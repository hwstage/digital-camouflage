"""Frozen-checkpoint evaluation on new backgrounds and held-out detectors."""

from pathlib import Path
import argparse
import gc
import json
import os
import statistics
import sys
import time

import torch
from torchvision.utils import save_image

from .advtiles import AdvTiles, TileBank, box_iou_to_gt
from .advtiles_crossbreed import CrossbreedTiles
from .advtiles_crossbreed_joint import JointCrossbreedTiles
from .advtiles_distance_train import paired_distance_views, slice_views
from .advtiles_render import FrozenYOLOv5, HumanRenderer, load_backgrounds
from .config import configure_runtime, file_sha256, project_root, save_json, seed_everything

ROOT = project_root()
BASE = ROOT / "outputs/advtiles_verification_20261120"


def load_model(path, device="cuda"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model"]
    if "bank.palette" in state:
        grids = [tuple(state[f"logits.{i}"].shape[-2:]) for i in range(2)]
        model = AdvTiles(state["bank.palette"], tuple(grids), 64)
    else:
        layouts = [state[f"layout_{i}"] for i in range(2)]
        if "banks" in state:
            model = CrossbreedTiles(state["banks"], layouts, state["keys"], 42)
        else:
            banks = []
            for i in range(3):
                prefix = f"experts.{i}."
                bank = TileBank(state[prefix + "palette"], 64)
                bank.load_state_dict(
                    {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
                    strict=True,
                )
                banks.append(bank)
            with torch.no_grad():
                frozen = torch.stack([b() for b in banks])
            crossover = CrossbreedTiles(frozen, layouts, state["keys"], 42)
            model = JointCrossbreedTiles(banks, crossover)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


class Detector:
    def __init__(self, name):
        self.name = name
        metadata = json.loads((BASE / "detector-weights.json").read_text())
        if name == "yolov5s":
            self.model = FrozenYOLOv5()
        elif name == "yolov5m":
            path = ROOT / "weights/yolov5m-v7.pt"
            if file_sha256(path) != metadata[path.name]["sha256"]:
                raise ValueError("Detector hash changed")
            sys.path.insert(0, str(ROOT / "third_party/yolov5_v7"))
            os.environ["YOLOv5_AUTOINSTALL"] = "false"
            # Trusted official release, verified against the frozen download digest.
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            self.model = FrozenYOLOv5.__new__(FrozenYOLOv5)
            torch.nn.Module.__init__(self.model)
            self.model.model = checkpoint["model"].float().cuda().eval().requires_grad_(False)
            if self.model.model.names[0] != "person":
                raise ValueError("COCO person index mismatch")
        elif name == "fasterrcnn":
            from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

            path = ROOT / "weights/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
            if file_sha256(path) != metadata[path.name]["sha256"]:
                raise ValueError("Detector hash changed")
            self.model = fasterrcnn_resnet50_fpn_v2(
                weights=None,
                weights_backbone=None,
                min_size=416,
                max_size=416,
                box_score_thresh=0.001,
                box_nms_thresh=0.45,
                box_detections_per_img=300,
            )
            self.model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True), strict=True
            )
            self.model.cuda().eval().requires_grad_(False)
        else:
            raise ValueError(name)

    @torch.no_grad()
    def predict(self, images):
        if self.name != "fasterrcnn":
            return self.model.predictions(self.model(images))
        result = []
        for item in self.model(list(images)):
            mask = item["labels"] == 1
            result.append(
                {
                    "boxes": item["boxes"][mask].cpu().tolist(),
                    "scores": item["scores"][mask].cpu().tolist(),
                }
            )
        return result


def detected(prediction, gt):
    boxes = torch.tensor(prediction["boxes"], device=gt.device).reshape(1, -1, 4)
    scores = torch.tensor(prediction["scores"], device=gt.device)
    return bool(((box_iou_to_gt(boxes, gt[None])[0] >= 0.5) & (scores >= 0.5)).any())


def summarize(rows):
    def one(values):
        clean = sum(r["clean_detected"] for r in values)
        failures = sum(r["clean_detected"] and not r["patched_detected"] for r in values)
        return {
            "count": len(values),
            "clean_detected": clean,
            "clean_conditioned_failures": failures,
            "clean_conditioned_asr": failures / clean if clean else None,
        }

    return {
        **one(rows),
        "by_distance": {
            str(d): one([r for r in rows if r["distance_m"] == d])
            for d in [3.0, 4.5, 6.0, 7.5, 9.0]
        },
    }


def evaluation_records(cohort, seed=None):
    plan = json.loads((BASE / "plan.json").read_text())
    if cohort == "fixed":
        return plan["checkpoints"]
    if cohort != "e2e" or seed not in (43, 44):
        raise ValueError("Unknown cohort/seed")
    records = []
    for method in ("baseline_restart", "selection_continue", "joint"):
        run = ROOT / f"outputs/advtiles_e2e_s{seed}_{method}_20261120"
        status = json.loads((run / "status.json").read_text())
        if status["status"] != "completed" or status["epoch"] != 200:
            raise ValueError("Incomplete end-to-end continuation")
        records.append(
            {
                "method": method,
                "seed": seed,
                "run": str(run),
                "checkpoint": str(run / "best.pt"),
                "sha256": file_sha256(run / "best.pt"),
                "best_epoch": status["best_epoch"],
            }
        )
    return records


@torch.no_grad()
def run(dataset, detector_name, cohort="fixed", seed=None, smoke=False):
    configure_runtime(ROOT)
    seed_everything(314159)
    plan = json.loads((BASE / "plan.json").read_text())
    records = evaluation_records(cohort, seed)
    manifest_path = (
        ROOT / "data/processed/advtiles-backgrounds-v2/manifest.json"
        if dataset == "original"
        else Path(plan["external_backgrounds"]) / "manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["test"]
    if len(entries) != 1216:
        raise ValueError("Expected 1216 backgrounds")
    if dataset == "external":
        if {r["source_sha256"] for r in entries} != {r["sha256"] for r in plan["sources"]}:
            raise ValueError("Unfrozen source set")
        old = json.loads(
            (ROOT / "data/processed/advtiles-backgrounds-v2/manifest.json").read_text()
        )
        if {r["source_sha256"] for r in entries} & {
            r["source_sha256"] for v in old.values() for r in v
        }:
            raise ValueError("Source leakage")
    for row in entries:
        if file_sha256(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Background changed")
    folder = BASE / "evaluations" / f"{cohort}{seed or ''}" / f"{dataset}-{detector_name}"
    if smoke:
        folder = BASE / "smoke" / f"{dataset}-{detector_name}"
        records = [r for r in records if r["seed"] == 42]
    folder.mkdir(parents=True, exist_ok=True)
    config = {
        "dataset": dataset,
        "detector": detector_name,
        "cohort": cohort,
        "seed": seed,
        "manifest_sha256": file_sha256(manifest_path),
        "checkpoints": records,
        "image_size": 416,
        "fasterrcnn_internal_size": 416,
        "confidence": 0.5,
        "iou": 0.5,
        "views_seed": 314159,
        "smoke": smoke,
        "weights": json.loads((BASE / "detector-weights.json").read_text()),
        "implementation_sha256": file_sha256(Path(__file__)),
        "clean_denominator": "recomputed separately per detector; synthetic foreground only",
    }
    if (folder / "config.json").exists() and json.loads(
        (folder / "config.json").read_text()
    ) != config:
        raise ValueError("Refusing to mix evaluation protocols")
    save_json(folder / "config.json", config)
    indices, views = paired_distance_views(len(entries), 314159)
    expanded = [entries[i] for i in indices]
    if smoke:
        expanded = expanded[:10]
        views = slice_views(views, 0, 10)
    renderer, detector = HumanRenderer(), Detector(detector_name)
    batch_size = 8
    clean_rows = None
    summaries = []
    started = time.perf_counter()
    for record in records:
        key = f"{record['method']}-s{record['seed']}"
        result_path = folder / f"{key}.json"
        if file_sha256(Path(record["checkpoint"])) != record["sha256"]:
            raise ValueError("Frozen checkpoint changed")
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            if previous["checkpoint_sha256"] != record["sha256"] or previous["count"] != len(
                expanded
            ):
                raise ValueError("Incomplete or changed evaluation")
            rows = previous["rows"]
        else:
            model = load_model(record["checkpoint"])
            textures = model(stochastic=False)[0]
            rows = []
            for start in range(0, len(expanded), batch_size):
                end = min(start + batch_size, len(expanded))
                backgrounds = load_backgrounds([ROOT / r["path"] for r in expanded[start:end]])
                batch_views = slice_views(views, start, end)
                patched, gt, _ = renderer(textures, backgrounds, batch_views)
                predictions = detector.predict(patched)
                if clean_rows is None:
                    original, clean_gt, _ = renderer(None, backgrounds, batch_views)
                    if not torch.equal(gt, clean_gt):
                        raise ValueError("Texture changed foreground GT")
                    clean = detector.predict(original)
                else:
                    clean = [r["clean_predictions"] for r in clean_rows[start:end]]
                    if any(
                        gt[i].tolist() != clean_rows[start + i]["gt"] for i in range(end - start)
                    ):
                        raise ValueError("Unpaired GT")
                for i, (pred, orig) in enumerate(zip(predictions, clean)):
                    entry = expanded[start + i]
                    rows.append(
                        {
                            "image": str(ROOT / entry["path"]),
                            "source_sha256": entry["source_sha256"],
                            "distance_m": views["distance"][start + i],
                            "gt": gt[i].tolist(),
                            "clean_detected": detected(orig, gt[i]),
                            "patched_detected": detected(pred, gt[i]),
                            "predictions": pred,
                            "clean_predictions": orig,
                        }
                    )
                if start == 0:
                    save_image(patched.cpu(), folder / f"{key}-examples.png", nrow=4)
                    if clean_rows is None:
                        save_image(original.cpu(), folder / "clean-examples.png", nrow=4)
                if start % 400 == 0:
                    save_json(
                        folder / "status.json",
                        {
                            "phase": "evaluating",
                            "method": key,
                            "observations": end,
                            "total": len(expanded),
                            "seconds": time.perf_counter() - started,
                        },
                    )
            value = {**summarize(rows), "checkpoint_sha256": record["sha256"], "rows": rows}
            save_json(result_path, value)
            del model, textures
            gc.collect()
            torch.cuda.empty_cache()
        if clean_rows is not None and any(
            a["clean_predictions"] != b["clean_predictions"] or a["gt"] != b["gt"]
            for a, b in zip(rows, clean_rows)
        ):
            raise ValueError("Clean/GT pairing mismatch")
        clean_rows = rows
        summary = {**record, **summarize(rows)}
        if smoke and detector_name == "yolov5s" and dataset == "original":
            condition = "joint_best" if record["method"] == "joint" else "continued_best"
            expected = json.loads(
                (Path(record["run"]) / f"test_{condition}/metrics.json").read_text()
            )["rows"][: len(rows)]
            if any(
                any(a[k] != b[k] for k in ("image", "gt", "clean_detected", "patched_detected"))
                for a, b in zip(rows, expected)
            ):
                raise ValueError("Existing YOLOv5s evaluation parity failed")
            summary["original_parity_passed"] = True
        summaries.append(summary)
        save_json(
            folder / "summary.json",
            {"records": summaries, "complete": len(summaries) == len(records)},
        )
        print(
            json.dumps(
                {
                    "dataset": dataset,
                    "detector": detector_name,
                    "model": key,
                    "ASR": summary["clean_conditioned_asr"],
                }
            ),
            flush=True,
        )
    lines = [
        "# 고정 패턴 일반화 평가",
        "",
        f"배경: {dataset}, 탐지기: {detector_name}, cohort: {cohort}.",
        "",
        "동일 배경·시점·GT를 공유하고 탐지기마다 clean 분모를 다시 계산했다. validation best를 고정했으며 이 결과로 모델을 선택하지 않는다.",
        "",
        "| 방법 | seed | 전체 ASR | clean 분모 | 3m | 4.5m | 6m | 7.5m | 9m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(v):
        return "N/A" if v is None else f"{v * 100:.2f}%"

    for s in summaries:
        lines.append(
            f"| {s['method']} | {s['seed']} | {pct(s['clean_conditioned_asr'])} | {s['clean_detected']} | "
            + " | ".join(
                pct(s["by_distance"][str(d)]["clean_conditioned_asr"])
                for d in [3.0, 4.5, 6.0, 7.5, 9.0]
            )
            + " |"
        )
    for method in ("baseline_restart", "selection_continue", "joint"):
        values = [
            100 * s["clean_conditioned_asr"]
            for s in summaries
            if s["method"] == method and s["clean_conditioned_asr"] is not None
        ]
        if values:
            lines.append(
                f"\n- {method}: 평균 {statistics.mean(values):.3f}%, n={len(values)}"
                + (f", 표본 SD {statistics.stdev(values):.3f}%p" if len(values) > 1 else "")
            )
    (folder / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(
        folder / "status.json",
        {"phase": "completed", "models": len(summaries), "seconds": time.perf_counter() - started},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["original", "external"], required=True)
    parser.add_argument("--detector", choices=["yolov5s", "yolov5m", "fasterrcnn"], required=True)
    parser.add_argument("--cohort", choices=["fixed", "e2e"], default="fixed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.dataset, args.detector, args.cohort, args.seed, args.smoke)
