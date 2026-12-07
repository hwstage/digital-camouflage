"""Paired, resumable evaluation of frozen AdvTiles patterns."""

from pathlib import Path
import argparse
import json
import time

import torch
from torchvision.utils import save_image

from .config import project_root, configure_runtime, seed_everything, file_sha256, save_json
from .advtiles import box_iou_to_gt
from .advtiles_distance_train import paired_distance_views, slice_views
from .advtiles_render import HumanRenderer, load_backgrounds
from .advtiles_verification_eval import Detector, load_model
from .pattern_sensitivity import CONDITIONS, transform_textures, transform_images

ROOT = project_root()
BASE = ROOT / "outputs/pattern_sensitivity_20261123"


class ExtendedDetector:
    def __init__(self, name, plan):
        self.name = name
        if name in ("yolov5s", "yolov5m", "fasterrcnn"):
            self.original = Detector(name)
            self.model = self.original.model
        else:
            from torchvision.models.detection import fcos_resnet50_fpn, retinanet_resnet50_fpn_v2

            factory = {"fcos": fcos_resnet50_fpn, "retinanet": retinanet_resnet50_fpn_v2}[name]
            weight = plan["weights"][name]
            if file_sha256(Path(weight["path"])) != weight["sha256"]:
                raise ValueError("Weight hash mismatch")
            self.model = factory(
                weights=None,
                weights_backbone=None,
                min_size=416,
                max_size=416,
                score_thresh=0.001,
                nms_thresh=0.45,
                detections_per_img=300,
            )
            self.model.load_state_dict(
                torch.load(weight["path"], map_location="cpu", weights_only=True), strict=True
            )
            self.model.cuda().eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, images):
        if hasattr(self, "original"):
            return self.original.predict(images)
        result = []
        for item in self.model(list(images)):
            select = item["labels"] == 1
            result.append(
                {
                    "boxes": item["boxes"][select].cpu().tolist(),
                    "scores": item["scores"][select].cpu().tolist(),
                }
            )
        return result


def matched_scores(predictions, boxes):
    scores = []
    for prediction, gt in zip(predictions, boxes):
        candidate = torch.tensor(prediction["boxes"], device=gt.device).reshape(1, -1, 4)
        iou = box_iou_to_gt(candidate, gt[None])[0]
        confidence = torch.tensor(prediction["scores"], device=gt.device)
        matched = confidence[iou >= 0.5]
        scores.append(float(matched.max()) if matched.numel() else 0.0)
    return scores


def metrics(clean, patched, distances):
    def one(indices, threshold=0.5):
        denominator = sum(clean[i] >= threshold for i in indices)
        failures = sum(clean[i] >= threshold and patched[i] < threshold for i in indices)
        return {
            "count": len(indices),
            "clean_detected": denominator,
            "clean_conditioned_failures": failures,
            "asr": failures / denominator if denominator else None,
            "mean_matched_confidence": sum(patched[i] for i in indices) / len(indices)
            if indices
            else None,
        }

    all_indices = list(range(len(clean)))
    return {
        **one(all_indices),
        "by_distance": {
            str(d): one([i for i, v in enumerate(distances) if v == d])
            for d in (3.0, 4.5, 6.0, 7.5, 9.0)
        },
        "by_threshold": {str(t): one(all_indices, t) for t in (0.3, 0.5, 0.7)},
    }


def scenes(plan, dataset):
    entries = plan["datasets"][dataset]
    if dataset in ("original_subset", "inria_raw_subset"):
        _, full = paired_distance_views(len(plan["datasets"]["original_full"]), plan["views_seed"])
        indices = [5 * i + d for i in plan["original_subset_indices"] for d in range(5)]
        views = {key: [values[i] for i in indices] for key, values in full.items()}
    elif dataset == "coco_subset":
        _, full = paired_distance_views(len(plan["datasets"]["coco_full"]), plan["views_seed"])
        views = slice_views(full, 0, len(entries) * 5)
    else:
        _, views = paired_distance_views(len(entries), plan["views_seed"])
    return [entry for entry in entries for _ in range(5)], views


@torch.no_grad()
def run(args):
    configure_runtime(ROOT)
    seed_everything(314159)
    plan = json.loads((BASE / "plan.json").read_text())
    if plan["conditions"] != CONDITIONS:
        raise ValueError("Transform protocol changed")
    for path, digest in plan["pins"].items():
        if file_sha256(ROOT / path) != digest:
            raise ValueError("Pinned file changed: " + path)
    selected = args.conditions.split(",")
    records = [r for r in plan["records"] if args.methods == "all" or r["method"] == "joint"]
    if args.smoke:
        records = [r for r in records if r["seed"] == 43 and r["method"] == "joint"]
    folder = BASE / ("smoke" if args.smoke else "evaluations") / f"{args.dataset}--{args.detector}"
    folder.mkdir(parents=True, exist_ok=True)
    entries, views = scenes(plan, args.dataset)
    if args.smoke:
        entries = entries[:10]
        views = slice_views(views, 0, 10)
    for entry in {e["path"]: e for e in entries}.values():
        if file_sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Background hash mismatch")
    config = {
        "plan_sha256": file_sha256(BASE / "plan.json"),
        "dataset": args.dataset,
        "detector": args.detector,
        "smoke": args.smoke,
        "count": len(entries),
    }
    if (folder / "config.json").exists() and json.loads(
        (folder / "config.json").read_text()
    ) != config:
        raise ValueError("Refusing mixed evaluation configs")
    save_json(folder / "config.json", config)
    save_json(folder / "scenes.json", {"entries": entries, "views": views})
    renderer, detector = HumanRenderer(), ExtendedDetector(args.detector, plan)
    batch = plan["batch_size"]
    start_time = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    clean_cache = {}
    completed = []
    for record in records:
        if file_sha256(Path(record["checkpoint"])) != record["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        model = load_model(record["checkpoint"])
        textures = model(stochastic=False)[0]
        for condition in selected:
            result_path = folder / f"{record['id']}--{condition}.json"
            if result_path.exists():
                previous = json.loads(result_path.read_text())
                if previous["checkpoint_sha256"] != record["sha256"] or previous["count"] != len(
                    entries
                ):
                    raise ValueError("Result metadata mismatch")
                completed.append(result_path.name)
                continue
            spec = CONDITIONS[condition]
            clean_key = condition if spec["domain"] == "image" else "original"
            clean_path = folder / f"clean--{clean_key}.json"
            if clean_key not in clean_cache and clean_path.exists():
                clean_cache[clean_key] = json.loads(clean_path.read_text())
                if len(clean_cache[clean_key]["scores"]) != len(entries):
                    raise ValueError("Truncated clean cache")
            cached = clean_cache.get(clean_key)
            clean_scores = [] if cached is None else cached["scores"]
            gt_rows = [] if cached is None else cached["gt"]
            patch_scores = []
            altered = transform_textures(textures, condition)
            if any(
                x.shape != y.shape or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1
                for x, y in zip(altered, textures)
            ):
                raise ValueError("Invalid texture transform")
            condition_start = time.perf_counter()
            for offset in range(0, len(entries), batch):
                end = min(offset + batch, len(entries))
                background = load_backgrounds([ROOT / e["path"] for e in entries[offset:end]])
                view = slice_views(views, offset, end)
                patched, gt, _ = renderer(altered, background, view)
                patched = transform_images(patched, condition)
                patch_scores.extend(matched_scores(detector.predict(patched), gt))
                if cached is None:
                    clean, clean_gt, _ = renderer(None, background, view)
                    assert torch.equal(gt, clean_gt)
                    clean = transform_images(clean, condition)
                    clean_scores.extend(matched_scores(detector.predict(clean), gt))
                    gt_rows.extend(gt.tolist())
                    if offset == 0:
                        save_image(clean, folder / f"clean--{clean_key}.png", nrow=4)
                else:
                    assert gt.tolist() == gt_rows[offset:end]
                if offset == 0:
                    save_image(patched, folder / f"{record['id']}--{condition}.png", nrow=4)
                if offset % 400 == 0:
                    save_json(
                        folder / "status.json",
                        {
                            "phase": "evaluating",
                            "record": record["id"],
                            "condition": condition,
                            "observations": end,
                            "total": len(entries),
                            "seconds": time.perf_counter() - start_time,
                        },
                    )
            if cached is None:
                clean_cache[clean_key] = {"scores": clean_scores, "gt": gt_rows}
                save_json(clean_path, clean_cache[clean_key])
            result = {
                **metrics(clean_scores, patch_scores, views["distance"]),
                "record": record,
                "condition": condition,
                "domain": spec["domain"],
                "checkpoint_sha256": record["sha256"],
                "clean_cache": clean_path.name,
                "matched_scores": patch_scores,
                "seconds": time.perf_counter() - condition_start,
                "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            # Check exact original binary outcomes against the already completed evaluation.
            if (
                args.dataset == "original_full"
                and args.detector == "yolov5s"
                and condition == "original"
            ):
                test = "joint_best" if record["method"] == "joint" else "continued_best"
                expected = json.loads(
                    (Path(record["run"]) / f"test_{test}/metrics.json").read_text()
                )["rows"][: len(entries)]
                if any(
                    (c >= 0.5) != r["clean_detected"] or (p >= 0.5) != r["patched_detected"]
                    for c, p, r in zip(clean_scores, patch_scores, expected)
                ):
                    raise ValueError("Original evaluation parity failed")
                result["original_parity_passed"] = True
            save_json(result_path, result)
            completed.append(result_path.name)
            print(
                json.dumps(
                    {
                        "record": record["id"],
                        "condition": condition,
                        "dataset": args.dataset,
                        "detector": args.detector,
                        "ASR": result["asr"],
                        "seconds": result["seconds"],
                    }
                ),
                flush=True,
            )
        del model, textures
        torch.cuda.empty_cache()
    save_json(
        folder / "status.json",
        {
            "phase": "completed",
            "completed_this_job": completed,
            "seconds": time.perf_counter() - start_time,
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--detector",
        required=True,
        choices=["yolov5s", "yolov5m", "fasterrcnn", "retinanet", "fcos"],
    )
    parser.add_argument("--conditions", default="original")
    parser.add_argument("--methods", choices=["all", "joint"], default="joint")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
