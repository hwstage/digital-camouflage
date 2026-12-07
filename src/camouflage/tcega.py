"""Pinned TC-EGA/YOLOv2 reproduction with separately named evaluation protocols.

Run ``python -m camouflage.tcega --help``. The original numerical building blocks
are vendored with their license and provenance; orchestration is project code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.interpolate import interp1d
import torch
from torchvision.transforms import functional as TF

from .config import (
    configure_runtime,
    file_sha256,
    project_root,
    resolve_device,
    save_json,
    seed_everything,
)
from .engine import (
    detector_digest,
    draw_panel,
    environment_report,
    memory_report,
    new_run,
    synchronize,
)
from .inria import InriaDataset
from .metrics import summarize_detection
from ._vendor.tcega.generator_dim import GAN_dis
from ._vendor.tcega import utils as texture_utils
from ._vendor.tcega.yolo2 import load_data, utils as yolo_utils
from ._vendor.tcega.yolo2.darknet import Darknet

COMMIT = "87553e84d21a1ce707d2cd89ffb2a8db32753757"
EXPECTED_ASSETS = {
    "yolov2.weights": "d9945162ed6f54ce1a901e3ec537bdba4d572ecae7873087bd730e5a7942df3f",
    "EGA.pkl": "e9d900170e26677ff51cc8ff1b970392727e48dcd2bb6d5fc98a85a236372198",
    "TCEGA_z.npy": "32c448a49b52e43b0e5ae2c6509c996c0f478b699ca33298f26d9c6882a980a2",
}
VENDOR = Path(__file__).parent / "_vendor/tcega"


def asset_provenance(root: Path) -> dict:
    hashes = {}
    for name, expected in EXPECTED_ASSETS.items():
        path = root / name
        if not path.is_file() or file_sha256(path) != expected:
            raise ValueError(
                f"Missing/changed pinned TC-EGA asset: {path}; run scripts/prepare_tcega.py"
            )
        hashes[name] = expected
    return {
        "upstream_commit": COMMIT,
        "assets": hashes,
        "runner_sha256": file_sha256(Path(__file__)),
        "vendor_provenance": json.loads((VENDOR / "provenance.json").read_text(encoding="utf-8")),
        "vendor_runtime_hashes": {
            str(p.relative_to(VENDOR)): file_sha256(p) for p in sorted(VENDOR.rglob("*.py"))
        },
    }


def load_detector(weights: Path, device: torch.device):
    model = Darknet(str(VENDOR / "data/models/yolov2.cfg"))
    model.load_weights(str(weights / "yolov2.weights"))
    model.eval().requires_grad_(False).to(device)
    return model


def load_generator(weights: Path, device: torch.device, pretrained: bool = True):
    gan = GAN_dis(DIM=128, z_dim=128, img_shape=(324, 324))
    if pretrained:
        gan.load_state_dict(torch.load(weights / "EGA.pkl", map_location="cpu", weights_only=True))
    return gan.to(device)


def decode(model, output, threshold: float):
    raw = yolo_utils.get_region_boxes_general(output, model, threshold, "yolov2")
    # Upstream NMS is class agnostic, sorted by objectness, before person filtering.
    return [yolo_utils.nms(boxes.detach().clone(), 0.4).cpu() for boxes in raw]


def person_prediction(boxes: torch.Tensor, size: int = 416):
    selected = boxes[boxes[:, 6] == 0]
    xyxy = (
        torch.cat(
            (selected[:, :2] - selected[:, 2:4] / 2, selected[:, :2] + selected[:, 2:4] / 2), 1
        )
        * size
    )
    return {"boxes": xyxy, "scores": selected[:, 4]}


def paper_ap(predictions: list[torch.Tensor], labels: list[torch.Tensor]) -> dict:
    """The repository's objectness-ranked 100-point linear PR interpolation.

    This is intentionally NOT COCO's 101-point precision-envelope AP.
    Empty/undefined cases are represented as null rather than JSON NaN.
    """
    total, positives = 0, []
    for boxes, target in zip(predictions, labels, strict=True):
        truths = target[target[:, 0] == 0, 1:].tolist()
        total += len(truths)
        for box in boxes:
            if box[6].item() != 0:
                continue
            best_iou, best_index = 0.0, None
            for i, truth in enumerate(truths):
                overlap = float(yolo_utils.bbox_iou(truth, box, x1y1x2y2=False))
                if overlap > best_iou:
                    best_iou, best_index = overlap, i
            matched = best_iou > 0.5
            if matched:
                del truths[best_index]
            positives.append((box[4].item(), matched))
    positives.sort(key=lambda p: p[0], reverse=True)
    tp = np.cumsum([p[1] for p in positives])
    precision = tp / np.arange(1, len(tp) + 1)
    recall = tp / total if total else np.zeros_like(tp, dtype=float)
    if total and len(tp) > 1:
        samples = np.arange(0.0, 1.0, 0.01)
        value = interp1d(
            recall, precision, bounds_error=False, fill_value=(precision[np.argmin(recall)], 0.0)
        )(samples).mean()
        ap = float(value) if np.isfinite(value) else None
    elif total and len(tp) == 1:
        ap = float(precision[0] * recall[0])
    else:
        ap = None
    return {
        "AP": ap,
        "pseudo_gt_count": total,
        "person_predictions": len(positives),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "scores": [p[0] for p in positives],
        "matched": [p[1] for p in positives],
    }


@torch.no_grad()
def prepare_cache(data_root: Path, dataset: InriaDataset, model, provenance: dict, batch_size: int):
    definition = {
        "format_version": 1,
        "paths": dataset.paths,
        "image_size": 416,
        "preparation_batch_size": batch_size,
        "pseudo_confidence": 0.5,
        "nms_iou": 0.4,
        "max_labels": 15,
        "weights": provenance["assets"]["yolov2.weights"],
        "preprocess": "upstream pad RGB127 to square, Pillow bilinear Resize, PNG roundtrip",
        "loader_sha256": file_sha256(VENDOR / "yolo2/load_data.py"),
        "source_sha256": {p: file_sha256(dataset.raw / p) for p in dataset.paths},
        "annotation_sha256": {
            p: file_sha256(dataset.annotation_paths[p])
            for p in dataset.paths
            if p in dataset.annotation_paths
        },
        "annotation_manifest_sha256": file_sha256(dataset.source_path),
    }
    key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()[:20]
    folder = data_root / "processed/inria/tcega" / key
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["definition"] != definition:
            raise ValueError("Cache identity mismatch")
        for record in manifest["records"]:
            if file_sha256(folder / record["file"]) != record["image_sha256"]:
                raise ValueError("Prepared image changed")
        return folder, manifest
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    device = next(model.parameters()).device
    for start in range(0, len(dataset), batch_size):
        images, samples = [], []
        for i in range(start, min(start + batch_size, len(dataset))):
            sample = dataset[i]
            with Image.open(sample["image_path"]) as original:
                padded, _ = load_data.InriaDataset.pad_and_scale(
                    SimpleNamespace(imgsize=416), original.convert("RGB"), None
                )
            images.append(TF.to_tensor(padded))
            samples.append(sample)
        boxes_batch = decode(model, model(torch.stack(images).to(device)), 0.5)
        for sample, image, boxes in zip(samples, images, boxes_batch):
            labels = boxes[boxes[:, 6] == 0][:, [6, 0, 1, 2, 3]]
            if len(labels) > 15:
                raise ValueError("More than 15 pseudo labels; refusing silent truncation")
            # Original preparation saves text labels with six decimal places.
            labels = [[float(f"{v:.6f}") for v in row] for row in labels.tolist()]
            name = sample["image_id"] + ".png"
            TF.to_pil_image(image).save(folder / name)
            height, width = sample["original_size"]
            side = max(height, width)
            offset = torch.tensor([(side - width) // 2, (side - height) // 2] * 2)
            manual = (sample["original_boxes"] + offset) * (416 / side)
            records.append(
                {
                    "image_id": sample["image_id"],
                    "file": name,
                    "relative_path": sample["relative_path"],
                    "labels": labels,
                    "manual_boxes": manual.tolist(),
                    "image_sha256": file_sha256(folder / name),
                }
            )
        print(json.dumps({"preparing_pseudo_gt": len(records), "total": len(dataset)}), flush=True)
    manifest = {"definition": definition, "records": records}
    save_json(manifest_path, manifest)
    return folder, manifest


def cache_batch(folder: Path, records: list[dict], device: torch.device):
    images = []
    labels = torch.full((len(records), 15, 5), -1.0, device=device)
    for i, record in enumerate(records):
        with Image.open(folder / record["file"]) as image:
            images.append(TF.to_tensor(image.convert("RGB")))
        if record["labels"]:
            values = torch.tensor(record["labels"], device=device)
            labels[i, : len(values)] = values
    return torch.stack(images).to(device), labels


def apply_pattern(images, labels, pattern, transformer, applier):
    transformed = transformer(
        pattern, labels, 416, do_rotate=True, rand_loc=False, pooling="median", old_fasion=True
    )
    return applier(images, transformed)


@torch.no_grad()
def evaluate_pretrained(
    args, output: Path, model, gan, z, folder: Path, cache: dict, *, transformer_factory=None
):
    factory = load_data.PatchTransformer if transformer_factory is None else transformer_factory
    transformer, applier = factory().to(args.device), load_data.PatchApplier().to(args.device)
    records = cache["records"]
    predictions = {"clean": [], "tcega": []}
    labels_all, manual_targets, images_ids = [], [], []
    seed_everything(args.seed)
    # The upstream script consumes one random phase for its exported texture
    # before its test loop. Keep that draw in the seeded reproduction.
    crop, _, _ = texture_utils.random_crop(z, [9, 9], crop_type="recursive")
    TF.to_pil_image(gan.generate(crop)[0].cpu()).save(output / "pattern.png")
    conditions = []
    for start in range(0, len(records), args.batch_size):
        subset = records[start : start + args.batch_size]
        images, labels = cache_batch(folder, subset, args.device)
        crop, row, col = texture_utils.random_crop(z, [9, 9], crop_type="recursive")
        pattern = gan.generate(crop)
        patched = apply_pattern(images, labels, pattern, transformer, applier)
        outputs = {
            "clean": decode(model, model(images), 0.01),
            "tcega": decode(model, model(patched), 0.01),
        }
        conditions.append({"batch_start": start, "latent_phase": [int(row), int(col)]})
        for i, record in enumerate(subset):
            target = {
                "boxes": torch.tensor(record["manual_boxes"]).reshape(-1, 4),
                "image_id": record["image_id"],
            }
            manual_targets.append(target)
            images_ids.append(record["image_id"])
            labels_all.append(labels[i].cpu())
            for name in predictions:
                predictions[name].append(outputs[name][i])
            if start + i < 6:
                panels = [
                    draw_panel(
                        images[i],
                        target,
                        person_prediction(outputs["clean"][i]),
                        "YOLOv2 clean | manual GT green",
                        0.5,
                    ),
                    draw_panel(
                        patched[i],
                        target,
                        person_prediction(outputs["tcega"][i]),
                        "TC-EGA | confidence 0.5",
                        0.5,
                    ),
                ]
                canvas = Image.new("RGB", (640, 348))
                canvas.paste(panels[0], (0, 0))
                canvas.paste(panels[1], (320, 0))
                canvas.save(output / ("comparison_" + record["image_id"] + ".png"))
        print(json.dumps({"evaluated": len(labels_all), "total": len(records)}), flush=True)
    report = {
        "split": args.split,
        "dataset_protocol": args.protocol,
        "image_count": len(records),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "protocol": "upstream objectness>0.01, class-agnostic NMS0.4, person argmax class, IoU>0.5, linear PR100",
        "placement": "clean YOLOv2 pseudo boxes, max15, original stochastic PatchTransformer; no evaluation TPS",
        "pattern_policy": "fixed generator/4x4 latent; random toroidal crop phase per batch, as upstream",
        "manual_gt_note": "auxiliary continuous published xyxy extrema, not paper pseudo-GT",
        "paper_pseudo_gt": {},
        "manual_gt": {},
    }
    if transformer_factory is not None:
        report["placement"] = getattr(transformer, "description", type(transformer).__name__)
    serial = {}
    for name, boxes in predictions.items():
        report["paper_pseudo_gt"][name] = paper_ap(boxes, labels_all)
        manual_predictions = [person_prediction(b) for b in boxes]
        report["manual_gt"][name] = summarize_detection(
            manual_predictions, manual_targets, 0.5, 0.5
        )
        serial[name] = [
            {"image_id": identity, "raw_xywh_objectness_classconf_class": b.tolist()}
            for identity, b in zip(images_ids, boxes)
        ]
    save_json(output / "predictions.json", serial)
    save_json(output / "conditions.json", conditions)
    save_json(output / "evaluation.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "prepare"])
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--weights", type=Path, default=project_root() / "weights/tcega")
    parser.add_argument("--output-root", type=Path, default=project_root() / "outputs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--protocol", choices=["development", "official"], default="development")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    configure_runtime()
    seed_everything(args.seed)
    args.device = resolve_device(args.device)
    config = {
        k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items()
    }
    output = new_run(config, "tcega_" + args.command)
    save_json(output / "environment.json", environment_report(args.device))
    provenance = asset_provenance(args.weights)
    save_json(output / "provenance.json", provenance)
    model = load_detector(args.weights, args.device)
    dataset = InriaDataset(
        args.data_root, split=args.split, protocol=args.protocol, image_size=416, limit=args.limit
    )
    if not len(dataset):
        raise ValueError("No images to process")
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    before = detector_digest(model)
    started = time.perf_counter()
    folder, cache = prepare_cache(args.data_root, dataset, model, provenance, args.batch_size)
    save_json(
        output / "dataset.json",
        {"cache": str(folder), "records": cache["records"], "definition": cache["definition"]},
    )
    if args.command == "evaluate":
        gan = load_generator(args.weights, args.device).eval().requires_grad_(False)
        z = torch.from_numpy(np.load(args.weights / "TCEGA_z.npy", allow_pickle=False)).to(
            args.device
        )
        report = evaluate_pretrained(args, output, model, gan, z, folder, cache)
        summary = {
            "paper_ap": {k: v["AP"] for k, v in report["paper_pseudo_gt"].items()},
            "manual_gt": report["manual_gt"],
            "image_count": report["image_count"],
        }
    else:
        summary = {"prepared_images": len(cache["records"])}
    synchronize(args.device)
    summary.update(
        seconds=time.perf_counter() - started,
        detector_unchanged=before == detector_digest(model),
        **memory_report(args.device),
    )
    save_json(output / "summary.json", summary)
    if not summary["detector_unchanged"]:
        raise RuntimeError("Frozen detector changed during evaluation")
    print(
        json.dumps({"output": str(output), "summary": summary}, ensure_ascii=True, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
