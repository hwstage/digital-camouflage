"""Bounded smoke checks, pattern optimization, and controlled evaluation."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from .config import file_sha256, resolve_device, save_json, seed_everything
from .data import PennFudanDataset
from .metrics import clean_conditioned_failure, summarize_detection
from .model import FrozenYOLO11, person_suppression_loss
from .patch import DigitalCamouflagePatch, baseline_pattern, render_patch, total_variation


def make_dataset(config: dict, split: str, limit: int | None = None):
    name = config.get("dataset", {}).get("name", "penn_fudan")
    if name == "inria":
        from .inria import InriaDataset

        return InriaDataset(
            Path(config["data_root"]),
            split=split,
            image_size=config["image_size"],
            limit=limit,
            annotations_path=config.get("annotations_path"),
            protocol=config["dataset"].get("protocol", "development"),
            include_negatives=config["dataset"].get("include_negatives", False),
        )
    if name != "penn_fudan":
        raise ValueError(f"Unknown dataset: {name}")
    return PennFudanDataset(
        Path(config["data_root"]),
        split=split,
        image_size=config["image_size"],
        limit=limit,
        annotations_path=config.get("annotations_path"),
    )


def split_fingerprint(config: dict) -> str:
    if config.get("dataset", {}).get("name", "penn_fudan") == "penn_fudan":
        return file_sha256(Path(config["data_root"]) / "processed/penn_fudan/splits.json")
    dataset = make_dataset(config, "train")
    payload = {"manifest": file_sha256(dataset.split_manifest_path), "dataset": config["dataset"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def new_run(config: dict, purpose: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = Path(config["output_root"]) / f"{purpose}_{timestamp}"
    path.mkdir(parents=True, exist_ok=False)
    save_json(path / "config.json", config)
    return path


def environment_report(device: torch.device) -> dict:
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "kornia", "numpy", "Pillow"):
        packages[name] = importlib.metadata.version(name)
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "device": str(device),
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        free, total = torch.cuda.mem_get_info(device)
        info.update(
            gpu_name=props.name,
            capability=list(torch.cuda.get_device_capability(device)),
            total_vram_mib=total / 2**20,
            free_vram_mib=free / 2**20,
            torch_arch_list=torch.cuda.get_arch_list(),
        )
    return info


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_report(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def detector_digest(model: FrozenYOLO11) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def create_patch(config: dict, device: torch.device) -> DigitalCamouflagePatch:
    values = config["patch"]
    return DigitalCamouflagePatch(
        grid_size=values["grid_size"],
        patch_size=values["patch_size"],
        palette=values["palette"],
        seed=config["seed"],
    ).to(device)


def load_patch(
    checkpoint_path: Path, config: dict, device: torch.device
) -> tuple[DigitalCamouflagePatch, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported patch checkpoint format")
    expected = {key: config["patch"][key] for key in ("grid_size", "patch_size", "palette")}
    if checkpoint["patch_config"] != expected:
        raise ValueError("Checkpoint grid/size/palette differs from the current config")
    patch = create_patch(config, device)
    patch.load_state_dict(checkpoint["patch_state"])
    return patch, checkpoint


def save_checkpoint(
    path: Path,
    config: dict,
    patch: DigitalCamouflagePatch,
    optimizer: torch.optim.Optimizer,
    step: int,
    detector: FrozenYOLO11,
    purpose: str,
    scaler=None,
) -> None:
    payload = {
        "format_version": 1,
        "purpose": purpose,
        "step": step,
        "patch_config": {
            key: config["patch"][key] for key in ("grid_size", "patch_size", "palette")
        },
        "patch_state": {key: tensor.detach().cpu() for key, tensor in patch.state_dict().items()},
        "optimizer_state": optimizer.state_dict(),
        "detector_sha256": detector.weights_sha256,
        "split_sha256": split_fingerprint(config),
        "seed": config["seed"],
        "scaler_state": scaler.state_dict() if scaler is not None else {},
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def composite(
    images: torch.Tensor,
    pattern: torch.Tensor,
    targets: list[dict],
    config: dict,
    *,
    eot=None,
    seed=None,
):
    generator = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
    return render_patch(
        images,
        pattern,
        targets,
        opacity=config["patch"]["opacity"],
        transforms=eot,
        generator=generator,
        min_box_size=config["patch"]["min_box_size"],
    )


def prediction_options(config: dict) -> dict:
    values = config["eval"]
    return {
        "score_floor": values["prediction_floor"],
        "nms_iou": values["nms_iou"],
        "max_detections": values["max_detections"],
    }


def draw_panel(
    tensor: torch.Tensor, target: dict, prediction: dict, title: str, threshold: float
) -> Image.Image:
    array = (
        tensor.detach().float().cpu().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    )
    image = Image.fromarray(array)
    draw = ImageDraw.Draw(image)
    for box in target["boxes"].tolist():
        draw.rectangle(box, outline=(30, 210, 80), width=2)
    for box, score in zip(prediction["boxes"].tolist(), prediction["scores"].tolist()):
        if score >= threshold:
            draw.rectangle(box, outline=(245, 65, 65), width=2)
            draw.text((box[0], max(0, box[1] - 12)), f"person {score:.2f}", fill=(245, 65, 65))
    image.thumbnail((320, 320))
    panel = Image.new("RGB", (320, 348), (245, 245, 245))
    panel.paste(image, (0, 28))
    ImageDraw.Draw(panel).text((8, 8), title, fill=(25, 25, 25))
    return panel


@torch.no_grad()
def evaluate(
    config: dict,
    detector: FrozenYOLO11,
    *,
    patch: DigitalCamouflagePatch | None = None,
    split: str = "val",
    limit: int | None = None,
    output: Path,
    save_examples: int = 3,
) -> dict:
    device = next(detector.parameters()).device
    dataset = make_dataset(config, split, limit)
    patch_args = {key: config["patch"][key] for key in ("grid_size", "patch_size", "palette")}
    variants = {
        name: baseline_pattern(name, **patch_args, seed=config["seed"], device=device)
        for name in ("solid", "random", "camo")
    }
    if patch is not None:
        variants["learned"] = patch(hard=True)
    all_predictions = {name: [] for name in ("clean", *variants)}
    targets, eligible_masks, coverage_records = [], [], []
    for index in range(len(dataset)):
        target = dataset[index]
        images = target["image"][None].to(device)
        clean_prediction = detector.predict(images, **prediction_options(config))[0]
        all_predictions["clean"].append(clean_prediction)
        targets.append({"boxes": target["boxes"], "image_id": target["image_id"]})
        panels = []
        if index < save_examples:
            panels.append(
                draw_panel(
                    images[0],
                    target,
                    clean_prediction,
                    "clean | GT green, prediction red",
                    config["eval"]["confidence_threshold"],
                )
            )
        reference_coverage = None
        reference_meta = None
        for name, pattern in variants.items():
            patched, coverage, metadata = composite(images, pattern, [target], config)
            if reference_coverage is None:
                reference_coverage, reference_meta = coverage, metadata[0]
            elif not torch.equal(reference_coverage, coverage):
                raise RuntimeError("Unfair evaluation: baseline application masks differ")
            prediction = detector.predict(patched, **prediction_options(config))[0]
            all_predictions[name].append(prediction)
            if index < save_examples:
                panels.append(
                    draw_panel(
                        patched[0], target, prediction, name, config["eval"]["confidence_threshold"]
                    )
                )
        eligible = torch.zeros(len(target["boxes"]), dtype=torch.bool)
        eligible[reference_meta["applied_indices"]] = True
        eligible_masks.append(eligible)
        coverage_records.append(
            {
                "image_id": target["image_id"],
                "quad_sources": target["quad_sources"],
                **reference_meta,
            }
        )
        if panels:
            canvas = Image.new("RGB", (320 * len(panels), 348))
            for column, panel in enumerate(panels):
                canvas.paste(panel, (320 * column, 0))
            output.mkdir(parents=True, exist_ok=True)
            canvas.save(output / f"comparison_{target['image_id']}.png")
    rows = []
    for name, predictions in all_predictions.items():
        metrics = summarize_detection(
            predictions,
            targets,
            config["eval"]["confidence_threshold"],
            config["eval"]["match_iou"],
        )
        failure = clean_conditioned_failure(
            all_predictions["clean"],
            predictions,
            targets,
            eligible_masks,
            conf=config["eval"]["confidence_threshold"],
            iou=config["eval"]["match_iou"],
        )
        rows.append(
            {
                "variant": name,
                **metrics,
                "failure_rate": failure["rate"],
                "failure_numerator": failure["numerator"],
                "failure_denominator": failure["denominator"],
            }
        )
    total = sum(len(target["boxes"]) for target in targets)
    eligible_count = sum(int(mask.sum()) for mask in eligible_masks)
    report = {
        "split": split,
        "image_count": len(dataset),
        "image_ids": dataset.image_ids,
        "gt_count": total,
        "applied_gt_count": eligible_count,
        "application_rate": eligible_count / total if total else None,
        "dataset": config.get("dataset", {"name": "penn_fudan"}),
        "placement": (
            "fixed original-image torso quads; bbox approximation, no person/garment masks"
            if config.get("dataset", {}).get("name") == "inria"
            else "fixed original-image torso quads intersected with PERSON masks; not garment simulation"
        ),
        "prediction_options": prediction_options(config),
        "evaluation_config": config["eval"],
        "rows": rows,
        "coverage": coverage_records,
    }
    save_json(output / "evaluation.json", report)
    fields = [
        "variant",
        "AP50",
        "AP50_95",
        "precision",
        "recall",
        "tp",
        "fp",
        "fn",
        "totalgt",
        "failure_rate",
        "failure_numerator",
        "failure_denominator",
    ]
    with (output / "evaluation.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    serialized = {
        name: [
            {
                "image_id": target["image_id"],
                "boxes": prediction["boxes"].tolist(),
                "scores": prediction["scores"].tolist(),
            }
            for target, prediction in zip(targets, predictions)
        ]
        for name, predictions in all_predictions.items()
    }
    save_json(output / "predictions.json", serialized)
    return report


def optimize(
    config: dict,
    *,
    steps: int,
    purpose: str,
    train_limit: int | None = None,
    eval_limit: int | None = None,
    resume: Path | None = None,
) -> tuple[Path, dict]:
    if steps < 1:
        raise ValueError("steps must be positive")
    device = resolve_device(config["device"])
    seed_everything(config["seed"], config["cpu_threads"])
    output = new_run(config, purpose)
    save_json(output / "environment.json", environment_report(device))
    dataset = make_dataset(config, "train", train_limit)
    detector = FrozenYOLO11(config["weights"], device)
    before_detector = detector_digest(detector)
    patch = create_patch(config, device)
    optimizer = torch.optim.Adam([patch.logits], lr=config["train"]["learning_rate"])
    initial_step = 0
    if resume:
        patch, checkpoint = load_patch(resume, config, device)
        if checkpoint["detector_sha256"] != detector.weights_sha256:
            raise ValueError("Checkpoint detector weights differ")
        split_hash = split_fingerprint(config)
        if checkpoint["split_sha256"] != split_hash or checkpoint["seed"] != config["seed"]:
            raise ValueError("Checkpoint data split or seed differs")
        optimizer = torch.optim.Adam([patch.logits], lr=config["train"]["learning_rate"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        initial_step = checkpoint["step"]
    original_logits = patch.logits.detach().clone()
    patch.export_png(output / "patch_initial.png")
    use_amp = config["train"]["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if resume and checkpoint.get("scaler_state") and use_amp:
        scaler.load_state_dict(checkpoint["scaler_state"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    history = []
    synchronize(device)
    started = time.perf_counter()
    best_validation = float("inf")
    for step in range(initial_step, initial_step + steps):
        # Step-derived sampling also keeps resumed data/EOT choices reproducible.
        chooser = random.Random(config["seed"] + step)
        indices = chooser.sample(range(len(dataset)), min(config["batch_size"], len(dataset)))
        batch = [dataset[index] for index in indices]
        images = torch.stack([sample["image"] for sample in batch]).to(device)
        optimizer.zero_grad(set_to_none=True)
        synchronize(device)
        tick = time.perf_counter()
        pattern = patch(temperature=config["patch"]["temperature"], hard=config["patch"]["hard"])
        patched, coverage, metadata = composite(
            images, pattern, batch, config, eot=config["train"]["eot"], seed=config["seed"] + step
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            boxes, scores = detector(patched)
            detection_loss = person_suppression_loss(
                boxes.float(),
                scores.float(),
                batch,
                [row["applied_indices"] for row in metadata],
                topk=config["train"]["loss_topk"],
            )
        tv = total_variation(pattern)
        loss = detection_loss + config["train"]["tv_weight"] * tv
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        detection_gradient_norm = None
        if purpose == "smoke" or step == initial_step:
            # TV alone could update a patch even if the detector graph broke.
            # Verify the detector-only gradient, with scaling to avoid FP16 underflow.
            detection_gradient = (
                torch.autograd.grad(
                    detection_loss * scaler.get_scale(),
                    patch.logits,
                    retain_graph=True,
                )[0]
                / scaler.get_scale()
            )
            if not torch.isfinite(detection_gradient).all() or detection_gradient.abs().max() == 0:
                raise RuntimeError("Detector-only gradient failed to reach the patch")
            detection_gradient_norm = float(detection_gradient.norm())
            del detection_gradient
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient = patch.logits.grad
        if gradient is None or not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
            raise RuntimeError("Patch gradient is missing, zero, or non-finite")
        gradient_norm = torch.nn.utils.clip_grad_norm_([patch.logits], config["train"]["grad_clip"])
        if any(parameter.grad is not None for parameter in detector.parameters()):
            raise RuntimeError("Frozen detector unexpectedly accumulated gradients")
        scaler.step(optimizer)
        scaler.update()
        synchronize(device)
        row = {
            "step": step + 1,
            "loss": float(loss.detach()),
            "detection_loss": float(detection_loss.detach()),
            "tv": float(tv.detach()),
            "gradient_norm": float(gradient_norm),
            "detector_only_gradient_norm": detection_gradient_norm,
            "seconds": time.perf_counter() - tick,
            "image_ids": [sample["image_id"] for sample in batch],
            "applied_instances": sum(len(item["applied_indices"]) for item in metadata),
            "coverage_pixels": float(coverage.detach().sum()),
            **memory_report(device),
        }
        history.append(row)
        with (output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        del boxes, scores, patched, pattern, coverage, loss, detection_loss, tv
        if purpose == "train" and (step + 1) % config["train"]["validate_every"] == 0:
            validation = evaluate(
                config,
                detector,
                patch=patch,
                split="val",
                limit=config["train"]["validation_limit"],
                output=output / f"validation_{step + 1:06d}",
                save_examples=1,
            )
            learned = next(item for item in validation["rows"] if item["variant"] == "learned")
            value = learned["AP50"]
            if value is not None and value < best_validation:
                best_validation = value
                save_checkpoint(
                    output / "best.pt",
                    config,
                    patch,
                    optimizer,
                    step + 1,
                    detector,
                    purpose,
                    scaler,
                )
            save_checkpoint(
                output / "last.pt", config, patch, optimizer, step + 1, detector, purpose, scaler
            )
    synchronize(device)
    elapsed = time.perf_counter() - started
    save_checkpoint(
        output / "last.pt",
        config,
        patch,
        optimizer,
        initial_step + steps,
        detector,
        purpose,
        scaler,
    )
    patch.export_png(output / "patch.png")
    reloaded, _ = load_patch(output / "last.pt", config, device)
    evaluation = evaluate(
        config,
        detector,
        patch=reloaded,
        split="val",
        limit=eval_limit,
        output=output / "evaluation",
        save_examples=3,
    )
    pixels = np.array(Image.open(output / "patch.png").convert("RGB")).reshape(-1, 3)
    exported_colors = {tuple(color) for color in np.unique(pixels, axis=0)}
    allowed_colors = {tuple(color) for color in patch.palette.mul(255).round().byte().cpu().numpy()}
    checks = {
        "finite_nonzero_gradient_every_step": all(row["gradient_norm"] > 0 for row in history),
        "detector_only_gradient_verified": any(
            (row["detector_only_gradient_norm"] or 0) > 0 for row in history
        ),
        "patch_parameters_changed": not torch.equal(original_logits, patch.logits.detach()),
        "detector_parameters_and_buffers_unchanged": before_detector == detector_digest(detector),
        "checkpoint_roundtrip_exact": torch.equal(patch.logits, reloaded.logits),
        "hard_export_uses_only_palette": exported_colors <= allowed_colors,
        "validation_clean_detections_present": evaluation["rows"][0]["tp"] > 0,
        "evaluation_has_all_five_conditions": len(evaluation["rows"]) == 5,
    }
    report = {
        "purpose": purpose,
        "main_training": purpose == "train",
        "steps_executed": steps,
        "initial_step": initial_step,
        "last_step": initial_step + steps,
        "train_image_limit": train_limit,
        "eval_image_limit": eval_limit,
        "image_size": config["image_size"],
        "batch_size": config["batch_size"],
        "optimization_seconds": elapsed,
        "mean_step_seconds": sum(row["seconds"] for row in history) / steps,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "detector_state_before": before_detector,
        "detector_state_after": detector_digest(detector),
        "detector_weights_sha256": detector.weights_sha256,
        "export_color_count": len(exported_colors),
        **memory_report(device),
    }
    save_json(output / "verification.json", report)
    if purpose == "smoke" and not report["all_checks_passed"]:
        raise RuntimeError(f"Smoke verification failed: {output / 'verification.json'}")
    return output, report
