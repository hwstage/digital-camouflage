"""Distance-conditioned AdvTiles runner, forked from the immutable baseline.

The first experiment uses INRIA negative backgrounds with held-out source images.
This is a method reimplementation, not the paper's nuScenes/IC-Light benchmark.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import torch
from torchvision.utils import save_image

from .advtiles import AdvTiles, detection_loss, box_iou_to_gt
from .advtiles_render import HumanRenderer, FrozenYOLOv5, load_backgrounds, sample_views
from .config import configure_runtime, file_sha256, project_root, save_json, seed_everything
from .engine import detector_digest, environment_report
from .resources import ResourceSampler
from .tcega_training import rng_state, restore_rng
from .tcega_validation import EarlyStopping


def append_json(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def background_manifest(root, seed):
    base = root / "data/raw/INRIAPerson"

    def files(split):
        return sorted(
            p
            for p in (base / split / "neg").iterdir()
            if p.suffix.lower() in {".jpg", ".png", ".jpeg", ".bmp"}
        )

    train, test = files("Train"), files("Test")
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(test)
    if len(train) < 736 or len(test) < 304:
        raise ValueError("Need at least 736 Train and 304 Test negative backgrounds")
    groups = {"train": train[:608], "validation": train[608:736], "test": test[:304]}
    output = {
        key: [{"path": str(p.relative_to(root)), "sha256": file_sha256(p)} for p in paths]
        for key, paths in groups.items()
    }
    hash_sets = {key: {row["sha256"] for row in rows} for key, rows in output.items()}
    for first, second in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        if hash_sets[first] & hash_sets[second]:
            raise RuntimeError(f"Duplicate source images across {first}/{second}")
    return output


def load_background_manifest(path, root):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(manifest) != {"train", "validation", "test"}:
        raise ValueError("Background manifest must define train/validation/test")
    seen_sources = {}
    for split, rows in manifest.items():
        if not rows:
            raise ValueError(f"Empty split: {split}")
        seen_paths = set()
        for row in rows:
            target = (root / row["path"]).resolve()
            if not target.is_relative_to(root.resolve()) or file_sha256(target) != row["sha256"]:
                raise ValueError("Background path/hash mismatch")
            if row["path"] in seen_paths:
                raise ValueError("Duplicate generated image path within split")
            seen_paths.add(row["path"])
            key = row["source_sha256"]
            if key in seen_sources and seen_sources[key] != split:
                raise ValueError("Source leakage across generated background splits")
            seen_sources[key] = split
    return manifest


def training_views(count, seed, minimum, maximum):
    if not 3.0 <= minimum < maximum <= 9.0:
        raise ValueError("Training distances must satisfy 3 <= min < max <= 9")
    views = sample_views(count, seed)
    if (minimum, maximum) != (3.0, 9.0):
        views["distance"] = [
            minimum + (distance - 3.0) / 6.0 * (maximum - minimum) for distance in views["distance"]
        ]
    return views


def temperature_at(epoch, epochs, start=2.0, end=0.1):
    return start * (end / start) ** (min(max(epoch - 1, 0), epochs - 1) / max(epochs - 1, 1))


def slice_views(views, start, end):
    return {key: values[start:end] for key, values in views.items()}


def paired_distance_views(count, seed):
    distances = [3.0, 4.5, 6.0, 7.5, 9.0]
    base = sample_views(count, seed)
    views = {key: [value for value in values for _ in distances] for key, values in base.items()}
    views["distance"] = distances * count
    indices = [index for index in range(count) for _ in distances]
    return indices, views


@torch.no_grad()
def evaluate(model, renderer, detector, paths, *, seed, batch_size=16, clean=None, output=None):
    """Fixed hard-layout views; success is lost detection among clean-detected GTs.

    Only the synthetic foreground has GT. Background false positives are not
    scored as precision/AP because negative source labels are not exhaustive.
    Raw boxes/scores are retained so this protocol is independently inspectable.
    """
    indices, views = paired_distance_views(len(paths), seed)
    paths = [paths[index] for index in indices]
    textures = model(temperature=1.0, stochastic=False)[0]
    rows, clean_rows, clean_images, patched_images = [], [], [], []
    for start in range(0, len(paths), batch_size):
        end = min(start + batch_size, len(paths))
        backgrounds = load_backgrounds(paths[start:end])
        batch_views = slice_views(views, start, end)
        patched, gt, _ = renderer(textures, backgrounds, batch_views)
        decoded = detector(patched)
        _, selected = detection_loss(decoded, gt)
        predictions = detector.predictions(decoded)
        if clean is None:
            original, clean_gt, _ = renderer(None, backgrounds, batch_views)
            if not torch.equal(gt, clean_gt):
                raise RuntimeError("Texture changed foreground geometry/GT")
            clean_predictions = detector.predictions(detector(original))
        else:
            clean_predictions = clean[start:end]
        for index, (prediction, baseline) in enumerate(zip(predictions, clean_predictions)):

            def detected(record):
                boxes = torch.tensor(record["boxes"], device=gt.device).reshape(1, -1, 4)
                scores = torch.tensor(record["scores"], device=gt.device)
                overlap = box_iou_to_gt(boxes, gt[index : index + 1])[0]
                return bool(((overlap >= 0.5) & (scores >= 0.5)).any())

            rows.append(
                {
                    "image": str(paths[start + index]),
                    "distance_m": views["distance"][start + index],
                    "gt": gt[index].tolist(),
                    "clean_detected": detected(baseline),
                    "patched_detected": detected(prediction),
                    "selected_score": float(selected["selected_scores"][index]),
                    "selected_iou": float(selected["selected_iou"][index]),
                    "predictions": prediction,
                    "clean_predictions": baseline,
                }
            )
            clean_rows.append(baseline)
        if start == 0 and output:
            patched_images = patched[:8].cpu()
            if clean is None:
                clean_images = original[:8].cpu()
    detected_clean = sum(row["clean_detected"] for row in rows)
    failures = sum(row["clean_detected"] and not row["patched_detected"] for row in rows)
    by_distance = {}
    for distance in sorted({row["distance_m"] for row in rows}):
        subset = [row for row in rows if row["distance_m"] == distance]
        denominator = sum(row["clean_detected"] for row in subset)
        numerator = sum(row["clean_detected"] and not row["patched_detected"] for row in subset)
        by_distance[str(distance)] = {
            "count": len(subset),
            "clean_detected": denominator,
            "clean_conditioned_failures": numerator,
            "clean_conditioned_asr": numerator / denominator if denominator else None,
        }
    result = {
        "count": len(rows),
        "clean_detected": detected_clean,
        "patched_detected": sum(row["patched_detected"] for row in rows),
        "clean_conditioned_failures": failures,
        "clean_conditioned_asr": failures / detected_clean if detected_clean else None,
        "mean_selected_score": sum(row["selected_score"] for row in rows) / len(rows),
        "by_distance": by_distance,
        "views": views,
        "rows": rows,
    }
    if output:
        output.mkdir(parents=True, exist_ok=True)
        save_json(output / "metrics.json", result)
        save_image(patched_images, output / "patched.png", nrow=4)
        if len(clean_images):
            save_image(clean_images, output / "clean.png", nrow=4)
    return result, clean_rows


def save_checkpoint(path, model, optimizer, epoch, stopper, config):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "format": "advtiles_v1",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "completed_epoch": epoch,
            "early_stopping": stopper.state_dict(),
            "config": config,
            "rng": rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, stopper, config):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "advtiles_v1" or checkpoint["config"] != config:
        raise ValueError("Checkpoint protocol/config mismatch")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    restored = EarlyStopping(**checkpoint["early_stopping"])
    stopper.__dict__.update(restored.__dict__)
    restore_rng(checkpoint["rng"])
    return checkpoint["completed_epoch"]


@torch.no_grad()
def preview(folder, model, epoch):
    folder.mkdir(parents=True, exist_ok=True)
    textures, _, _ = model(stochastic=False)
    save_image(model.bank(), folder / f"bank_{epoch:04d}.png", nrow=10)
    for index, texture in enumerate(textures):
        save_image(texture, folder / f"texture_{index}_{epoch:04d}.png")
    save_json(
        folder / f"layout_{epoch:04d}.json", [logits.argmax(0).tolist() for logits in model.logits]
    )


def run(args):
    root = project_root()
    configure_runtime(root)
    seed_everything(args.seed)
    out = Path(args.output).resolve()
    if args.resume:
        if not (out / "config.json").exists():
            raise ValueError("Resume requires an existing run")
        recorded_sources = json.loads((out / "source-sha256.json").read_text())
        for name, expected in recorded_sources.items():
            if file_sha256(Path(__file__).with_name(name)) != expected:
                raise ValueError(f"Resume source code changed: {name}")
    else:
        out.mkdir(parents=True, exist_ok=False)
    renderer = HumanRenderer()
    detector = FrozenYOLOv5()
    model = AdvTiles(renderer.palette).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    stopper = EarlyStopping(args.patience, args.min_delta, last_epoch=-1)
    manifest = (
        load_background_manifest(args.background_manifest, root)
        if args.background_manifest
        else background_manifest(root, args.seed)
    )
    views_per_source = 1 if args.background_manifest else 4
    config = {
        "method": "AdvTiles independent 3DGS reimplementation",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_distance_m": [args.distance_min, args.distance_max],
        "seed": args.seed,
        "lr": args.lr,
        "weight_decay": 0.01,
        "optimizer": "AdamW",
        "image_size": 416,
        "tiles": 76,
        "tile_size": 64,
        "grids": [[6, 14], [8, 12]],
        "loss_weights": {"detection": 1.0, "edge": 0.5, "diversity": 0.5, "seam": 0.3},
        "temperature": {"start": 2.0, "end": 0.1, "schedule": "geometric over declared epochs"},
        "patience_epochs": args.patience,
        "min_delta": args.min_delta,
        "validation_every": 10,
        "background_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        "background_mode": (
            "IC-Light FC with edge/depth/semantic-layout ControlNets; source images INRIA negatives"
            if args.background_manifest
            else "INRIA negatives, original lighting; NOT IC-Light"
        ),
        "background_manifest_path": str(Path(args.background_manifest).resolve())
        if args.background_manifest
        else None,
        "background_protocol_sha256": (
            file_sha256(Path(args.background_manifest).parent / "protocol.json")
            if args.background_manifest
            else None
        ),
        "observations_per_epoch": len(manifest["train"]) * views_per_source,
        "validation_images": len(manifest["validation"]),
        "test_images": len(manifest["test"]),
        "evaluation_protocol": "each background at all 5 distances with shared azimuth/elevation/light/offset",
        "selection": "held-out background validation mean Eq7 selected score at fixed hard-layout views; no Test selection",
        "renderer": renderer.provenance,
        "yolov5_version": "v7.0 915bbf294bb74c859f0b41f1c23bc395014ea679",
        "yolov5_weights_sha256": file_sha256(root / "weights/yolov5s-v7.pt"),
        "deviations": [
            "independently defined tile generator and 76-key catalog",
            "mesh-derived fixed UV Gaussians, not author reconstruction",
            (
                "INRIA sources instead of nuScenes; independent IC-Light conditioning pipeline"
                if args.background_manifest
                else "INRIA sources, no nuScenes or IC-Light variants"
            ),
            "SH HDR illumination operator, exposure and cameras specified locally",
            "YOLOv5s size, LR, temperature, UV grid and validation/early stop chosen locally",
        ],
    }
    if not args.resume:
        save_json(out / "config.json", config)
        save_json(out / "backgrounds.json", manifest)
        save_json(out / "environment.json", environment_report(torch.device("cuda")))
        source = out / "source"
        source.mkdir()
        for name in ["advtiles.py", "advtiles_render.py", "advtiles_distance_train.py"]:
            shutil.copy2(Path(__file__).with_name(name), source / name)
        save_json(out / "source-sha256.json", {p.name: file_sha256(p) for p in source.iterdir()})
    frozen = {"renderer": detector_digest(renderer), "detector": detector_digest(detector)}
    paths = {key: [root / row["path"] for row in rows] for key, rows in manifest.items()}
    completed = (
        load_checkpoint(out / "last.pt", model, optimizer, stopper, config) if args.resume else 0
    )
    started = time.perf_counter()
    with ResourceSampler(out / "resources.jsonl", interval=5) as resources:
        resources.phase = "validation_baseline"
        saved_rng = rng_state()
        validation, clean = evaluate(
            model,
            renderer,
            detector,
            paths["validation"],
            seed=271828,
            output=out / f"validation_{completed:04d}",
        )
        restore_rng(saved_rng)
        if validation["clean_detected"] < validation["count"] // 2:
            raise RuntimeError(
                "Fewer than half of clean synthetic persons detected; inspect renderer before training"
            )
        if not args.resume:
            stopper.update(0, validation["mean_selected_score"])
            preview(out / "patterns", model, 0)
            save_checkpoint(out / "initial.pt", model, optimizer, 0, stopper, config)
            save_checkpoint(out / "best.pt", model, optimizer, 0, stopper, config)
        print(
            json.dumps(
                {
                    "phase": "validated",
                    "epoch": completed,
                    "clean_detected": validation["clean_detected"],
                    "count": validation["count"],
                    "mean_selected_score": validation["mean_selected_score"],
                }
            ),
            flush=True,
        )
        stop = False
        for epoch in range(completed + 1, args.epochs + 1):
            resources.phase = f"train_epoch_{epoch}"
            seed_everything(args.seed * 100000 + epoch)
            indices = list(range(len(paths["train"]))) * views_per_source
            random.Random(args.seed * 100000 + epoch).shuffle(indices)
            start_time = time.perf_counter()
            rows = []
            before = {
                name: parameter.detach().clone() for name, parameter in model.named_parameters()
            }
            for batch, start in enumerate(range(0, len(indices), args.batch_size)):
                selected_indices = indices[start : start + args.batch_size]
                backgrounds = load_backgrounds([paths["train"][i] for i in selected_indices])
                views = training_views(
                    len(selected_indices),
                    args.seed * 100000000 + epoch * 1000 + batch,
                    args.distance_min,
                    args.distance_max,
                )
                optimizer.zero_grad(set_to_none=True)
                textures, penalties, _ = model(temperature_at(epoch, args.epochs))
                image, gt, _ = renderer(textures, backgrounds, views)
                detection, info = detection_loss(detector(image), gt)
                loss = (
                    detection
                    + 0.5 * penalties["edge"]
                    + 0.5 * penalties["diversity"]
                    + 0.3 * penalties["seam"]
                )
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                loss.backward()
                gradients = {}
                for name, parameter in model.named_parameters():
                    if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                        raise RuntimeError(f"Missing or non-finite gradient: {name}")
                    gradients[name] = float(parameter.grad.norm())
                optimizer.step()
                row = {
                    "epoch": epoch,
                    "batch": batch,
                    "images": len(selected_indices),
                    "source_indices": selected_indices,
                    "sampled_distance_min": min(views["distance"]),
                    "sampled_distance_max": max(views["distance"]),
                    "loss": float(loss.detach()),
                    "detection_sum": float(detection.detach()),
                    **{key: float(value.detach()) for key, value in penalties.items()},
                    "gradient_norms": gradients,
                    "mean_selected_iou": float(info["selected_iou"].mean()),
                    "temperature": temperature_at(epoch, args.epochs),
                }
                append_json(out / "batches.jsonl", row)
                rows.append(row)
            torch.cuda.synchronize()
            if sorted(indices) != sorted(list(range(len(paths["train"]))) * views_per_source):
                raise RuntimeError("Epoch coverage mismatch")
            if not all(
                not torch.equal(before[name], parameter)
                for name, parameter in model.named_parameters()
            ):
                raise RuntimeError("A parameter family did not update during epoch")
            if frozen != {
                "renderer": detector_digest(renderer),
                "detector": detector_digest(detector),
            }:
                raise RuntimeError("Frozen model/geometry changed")
            report = {
                "epoch": epoch,
                "images": len(indices),
                "batches": len(rows),
                "seconds": time.perf_counter() - start_time,
                "mean_loss": sum(r["loss"] for r in rows) / len(rows),
                "mean_detection_per_image": sum(r["detection_sum"] for r in rows) / len(indices),
                "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "frozen_hashes": frozen,
                "all_parameter_families_updated": True,
            }
            append_json(out / "epochs.jsonl", report)
            print(json.dumps({"phase": "epoch", **report}), flush=True)
            if epoch % 10 == 0 or epoch == args.epochs:
                resources.phase = f"validation_epoch_{epoch}"
                saved_rng = rng_state()
                validation, _ = evaluate(
                    model,
                    renderer,
                    detector,
                    paths["validation"],
                    seed=271828,
                    clean=clean,
                    output=out / f"validation_{epoch:04d}",
                )
                restore_rng(saved_rng)
                improved, stop = stopper.update(epoch, validation["mean_selected_score"])
                append_json(
                    out / "validation.jsonl",
                    {
                        "epoch": epoch,
                        "score": validation["mean_selected_score"],
                        "asr": validation["clean_conditioned_asr"],
                        "improved": improved,
                        "stop": stop,
                        "best_epoch": stopper.best_epoch,
                    },
                )
                if improved:
                    save_checkpoint(out / "best.pt", model, optimizer, epoch, stopper, config)
            save_checkpoint(out / "last.pt", model, optimizer, epoch, stopper, config)
            if epoch == 1 or epoch % 10 == 0 or stop:
                preview(out / "patterns", model, epoch)
            if epoch % 100 == 0:
                save_checkpoint(
                    out / f"epoch_{epoch:04d}.pt", model, optimizer, epoch, stopper, config
                )
            save_json(
                out / "status.json",
                {
                    "status": "running",
                    "pid": os.getpid(),
                    "epoch": epoch,
                    "best_epoch": stopper.best_epoch,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            save_json(out / "resource-summary.json", resources.summary())
            if args.profile_epochs and epoch >= args.profile_epochs:
                save_json(
                    out / "status.json",
                    {
                        "status": "profile_completed",
                        "epoch": epoch,
                        "seconds": time.perf_counter() - started,
                    },
                )
                return
            if stop:
                break
        resources.phase = "test_best"
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
        initial = torch.load(out / "initial.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(initial["model"])
        _, test_clean = evaluate(
            model, renderer, detector, paths["test"], seed=314159, output=out / "test_initial"
        )
        model.load_state_dict(best["model"])
        evaluate(
            model,
            renderer,
            detector,
            paths["test"],
            seed=314159,
            clean=test_clean,
            output=out / "test_best",
        )
        save_json(
            out / "status.json",
            {
                "status": "completed",
                "epoch": epoch,
                "best_epoch": best["completed_epoch"],
                "stop_reason": "patience" if stop else "max_epochs",
                "seconds": time.perf_counter() - started,
            },
        )
    save_json(out / "resource-summary.json", resources.summary())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distance-min", type=float, required=True)
    parser.add_argument("--distance-max", type=float, required=True)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--profile-epochs", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--background-manifest", help="Verified source-disjoint generated-background manifest"
    )
    args = parser.parse_args()
    if not 3.0 <= args.distance_min < args.distance_max <= 9.0:
        parser.error("Require 3 <= distance-min < distance-max <= 9")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch size and patience must be positive")
    try:
        run(args)
    except Exception as error:
        out = Path(args.output)
        if out.is_dir():
            save_json(
                out / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()}
            )
        raise


if __name__ == "__main__":
    main()
