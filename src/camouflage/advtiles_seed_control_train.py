"""Run baseline warm restart or matched selection-only continuation controls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback

import torch
from torchvision.utils import save_image

from .advtiles import AdvTiles, detection_loss
from .advtiles_crossbreed import CrossbreedTiles
from .advtiles_crossbreed_joint import JointCrossbreedTiles
from .advtiles_seed_control_report import write_report
from .advtiles_control import (
    build_control,
    trainable,
    frozen_digest,
    optimizer_for,
    control_loss,
    assignments,
)
from .advtiles_distance_train import (
    evaluate,
    load_background_manifest,
    training_views,
    temperature_at,
    append_json,
)
from .advtiles_render import HumanRenderer, FrozenYOLOv5, load_backgrounds
from .config import configure_runtime, file_sha256, project_root, save_json, seed_everything
from .engine import detector_digest, environment_report
from .resources import ResourceSampler
from .tcega_training import rng_state, restore_rng

PARENTS = {
    "baseline": "outputs/advtiles_iclight_20261117",
    "near": "outputs/advtiles_distance_near_3_5_20261118",
    "middle": "outputs/advtiles_distance_middle_5_7_20261118",
    "far": "outputs/advtiles_distance_far_7_9_20261118",
}
SOURCES = [
    "advtiles_seed_control_train.py",
    "advtiles_seed_control_report.py",
    "advtiles_control.py",
    "advtiles_control_train.py",
    "advtiles_control_report.py",
    "advtiles_crossbreed_joint.py",
    "advtiles_crossbreed_joint_train.py",
    "advtiles_crossbreed_joint_report.py",
    "advtiles_crossbreed.py",
    "advtiles_crossbreed_train.py",
    "advtiles.py",
    "advtiles_distance_train.py",
    "advtiles_render.py",
    "config.py",
    "engine.py",
    "resources.py",
    "tcega_training.py",
]


def load_parents(root):
    models, metadata = {}, {}
    reference = None
    shared = [
        "tiles",
        "tile_size",
        "grids",
        "background_manifest_sha256",
        "background_protocol_sha256",
        "yolov5_weights_sha256",
        "renderer",
    ]
    for name, relative in PARENTS.items():
        folder = root / relative
        status = json.loads((folder / "status.json").read_text())
        if status["status"] != "completed" or status["epoch"] != 800:
            raise ValueError(f"Incomplete parent {name}")
        path = folder / "best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = json.loads((folder / "config.json").read_text())
        if (
            checkpoint["format"] != "advtiles_v1"
            or checkpoint["completed_epoch"] != status["best_epoch"]
            or checkpoint["config"] != config
        ):
            raise ValueError(f"Invalid best checkpoint {name}")
        subset = {k: config[k] for k in shared}
        if reference is not None and subset != reference:
            raise ValueError(f"Parent protocol mismatch {name}")
        reference = subset
        model = AdvTiles(
            checkpoint["model"]["bank.palette"],
            tuple(map(tuple, config["grids"])),
            config["tile_size"],
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        models[name] = model.eval().requires_grad_(False)
        if name != "baseline":
            if not torch.equal(model.bank.keys, models["baseline"].bank.keys) or not torch.equal(
                model.bank.palette, models["baseline"].bank.palette
            ):
                raise ValueError("Expert keys/palettes differ")
        metadata[name] = {
            "path": str(path),
            "sha256": file_sha256(path),
            "best_epoch": checkpoint["completed_epoch"],
        }
    with torch.no_grad():
        banks = torch.stack([models[name].bank() for name in ("near", "middle", "far")])
        layouts = [x.argmax(0) for x in models["baseline"].logits]
    return models, banks, layouts, metadata, reference


def checkpoint(path, model, optimizer, epoch, best_epoch, best_score, config):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "format": "advtiles_control_v1",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "completed_epoch": epoch,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "config": config,
            "rng": rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def restore(path, model, optimizer, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != "advtiles_control_v1" or state["config"] != config:
        raise ValueError("Resume checkpoint/config mismatch")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    return state["completed_epoch"], state["best_epoch"], state["best_score"]


@torch.no_grad()
def preview(out, model, epoch):
    folder = out / "patterns"
    folder.mkdir(exist_ok=True)
    textures, _, _ = model(stochastic=False)
    maps = assignments(model)
    for i, texture in enumerate(textures):
        save_image(texture, folder / f"texture_{i}_{epoch:04d}.png")
    save_json(
        folder / f"layout_{epoch:04d}.json",
        {
            "assignment_kind": "expert_origin" if hasattr(model, "experts") else "tile_index",
            "maps": [x.tolist() for x in maps],
        },
    )
    if hasattr(model, "experts"):
        for name, bank in zip(("near", "middle", "far"), model.experts):
            save_image(bank(), folder / f"bank_{name}_{epoch:04d}.png", nrow=10)
    else:
        save_image(model.bank(), folder / f"bank_{epoch:04d}.png", nrow=10)


def compact(metrics):
    return {k: v for k, v in metrics.items() if k not in ("rows", "views")}


def run(args):
    root = project_root()
    configure_runtime(root)
    seed_everything(args.seed)
    out = root / args.output
    if args.resume:
        if not (out / "last.pt").exists():
            raise ValueError("Resume requires last.pt")
    else:
        out.mkdir(parents=True, exist_ok=False)

    def status(phase, **values):
        record = {
            "status": phase,
            "pid": os.getpid(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            **values,
        }
        save_json(out / "status.json", record)
        print(json.dumps(record), flush=True)

    status("preparing")
    parent_models, banks, layouts, parents, parent_protocol = load_parents(root)
    baseline = parent_models["baseline"]
    crossover_dir = root / args.crossover
    crossover_path = crossover_dir / "best.pt"
    crossover_status = json.loads((crossover_dir / "status.json").read_text())
    previous = torch.load(crossover_path, map_location="cpu", weights_only=True)
    if (
        crossover_status["status"] != "completed"
        or previous["format"] != "advtiles_crossbreed_v1"
        or previous["completed_epoch"] != crossover_status["best_epoch"]
        or previous["config"]["parents"] != parents
        or previous["config"]["parent_protocol"] != parent_protocol
    ):
        raise ValueError("Crossover checkpoint/provenance mismatch")
    crossover = CrossbreedTiles(banks, layouts, baseline.bank.keys, args.seed)
    crossover.load_state_dict(previous["model"], strict=True)
    if not torch.equal(crossover.banks, banks) or any(
        not torch.equal(getattr(crossover, f"layout_{i}"), v) for i, v in enumerate(layouts)
    ):
        raise ValueError("Crossover frozen tiles/layout changed")
    model = build_control(args.mode, parent_models, crossover)
    joint_dir = root / args.joint_reference
    joint_config = json.loads((joint_dir / "config.json").read_text())
    joint_status = json.loads((joint_dir / "status.json").read_text())
    if joint_status["status"] != "completed" or joint_config["initialization"][
        "sha256"
    ] != file_sha256(crossover_path):
        raise ValueError("Completed joint reference with same crossover required")
    if (
        joint_config["epochs"],
        joint_config["batch_size"],
        joint_config["seed"],
        joint_config["lr"],
        joint_config["shape_lr"],
    ) != (args.epochs, args.batch_size, args.seed, args.lr, args.shape_lr):
        raise ValueError("Control schedule must match completed joint experiment")
    for name in (
        "advtiles.py",
        "advtiles_crossbreed_joint.py",
        "advtiles_crossbreed.py",
        "advtiles_render.py",
        "advtiles_distance_train.py",
    ):
        if file_sha256(Path(__file__).with_name(name)) != joint_config["source_sha256"][name]:
            raise ValueError(f"Joint reference source mismatch: {name}")
    joint_initial = torch.load(joint_dir / "initial.pt", map_location="cpu", weights_only=True)
    if args.mode == "selection_continue":
        for name, value in model.state_dict().items():
            if not torch.equal(value, joint_initial["model"][name]):
                raise ValueError(f"Initial joint state mismatch: {name}")
    joint_reference = JointCrossbreedTiles(
        [parent_models[k].bank for k in ("near", "middle", "far")], crossover
    )
    joint_best = torch.load(joint_dir / "best.pt", map_location="cpu", weights_only=True)
    if (
        joint_best["format"] != "advtiles_crossbreed_joint_v1"
        or joint_best["completed_epoch"] != joint_status["best_epoch"]
    ):
        raise ValueError("Joint reference best checkpoint mismatch")
    joint_reference.load_state_dict(joint_best["model"])
    reference_metadata = {
        "path": str(joint_dir / "best.pt"),
        "sha256": file_sha256(joint_dir / "best.pt"),
        "best_epoch": joint_best["completed_epoch"],
        "config_sha256": file_sha256(joint_dir / "config.json"),
    }
    initial_path = (
        Path(parents["baseline"]["path"]) if args.mode == "baseline_restart" else crossover_path
    )
    initial_epoch = (
        parents["baseline"]["best_epoch"]
        if args.mode == "baseline_restart"
        else previous["completed_epoch"]
    )
    initialization = {
        "path": str(initial_path),
        "sha256": file_sha256(initial_path),
        "epoch": initial_epoch,
        "optimizer": "fresh AdamW; retain initial weights/logits; reset temperature 2 to 0.1",
    }
    manifest = load_background_manifest(root / args.background_manifest, root)
    import hashlib

    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if manifest_hash != parent_protocol["background_manifest_sha256"]:
        raise ValueError("Training backgrounds differ from parents")
    if (
        file_sha256((root / args.background_manifest).parent / "protocol.json")
        != parent_protocol["background_protocol_sha256"]
    ):
        raise ValueError("Background generation protocol changed")
    renderer, detector = HumanRenderer(), FrozenYOLOv5()
    if renderer.provenance != parent_protocol["renderer"] or not torch.equal(
        renderer.palette.cpu(), baseline.bank.palette
    ):
        raise ValueError("Renderer/palette differs from parents")
    if file_sha256(root / "weights/yolov5s-v7.pt") != parent_protocol["yolov5_weights_sha256"]:
        raise ValueError("Detector weights changed")
    model = model.cuda()
    baseline = baseline.cuda()
    joint_reference = joint_reference.cuda().eval().requires_grad_(False)
    crossover = crossover.cuda().eval().requires_grad_(False)
    with torch.no_grad():
        old_textures = (baseline if args.mode == "baseline_restart" else crossover)(
            stochastic=False
        )[0]
        new_textures = model(stochastic=False)[0]
        for old, new in zip(old_textures, new_textures):
            torch.testing.assert_close(new, old, atol=2e-6, rtol=1e-5)
        initialization["max_abs_texture_error"] = [
            float((new - old).abs().max()) for old, new in zip(old_textures, new_textures)
        ]
    optimizer = optimizer_for(model, args.mode, args.lr, args.shape_lr)
    source_hashes = {name: file_sha256(Path(__file__).with_name(name)) for name in SOURCES}
    config = {
        "mode": args.mode,
        "method": "baseline best warm restart with original loss"
        if args.mode == "baseline_restart"
        else "matched joint initialization and schedule, only source-selection trainable",
        "joint_reference": reference_metadata,
        "initialization": initialization,
        "shape_lr": args.shape_lr,
        "parents": parents,
        "epochs": args.epochs,
        "seed": args.seed,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "weight_decay": 0.01,
        "train_distance_m": [3.0, 9.0],
        "temperature": {"start": 2.0, "end": 0.1, "schedule_epochs": args.epochs},
        "early_stopping": False,
        "trainable_parameters": sum(x.numel() for _, x in trainable(model)),
        "grids": [list(x.shape) for x in layouts],
        "loss": "detection + .5 edge + .5 diversity + .3 seam"
        if args.mode == "baseline_restart"
        else "detection + .3 seam (fixed keys)",
        "source_balance": "not forced; collapse to one expert is a valid negative result",
        "selection": "lowest hard-layout validation mean_selected_score, every 10 epochs; exact minimum, no Test selection",
        "validation_seed": 271828,
        "test_seed": 314159,
        "test_distances_m": [3.0, 4.5, 6.0, 7.5, 9.0],
        "source_sha256": source_hashes,
        "background_manifest_sha256": manifest_hash,
        "parent_protocol": parent_protocol,
        "controls": ["baseline_original", "crossover_original", "joint_reference"],
        "additional_test": "continued_last; no Test checkpoint selection",
        "limitations": [
            "warm restart from best, not an uninterrupted extension of last checkpoint",
            "one training seed; synthetic 3D distance; not equal total compute across expert parents",
            "selection-only paired control isolates allowing shape adaptation under this schedule, not universal causality",
        ],
    }
    if args.resume:
        if json.loads((out / "config.json").read_text()) != config:
            raise ValueError("Resume config/source pins changed")
    else:
        save_json(out / "config.json", config)
        save_json(out / "environment.json", environment_report(torch.device("cuda")))
        save_json(out / "backgrounds.json", manifest)
        (out / "source").mkdir()
        for name in SOURCES:
            shutil.copy2(Path(__file__).with_name(name), out / "source" / name)
    frozen = {
        "model_buffers": frozen_digest(model),
        "renderer": detector_digest(renderer),
        "detector": detector_digest(detector),
    }
    control_digest = detector_digest(crossover)
    joint_digest = detector_digest(joint_reference)
    paths = {key: [root / r["path"] for r in rows] for key, rows in manifest.items()}
    completed, best_epoch, best_score = (
        restore(out / "last.pt", model, optimizer, config) if args.resume else (0, 0, float("inf"))
    )
    if frozen_digest(model) != frozen["model_buffers"]:
        raise ValueError("Checkpoint modified fixed palette, catalog, coordinates or layout")
    start = time.perf_counter()
    with ResourceSampler(out / "resources.jsonl", interval=5) as resources:
        status("validation_initial", epoch=completed)
        saved = rng_state()
        validation, clean = evaluate(
            model,
            renderer,
            detector,
            paths["validation"],
            seed=271828,
            output=out / f"validation_{completed:04d}",
        )
        restore_rng(saved)
        if validation["count"] != 2560 or validation["clean_detected"] < validation["count"] // 2:
            raise RuntimeError("Invalid full validation or clean detection")
        if not args.resume:
            best_score = validation["mean_selected_score"]
            for name in ("initial.pt", "best.pt"):
                checkpoint(out / name, model, optimizer, 0, 0, best_score, config)
            preview(out, model, 0)
            append_json(
                out / "validation.jsonl", {"epoch": 0, "best_epoch": 0, **compact(validation)}
            )
        for epoch in range(completed + 1, args.epochs + 1):
            resources.phase = f"train_epoch_{epoch}"
            status("training", epoch=epoch, completed_epoch=epoch - 1, best_epoch=best_epoch)
            seed_everything(args.seed * 100000 + epoch)
            indices = list(range(len(paths["train"])))
            random.Random(args.seed * 100000 + epoch).shuffle(indices)
            epoch_start = time.perf_counter()
            before = [x.detach().clone() for _, x in trainable(model)]
            sums = {"loss": 0.0, "detection": 0.0, "seam": 0.0}
            rows = 0
            for batch, offset in enumerate(range(0, len(indices), args.batch_size)):
                chosen = indices[offset : offset + args.batch_size]
                backgrounds = load_backgrounds([paths["train"][i] for i in chosen])
                views = training_views(
                    len(chosen), args.seed * 100000000 + epoch * 1000 + batch, 3.0, 9.0
                )
                optimizer.zero_grad(set_to_none=True)
                textures, penalties, probabilities = model(temperature_at(epoch, args.epochs))
                image, gt, _ = renderer(textures, backgrounds, views)
                detection, _ = detection_loss(detector(image), gt)
                loss = control_loss(args.mode, detection, penalties)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
                loss.backward()
                grads = {}
                for name, p in trainable(model):
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"Invalid joint gradient {name}")
                    grads[name] = float(p.grad.norm())
                if epoch == 1 and batch == 0 and not all(value > 0 for value in grads.values()):
                    raise RuntimeError(
                        "First real rendering batch did not reach all selector/shape parameter families"
                    )
                optimizer.step()
                row = {
                    "epoch": epoch,
                    "batch": batch,
                    "images": len(chosen),
                    "source_indices": chosen,
                    "loss": float(loss.detach()),
                    "detection_sum": float(detection.detach()),
                    "seam": float(penalties["seam"].detach()),
                    "gradient_norms": grads,
                    "temperature": temperature_at(epoch, args.epochs),
                }
                append_json(out / "batches.jsonl", row)
                sums["loss"] += row["loss"]
                sums["detection"] += row["detection_sum"]
                sums["seam"] += row["seam"]
                rows += 1
            torch.cuda.synchronize()
            if frozen != {
                "model_buffers": frozen_digest(model),
                "renderer": detector_digest(renderer),
                "detector": detector_digest(detector),
            }:
                raise RuntimeError("Frozen palette/catalog/layout/renderer/detector changed")
            updated = [
                not torch.equal(a, b) for a, b in zip(before, [p for _, p in trainable(model)])
            ]
            if epoch == 1 and not all(updated):
                raise RuntimeError("A selector or shape parameter family did not update")
            report = {
                "epoch": epoch,
                "images": len(indices),
                "batches": rows,
                "seconds": time.perf_counter() - epoch_start,
                "mean_loss": sums["loss"] / rows,
                "mean_detection_per_image": sums["detection"] / len(indices),
                "mean_seam": sums["seam"] / rows,
                "parameter_groups_updated": updated,
                "frozen_verified": True,
                "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "assignment_kind": "tile_index"
                if args.mode == "baseline_restart"
                else "expert_origin",
                "assignment_counts": [
                    torch.bincount(
                        m.flatten(), minlength=76 if args.mode == "baseline_restart" else 3
                    ).tolist()
                    for m in assignments(model)
                ],
                "parameter_names": [name for name, _ in trainable(model)],
                "max_parameter_delta": {
                    name: float((old - p).detach().abs().max())
                    for (name, p), old in zip(trainable(model), before)
                },
            }
            append_json(out / "epochs.jsonl", report)
            print(json.dumps(report), flush=True)
            if epoch % 10 == 0 or epoch == args.epochs:
                status("validating", epoch=epoch, best_epoch=best_epoch)
                saved = rng_state()
                validation, _ = evaluate(
                    model,
                    renderer,
                    detector,
                    paths["validation"],
                    seed=271828,
                    clean=clean,
                    output=out / f"validation_{epoch:04d}",
                )
                restore_rng(saved)
                if validation["mean_selected_score"] < best_score:
                    best_epoch, best_score = epoch, validation["mean_selected_score"]
                    checkpoint(
                        out / "best.pt", model, optimizer, epoch, best_epoch, best_score, config
                    )
                append_json(
                    out / "validation.jsonl",
                    {"epoch": epoch, "best_epoch": best_epoch, **compact(validation)},
                )
            checkpoint(out / "last.pt", model, optimizer, epoch, best_epoch, best_score, config)
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                preview(out, model, epoch)
            if epoch % 50 == 0:
                checkpoint(
                    out / f"epoch_{epoch:04d}.pt",
                    model,
                    optimizer,
                    epoch,
                    best_epoch,
                    best_score,
                    config,
                )
            save_json(out / "resource-summary.json", resources.summary())
            status("training", epoch=epoch, completed_epoch=epoch, best_epoch=best_epoch)
            if args.profile_epochs and epoch >= args.profile_epochs:
                status(
                    "profile_completed",
                    epoch=epoch,
                    best_epoch=best_epoch,
                    seconds=time.perf_counter() - start,
                )
                return
        # Test controls are assessed only after training and validation selection.
        best = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best["model"])
        tests = {}
        status("testing", condition="baseline_original", epoch=args.epochs, best_epoch=best_epoch)
        result, test_clean = evaluate(
            baseline,
            renderer,
            detector,
            paths["test"],
            seed=314159,
            output=out / "test_baseline_original",
        )
        tests["baseline_original"] = compact(result)
        candidates = [
            ("crossover_original", crossover),
            ("joint_reference", joint_reference),
            ("continued_best", model),
            ("continued_last", model),
        ]
        for name, candidate in candidates:
            if name == "continued_last":
                model.load_state_dict(
                    torch.load(out / "last.pt", map_location="cpu", weights_only=True)["model"]
                )
            status("testing", condition=name, epoch=args.epochs, best_epoch=best_epoch)
            result, _ = evaluate(
                candidate,
                renderer,
                detector,
                paths["test"],
                seed=314159,
                clean=test_clean,
                output=out / f"test_{name}",
            )
            if (
                result["count"] != 6080
                or result["clean_detected"] != tests["baseline_original"]["clean_detected"]
            ):
                raise RuntimeError("Test pairing/count mismatch")
            tests[name] = compact(result)
            save_json(out / "test-summary.json", tests)
        old_tests = json.loads((crossover_dir / "test-summary.json").read_text())
        controls_reproduced = True
        for current, old in [
            ("baseline_original", "baseline_original"),
            ("crossover_original", "learned_best"),
        ]:
            for key in ("count", "clean_detected", "clean_conditioned_failures", "by_distance"):
                controls_reproduced = (
                    controls_reproduced and tests[current][key] == old_tests[old][key]
                )
        previous_joint_tests = json.loads((joint_dir / "test-summary.json").read_text())
        for key in ("count", "clean_detected", "clean_conditioned_failures", "by_distance"):
            controls_reproduced = (
                controls_reproduced
                and tests["joint_reference"][key] == previous_joint_tests["joint_best"][key]
            )
        training_inputs_matched = True
        if args.mode == "selection_continue":
            import itertools

            with (
                (out / "batches.jsonl").open() as actual,
                (joint_dir / "batches.jsonl").open() as reference,
            ):
                for a, b in itertools.zip_longest(actual, reference):
                    if a is None or b is None:
                        training_inputs_matched = False
                        break
                    ra, rb = json.loads(a), json.loads(b)
                    if any(
                        ra[key] != rb[key]
                        for key in ("epoch", "batch", "images", "source_indices", "temperature")
                    ):
                        training_inputs_matched = False
                        break
        checks = {
            "crossover_unchanged": detector_digest(crossover) == control_digest
            and file_sha256(crossover_path) == joint_config["initialization"]["sha256"],
            "joint_reference_unchanged": detector_digest(joint_reference) == joint_digest
            and file_sha256(joint_dir / "best.pt") == reference_metadata["sha256"],
            "training_inputs_matched": training_inputs_matched,
            "controls_reproduced": controls_reproduced,
            "frozen": frozen
            == {
                "model_buffers": frozen_digest(model),
                "renderer": detector_digest(renderer),
                "detector": detector_digest(detector),
            },
            "parent_checkpoints_unchanged": all(
                file_sha256(Path(p["path"])) == p["sha256"] for p in parents.values()
            ),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Final integrity checks failed: {checks}")
        save_json(
            out / "summary.json",
            {
                "status": "completed",
                "epoch": args.epochs,
                "best_epoch": best_epoch,
                "checks": checks,
                "tests": tests,
                "seconds_this_process": time.perf_counter() - start,
            },
        )
        write_report(out)
        status("completed", epoch=args.epochs, best_epoch=best_epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["baseline_restart", "selection_continue"], required=True)
    parser.add_argument("--joint-reference", default="outputs/advtiles_crossbreed_joint_20261119")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--shape-lr", type=float, default=0.001)
    parser.add_argument("--crossover", default="outputs/advtiles_crossbreed_20261119")
    parser.add_argument(
        "--background-manifest", default="data/processed/advtiles-backgrounds-v2/manifest.json"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile-epochs", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.shape_lr <= 0:
        parser.error("Positive epochs, batch size and learning rate required")
    try:
        run(args)
    except Exception as error:
        out = project_root() / args.output
        if out.is_dir():
            save_json(
                out / "failure.json", {"error": repr(error), "traceback": traceback.format_exc()}
            )
            save_json(out / "status.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
