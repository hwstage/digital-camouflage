"""Explicit CLI: preparation, diagnostics, bounded smoke, training, evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .config import configure_runtime, load_config, resolve_device, save_json, seed_everything


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="camouflage", description="2D person camouflage research pipeline"
    )
    result.add_argument(
        "--config", type=Path, help="YAML configuration (default: configs/base.yaml)"
    )
    result.add_argument("--device", help="Explicit device override, e.g. cuda:0 or cpu")
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Install official Penn-Fudan data and YOLO11n weights")
    commands.add_parser(
        "prepare-inria", help="Create preserved development splits from installed INRIA"
    )
    commands.add_parser("doctor", help="Check CUDA forward/backward and torchvision NMS")
    preview = commands.add_parser(
        "preview", help="Export compositing previews and editable quad examples"
    )
    preview.add_argument("--limit", type=int, default=6)
    smoke = commands.add_parser(
        "smoke", help="Run at most 10 optimization steps; never starts full training"
    )
    smoke.add_argument("--steps", type=int, default=5)
    smoke.add_argument("--train-limit", type=int, default=8)
    smoke.add_argument("--eval-limit", type=int, default=6)
    smoke.add_argument("--resume", type=Path)
    training = commands.add_parser("train", help="Explicitly start a full pattern training run")
    training.add_argument("--steps", type=int, help="Number of additional optimizer steps")
    training.add_argument("--resume", type=Path)
    evaluation = commands.add_parser(
        "evaluate", help="Evaluate fixed baselines and an optional patch checkpoint"
    )
    evaluation.add_argument("--checkpoint", type=Path)
    evaluation.add_argument("--split", choices=["train", "val", "test"], default="val")
    evaluation.add_argument("--limit", type=int)
    return result


def doctor(config: dict) -> tuple[Path, dict]:
    from torchvision.ops import nms
    from .engine import environment_report, new_run

    device = resolve_device(config["device"])
    seed_everything(config["seed"], config["cpu_threads"])
    tensor = torch.randn(1, 3, 64, 64, device=device, requires_grad=True)
    layer = torch.nn.Conv2d(3, 8, 3).to(device)
    layer(tensor).square().mean().backward()
    keep = nms(
        torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device=device),
        torch.tensor([0.9, 0.8], device=device),
        0.5,
    )
    report = environment_report(device)
    report["checks"] = {
        "forward_backward": bool(torch.isfinite(tensor.grad).all() and tensor.grad.abs().max() > 0),
        "torchvision_nms": keep.tolist() == [0],
    }
    report["all_checks_passed"] = all(report["checks"].values())
    output = new_run(config, "doctor")
    save_json(output / "doctor.json", report)
    if not report["all_checks_passed"]:
        raise RuntimeError(f"Environment checks failed: {output}")
    return output, report


def preview(config: dict, limit: int) -> tuple[Path, dict]:
    from .engine import composite, draw_panel, make_dataset, new_run
    from .patch import baseline_pattern

    dataset = make_dataset(config, "train", limit)
    device = resolve_device(config["device"])
    seed_everything(config["seed"], config["cpu_threads"])
    output = new_run(config, "preview")
    values = {key: config["patch"][key] for key in ("grid_size", "patch_size", "palette")}
    pattern = baseline_pattern("camo", **values, seed=config["seed"], device=device)
    empty = {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0)}
    annotations, records = {}, []
    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]
            images = sample["image"][None].to(device)
            result, coverage, metadata = composite(images, pattern, [sample], config)
            panels = [
                draw_panel(images[0], sample, empty, "original | GT green", 0.25),
                draw_panel(
                    result[0],
                    sample,
                    empty,
                    "torso heuristic | bbox approximation"
                    if sample.get("mask_source") == "none_bbox_quad_only"
                    else "torso heuristic + PERSON mask",
                    0.25,
                ),
            ]
            canvas = Image.new("RGB", (640, 348))
            canvas.paste(panels[0], (0, 0))
            canvas.paste(panels[1], (320, 0))
            canvas.save(output / f"{sample['image_id']}.png")
            annotations[sample["image_id"]] = {
                str(object_id): quad
                for object_id, quad in zip(
                    sample["object_ids"].tolist(), sample["original_quads"].tolist()
                )
            }
            records.append(
                {
                    "image_id": sample["image_id"],
                    "quad_sources": sample["quad_sources"],
                    **metadata[0],
                }
            )
    save_json(output / "quad_template.json", annotations)
    report = {
        "images": len(dataset),
        "placement": "automatic bbox heuristic; not manual annotations or garment segmentation",
        "quad_template": "Original-image pixel coordinates TL/TR/BR/BL. Edit before using as manual annotations.",
        "records": records,
    }
    save_json(output / "preview.json", report)
    return output, report


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    configure_runtime()
    if args.command == "prepare-inria":
        from .inria import prepare_inria_splits

        manifest = prepare_inria_splits(Path(config["data_root"]), config["seed"])
        print(
            json.dumps(
                {
                    "counts": {
                        s: {k: len(v) for k, v in groups.items()}
                        for s, groups in manifest["splits"].items()
                    },
                    "audit": manifest["audit"],
                },
                indent=2,
            )
        )
        return
    if args.command == "prepare":
        from .data import prepare_penn_fudan
        from .model import prepare_weights

        data = prepare_penn_fudan(Path(config["data_root"]), seed=config["seed"])
        weights = prepare_weights(Path(config["weights"]))
        print(
            json.dumps(
                {
                    "dataset": data["counts"],
                    "split_protocol": data["split_protocol"],
                    "weights": weights,
                },
                indent=2,
            )
        )
        return
    if args.command == "doctor":
        output, report = doctor(config)
    elif args.command == "preview":
        output, report = preview(config, args.limit)
    elif args.command in ("smoke", "train"):
        from .engine import optimize

        if args.command == "smoke":
            if not 1 <= args.steps <= 10:
                raise ValueError(
                    "smoke is limited to 1–10 steps; full training is a separate command"
                )
            output, report = optimize(
                config,
                steps=args.steps,
                purpose="smoke",
                train_limit=args.train_limit,
                eval_limit=args.eval_limit,
                resume=args.resume,
            )
        else:
            output, report = optimize(
                config,
                steps=args.steps if args.steps is not None else config["train"]["max_steps"],
                purpose="train",
                resume=args.resume,
            )
    else:
        from .engine import environment_report, evaluate, load_patch, new_run
        from .model import FrozenYOLO11

        device = resolve_device(config["device"])
        seed_everything(config["seed"], config["cpu_threads"])
        detector = FrozenYOLO11(config["weights"], device)
        patch = load_patch(args.checkpoint, config, device)[0] if args.checkpoint else None
        output = new_run(config, "evaluate")
        save_json(output / "environment.json", environment_report(device))
        report = evaluate(
            config, detector, patch=patch, split=args.split, limit=args.limit, output=output
        )
    print(
        json.dumps({"output": str(output), "report": report}, ensure_ascii=False, indent=2),
        flush=True,
    )
