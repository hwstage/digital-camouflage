"""Bounded TC-EGA two-stage training checks, including checkpoint resume.

This command deliberately runs 1-10 updates per stage, not 2,000 epochs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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
from .engine import detector_digest, environment_report, memory_report, new_run, synchronize
from .inria import InriaDataset
from .tcega import (
    apply_pattern,
    asset_provenance,
    cache_batch,
    load_detector,
    load_generator,
    prepare_cache,
)
from ._vendor.tcega import utils
from ._vendor.tcega.tps_grid_gen import TPSGridGen
from ._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer


def rng_state():
    state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
        "python": random.getstate(),
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    random.setstate(state["python"])


def save_training(path, stage, gan, z, optimizers, step, attempt, identity):
    payload = {
        "format_version": 1,
        "stage": stage,
        "step": step,
        "attempt": attempt,
        "identity": identity,
        "gan": {k: v.detach().cpu() for k, v in gan.state_dict().items()},
        "latent": z.detach().cpu() if z is not None else None,
        "optimizers": [o.state_dict() for o in optimizers],
        "rng": rng_state(),
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_stage(args, stage, gan, model, records, folder, output, identity, checkpoint=None):
    device = args.device
    transformer, applier = PatchTransformer().to(device), PatchApplier().to(device)
    points = torch.tensor(list(itertools.product(torch.arange(-1.0, 1.00001, 0.5), repeat=2)))
    tps = TPSGridGen(torch.Size([324, 324]), points).to(device)
    z = None
    if stage == "generator":
        gan.train().requires_grad_(True)
        optimizers = [
            torch.optim.Adam(part.parameters(), lr=0.001, betas=(0.5, 0.9))
            for part in (gan.G, gan.D)
        ]
        parameters = list(gan.parameters())
    else:
        gan.eval().requires_grad_(False)
        z = torch.randn(1, 128, 4, 4, device=device, requires_grad=True)
        optimizers = [torch.optim.Adam([z], lr=0.03, amsgrad=True)]
        parameters = [z]
    step, attempt = 0, 0
    if checkpoint:
        gan.load_state_dict(checkpoint["gan"])
        if z is not None:
            with torch.no_grad():
                z.copy_(checkpoint["latent"])
        for optimizer, state in zip(optimizers, checkpoint["optimizers"], strict=True):
            optimizer.load_state_dict(state)
        step, attempt = checkpoint["step"], checkpoint["attempt"]
        restore_rng(checkpoint["rng"])
    initial_step, initial_attempt = step, attempt
    initial_generator = detector_digest(gan)
    initial_discriminator = detector_digest(gan.D)
    initial_g = detector_digest(gan.G)
    initial_z = z.detach().clone() if z is not None else None
    loss_args = SimpleNamespace(conf_thresh=0.01, iou_thresh=0.3)
    history = []
    while step < initial_step + args.steps_per_stage:
        if attempt - initial_attempt > args.steps_per_stage * 10:
            raise RuntimeError("No valid detector gradient after bounded smoke attempts")
        subset = [
            records[(attempt * args.batch_size + i) % len(records)] for i in range(args.batch_size)
        ]
        images, labels = cache_batch(folder, subset, device)
        attempt += 1
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        synchronize(device)
        started = time.perf_counter()
        if stage == "generator":
            latent_input = torch.randn(len(subset), 128, 9, 9, device=device)
        else:
            latent_input, _, _ = utils.random_crop(z, [9, 9], crop_type="recursive")
        pattern = gan.generate(latent_input)
        warped, _ = tps.tps_trans(
            pattern, max_range=0.1, canvas=0.5, target_shape=pattern.shape[-2:]
        )
        patched = apply_pattern(images, labels, warped, transformer, applier)
        detection, valid = utils.get_det_loss(model, patched, labels, loss_args, {"name": "yolov2"})
        if not valid:
            save_json(
                output / f"{stage}_last_skip.json",
                {"attempt": attempt, "reason": "no_iou_selected_prediction"},
            )
            continue
        detection = detection / valid
        detector_grad = torch.autograd.grad(detection, pattern, retain_graph=True)[0]
        if not torch.isfinite(detector_grad).all() or detector_grad.abs().max() == 0:
            raise RuntimeError("Detector gradient did not reach generated texture")
        # Upstream TCEGA profile: TV coefficient zero, floored contribution 0.1.
        loss = detection + 0.1
        mutual_info = pattern.new_zeros(())
        if stage == "generator":
            mutual_info, _, _ = gan.get_loss(pattern, latent_input, gp=0.0)
            loss = loss + 0.5 * mutual_info
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite TC-EGA loss")
        loss.backward()
        gradients = [p.grad for p in parameters if p.grad is not None]
        if not gradients or any(not torch.isfinite(g).all() for g in gradients):
            raise RuntimeError("Invalid TC-EGA parameter gradients")
        grad_norm = float(torch.stack([g.norm() for g in gradients]).norm())
        if grad_norm == 0 or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Zero trainable gradient or unexpected detector gradient")
        for optimizer in optimizers:
            optimizer.step()
        step += 1
        synchronize(device)
        row = {
            "stage": stage,
            "step": step,
            "attempt": attempt,
            "loss": float(loss.detach()),
            "detection_loss": float(detection.detach()),
            "mutual_info_loss": float(mutual_info.detach()),
            "gradient_norm": grad_norm,
            "detector_texture_gradient_norm": float(detector_grad.norm()),
            "valid_images": valid,
            "image_ids": [r["image_id"] for r in subset],
            "seconds": time.perf_counter() - started,
            **memory_report(device),
        }
        with (output / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        history.append(row)
        del patched, warped, pattern, loss, detection, mutual_info, detector_grad
    checkpoint_path = output / f"{stage}.pt"
    save_training(checkpoint_path, stage, gan, z, optimizers, step, attempt, identity)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    exact = all(
        torch.equal(value.detach().cpu(), saved["gan"][k]) for k, value in gan.state_dict().items()
    )
    if z is not None:
        exact = exact and torch.equal(z.detach().cpu(), saved["latent"])
    report = {
        "stage": stage,
        "initial_step": initial_step,
        "last_step": step,
        "successful_updates": len(history),
        "attempts": attempt - initial_attempt,
        "checkpoint_state_roundtrip_exact": exact,
        "generator_changed": initial_g != detector_digest(gan.G),
        "discriminator_changed": initial_discriminator != detector_digest(gan.D),
        "frozen_generator_unchanged": initial_generator == detector_digest(gan)
        if stage == "latent"
        else None,
        "latent_changed": not torch.equal(initial_z, z.detach()) if z is not None else None,
        "detector_texture_gradient_verified": all(
            r["detector_texture_gradient_norm"] > 0 for r in history
        ),
        "checkpoint_sha256": file_sha256(checkpoint_path),
    }
    passed = exact and report["detector_texture_gradient_verified"]
    passed = passed and (
        report["generator_changed"] and report["discriminator_changed"]
        if stage == "generator"
        else report["frozen_generator_unchanged"] and report["latent_changed"]
    )
    report["all_checks_passed"] = bool(passed)
    save_json(output / f"{stage}_verification.json", report)
    if not passed:
        raise RuntimeError(f"TC-EGA {stage} verification failed")
    gan.eval()
    with torch.no_grad():
        sample = (
            saved["latent"].to(device)
            if z is not None
            else torch.zeros(1, 128, 9, 9, device=device)
        )
        if z is not None:
            sample, _, _ = utils.random_crop(sample, [9, 9], pos=[0, 0], crop_type="recursive")
        TF.to_pil_image(gan.generate(sample)[0].cpu()).save(output / f"{stage}_pattern.png")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps-per-stage", type=int, default=3)
    parser.add_argument("--stage", choices=["both", "generator", "latent"], default="both")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--weights", type=Path, default=project_root() / "weights/tcega")
    parser.add_argument("--output-root", type=Path, default=project_root() / "outputs")
    args = parser.parse_args(argv)
    if not 1 <= args.steps_per_stage <= 10 or args.batch_size < 1 or args.limit < 1:
        parser.error("Smoke requires 1-10 updates/stage and positive batch-size/limit")
    configure_runtime()
    seed_everything(args.seed)
    args.device = resolve_device(args.device)
    config = {
        k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items()
    }
    config["purpose"] = "bounded training smoke; not full-epoch reproduction"
    output = new_run(config, "tcega_training_smoke")
    save_json(output / "environment.json", environment_report(args.device))
    provenance = asset_provenance(args.weights)
    save_json(output / "provenance.json", provenance)
    model = load_detector(args.weights, args.device)
    before = detector_digest(model)
    dataset = InriaDataset(args.data_root, protocol="development", split="train", limit=args.limit)
    folder, cache = prepare_cache(args.data_root, dataset, model, provenance, args.batch_size)
    records = [r for r in cache["records"] if r["labels"]]
    if not records:
        raise ValueError("No clean-detected people in smoke subset")
    identity = {
        "assets": provenance["assets"],
        "vendor": provenance["vendor_runtime_hashes"],
        "cache_sha256": file_sha256(folder / "manifest.json"),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "training_source_sha256": file_sha256(Path(__file__)),
    }
    save_json(
        output / "dataset.json",
        {
            "cache": str(folder),
            "used_ids": [r["image_id"] for r in records],
            "no_pseudo_person_ids": [r["image_id"] for r in cache["records"] if not r["labels"]],
        },
    )
    checkpoint = (
        torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    )
    if checkpoint and (checkpoint.get("format_version") != 1 or checkpoint["identity"] != identity):
        raise ValueError("Resume configuration/data/assets/code differ from checkpoint")
    stages = (
        [checkpoint["stage"]]
        if checkpoint
        else (["generator", "latent"] if args.stage == "both" else [args.stage])
    )
    gan = load_generator(
        args.weights, args.device, pretrained=stages[0] == "latent" and not checkpoint
    )
    seed_everything(args.seed)
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.perf_counter()
    reports = []
    for stage in stages:
        reports.append(
            train_stage(args, stage, gan, model, records, folder, output, identity, checkpoint)
        )
    summary = {
        "purpose": config["purpose"],
        "stages": reports,
        "initialization": "checkpoint resume"
        if checkpoint
        else (
            "official pretrained generator"
            if stages[0] == "latent"
            else "random generator initialization"
        ),
        "sampling": "cyclic development-Train subset; no test images; not full-epoch sampling",
        "detector_unchanged": before == detector_digest(model),
        "seconds": time.perf_counter() - started,
        **memory_report(args.device),
    }
    summary["all_checks_passed"] = summary["detector_unchanged"] and all(
        r["all_checks_passed"] for r in reports
    )
    save_json(output / "summary.json", summary)
    if not summary["all_checks_passed"]:
        raise RuntimeError("TC-EGA training smoke failed")
    print(
        json.dumps({"output": str(output), "summary": summary}, ensure_ascii=True, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
