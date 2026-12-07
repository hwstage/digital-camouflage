"""TC-EGA full-image epochs with epoch-boundary resume and resource measurements."""

from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path
import random
import shutil
import time
from types import SimpleNamespace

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
from .resources import ResourceSampler
from .tcega import (
    apply_pattern,
    asset_provenance,
    cache_batch,
    load_detector,
    load_generator,
    prepare_cache,
)
from .tcega_training import rng_state, restore_rng
from .tcega_validation import EarlyStopping, validate
from .tcega_upstream import default_upstream, prepare_upstream_cache
from ._vendor.tcega import utils
from ._vendor.tcega.tps_grid_gen import TPSGridGen
from ._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer, TotalVariation


def epoch_batches(count, batch_size, seed, stage, epoch):
    """Visit each index once, including the final partial batch; resumable order."""
    if count < 1 or batch_size < 1 or epoch < 1:
        raise ValueError("Positive count, batch size and epoch required")
    indices = list(range(count))
    random.Random(f"{seed}:{stage}:{epoch}").shuffle(indices)
    return [indices[i : i + batch_size] for i in range(0, count, batch_size)]


def append_json(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def copy_checkpoint(source, destination):
    temporary = destination.with_suffix(".pt.tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


def save_checkpoint(
    path, gan, z, optimizers, scheduler, stage, epoch, step, identity, early_stopping=None
):
    payload = {
        "format": "tcega_epoch_v2",
        "stage": stage,
        "completed_epoch": epoch,
        "step": step,
        "identity": identity,
        "rng": rng_state(),
        "gan": {k: v.detach().cpu() for k, v in gan.state_dict().items()},
        "latent": None if z is None else z.detach().cpu(),
        "optimizers": [o.state_dict() for o in optimizers],
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "early_stopping": early_stopping,
    }
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(checkpoint, identity, gan, z, optimizers, scheduler):
    if checkpoint.get("format") != "tcega_epoch_v2" or checkpoint["identity"] != identity:
        raise ValueError("Epoch checkpoint code/data/assets/configuration mismatch")
    gan.load_state_dict(checkpoint["gan"])
    if (z is None) != (checkpoint["latent"] is None):
        raise ValueError("Checkpoint stage/latent mismatch")
    if z is not None:
        with torch.no_grad():
            z.copy_(checkpoint["latent"])
    for optimizer, state in zip(optimizers, checkpoint["optimizers"], strict=True):
        optimizer.load_state_dict(state)
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng(checkpoint["rng"])
    return checkpoint["completed_epoch"], checkpoint["step"]


def update_batch(
    stage, gan, z, model, images, labels, optimizers, transformer, applier, tps, upstream=False
):
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    latent = (
        torch.randn(len(images), 128, 9, 9, device=images.device)
        if stage == "generator"
        else utils.random_crop(z, [9, 9], crop_type="recursive")[0]
    )
    pattern = gan.generate(latent)
    warped, _ = tps.tps_trans(pattern, max_range=0.1, canvas=0.5, target_shape=pattern.shape[-2:])
    patched = apply_pattern(images, labels, warped, transformer, applier)
    # Upstream max(IoU) is undefined for an empty label set. Preserve every image
    # in epoch coverage, but omit empty-label images from the detection loss only.
    has_labels = (
        torch.ones(len(images), dtype=torch.bool, device=images.device)
        if upstream
        else (labels[:, :, 0] == 0).any(1)
    )
    detection, valid = (
        utils.get_det_loss(
            model,
            patched[has_labels],
            labels[has_labels],
            SimpleNamespace(conf_thresh=0.01, iou_thresh=0.3),
            {"name": "yolov2"},
        )
        if has_labels.any()
        else (pattern.new_zeros(()), 0)
    )
    detector_grad_norm = None
    if valid:
        detection = detection / valid
    if valid and not upstream:
        gradient = torch.autograd.grad(detection, pattern, retain_graph=True)[0]
        if not torch.isfinite(gradient).all():
            raise RuntimeError("Non-finite detector-to-texture gradient")
        detector_grad_norm = float(gradient.norm())
    mutual_info = (
        gan.get_loss(pattern, latent, gp=0.0)[0] if stage == "generator" else pattern.new_zeros(())
    )
    tv_floor = (
        torch.max(TotalVariation()(pattern) * 0.0, pattern.new_tensor(0.1)) if upstream else 0.1
    )
    loss = detection + tv_floor + 0.5 * mutual_info
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss; checkpoint not updated")
    # Generator still has MI loss when detection has no selected candidate.
    # A latent-only constant loss has no update; record this batch explicitly.
    updated = loss.requires_grad
    grad_norm = None
    if updated:
        loss.backward()
        parameters = list(gan.parameters()) if stage == "generator" else [z]
        gradients = [p.grad for p in parameters if p.grad is not None]
        if not gradients or any(not torch.isfinite(g).all() for g in gradients):
            raise RuntimeError("Non-finite/missing trainable gradient")
        grad_norm = float(torch.stack([g.norm() for g in gradients]).norm())
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen detector received parameter gradients")
        for optimizer in optimizers:
            optimizer.step()
        if any(not torch.isfinite(p).all() for p in parameters):
            raise RuntimeError("Non-finite parameter after update; checkpoint not updated")
    result = {
        "updated": bool(updated),
        "skip_reason": None if updated else "no_detection_gradient",
        "loss": float(loss.detach()),
        "detection_loss": float(detection.detach()),
        "mutual_info_loss": float(mutual_info.detach()),
        "valid_images": valid,
        "no_pseudo_label_images": int((~has_labels).sum()),
        "gradient_norm": grad_norm,
        "detector_texture_gradient_norm": detector_grad_norm,
    }
    if upstream:
        result["_training_preview"] = pattern[0].detach().cpu()
    return result


def train_stage(
    args,
    stage,
    gan,
    model,
    records,
    folder,
    output,
    identity,
    monitor,
    checkpoint=None,
    validation=None,
):
    device = args.device
    gan.zero_grad(set_to_none=True)
    gan.train(stage == "generator").requires_grad_(stage == "generator")
    z = (
        None
        if stage == "generator"
        else torch.randn(1, 128, 4, 4, device=device, requires_grad=True)
    )
    optimizers = (
        [torch.optim.Adam(part.parameters(), lr=0.001, betas=(0.5, 0.9)) for part in (gan.G, gan.D)]
        if stage == "generator"
        else [torch.optim.Adam([z], lr=0.03, amsgrad=True)]
    )
    scheduler = (
        None
        if z is None
        else torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizers[0], "min", patience=50, cooldown=500, min_lr=0.0003
        )
    )
    initial_epoch, step = (
        (0, 0)
        if checkpoint is None
        else restore_checkpoint(checkpoint, identity, gan, z, optimizers, scheduler)
    )
    stopper = EarlyStopping(args.patience, args.min_delta) if args.patience else None
    best_path = output / f"{stage}_best.pt"
    if stopper and checkpoint:
        stopper = EarlyStopping(**checkpoint["early_stopping"])
        source_best = args.resume.parent / best_path.name
        if not source_best.is_file():
            raise ValueError(f"Resume also requires best checkpoint: {source_best}")
        prior_best = torch.load(source_best, map_location="cpu", weights_only=True)
        if (
            prior_best["identity"] != identity
            or prior_best["stage"] != stage
            or prior_best["completed_epoch"] != stopper.best_epoch
        ):
            raise ValueError("Best checkpoint does not match resume state")
        del prior_best
        copy_checkpoint(source_best, best_path)
        if stopper.last_epoch - stopper.best_epoch >= stopper.patience:
            raise ValueError(
                "This stage already met early stopping; start a new experiment to change its policy"
            )
    transformer, applier = PatchTransformer().to(device), PatchApplier().to(device)
    points = torch.tensor(list(itertools.product(torch.arange(-1.0, 1.00001, 0.5), repeat=2)))
    tps = TPSGridGen(torch.Size([324, 324]), points).to(device)
    reports = []
    for epoch in range(initial_epoch + 1, initial_epoch + args.epochs + 1):
        monitor.phase = f"{stage}_epoch_{epoch}"
        initial_g, initial_d = detector_digest(gan.G), detector_digest(gan.D)
        initial_z = None if z is None else z.detach().clone()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        started = time.perf_counter()
        batches = (
            list(
                torch.utils.data.DataLoader(
                    list(range(len(records))), batch_size=8, shuffle=True, num_workers=10
                )
            )
            if args.protocol == "upstream"
            else epoch_batches(len(records), args.batch_size, args.seed, stage, epoch)
        )
        batches = [list(map(int, batch)) for batch in batches]
        rows, seen, first_step = [], [], step
        for batch_index, indices in enumerate(batches, 1):
            tick = time.perf_counter()
            subset = [records[i] for i in indices]
            images, labels = cache_batch(folder, subset, device)
            row = update_batch(
                stage,
                gan,
                z,
                model,
                images,
                labels,
                optimizers,
                transformer,
                applier,
                tps,
                upstream=args.protocol == "upstream",
            )
            training_preview = row.pop("_training_preview", None)
            step += int(row["updated"])
            synchronize(device)
            row.update(
                stage=stage,
                epoch=epoch,
                batch=batch_index,
                step=step,
                image_ids=[r["image_id"] for r in subset],
                seconds=time.perf_counter() - tick,
            )
            append_json(output / "training.jsonl", row)
            rows.append(row)
            seen.extend(indices)
            if batch_index == 1 or batch_index % 10 == 0 or batch_index == len(batches):
                print(
                    json.dumps(
                        {k: row[k] for k in ("stage", "epoch", "batch", "step", "loss", "seconds")}
                    ),
                    flush=True,
                )
            del images, labels
        synchronize(device)
        training_seconds = time.perf_counter() - started
        mean_loss = sum(r["loss"] for r in rows) / len(rows)
        if scheduler is not None and epoch > 300:
            scheduler.step(mean_loss)
        checks = {
            "exactly_once_coverage": sorted(seen) == list(range(len(records))),
            "detector_unchanged": detector_digest(model) == identity["detector_state"],
            "generator_changed": initial_g != detector_digest(gan.G),
            "discriminator_changed": initial_d != detector_digest(gan.D),
            "latent_changed": None if z is None else not torch.equal(initial_z, z.detach()),
            "detector_texture_gradient_observed": None
            if args.protocol == "upstream"
            else any((r["detector_texture_gradient_norm"] or 0) > 0 for r in rows),
        }
        # A converged attack can have no selected detector candidates. Record the
        # lack of updates and let validation/patience decide; it is not corruption.
        passed = checks["exactly_once_coverage"] and checks["detector_unchanged"]
        passed = passed and (
            z is None or (not checks["generator_changed"] and not checks["discriminator_changed"])
        )
        if not passed:
            save_json(output / "failed_verification.json", checks)
            raise RuntimeError("Epoch invariant verification failed; checkpoint not updated")
        validation_result, improved, stop = None, False, False
        validation_seconds = 0.0
        if stopper and (
            epoch == 1 or epoch % args.validate_every == 0 or epoch == initial_epoch + args.epochs
        ):
            monitor.phase = f"{stage}_validation_{epoch}"
            tick = time.perf_counter()
            validation_result = validate(
                gan,
                z,
                model,
                validation[0],
                validation[1],
                args.batch_size,
                args.validation_seed,
                device,
            )
            validation_seconds = time.perf_counter() - tick
            improved, stop = stopper.update(epoch, validation_result["score"])
            append_json(
                output / "validation.jsonl",
                {
                    "stage": stage,
                    "epoch": epoch,
                    **validation_result,
                    "improved": improved,
                    "early_stopping": stopper.state_dict(),
                },
            )
            if detector_digest(model) != identity["detector_state"]:
                raise RuntimeError("Detector changed during validation")
        monitor.phase = f"{stage}_checkpoint_{epoch}"
        checkpoint_started = time.perf_counter()
        path = output / f"{stage}_last.pt"
        save_checkpoint(
            path,
            gan,
            z,
            optimizers,
            scheduler,
            stage,
            epoch,
            step,
            identity,
            None if stopper is None else stopper.state_dict(),
        )
        saved = torch.load(path, map_location="cpu", weights_only=True)
        exact = all(
            torch.equal(v.detach().cpu(), saved["gan"][k]) for k, v in gan.state_dict().items()
        )
        if z is not None:
            exact = exact and torch.equal(z.detach().cpu(), saved["latent"])
        if not exact:
            raise RuntimeError("Checkpoint state roundtrip failed")
        del saved
        if improved:
            copy_checkpoint(path, best_path)
        if epoch % args.save_every == 0:
            copy_checkpoint(path, output / f"{stage}_epoch_{epoch:04d}.pt")
        # Preview must not consume training RNG or mutate BatchNorm buffers.
        state, was_training = rng_state(), gan.training
        gan.eval()
        with torch.no_grad():
            if training_preview is None:
                sample = (
                    torch.zeros(1, 128, 9, 9, device=device)
                    if z is None
                    else utils.random_crop(z, [9, 9], pos=[0, 0], crop_type="recursive")[0]
                )
                training_preview = gan.generate(sample)[0].cpu()
            TF.to_pil_image(training_preview).save(output / f"{stage}_epoch_{epoch:04d}.png")
        gan.train(was_training)
        restore_rng(state)
        synchronize(device)
        report = {
            "stage": stage,
            "epoch": epoch,
            "image_count": len(seen),
            "batches": len(batches),
            "last_batch_size": len(batches[-1]),
            "successful_updates": step - first_step,
            "skipped_batches": sum(not r["updated"] for r in rows),
            "last_step": step,
            "mean_batch_loss": mean_loss,
            "training_seconds": training_seconds,
            "validation": validation_result,
            "validation_seconds": validation_seconds,
            "early_stopping": None if stopper is None else stopper.state_dict(),
            "stopped_early": stop,
            "checkpoint_and_preview_seconds": time.perf_counter() - checkpoint_started,
            "epoch_total_seconds": time.perf_counter() - started,
            **memory_report(device),
            "checks": checks,
            "checkpoint_state_roundtrip_exact": exact,
            "all_checks_passed": True,
            "checkpoint": path.name,
            "checkpoint_sha256": file_sha256(path),
        }
        append_json(output / "epochs.jsonl", report)
        save_json(output / f"{stage}_epoch_{epoch:04d}.json", report)
        print(json.dumps(report), flush=True)
        reports.append(report)
        save_json(
            output / "status.json",
            {
                "status": "running",
                "stage": stage,
                "epoch": epoch,
                "early_stopping": report["early_stopping"],
                "stopped_early": stop,
            },
        )
        if stop:
            break
    if stopper:
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        gan.load_state_dict(best["gan"])
        # The next stage uses the best generator, not the stale stopping epoch.
        save_json(
            output / f"{stage}_selection.json",
            {
                "best_epoch": stopper.best_epoch,
                "best_score": stopper.best_score,
                "checkpoint": best_path.name,
                "stopped_epoch": reports[-1]["epoch"],
                "stop_reason": "patience" if reports[-1]["stopped_early"] else "epoch_limit",
            },
        )
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs", type=int, default=1, help="Additional full epochs per selected stage"
    )
    parser.add_argument("--stage", choices=["both", "generator", "latent"], default="both")
    parser.add_argument(
        "--resume", type=Path, help="Resume only the saved stage at an epoch boundary"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--protocol", choices=["official", "development", "upstream"], default="official"
    )
    parser.add_argument("--upstream-root", type=Path, default=default_upstream())
    parser.add_argument("--limit", type=int, help="Debug subset only; omit for a full Train epoch")
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="Epochs without meaningful validation improvement; 0 disables",
    )
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--validate-every", type=int, default=5)
    parser.add_argument("--validation-seed", type=int, default=12345)
    parser.add_argument(
        "--save-every",
        type=int,
        default=50,
        help="Keep numbered snapshots every N epochs; last/best and every PNG remain",
    )
    parser.add_argument("--resource-interval", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--weights", type=Path, default=project_root() / "weights/tcega")
    parser.add_argument("--output-root", type=Path, default=project_root() / "outputs")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("epochs/batch-size/limit must be positive")
    if (
        args.patience < 0
        or not 0 <= args.min_delta < 1
        or min(args.validate_every, args.save_every, args.resource_interval) <= 0
    ):
        parser.error("Invalid patience, min-delta, validation/save/resource interval")
    if args.patience and (args.protocol != "development" or args.patience < args.validate_every):
        parser.error("Early stopping requires development split and patience >= validate-every")
    if args.protocol == "upstream" and (args.batch_size != 8 or args.limit or args.patience):
        parser.error("Upstream protocol requires batch 8, full 614 images, and patience 0")
    configure_runtime()
    seed_everything(args.seed)
    args.device = resolve_device(args.device)
    config = {
        k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(args).items()
    }
    config.update(
        precision="float32",
        input_size=416,
        drop_last=False,
        training_labels="pinned upstream labels"
        if args.protocol == "upstream"
        else "regenerated YOLOv2 pseudo labels",
        stage_transition="validation best" if args.patience else "final generator",
        validation="held-out Train manual-GT AP50, minimize, fixed seed"
        if args.patience
        else "disabled",
    )
    output = new_run(config, "tcega_epochs")
    print(json.dumps({"output": str(output)}), flush=True)
    wall_started = time.perf_counter()
    monitor = ResourceSampler(output / "resources.jsonl", args.resource_interval)
    save_json(output / "status.json", {"status": "preparing"})
    try:
        with monitor:
            save_json(output / "environment.json", environment_report(args.device))
            provenance = asset_provenance(args.weights)
            save_json(output / "provenance.json", provenance)
            model = load_detector(args.weights, args.device)
            monitor.phase = "prepare_cache"
            tick = time.perf_counter()
            if args.protocol == "upstream":
                folder, cache = prepare_upstream_cache(args.data_root, args.upstream_root)
            else:
                dataset = InriaDataset(
                    args.data_root, protocol=args.protocol, split="train", limit=args.limit
                )
                folder, cache = prepare_cache(
                    args.data_root, dataset, model, provenance, args.batch_size
                )
            preparation_seconds = time.perf_counter() - tick
            records = cache["records"]
            validation = None
            validation_hash = None
            if args.patience:
                val_data = InriaDataset(args.data_root, protocol="development", split="val")
                val_folder, val_cache = prepare_cache(
                    args.data_root, val_data, model, provenance, args.batch_size
                )
                if set(dataset.paths) & set(val_data.paths):
                    raise ValueError("Training/validation overlap")
                validation = (val_folder, val_cache["records"])
                validation_hash = file_sha256(val_folder / "manifest.json")
                save_json(
                    output / "validation-dataset.json",
                    {
                        "cache": str(val_folder),
                        "image_ids": [r["image_id"] for r in val_cache["records"]],
                    },
                )
            identity = {
                "assets": provenance["assets"],
                "vendor": provenance["vendor_runtime_hashes"],
                "detector_state": detector_digest(model),
                "cache_sha256": file_sha256(folder / "manifest.json"),
                "protocol": args.protocol,
                "seed": args.seed,
                "batch_size": args.batch_size,
                "validation_cache": validation_hash,
                "patience": args.patience,
                "min_delta": args.min_delta,
                "validate_every": args.validate_every,
                "validation_seed": args.validation_seed,
                "code": {
                    name: file_sha256(Path(__file__).with_name(name))
                    for name in (
                        "tcega_epochs.py",
                        "tcega_validation.py",
                        "tcega.py",
                        "tcega_training.py",
                        "inria.py",
                        "tcega_upstream.py",
                    )
                },
            }
            save_json(
                output / "dataset.json",
                {
                    "cache": str(folder),
                    "image_ids": [r["image_id"] for r in records],
                    "no_pseudo_labels": [r["image_id"] for r in records if not r["labels"]],
                },
            )
            saved = (
                torch.load(args.resume, map_location="cpu", weights_only=True)
                if args.resume
                else None
            )
            if saved and (saved.get("format") != "tcega_epoch_v2" or saved["identity"] != identity):
                raise ValueError("Incompatible epoch checkpoint")
            if saved and args.stage not in ("both", saved["stage"]):
                raise ValueError("Requested stage differs from resume checkpoint")
            stages = (
                [saved["stage"]]
                if saved
                else (["generator", "latent"] if args.stage == "both" else [args.stage])
            )
            gan = load_generator(
                args.weights, args.device, pretrained=stages[0] == "latent" and not saved
            )
            reports = []
            for stage in stages:
                reports.extend(
                    train_stage(
                        args,
                        stage,
                        gan,
                        model,
                        records,
                        folder,
                        output,
                        identity,
                        monitor,
                        saved,
                        validation,
                    )
                )
            summary = {
                "status": "completed",
                "epochs": reports,
                "preparation_seconds": preparation_seconds,
                "initialization": "checkpoint"
                if saved
                else (
                    "official pretrained generator"
                    if stages[0] == "latent"
                    else "scratch generator; latent stage uses resulting generator"
                ),
                "all_checks_passed": all(r["all_checks_passed"] for r in reports),
            }
    except BaseException as exc:
        save_json(
            output / "status.json",
            {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)},
        )
        save_json(
            output / "summary.json",
            {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "wall_seconds": time.perf_counter() - wall_started,
            },
        )
        raise
    finally:
        save_json(output / "resource-summary.json", monitor.summary())
    summary["wall_seconds"] = time.perf_counter() - wall_started
    save_json(output / "summary.json", summary)
    save_json(output / "status.json", {"status": "completed", "stages": stages})
    print(json.dumps({"output": str(output), "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
