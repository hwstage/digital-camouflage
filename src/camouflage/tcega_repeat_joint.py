"""Joint generator/latent fine-tuning under fixed-canvas repetition."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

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
from .engine import detector_digest, environment_report, memory_report, synchronize
from .inria import InriaDataset
from .resources import ResourceSampler
from .tcega import asset_provenance, cache_batch, load_detector, load_generator, prepare_cache
from .tcega_color import rng_digest
from .tcega_epochs import append_json, epoch_batches
from .tcega_repeat_recovery import evaluate_all
from .tcega import apply_pattern
from ._vendor.tcega.yolo2.load_data import TotalVariation
from .tcega_final import validate_final_pair
from .tcega_repeat import repeat_fixed_canvas
from .tcega_training import rng_state, restore_rng
from ._vendor.tcega import utils
from ._vendor.tcega.tps_grid_gen import TPSGridGen
from ._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer


class RepeatedGenerator:
    def __init__(self, gan, repeats):
        self.gan, self.repeats = gan, repeats

    def generate(self, z):
        return repeat_fixed_canvas(self.gan.generate(z), self.repeats)


def checked_joint_step(loss, gan, z, model, optimizer):
    """Validate both gradient paths before allowing either parameter group to step."""
    if not torch.isfinite(loss) or not loss.requires_grad:
        raise RuntimeError("Non-finite or detached joint loss")
    loss.backward()
    groups = [list(gan.G.parameters()), [z]]
    norms = []
    for parameters in groups:
        gradients = [p.grad for p in parameters]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):
            raise RuntimeError("Non-finite/missing joint gradient; no optimizer step")
        norms.append(float(torch.stack([g.norm() for g in gradients]).norm()))
    if any(p.grad is not None for net in (model, gan.D) for p in net.parameters()):
        raise RuntimeError("Frozen network received gradients")
    optimizer.step()
    if any(not torch.isfinite(p).all() for group in groups for p in group):
        raise RuntimeError("Non-finite joint parameter after update")
    return norms


def update_joint(wrapped, gan, z, model, images, labels, optimizer, transformer, applier, tps):
    optimizer.zero_grad(set_to_none=True)
    latent = utils.random_crop(z, [9, 9], crop_type="recursive")[0]
    pattern = wrapped.generate(latent)
    warped, _ = tps.tps_trans(pattern, max_range=0.1, canvas=0.5, target_shape=pattern.shape[-2:])
    patched = apply_pattern(images, labels, warped, transformer, applier)
    detection, valid = utils.get_det_loss(
        model,
        patched,
        labels,
        SimpleNamespace(conf_thresh=0.01, iou_thresh=0.3),
        {"name": "yolov2"},
    )
    if valid:
        detection = detection / valid
    # Match the previous upstream latent-stage objective exactly, including its TV floor.
    loss = detection + torch.max(TotalVariation()(pattern) * 0.0, pattern.new_tensor(0.1))
    gnorm, znorm = checked_joint_step(loss, gan, z, model, optimizer)
    return {
        "updated": True,
        "loss": float(loss.detach()),
        "detection_loss": float(detection.detach()),
        "mutual_info_loss": 0.0,
        "valid_images": valid,
        "gradient_norm": znorm,
        "generator_gradient_norm": gnorm,
    }


def save_joint(path, gan, z, optimizer, epoch, updates, config):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "tcega_repeat_joint_v1",
            "latent": z.detach().cpu(),
            "gan": {k: v.detach().cpu().clone() for k, v in gan.state_dict().items()},
            "optimizer": optimizer.state_dict(),
            "completed_epoch": epoch,
            "updates": updates,
            "config": config,
            "rng": rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def train_condition(
    args, out, gan, model, initial_z, images, labels, records, monitor, shared_trace
):
    n = args.repeats
    folder = out / f"train_{n}x{n}"
    folder.mkdir()
    seed_everything(args.seed)
    z = initial_z.detach().clone().requires_grad_(True)
    initial_hash = hashlib.sha256(z.detach().cpu().numpy().tobytes()).hexdigest()
    gan.eval().requires_grad_(False)
    gan.zero_grad(set_to_none=True)
    gan.G.requires_grad_(True)
    initial_g = detector_digest(gan.G)
    buffers = {k: v.detach().clone() for k, v in gan.G.named_buffers()}
    optimizer = torch.optim.Adam(
        [{"params": gan.G.parameters(), "lr": args.g_lr}, {"params": [z], "lr": args.lr}],
        amsgrad=True,
    )
    # Predeclared schedule, independent of Test or the resulting loss curve.
    wrapped = RepeatedGenerator(gan, n)
    transformer, applier = PatchTransformer().to(args.device), PatchApplier().to(args.device)
    points = torch.tensor(list(itertools.product(torch.arange(-1.0, 1.00001, 0.5), repeat=2)))
    tps = TPSGridGen(torch.Size([324, 324]), points).to(args.device)
    updates, history = 0, []
    started = time.perf_counter()
    condition_config = {
        "repeats": n,
        "epochs": args.epochs,
        "seed": args.seed,
        "initial_z_sha256": initial_hash,
        "optimizer": "Adam amsgrad, reset state",
        "lr": args.lr,
        "g_lr": args.g_lr,
        "schedule": "lr*0.1 after 50% and 80% of planned epochs",
        "selection": "final epoch, no Test or validation selection",
    }
    save_json(folder / "config.json", condition_config)
    for epoch in range(1, args.epochs + 1):
        seed_everything(args.seed * 100000 + epoch)
        fraction = (epoch - 1) / args.epochs
        lr = args.lr * (0.01 if fraction >= 0.8 else 0.1 if fraction >= 0.5 else 1.0)
        optimizer.param_groups[0]["lr"] = args.g_lr * (lr / args.lr)
        optimizer.param_groups[1]["lr"] = lr
        monitor.phase = f"train_{n}x{n}_epoch_{epoch}"
        tick = time.perf_counter()
        batches = epoch_batches(len(records), 8, args.seed, "repeat_recovery", epoch)
        trace = {
            "before": rng_digest(),
            "order_sha256": hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
        }
        rows, seen, prior_updates = [], [], updates
        for index, indices in enumerate(batches, 1):
            idx = torch.tensor(indices, device=args.device)
            row = update_joint(
                wrapped,
                gan,
                z,
                model,
                images[idx],
                labels[idx],
                optimizer,
                transformer,
                applier,
                tps,
            )
            updates += int(row["updated"])
            seen.extend(indices)
            row.update(
                epoch=epoch,
                batch=index,
                learning_rate=lr,
                image_ids=[records[i]["image_id"] for i in indices],
            )
            append_json(folder / "training.jsonl", row)
            rows.append(row)
        trace["after"] = rng_digest()
        if shared_trace[epoch] != trace:
            raise RuntimeError("Training randomness/order differs across repeat conditions")
        if sorted(seen) != list(range(len(records))):
            raise RuntimeError("Incomplete training image coverage")
        synchronize(args.device)
        report = {
            "epoch": epoch,
            "repeats": n,
            "batches": len(rows),
            "image_count": len(seen),
            "successful_updates": updates - prior_updates,
            "total_updates": updates,
            "mean_detection_loss": sum(r["detection_loss"] for r in rows) / len(rows),
            "mean_loss": sum(r["loss"] for r in rows) / len(rows),
            "mean_gradient_norm": sum(r["gradient_norm"] or 0 for r in rows) / len(rows),
            "mean_generator_gradient_norm": sum(r["generator_gradient_norm"] for r in rows)
            / len(rows),
            "generator_learning_rate": optimizer.param_groups[0]["lr"],
            "learning_rate": lr,
            "training_seconds": time.perf_counter() - tick,
            "rng_order_trace": trace,
            **memory_report(args.device),
        }
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            save_joint(
                folder / "joint_last.pt", gan, z, optimizer, epoch, updates, condition_config
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            state = rng_state()
            with torch.no_grad():
                crop = utils.random_crop(z, [9, 9], pos=[0, 0], crop_type="recursive")[0]
                TF.to_pil_image(wrapped.generate(crop)[0].cpu()).save(
                    folder / f"pattern_{epoch:04d}.png"
                )
                TF.to_pil_image(gan.generate(crop)[0].cpu()).save(
                    folder / f"source_{epoch:04d}.png"
                )
            restore_rng(state)
            if epoch in (1, 10, 50, 100, args.epochs):
                save_joint(
                    folder / f"joint_{epoch:04d}.pt",
                    gan,
                    z,
                    optimizer,
                    epoch,
                    updates,
                    condition_config,
                )
        append_json(folder / "epochs.jsonl", report)
        history.append(report)
        save_json(
            out / "status.json",
            {"status": "training", "repeats": n, "epoch": epoch, "epochs": args.epochs},
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps({"phase": "training", **report}), flush=True)
    changed = not torch.equal(z.detach(), initial_z)
    if not changed or not any(r["mean_gradient_norm"] > 0 for r in history):
        raise RuntimeError("No adaptation gradient or latent change observed")
    roundtrip = torch.load(folder / "joint_last.pt", map_location="cpu", weights_only=True)
    if not torch.equal(roundtrip["latent"], z.detach().cpu()):
        raise RuntimeError("Latent checkpoint roundtrip failed")
    generator_changed = detector_digest(gan.G) != initial_g
    buffers_fixed = all(torch.equal(v, buffers[k]) for k, v in gan.G.named_buffers())
    if not generator_changed or not buffers_fixed:
        raise RuntimeError("Generator must change while BN statistics stay fixed")
    if any(not torch.equal(v.cpu(), roundtrip["gan"][k]) for k, v in gan.state_dict().items()):
        raise RuntimeError("Generator checkpoint roundtrip failed")
    result = {
        "status": "completed",
        "generator_changed": generator_changed,
        "generator_buffers_frozen": buffers_fixed,
        "epochs": args.epochs,
        "updates": updates,
        "seconds": time.perf_counter() - started,
        "latent_changed": changed,
        "initial_z_sha256": initial_hash,
        "final_latent_sha256": file_sha256(folder / "joint_last.pt"),
        "first_detection_loss": history[0]["mean_detection_loss"],
        "last_detection_loss": history[-1]["mean_detection_loss"],
        "history": history,
    }
    save_json(folder / "summary.json", result)
    return z.detach().clone(), result


def run(args, out, monitor):
    root = project_root()
    configure_runtime()
    seed_everything(args.seed)
    args.device = resolve_device(args.device)
    source = root / args.training_run
    paths = [source / "generator_last.pt", source / "latent_last.pt"]
    source_hashes = {p.name: file_sha256(p) for p in paths}
    generator, latent = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    validate_final_pair(generator, latent)
    weights = root / "weights/tcega"
    provenance = asset_provenance(weights)
    model = load_detector(weights, args.device)
    gan = load_generator(weights, args.device, pretrained=False).eval().requires_grad_(False)
    gan.load_state_dict(latent["gan"])
    initial_z = latent["latent"].to(args.device)
    parent_state = {k: v.clone() for k, v in latent["gan"].items()}
    digests = {"discriminator": detector_digest(gan.D), "detector": detector_digest(model)}
    recovery = root / args.recovery_run
    recovery_summary = json.loads((recovery / "summary.json").read_text())
    recovery_config = json.loads((recovery / "config.json").read_text())
    if (
        recovery_config["source_sha256"] != source_hashes
        or recovery_config["training_seed"] != args.seed
    ):
        raise ValueError("z-only comparison initialization/seed mismatch")
    if not args.profile_only and args.epochs != recovery_config["epochs_per_condition"]:
        raise ValueError("Joint and z-only epoch budgets must match")
    prior_paths = [recovery / f"train_{n}x{n}/latent_last.pt" for n in (2, 4)]
    prior_hashes = {str(p): file_sha256(p) for p in prior_paths}
    train_folder = Path(json.loads((source / "dataset.json").read_text())["cache"])
    if file_sha256(train_folder / "manifest.json") != latent["identity"]["cache_sha256"]:
        raise ValueError("Parent training cache changed")
    cache = json.loads((train_folder / "manifest.json").read_text())
    records = cache["records"]
    if len(records) != 614 or cache["definition"]["label_source"] != "upstream_provided":
        raise ValueError("Expected original 614-image upstream training set")
    monitor.phase = "preload_train_gpu"
    for r in records:
        if file_sha256(train_folder / r["file"]) != r["image_sha256"]:
            raise ValueError("Training image changed")
    chunks = [
        cache_batch(train_folder, records[i : i + 8], args.device)
        for i in range(0, len(records), 8)
    ]
    images = torch.cat([x[0] for x in chunks])
    labels = torch.cat([x[1] for x in chunks])
    del chunks
    # Check the in-memory path against the same loader used in prior training.
    check_images, check_labels = cache_batch(train_folder, records[:8], args.device)
    if not torch.equal(images[:8], check_images) or not torch.equal(labels[:8], check_labels):
        raise RuntimeError("Preloading altered training inputs")
    config = {
        "training_run": str(source),
        "source_sha256": source_hashes,
        "provenance": provenance,
        "epochs_per_condition": args.epochs,
        "training_seed": args.seed,
        "train_count": len(records),
        "initialization": "same completed retrained G and final 4x4 z for every condition",
        "trainable": "G weights (including BN affine) and z; G eval mode fixes BN statistics; D and detector frozen",
        "batch_size": 8,
        "training_cache_sha256": file_sha256(train_folder / "manifest.json"),
        "lr": args.lr,
        "g_lr": args.g_lr,
        "z_only_run": str(recovery),
        "z_only_sha256": prior_hashes,
        "lr_schedule": "x0.1 after 50%, x0.01 after 80% of planned epochs",
        "train_pipeline": "G(z crop) -> fixed canvas repeat/area average -> upstream TPS -> upstream PatchTransformer -> detection loss",
        "loss": "original latent stage: detection + constant 0.1; no MI",
        "comparison": "same batches and epoch EOT seeds as existing z-only runs, verified against saved traces",
        "selection": "fixed final epoch; no early stopping or Test selection",
        "profile_only": args.profile_only,
        "note": "single training seed pilot; final checkpoints evaluated under all 1x1/2x2/4x4 conditions",
        "code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in [
                "tcega_repeat_joint.py",
                "tcega_repeat_recovery.py",
                "tcega_repeat.py",
                "tcega_epochs.py",
                "tcega.py",
                "tcega_color.py",
            ]
        },
    }
    save_json(out / "config.json", config)
    save_json(out / "environment.json", environment_report(args.device))
    save_json(
        out / "train-dataset.json",
        {"cache": str(train_folder), "image_ids": [r["image_id"] for r in records]},
    )
    variants, trained = {"initial": initial_z}, {}
    states = {"initial": parent_state}
    controls = {"initial": "initial"}
    for n in (2, 4):
        prior = torch.load(
            recovery / f"train_{n}x{n}/latent_last.pt", map_location="cpu", weights_only=True
        )
        variants[f"z{n}x{n}"] = prior["latent"].to(args.device)
        states[f"z{n}x{n}"] = parent_state
        controls[f"z{n}x{n}"] = f"z{n}x{n}"
    for n in (2, 4):
        gan.load_state_dict(parent_state)
        args.repeats = n
        trace = {
            r["epoch"]: r["rng_order_trace"]
            for r in recovery_summary["training"][str(n)]["history"]
        }
        z, result = train_condition(
            args, out, gan, model, initial_z, images, labels, records, monitor, trace
        )
        variants[f"joint{n}x{n}"] = z
        states[f"joint{n}x{n}"] = {k: v.detach().cpu().clone() for k, v in gan.state_dict().items()}
        controls[f"joint{n}x{n}"] = f"z{n}x{n}"
        trained[str(n)] = result
        if (
            detector_digest(gan.D) != digests["discriminator"]
            or detector_digest(model) != digests["detector"]
        ):
            raise RuntimeError("Frozen D/detector changed")
    gan.zero_grad(set_to_none=True)
    gan.eval().requires_grad_(False)
    del images, labels
    evaluation = {}
    if not args.profile_only:
        monitor.phase = "test_prepare"
        test = InriaDataset(root / "data", split="test", protocol="official", image_size=416)
        test_folder, test_cache = prepare_cache(
            root / "data", test, model, provenance, batch_size=8
        )
        assert len(test) == 288 and not (
            {r["image_id"] for r in test_cache["records"]} & {r["image_id"] for r in records}
        )
        save_json(out / "test-dataset.json", test_cache)
        evaluation = evaluate_all(
            out,
            gan,
            model,
            variants,
            test_folder,
            test_cache,
            args.device,
            monitor,
            states,
            controls,
        )
    checks = {
        "discriminator_frozen": detector_digest(gan.D) == digests["discriminator"],
        "generator_weights_updated": all(r["generator_changed"] for r in trained.values()),
        "generator_buffers_frozen": all(r["generator_buffers_frozen"] for r in trained.values()),
        "z_only_checkpoints_unchanged": prior_hashes
        == {str(p): file_sha256(p) for p in prior_paths},
        "detector_frozen": detector_digest(model) == digests["detector"],
        "source_checkpoints_unchanged": source_hashes == {p.name: file_sha256(p) for p in paths},
        "matched_training_rng_and_order": True,
        "all_conditions_same_initial_z": len({r["initial_z_sha256"] for r in trained.values()})
        == 1,
        "latent_updates_observed": all(r["latent_changed"] for r in trained.values()),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Final integrity failure: {checks}")
    return {
        "status": "completed",
        "profile_only": args.profile_only,
        "checks": checks,
        "training": trained,
        **evaluation,
        "captured_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--recovery-run", type=Path, required=True)
    parser.add_argument("--g-lr", type=float, default=1e-5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or args.g_lr <= 0:
        parser.error("Positive epochs and lr required")
    out = project_root() / args.output
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "status.json", {"status": "preparing"})
    started = time.perf_counter()
    monitor = ResourceSampler(out / "resources.jsonl", interval=5.0)
    try:
        with monitor:
            summary = run(args, out, monitor)
        summary["seconds"] = time.perf_counter() - started
        save_json(out / "summary.json", summary)
        save_json(out / "status.json", {"status": "completed"})
        print(
            json.dumps(
                {"phase": "complete", "seconds": summary["seconds"], "checks": summary["checks"]}
            ),
            flush=True,
        )
    except BaseException as exc:
        save_json(out / "status.json", {"status": "failed", "error": repr(exc)})
        raise
    finally:
        save_json(out / "resource-summary.json", monitor.summary())


if __name__ == "__main__":
    main()
