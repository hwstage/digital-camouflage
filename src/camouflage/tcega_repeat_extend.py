"""Continue joint repeat training with epoch-counted, fixed-Train-probe patience."""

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
from .tcega import (
    apply_pattern,
    asset_provenance,
    cache_batch,
    load_detector,
    load_generator,
    prepare_cache,
)
from .tcega_color import rng_digest
from .tcega_epochs import append_json, epoch_batches
from .tcega_repeat_joint import RepeatedGenerator, update_joint
from .tcega_repeat_recovery import evaluate_all
from .tcega_training import rng_state, restore_rng
from .tcega_validation import EarlyStopping
from ._vendor.tcega import utils
from ._vendor.tcega.tps_grid_gen import TPSGridGen
from ._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer


def restore_joint(checkpoint, gan, device):
    if checkpoint["format"] != "tcega_repeat_joint_v1" or checkpoint["completed_epoch"] != 200:
        raise ValueError("Expected the completed 200-epoch joint checkpoint")
    gan.load_state_dict(checkpoint["gan"])
    gan.eval().requires_grad_(False)
    gan.zero_grad(set_to_none=True)
    gan.G.requires_grad_(True)
    z = checkpoint["latent"].to(device).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([{"params": gan.G.parameters()}, {"params": [z]}], amsgrad=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    restored = optimizer.state_dict()
    if restored["param_groups"] != checkpoint["optimizer"]["param_groups"]:
        raise RuntimeError("Optimizer parameter groups changed on restore")
    for key, state in checkpoint["optimizer"]["state"].items():
        for name, value in state.items():
            actual = restored["state"][key][name]
            if isinstance(value, torch.Tensor):
                if not torch.equal(actual.cpu(), value.cpu()):
                    raise RuntimeError("Optimizer moments changed on restore")
            elif actual != value:
                raise RuntimeError("Optimizer state changed on restore")
    if not torch.equal(z.detach().cpu(), checkpoint["latent"]):
        raise RuntimeError("Latent restore mismatch")
    restore_rng(checkpoint["rng"])
    return z, optimizer


@torch.no_grad()
def probe(wrapped, z, model, images, labels, transformer, applier, tps, seed):
    """Full training-image diagnostic, fixed EOT; never a held-out validation score."""
    saved, before = rng_state(), rng_digest()
    losses, valid_total = [], 0
    try:
        seed_everything(seed)
        for start in range(0, len(images), 8):
            latent = utils.random_crop(z, [9, 9], crop_type="recursive")[0]
            pattern = wrapped.generate(latent)
            warped, _ = tps.tps_trans(
                pattern, max_range=0.1, canvas=0.5, target_shape=pattern.shape[-2:]
            )
            patched = apply_pattern(
                images[start : start + 8], labels[start : start + 8], warped, transformer, applier
            )
            loss, valid = utils.get_det_loss(
                model,
                patched,
                labels[start : start + 8],
                SimpleNamespace(conf_thresh=0.01, iou_thresh=0.3),
                {"name": "yolov2"},
            )
            if valid:
                loss = loss / valid
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite probe score")
            losses.append(float(loss))
            valid_total += valid
        result = {
            "score": sum(losses) / len(losses),
            "batches": len(losses),
            "image_count": len(images),
            "valid_images": valid_total,
            "seed": seed,
            "eot_end_rng": rng_digest(),
        }
    finally:
        restore_rng(saved)
    if rng_digest() != before:
        raise RuntimeError("Probe changed training RNG")
    return result


def save_checkpoint(path, gan, z, optimizer, epoch, updates, config, stopper):
    temp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "tcega_repeat_extend_v1",
            "gan": {k: v.detach().cpu().clone() for k, v in gan.state_dict().items()},
            "latent": z.detach().cpu(),
            "optimizer": optimizer.state_dict(),
            "completed_epoch": epoch,
            "updates": updates,
            "config": config,
            "early_stopping": stopper.state_dict(),
            "rng": rng_state(),
        },
        temp,
    )
    temp.replace(path)


@torch.no_grad()
def preview(folder, suffix, gan, z, wrapped):
    saved = rng_state()
    crop = utils.random_crop(z, [9, 9], pos=[0, 0], crop_type="recursive")[0]
    TF.to_pil_image(wrapped.generate(crop)[0].cpu()).save(folder / f"pattern_{suffix}.png")
    TF.to_pil_image(gan.generate(crop)[0].cpu()).save(folder / f"source_{suffix}.png")
    restore_rng(saved)


def train_condition(args, out, gan, model, checkpoint, images, labels, records, monitor, traces):
    n = checkpoint["config"]["repeats"]
    folder = out / f"train_{n}x{n}"
    folder.mkdir()
    z, optimizer = restore_joint(checkpoint, gan, args.device)
    initial_z, initial_g = z.detach().clone(), detector_digest(gan.G)
    buffers = {k: v.detach().clone() for k, v in gan.G.named_buffers()}
    rates = [g["lr"] for g in optimizer.param_groups]
    if any(abs(a - b) > 1e-12 for a, b in zip(rates, [1e-7, 0.0003])):
        raise ValueError("Unexpected continuation learning rates")
    transformer, applier = PatchTransformer().to(args.device), PatchApplier().to(args.device)
    points = torch.tensor(list(itertools.product(torch.arange(-1.0, 1.00001, 0.5), repeat=2)))
    tps = TPSGridGen(torch.Size([324, 324]), points).to(args.device)
    wrapped = RepeatedGenerator(gan, n)
    stopper = EarlyStopping(args.patience, args.min_delta)
    config = {
        "repeats": n,
        "start_epoch": 200,
        "max_epoch": args.max_epoch,
        "seed": 42,
        "patience_epochs": args.patience,
        "min_delta": args.min_delta,
        "probe_every_epochs": 10,
        "probe": "full Train 614, original TPS+PatchTransformer, fixed seed; NOT held-out validation",
        "probe_seed": args.probe_seed,
        "learning_rates": rates,
        "optimizer": "restored Adam AMSGrad including moments and step",
        "learning_rate_schedule": "constant checkpoint learning rates; no restart",
        "selection": "significant best probe loss, including epoch 200; final checkpoint evaluated too",
    }
    save_json(folder / "config.json", config)
    updates = checkpoint["updates"]
    started = time.perf_counter()
    monitor.phase = f"probe_{n}x{n}_epoch_200"
    baseline = probe(wrapped, z, model, images, labels, transformer, applier, tps, args.probe_seed)
    # Verify fixed EOT and absence of optimizer/RNG side effects before training.
    repeated = probe(wrapped, z, model, images, labels, transformer, applier, tps, args.probe_seed)
    save_json(
        folder / "probe-repeatability.json",
        {
            "first": baseline,
            "second": repeated,
            "absolute_score_delta": abs(baseline["score"] - repeated["score"]),
        },
    )
    if baseline["eot_end_rng"] != repeated["eot_end_rng"] or abs(
        baseline["score"] - repeated["score"]
    ) > min(1e-5, args.min_delta / 10):
        raise RuntimeError(f"Fixed probe is not repeatable to tolerance: {baseline}, {repeated}")
    stopper.update(200, baseline["score"])
    baseline.update(epoch=200, improved=True, stop=False, best_epoch=200)
    probes, history = [baseline], []
    append_json(folder / "probe.jsonl", baseline)
    save_checkpoint(folder / "joint_best.pt", gan, z, optimizer, 200, updates, config, stopper)
    preview(folder, "0200", gan, z, wrapped)
    preview(folder, "best", gan, z, wrapped)
    print(json.dumps({"phase": "probe", "repeats": n, **baseline}), flush=True)
    stopped = False
    for epoch in range(201, args.max_epoch + 1):
        seed_everything(42 * 100000 + epoch)
        monitor.phase = f"train_{n}x{n}_epoch_{epoch}"
        tick = time.perf_counter()
        batches = epoch_batches(len(records), 8, 42, "repeat_recovery", epoch)
        trace = {
            "before": rng_digest(),
            "order_sha256": hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
        }
        rows, seen = [], []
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
            row.update(
                epoch=epoch, batch=index, image_ids=[records[i]["image_id"] for i in indices]
            )
            append_json(folder / "training.jsonl", row)
            rows.append(row)
            updates += int(row["updated"])
            seen.extend(indices)
        trace["after"] = rng_digest()
        if epoch in traces and traces[epoch] != trace:
            raise RuntimeError("Training RNG/order differs across repeat counts")
        traces[epoch] = trace
        if sorted(seen) != list(range(614)):
            raise RuntimeError("Incomplete epoch coverage")
        synchronize(args.device)
        report = {
            "epoch": epoch,
            "repeats": n,
            "image_count": len(seen),
            "batches": len(rows),
            "total_updates": updates,
            "successful_updates": sum(r["updated"] for r in rows),
            "learning_rates": rates,
            "mean_detection_loss": sum(r["detection_loss"] for r in rows) / len(rows),
            "mean_generator_gradient_norm": sum(r["generator_gradient_norm"] for r in rows)
            / len(rows),
            "mean_gradient_norm": sum(r["gradient_norm"] for r in rows) / len(rows),
            "training_seconds": time.perf_counter() - tick,
            "rng_order_trace": trace,
            **memory_report(args.device),
        }
        history.append(report)
        append_json(folder / "epochs.jsonl", report)
        if epoch % 10 == 0 or epoch == args.max_epoch:
            monitor.phase = f"probe_{n}x{n}_epoch_{epoch}"
            measurement = probe(
                wrapped, z, model, images, labels, transformer, applier, tps, args.probe_seed
            )
            if measurement["eot_end_rng"] != baseline["eot_end_rng"]:
                raise RuntimeError("Probe EOT changed")
            improved, stopped = stopper.update(epoch, measurement["score"])
            measurement.update(
                epoch=epoch, improved=improved, stop=stopped, best_epoch=stopper.best_epoch
            )
            probes.append(measurement)
            append_json(folder / "probe.jsonl", measurement)
            if improved:
                save_checkpoint(
                    folder / "joint_best.pt", gan, z, optimizer, epoch, updates, config, stopper
                )
                preview(folder, "best", gan, z, wrapped)
            save_checkpoint(
                folder / "joint_last.pt", gan, z, optimizer, epoch, updates, config, stopper
            )
            preview(folder, f"{epoch:04d}", gan, z, wrapped)
            if epoch % 100 == 0:
                save_checkpoint(
                    folder / f"joint_{epoch:04d}.pt",
                    gan,
                    z,
                    optimizer,
                    epoch,
                    updates,
                    config,
                    stopper,
                )
            print(json.dumps({"phase": "probe", "repeats": n, **measurement}), flush=True)
        save_json(
            out / "status.json",
            {
                "status": "training",
                "repeats": n,
                "epoch": epoch,
                "max_epoch": args.max_epoch,
                "best_epoch": stopper.best_epoch,
                "best_score": stopper.best_score,
            },
        )
        if stopped:
            break
    preview(folder, "last", gan, z, wrapped)
    last = torch.load(folder / "joint_last.pt", map_location="cpu", weights_only=True)
    if not torch.equal(last["latent"], z.detach().cpu()) or any(
        not torch.equal(v.cpu(), last["gan"][k]) for k, v in gan.state_dict().items()
    ):
        raise RuntimeError("Checkpoint tensor roundtrip failed")
    checks = {
        "generator_changed": detector_digest(gan.G) != initial_g,
        "latent_changed": not torch.equal(z.detach(), initial_z),
        "generator_buffers_frozen": all(
            torch.equal(v, buffers[k]) for k, v in gan.G.named_buffers()
        ),
        "optimizer_restored": True,
        "checkpoint_roundtrip": True,
        "probe_rng_restored": True,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Training integrity failure: {checks}")
    summary = {
        "status": "completed",
        "start_epoch": 200,
        "stop_epoch": epoch,
        "additional_epochs": epoch - 200,
        "best_epoch": stopper.best_epoch,
        "best_score": stopper.best_score,
        "stop_reason": "patience" if stopped else "max_epoch",
        "updates": updates,
        "additional_updates": updates - checkpoint["updates"],
        "seconds": time.perf_counter() - started,
        "checks": checks,
        "early_stopping": stopper.state_dict(),
        "history": history,
        "probes": probes,
        "checkpoint_sha256": {
            name: file_sha256(folder / name) for name in ["joint_best.pt", "joint_last.pt"]
        },
    }
    save_json(folder / "summary.json", summary)
    return summary


def run(args, out, monitor):
    root = project_root()
    configure_runtime()
    seed_everything(42)
    args.device = resolve_device(args.device)
    parent = root / args.joint_run
    pc = json.loads((parent / "config.json").read_text())
    ps = json.loads((parent / "summary.json").read_text())
    if ps["status"] != "completed" or not all(ps["checks"].values()):
        raise ValueError("Parent joint run incomplete")
    original = Path(pc["training_run"])
    recovery = Path(pc["z_only_run"])
    parent_paths = [parent / f"train_{n}x{n}/joint_last.pt" for n in [2, 4]]
    prior_paths = [recovery / f"train_{n}x{n}/latent_last.pt" for n in [2, 4]]
    base_path = original / "latent_last.pt"
    paths = parent_paths + prior_paths + [base_path]
    hashes = {str(p): file_sha256(p) for p in paths}
    for n, p in zip([2, 4], parent_paths):
        if hashes[str(p)] != ps["training"][str(n)]["final_latent_sha256"]:
            raise ValueError("Parent checkpoint hash mismatch")
    for p in prior_paths:
        if hashes[str(p)] != pc["z_only_sha256"][str(p)]:
            raise ValueError("z-only checkpoint changed")
    if hashes[str(base_path)] != pc["source_sha256"]["latent_last.pt"]:
        raise ValueError("Original checkpoint changed")
    provenance = asset_provenance(root / "weights/tcega")
    model = load_detector(root / "weights/tcega", args.device)
    gan = (
        load_generator(root / "weights/tcega", args.device, pretrained=False)
        .eval()
        .requires_grad_(False)
    )
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    gan.load_state_dict(base["gan"])
    digests = {"detector": detector_digest(model), "discriminator": detector_digest(gan.D)}
    folder = Path(json.loads((original / "dataset.json").read_text())["cache"])
    if file_sha256(folder / "manifest.json") != pc["training_cache_sha256"]:
        raise ValueError("Training cache changed")
    cache = json.loads((folder / "manifest.json").read_text())
    records = cache["records"]
    if len(records) != 614 or cache["definition"]["label_source"] != "upstream_provided":
        raise ValueError("Wrong training dataset")
    for r in records:
        if file_sha256(folder / r["file"]) != r["image_sha256"]:
            raise ValueError("Training image changed")
    chunks = [
        cache_batch(folder, records[i : i + 8], args.device) for i in range(0, len(records), 8)
    ]
    images, labels = torch.cat([x[0] for x in chunks]), torch.cat([x[1] for x in chunks])
    del chunks
    config = {
        "parent_joint_run": str(parent),
        "source_sha256": hashes,
        "max_total_epoch": args.max_epoch,
        "patience_epochs": args.patience,
        "min_delta": args.min_delta,
        "probe_seed": args.probe_seed,
        "probe_interval_epochs": 10,
        "training_cache_sha256": file_sha256(folder / "manifest.json"),
        "train_count": 614,
        "train_seed": 42,
        "batch_size": 8,
        "canvas": [324, 324],
        "continuation": "G,z,Adam moments/step restored at epoch 200; constant G=1e-7,z=3e-4",
        "stopping_metric": "fixed-EOT full Train detection loss; not independent validation; Test excluded",
        "provenance": provenance,
        "profile_only": args.profile_only,
        "code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in [
                "tcega_repeat_extend.py",
                "tcega_repeat_joint.py",
                "tcega_repeat_recovery.py",
                "tcega_repeat.py",
                "tcega_validation.py",
                "tcega.py",
                "tcega_color.py",
            ]
        },
    }
    save_json(out / "config.json", config)
    save_json(out / "environment.json", environment_report(args.device))
    save_json(
        out / "train-dataset.json",
        {"cache": str(folder), "image_ids": [r["image_id"] for r in records]},
    )
    variants = {"initial": base["latent"].to(args.device)}
    states, controls = {"initial": base["gan"]}, {"initial": "initial"}
    trained, traces = {}, {}
    for n, p, zp in zip([2, 4], parent_paths, prior_paths):
        checkpoint = torch.load(p, map_location="cpu", weights_only=True)
        if checkpoint["config"]["repeats"] != n or checkpoint["updates"] != 15400:
            raise ValueError("Wrong parent condition")
        variants[f"joint200_{n}x{n}"] = checkpoint["latent"].to(args.device)
        states[f"joint200_{n}x{n}"] = checkpoint["gan"]
        controls[f"joint200_{n}x{n}"] = f"joint200_{n}x{n}"
        oldz = torch.load(zp, map_location="cpu", weights_only=True)
        variants[f"z200_{n}x{n}"] = oldz["latent"].to(args.device)
        states[f"z200_{n}x{n}"] = base["gan"]
        controls[f"z200_{n}x{n}"] = f"joint200_{n}x{n}"
        trained[str(n)] = train_condition(
            args, out, gan, model, checkpoint, images, labels, records, monitor, traces
        )
        for kind in ["best", "last"]:
            selected = torch.load(
                out / f"train_{n}x{n}/joint_{kind}.pt", map_location="cpu", weights_only=True
            )
            name = f"{kind}_{n}x{n}"
            variants[name], states[name], controls[name] = (
                selected["latent"].to(args.device),
                selected["gan"],
                f"joint200_{n}x{n}",
            )
        if (
            detector_digest(gan.D) != digests["discriminator"]
            or detector_digest(model) != digests["detector"]
        ):
            raise RuntimeError("Frozen network changed")
    del images, labels
    gan.zero_grad(set_to_none=True)
    gan.eval().requires_grad_(False)
    evaluation = {}
    if not args.profile_only:
        test = InriaDataset(root / "data", split="test", protocol="official", image_size=416)
        tf, tc = prepare_cache(root / "data", test, model, provenance, batch_size=8)
        if len(test) != 288 or {r["image_id"] for r in tc["records"]} & {
            r["image_id"] for r in records
        }:
            raise RuntimeError("Test leakage/size failure")
        save_json(out / "test-dataset.json", tc)
        evaluation = evaluate_all(
            out, gan, model, variants, tf, tc, args.device, monitor, states, controls
        )
    checks = {
        "source_checkpoints_unchanged": hashes == {str(p): file_sha256(p) for p in paths},
        "detector_frozen": detector_digest(model) == digests["detector"],
        "discriminator_frozen": detector_digest(gan.D) == digests["discriminator"],
        "training_checks": all(all(t["checks"].values()) for t in trained.values()),
        "shared_epoch_rng_order": True,
        "test_unused_for_stopping": True,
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
    parser.add_argument("--joint-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-epoch", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--probe-seed", type=int, default=314159)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    if not 200 < args.max_epoch <= 2000 or args.patience < 1 or args.min_delta <= 0:
        parser.error("Require 200 < max_epoch <= 2000, positive patience and min_delta")
    out = project_root() / args.output
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "status.json", {"status": "preparing"})
    monitor = ResourceSampler(out / "resources.jsonl", interval=5.0)
    start = time.perf_counter()
    try:
        with monitor:
            summary = run(args, out, monitor)
        summary["seconds"] = time.perf_counter() - start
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
