"""Matched-budget latent adaptation to fixed-canvas texture repetition."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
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
from .metrics import clean_conditioned_failure
from .resources import ResourceSampler
from .tcega import (
    asset_provenance,
    cache_batch,
    evaluate_pretrained,
    load_detector,
    load_generator,
    person_prediction,
    prepare_cache,
)
from .tcega_color import ColorGenerator, rng_digest
from .tcega_epochs import append_json, epoch_batches, update_batch
from .tcega_final import mean_sd, validate_final_pair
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


def save_latent(path, z, optimizer, epoch, updates, config):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "tcega_repeat_recovery_v1",
            "latent": z.detach().cpu(),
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
    optimizer = torch.optim.Adam([z], lr=args.lr, amsgrad=True)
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
        "schedule": "lr*0.1 after 50% and 80% of planned epochs",
        "selection": "final epoch, no Test or validation selection",
    }
    save_json(folder / "config.json", condition_config)
    for epoch in range(1, args.epochs + 1):
        seed_everything(args.seed * 100000 + epoch)
        fraction = (epoch - 1) / args.epochs
        lr = args.lr * (0.01 if fraction >= 0.8 else 0.1 if fraction >= 0.5 else 1.0)
        optimizer.param_groups[0]["lr"] = lr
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
            row = update_batch(
                "latent",
                wrapped,
                z,
                model,
                images[idx],
                labels[idx],
                [optimizer],
                transformer,
                applier,
                tps,
                upstream=True,
            )
            row.pop("_training_preview", None)
            if any(p.grad is not None for p in gan.parameters()):
                raise RuntimeError("Frozen generator received parameter gradients")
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
        if epoch in shared_trace and shared_trace[epoch] != trace:
            raise RuntimeError("Training randomness/order differs across repeat conditions")
        shared_trace[epoch] = trace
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
            "learning_rate": lr,
            "training_seconds": time.perf_counter() - tick,
            "rng_order_trace": trace,
            **memory_report(args.device),
        }
        save_latent(folder / "latent_last.pt", z, optimizer, epoch, updates, condition_config)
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
                save_latent(
                    folder / f"latent_{epoch:04d}.pt",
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
    roundtrip = torch.load(folder / "latent_last.pt", map_location="cpu", weights_only=True)
    if not torch.equal(roundtrip["latent"], z.detach().cpu()):
        raise RuntimeError("Latent checkpoint roundtrip failed")
    result = {
        "status": "completed",
        "epochs": args.epochs,
        "updates": updates,
        "seconds": time.perf_counter() - started,
        "latent_changed": changed,
        "initial_z_sha256": initial_hash,
        "final_latent_sha256": file_sha256(folder / "latent_last.pt"),
        "first_detection_loss": history[0]["mean_detection_loss"],
        "last_detection_loss": history[-1]["mean_detection_loss"],
        "history": history,
    }
    save_json(folder / "summary.json", result)
    return z.detach().clone(), result


def evaluate_all(
    out,
    gan,
    model,
    variants,
    test_folder,
    test_cache,
    device,
    monitor,
    generator_states=None,
    controls=None,
):
    targets = [
        {"image_id": r["image_id"], "boxes": r["manual_boxes"]} for r in test_cache["records"]
    ]
    rows, common = [], {}
    for trained_on, z in variants.items():
        if generator_states is not None:
            gan.load_state_dict(generator_states[trained_on])
        for n in (1, 2, 4):
            name = f"{trained_on}_eval{n}x{n}"
            with torch.no_grad():
                crop = utils.random_crop(z, [9, 9], pos=[0, 0], crop_type="recursive")[0]
                TF.to_pil_image(repeat_fixed_canvas(gan.generate(crop), n)[0].cpu()).save(
                    out / f"{name}.png"
                )
            for seed in (42, 43, 44):
                dest = out / f"{name}_seed{seed}"
                dest.mkdir()
                monitor.phase = f"test_{name}_{seed}"
                save_json(
                    out / "status.json",
                    {"status": "evaluating", "trained_on": trained_on, "repeats": n, "seed": seed},
                )
                wrapper = ColorGenerator(gan, n, repeat_fixed_canvas)
                with (dest / "evaluation.log").open("w") as log, redirect_stdout(log):
                    report = evaluate_pretrained(
                        SimpleNamespace(
                            device=device,
                            seed=seed,
                            batch_size=8,
                            split="test",
                            protocol="official",
                        ),
                        dest,
                        model,
                        wrapper,
                        z,
                        test_folder,
                        test_cache,
                    )
                serial = json.loads((dest / "predictions.json").read_text())
                trace = {
                    "rng": wrapper.trace,
                    "crops": json.loads((dest / "conditions.json").read_text()),
                }
                save_json(dest / "paired_trace.json", trace)
                if seed in common and (
                    trace != common[seed]["trace"] or serial["clean"] != common[seed]["clean"]
                ):
                    raise RuntimeError(
                        "Test transforms or clean predictions changed across conditions"
                    )
                common[seed] = {"trace": trace, "clean": serial["clean"]}
                preds = {
                    key: [
                        person_prediction(
                            torch.tensor(r["raw_xywh_objectness_classconf_class"]).reshape(-1, 7)
                        )
                        for r in serial[key]
                    ]
                    for key in ("clean", "tcega")
                }
                failure = clean_conditioned_failure(
                    preds["clean"], preds["tcega"], targets, conf=0.5, iou=0.5
                )
                row = {
                    "trained_on": trained_on,
                    "eval_repeats": n,
                    "seed": seed,
                    "AP50": report["manual_gt"]["tcega"]["AP50"],
                    "paper_AP": report["paper_pseudo_gt"]["tcega"]["AP"],
                    "failure_rate": failure["rate"],
                    "failure": failure,
                }
                rows.append(row)
                save_json(dest / "comparison_metrics.json", row)
                print(
                    json.dumps(
                        {
                            "phase": "evaluation",
                            "completed": len(rows),
                            "total": len(variants) * 9,
                            **row,
                        }
                    ),
                    flush=True,
                )
    agg = {}
    for trained_on in variants:
        agg[trained_on] = {}
        for n in (1, 2, 4):
            subset = [r for r in rows if r["trained_on"] == trained_on and r["eval_repeats"] == n]
            base = {
                r["seed"]: r
                for r in rows
                if r["trained_on"] == "initial" and r["eval_repeats"] == n
            }
            control = controls[trained_on] if controls else "train1x1"
            same_budget = {
                r["seed"]: r for r in rows if r["trained_on"] == control and r["eval_repeats"] == n
            }
            a = {k: mean_sd([r[k] for r in subset]) for k in ["AP50", "paper_AP", "failure_rate"]}
            for k in ["AP50", "failure_rate"]:
                a[f"delta_initial_{k}"] = mean_sd([r[k] - base[r["seed"]][k] for r in subset])
                a[f"delta_control_{k}"] = mean_sd(
                    [r[k] - same_budget[r["seed"]][k] for r in subset]
                )
            a["miss_numerators"] = [r["failure"]["numerator"] for r in subset]
            a["clean_denominators"] = [r["failure"]["denominator"] for r in subset]
            agg[trained_on][str(n)] = a
    return {"rows": rows, "aggregates": agg, "paired_test": True}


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
    digests = {"generator": detector_digest(gan), "detector": detector_digest(model)}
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
        "trainable": "z only; G and YOLOv2 frozen; optimizer reset",
        "batch_size": 8,
        "training_cache_sha256": file_sha256(train_folder / "manifest.json"),
        "lr": args.lr,
        "lr_schedule": "x0.1 after 50%, x0.01 after 80% of planned epochs",
        "train_pipeline": "G(z crop) -> fixed canvas repeat/area average -> upstream TPS -> upstream PatchTransformer -> detection loss",
        "loss": "original latent stage: detection + constant 0.1; no MI",
        "comparison": "same batches and epoch EOT seeds for 1x1/2x2/4x4",
        "selection": "fixed final epoch; no early stopping or Test selection",
        "profile_only": args.profile_only,
        "note": "single training seed pilot; final checkpoints evaluated under all 1x1/2x2/4x4 conditions",
        "code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in [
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
    variants, trained, trace = {"initial": initial_z}, {}, {}
    for n in (1, 2, 4):
        args.repeats = n
        z, result = train_condition(
            args, out, gan, model, initial_z, images, labels, records, monitor, trace
        )
        variants[f"train{n}x{n}"] = z
        trained[str(n)] = result
        if any(
            detector_digest(obj) != digests[name]
            for obj, name in [(gan, "generator"), (model, "detector")]
        ):
            raise RuntimeError("Frozen network changed in training")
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
            out, gan, model, variants, test_folder, test_cache, args.device, monitor
        )
    checks = {
        "generator_frozen": detector_digest(gan) == digests["generator"],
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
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
