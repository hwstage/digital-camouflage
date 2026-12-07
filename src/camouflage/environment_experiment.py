"""Fixed-G TC-EGA environment comparison with equal image/update budgets.

This is a manual-GT extension experiment, not an unchanged paper reproduction.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import random
import time

import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .config import configure_runtime, file_sha256, project_root, resolve_device, seed_everything
from .engine import detector_digest, draw_panel, environment_report, memory_report, synchronize
from .environment_data import verify_manifest
from .metrics import clean_conditioned_failure, summarize_detection
from .tcega import (
    apply_pattern,
    asset_provenance,
    cache_batch,
    decode,
    load_detector,
    load_generator,
    person_prediction,
)
from .tcega_epochs import update_batch
from .tcega_training import rng_state, restore_rng
from ._vendor.tcega import utils
from ._vendor.tcega.tps_grid_gen import TPSGridGen
from ._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def state_equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.detach().cpu(), b.detach().cpu())
    if isinstance(a, dict):
        return (
            isinstance(b, dict) and a.keys() == b.keys() and all(state_equal(a[k], b[k]) for k in a)
        )
    if isinstance(a, (tuple, list)):
        return (
            isinstance(b, (tuple, list))
            and len(a) == len(b)
            and all(state_equal(x, y) for x, y in zip(a, b))
        )
    return a == b


def batches_for_epoch(records, batch_size, seed, epoch, condition):
    if batch_size < 2 or batch_size % 2 or len(records) % batch_size:
        raise ValueError("Full even batches required for equal-budget experiment")
    if condition == "mixed":
        pools = [
            [i for i, r in enumerate(records) if r["domain"] == d] for d in ("forest", "urban")
        ]
        if len(pools[0]) != len(pools[1]):
            raise ValueError("Mixed condition must contain equal domain counts")
        for domain, pool in zip(("forest", "urban"), pools):
            random.Random(f"{seed}:{epoch}:{domain}").shuffle(pool)
        half = batch_size // 2
        result = [
            pools[0][i : i + half] + pools[1][i : i + half] for i in range(0, len(pools[0]), half)
        ]
    else:
        order = list(range(len(records)))
        random.Random(f"{seed}:{epoch}:{condition}").shuffle(order)
        result = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if sorted(i for batch in result for i in batch) != list(range(len(records))):
        raise ValueError("Epoch coverage failure")
    return result


def shuffle_blocks(pattern, seed):
    """Shuffle 18x18 blocks, preserving every RGB pixel and the exact histogram."""
    if pattern.shape != (1, 3, 324, 324):
        raise ValueError("Expected 324px pattern")
    blocks = pattern.reshape(1, 3, 18, 18, 18, 18).permute(0, 2, 4, 1, 3, 5).reshape(324, 3, 18, 18)
    order = torch.randperm(324, generator=torch.Generator().manual_seed(seed)).to(pattern.device)
    return blocks[order].reshape(1, 18, 18, 3, 18, 18).permute(0, 3, 1, 4, 2, 5).reshape_as(pattern)


def metric_report(clean, predictions, targets):
    result = summarize_detection(predictions, targets, confidence_threshold=0.5, match_iou=0.5)
    result["clean_conditioned_failure"] = clean_conditioned_failure(
        clean, predictions, targets, conf=0.5, iou=0.5
    )
    result["size_conditioned_failure"] = {}
    for name, low, high in [
        ("small_lt64px", 0, 64),
        ("medium_64_128px", 64, 128),
        ("large_ge128px", 128, 1e9),
    ]:
        masks = [[low <= box[3] - box[1] < high for box in target["boxes"]] for target in targets]
        result["size_conditioned_failure"][name] = clean_conditioned_failure(
            clean, predictions, targets, eligible_masks=masks, conf=0.5, iou=0.5
        )
    return result


@torch.no_grad()
def evaluate(model, gan, z, folder, records, output, batch_size, repeats=3):
    if not records:
        raise ValueError("Empty evaluation split")
    output.mkdir(parents=True, exist_ok=True)
    state = rng_state()
    transformer, applier = PatchTransformer().to(z.device), PatchApplier().to(z.device)
    results = {}
    try:
        for domain in sorted({r["domain"] for r in records}):
            subset = [r for r in records if r["domain"] == domain]
            if not subset:
                raise ValueError(f"No {domain} evaluation images")
            targets = [{"boxes": r["manual_boxes"], "image_id": r["image_id"]} for r in subset]
            domain_reports = []
            for repeat in range(repeats):
                predictions = {name: [] for name in ("clean", "solid", "shuffled", "learned")}
                for start in range(0, len(subset), batch_size):
                    batch = subset[start : start + batch_size]
                    images, labels = cache_batch(folder, batch, z.device)
                    paired_seed = 700000 + repeat * 10000 + start
                    seed_everything(paired_seed)
                    latent = utils.random_crop(z, [9, 9], crop_type="recursive")[0]
                    pattern = gan.generate(latent)
                    patterns = {
                        "solid": pattern.mean(dim=(2, 3), keepdim=True).expand_as(pattern),
                        "shuffled": shuffle_blocks(pattern, paired_seed),
                        "learned": pattern,
                    }
                    rendered = {"clean": images}
                    for name, value in patterns.items():
                        seed_everything(paired_seed + 1)
                        rendered[name] = apply_pattern(images, labels, value, transformer, applier)
                    batch_predictions = {}
                    for name, view in rendered.items():
                        raw = decode(model, model(view), 0.01)
                        batch_predictions[name] = [person_prediction(b) for b in raw]
                        for r, p in zip(batch, batch_predictions[name]):
                            predictions[name].append(
                                {
                                    "image_id": r["image_id"],
                                    "boxes": p["boxes"].tolist(),
                                    "scores": p["scores"].tolist(),
                                }
                            )
                    if repeat == 0 and start == 0:
                        for i, record in enumerate(batch[:2]):
                            canvas = Image.new("RGB", (1280, 348), "white")
                            target = {"boxes": torch.tensor(record["manual_boxes"])}
                            for col, name in enumerate(rendered):
                                panel = draw_panel(
                                    rendered[name][i], target, batch_predictions[name][i], name, 0.5
                                )
                                canvas.paste(panel, (col * 320, 0))
                            canvas.save(output / f"{domain}_{record['image_id']}.jpg", quality=92)
                report = {
                    name: metric_report(predictions["clean"], p, targets)
                    for name, p in predictions.items()
                }
                atomic_json(output / f"{domain}_repeat{repeat}_predictions.json", predictions)
                domain_reports.append(report)
            results[domain] = domain_reports
        atomic_json(
            output / "evaluation.json",
            {
                "repeats": repeats,
                "results": results,
                "placement": "manual GT boxes fixed before applying pattern",
                "controls": "solid=pattern RGB mean; shuffled=18px block permutation, exact pixel palette",
                "stochastic_policy": "same crop phase/EOT random draws per image batch and repeat across conditions",
                "detector": "YOLOv2 objectness>0.01, class-agnostic NMS0.4, person class; manual GT AP101",
                "primary": "manual AP50 and clean-conditioned misses at confidence0.5/IoU0.5",
                "limitations": "bbox proxy clothing; no evaluation TPS; size is pixels not metres",
            },
        )
    finally:
        restore_rng(state)
    return results


def save_checkpoint(path, z, optimizer, epoch, updates, identity):
    payload = {
        "format": "environment_latent_v1",
        "identity": identity,
        "epoch": epoch,
        "successful_updates": updates,
        "latent": z.detach().cpu(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_state(),
    }
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    if not torch.equal(loaded["latent"], z.detach().cpu()):
        raise RuntimeError("Checkpoint roundtrip failed")


def train(args):
    root = project_root()
    folder = root / args.dataset
    output = root / args.output
    configure_runtime()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    verification = verify_manifest(folder, manifest)
    by_id = {r["image_id"]: r for r in manifest["records"]}
    records = [by_id[i] for i in manifest["training_sets"][args.condition]]
    if any(r["split"] != "train" for r in records):
        raise ValueError("Evaluation data in training set")
    if args.epochs < 1 or args.eval_repeats < 1:
        raise ValueError("Positive epoch/repeat counts required")
    batches_for_epoch(records, args.batch_size, args.seed, 1, args.condition)
    weights = root / "weights/tcega"
    provenance = asset_provenance(weights)
    identity = {
        "format": "environment_latent_v1",
        "manifest_sha256": file_sha256(folder / "manifest.json"),
        "condition": args.condition,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": 0.03,
        "amsgrad": True,
        "scheduler": None,
        "selection": "last fixed epoch, no early stopping or test selection",
        "eval_repeats": args.eval_repeats,
        "smoke": args.smoke,
        "training_ids": [r["image_id"] for r in records],
        "source_hashes": {
            p.relative_to(root).as_posix(): file_sha256(p)
            for p in sorted((root / "src/camouflage").rglob("*.py"))
        },
        "assets": provenance["assets"],
    }
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError("Output exists; explicit --resume required")
    output.mkdir(parents=True, exist_ok=True)
    model = load_detector(weights, device)
    gan = load_generator(weights, device).eval().requires_grad_(False)
    frozen = {"detector": detector_digest(model), "generator_and_D": detector_digest(gan)}
    seed_everything(args.seed)
    z = torch.randn(1, 128, 4, 4, device=device, requires_grad=True)
    initial_z = z.detach().clone()
    optimizer = torch.optim.Adam([z], lr=0.03, amsgrad=True)
    initial_epoch, updates = 0, 0
    if args.resume:
        checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Resume code/data/config identity mismatch")
        with torch.no_grad():
            z.copy_(checkpoint["latent"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_rng(checkpoint["rng"])
        resume_checks = {
            "latent_exact": state_equal(z, checkpoint["latent"]),
            "optimizer_exact": state_equal(optimizer.state_dict(), checkpoint["optimizer"]),
            "rng_exact": state_equal(rng_state(), checkpoint["rng"]),
        }
        atomic_json(output / "resume_verification.json", resume_checks)
        if not all(resume_checks.values()):
            raise RuntimeError("Resume state restoration failed")
        initial_epoch, updates = checkpoint["epoch"], checkpoint["successful_updates"]
        # Discard only uncommitted log rows after the saved epoch boundary.
        for name in ("batches.jsonl", "epochs.jsonl"):
            path = output / name
            if path.exists():
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                path.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows if row["epoch"] <= initial_epoch)
                )
    atomic_json(output / "config.json", identity)
    atomic_json(output / "environment.json", environment_report(device))
    transformer, applier = PatchTransformer().to(device), PatchApplier().to(device)
    points = torch.tensor(list(itertools.product(torch.arange(-1.0, 1.00001, 0.5), repeat=2)))
    tps = TPSGridGen(torch.Size([324, 324]), points).to(device)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for epoch in range(initial_epoch + 1, args.epochs + 1):
            tick = time.perf_counter()
            rows = []
            atomic_json(
                output / "status.json", {"status": "running", "phase": "train", "epoch": epoch}
            )
            for batch_number, indices in enumerate(
                batches_for_epoch(records, args.batch_size, args.seed, epoch, args.condition), 1
            ):
                subset = [records[i] for i in indices]
                images, labels = cache_batch(folder, subset, device)
                row = update_batch(
                    "latent", gan, z, model, images, labels, [optimizer], transformer, applier, tps
                )
                updates += int(row["updated"])
                row.update(
                    epoch=epoch, batch=batch_number, image_ids=[r["image_id"] for r in subset]
                )
                rows.append(row)
                with (output / "batches.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
            synchronize(device)
            report = {
                "epoch": epoch,
                "attempted_batches": len(rows),
                "images": len(records),
                "successful_updates": sum(r["updated"] for r in rows),
                "total_updates": updates,
                "mean_loss": sum(r["loss"] for r in rows) / len(rows),
                "seconds": time.perf_counter() - tick,
                **memory_report(device),
            }
            with (output / "epochs.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report) + "\n")
            save_checkpoint(output / "last.pt", z, optimizer, epoch, updates, identity)
            if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
                shutil_checkpoint = output / f"epoch_{epoch:04d}.pt"
                shutil_checkpoint.write_bytes((output / "last.pt").read_bytes())
                state = rng_state()
                with torch.no_grad():
                    sample = gan.generate(
                        utils.random_crop(z, [9, 9], pos=[0, 0], crop_type="recursive")[0]
                    )
                    TF.to_pil_image(sample[0].cpu()).save(output / f"pattern_{epoch:04d}.png")
                restore_rng(state)
                print(json.dumps(report), flush=True)
            if epoch % 100 == 0 and epoch != args.epochs:
                evaluate(
                    model,
                    gan,
                    z,
                    folder,
                    [r for r in manifest["records"] if r["split"] == "val"],
                    output / f"val_epoch_{epoch:04d}",
                    args.batch_size,
                    repeats=1,
                )
        checks = {
            "detector_unchanged": frozen["detector"] == detector_digest(model),
            "generator_and_D_unchanged": frozen["generator_and_D"] == detector_digest(gan),
            "latent_changed": not torch.equal(initial_z, z.detach()),
            "successful_updates_positive": updates > 0,
        }
        if not all(checks.values()):
            raise RuntimeError(f"Invariant or gradient failure: {checks}")
        atomic_json(
            output / "status.json", {"status": "running", "phase": "evaluate", "epoch": args.epochs}
        )
        split = "val" if args.smoke else "test"
        results = evaluate(
            model,
            gan,
            z,
            folder,
            [r for r in manifest["records"] if r["split"] == split],
            output / split,
            args.batch_size,
            args.eval_repeats,
        )
        external_results = None
        if not args.smoke:
            external_results = evaluate(
                model,
                gan,
                z,
                folder,
                [r for r in manifest["records"] if r["split"] == "external"],
                output / "external",
                args.batch_size,
                args.eval_repeats,
            )
        if frozen["detector"] != detector_digest(model) or frozen[
            "generator_and_D"
        ] != detector_digest(gan):
            raise RuntimeError("Evaluation changed frozen models")
        summary = {
            "status": "completed",
            "identity": identity,
            "checks": checks,
            "dataset_verification": verification,
            "epochs_completed": args.epochs,
            "attempted_batches": args.epochs * len(records) // args.batch_size,
            "successful_updates": updates,
            "evaluation_split": split,
            "seconds_this_invocation": time.perf_counter() - started,
            **memory_report(device),
            "evaluation": results,
            "external_evaluation": external_results,
            "checkpoint_sha256": file_sha256(output / "last.pt"),
        }
        atomic_json(output / "summary.json", summary)
        atomic_json(
            output / "status.json",
            {"status": "completed", "epoch": args.epochs, "evaluation_split": split},
        )
        print(
            json.dumps({"status": "completed", "output": str(output), "checks": checks}), flush=True
        )
    except BaseException as exc:
        atomic_json(output / "status.json", {"status": "failed", "error": repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/environments/v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=["forest", "urban", "mixed"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Evaluate validation only, never Test")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
