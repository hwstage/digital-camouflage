"""Paired Test evaluation of official and completed retrained TC-EGA assets."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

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
from .engine import detector_digest, environment_report
from .inria import InriaDataset
from .metrics import clean_conditioned_failure
from .tcega import (
    asset_provenance,
    evaluate_pretrained,
    load_detector,
    load_generator,
    person_prediction,
    prepare_cache,
)
from .tcega_training import restore_rng, rng_state
from ._vendor.tcega import utils


def validate_final_pair(generator, latent):
    for checkpoint, stage in ((generator, "generator"), (latent, "latent")):
        if (
            checkpoint.get("format") != "tcega_epoch_v2"
            or checkpoint["stage"] != stage
            or checkpoint["completed_epoch"] != 2000
            or checkpoint["identity"]["protocol"] != "upstream"
        ):
            raise ValueError("Expected completed upstream 2000-epoch checkpoints")
    if generator["identity"] != latent["identity"]:
        raise ValueError("Checkpoint experiment identity mismatch")
    if generator["gan"].keys() != latent["gan"].keys() or any(
        not torch.equal(v, latent["gan"][k]) for k, v in generator["gan"].items()
    ):
        raise ValueError("Latent stage did not preserve final generator")
    z = latent["latent"]
    if z.shape != (1, 128, 4, 4) or not torch.isfinite(z).all():
        raise ValueError("Invalid final latent")
    return True


def mean_sd(values):
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = project_root()
    run, out = root / args.training_run, root / args.output
    if out.exists():
        raise FileExistsError("Use a fresh evaluation output directory")
    out.mkdir(parents=True)
    configure_runtime()
    seed_everything(42)
    device = resolve_device(args.device)
    save_json(out / "status.json", {"status": "preparing"})
    start = time.perf_counter()
    paths = [run / "generator_last.pt", run / "latent_last.pt"]
    before = {p.name: file_sha256(p) for p in paths}
    generator = torch.load(paths[0], map_location="cpu", weights_only=True)
    latent = torch.load(paths[1], map_location="cpu", weights_only=True)
    validate_final_pair(generator, latent)
    training_summary = json.loads((run / "summary.json").read_text())
    if training_summary["status"] != "completed" or not training_summary["all_checks_passed"]:
        raise ValueError("Training completion not verified")
    weights = root / "weights/tcega"
    provenance = asset_provenance(weights)
    model = load_detector(weights, device)
    official = load_generator(weights, device).eval().requires_grad_(False)
    trained = load_generator(weights, device, pretrained=False).eval().requires_grad_(False)
    trained.load_state_dict(latent["gan"])
    digests = {
        "detector": detector_digest(model),
        "official": detector_digest(official),
        "trained": detector_digest(trained),
    }
    # train_stage creates this z as its first random draw after generator training.
    # Checkpoint saving/preview between the stages preserves RNG in the epoch runner.
    previous_rng = rng_state()
    restore_rng(generator["rng"])
    initial_z = torch.randn(1, 128, 4, 4, device=device)
    restore_rng(previous_rng)
    final_z = latent["latent"].to(device)
    official_z = torch.from_numpy(np.load(weights / "TCEGA_z.npy", allow_pickle=False)).to(device)
    variants = {
        "official_final": (official, official_z),
        "official_initial_z": (official, initial_z),
        "retrained_initial_z": (trained, initial_z),
        "retrained_final": (trained, final_z),
    }
    dataset = InriaDataset(root / "data", split="test", protocol="official", image_size=416)
    if len(dataset) != 288:
        raise ValueError("Full INRIA Test 288 positive images required")
    folder, cache = prepare_cache(root / "data", dataset, model, provenance, batch_size=8)
    save_json(out / "dataset.json", cache)
    save_json(out / "environment.json", environment_report(device))
    config = {
        "training_run": str(run),
        "checkpoint_sha256": before,
        "provenance": provenance,
        "code_sha256": {
            p.name: file_sha256(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("tcega.py"),
                Path(__file__).with_name("metrics.py"),
            ]
        },
        "cache_manifest_sha256": file_sha256(folder / "manifest.json"),
        "seeds": [42, 43, 44],
        "batch_size": 8,
        "selection": "final epoch, no Test selection",
        "initial_z_policy": "reconstructed first torch.randn draw from generator_last RNG on original CUDA device",
        "initial_z_note": "pre-optimization G diagnostic with 4x4 toroidal z, not original EGA random 9x9 protocol",
        "comparison": "paired crop phases and PatchTransformer random draws, no evaluation TPS",
        "metric_note": "paper AP is regenerated clean pseudo-GT PR100; manual AP50 uses 101-point envelope",
        "test_note": "Test was used for earlier baseline evaluations; not a newly unseen dataset",
    }
    save_json(out / "config.json", config)
    np.save(out / "reconstructed_initial_z.npy", initial_z.cpu().numpy(), allow_pickle=False)
    targets = [{"image_id": r["image_id"], "boxes": r["manual_boxes"]} for r in cache["records"]]
    rows, paired_conditions, clean_predictions = [], {}, {}
    try:
        for name, (gan, z) in variants.items():
            with torch.no_grad():
                crop = utils.random_crop(z, [9, 9], pos=[0, 0], crop_type="recursive")[0]
                TF.to_pil_image(gan.generate(crop)[0].cpu()).save(out / f"{name}_fixed_phase.png")
            for seed in (42, 43, 44):
                destination = out / f"{name}_seed{seed}"
                destination.mkdir()
                save_json(out / "status.json", {"status": "running", "variant": name, "seed": seed})
                report = evaluate_pretrained(
                    SimpleNamespace(
                        device=device, seed=seed, batch_size=8, split="test", protocol="official"
                    ),
                    destination,
                    model,
                    gan,
                    z,
                    folder,
                    cache,
                )
                conditions = json.loads((destination / "conditions.json").read_text())
                serial = json.loads((destination / "predictions.json").read_text())
                if seed in paired_conditions and conditions != paired_conditions[seed]:
                    raise RuntimeError("Paired crop phase mismatch")
                paired_conditions[seed] = conditions
                if seed in clean_predictions and serial["clean"] != clean_predictions[seed]:
                    raise RuntimeError("Clean predictions changed between variants")
                clean_predictions[seed] = serial["clean"]
                predictions = {
                    kind: [
                        person_prediction(
                            torch.tensor(r["raw_xywh_objectness_classconf_class"]).reshape(-1, 7)
                        )
                        for r in serial[kind]
                    ]
                    for kind in ("clean", "tcega")
                }
                failure = clean_conditioned_failure(
                    predictions["clean"], predictions["tcega"], targets, conf=0.5, iou=0.5
                )
                row = {
                    "variant": name,
                    "seed": seed,
                    "paper_ap": report["paper_pseudo_gt"]["tcega"]["AP"],
                    "manual_AP50": report["manual_gt"]["tcega"]["AP50"],
                    "manual_AP50_95": report["manual_gt"]["tcega"]["AP50_95"],
                    "recall": report["manual_gt"]["tcega"]["recall"],
                    "failure": failure,
                    "clean": {
                        "paper_ap": report["paper_pseudo_gt"]["clean"]["AP"],
                        **report["manual_gt"]["clean"],
                    },
                }
                rows.append(row)
                save_json(destination / "comparison_metrics.json", row)
        unchanged = {
            "detector": digests["detector"] == detector_digest(model),
            "official_generator": digests["official"] == detector_digest(official),
            "trained_generator": digests["trained"] == detector_digest(trained),
            "source_checkpoints": before == {p.name: file_sha256(p) for p in paths},
        }
        if not all(unchanged.values()):
            raise RuntimeError(f"Evaluation mutated inputs: {unchanged}")
        aggregates = {}
        for name in variants:
            selected = [r for r in rows if r["variant"] == name]
            aggregates[name] = {
                key: mean_sd([r[key] for r in selected])
                for key in ("paper_ap", "manual_AP50", "manual_AP50_95", "recall")
            }
            aggregates[name]["failure_rate"] = mean_sd([r["failure"]["rate"] for r in selected])
            aggregates[name]["miss_numerators"] = [r["failure"]["numerator"] for r in selected]
            aggregates[name]["clean_denominators"] = [r["failure"]["denominator"] for r in selected]
        result = {
            "status": "completed",
            "captured_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
            "seconds": time.perf_counter() - start,
            "checks": unchanged,
            "paired_conditions_equal": True,
            "clean_predictions_equal": True,
            "image_count": len(dataset),
            "manual_person_count": sum(len(t["boxes"]) for t in targets),
            "pseudo_person_count": sum(len(r["labels"]) for r in cache["records"]),
            "clean": rows[0]["clean"],
            "rows": rows,
            "aggregates": aggregates,
        }
        save_json(out / "summary.json", result)
        save_json(out / "status.json", {"status": "completed"})
        print(
            json.dumps({"output": str(out), "aggregates": aggregates, "checks": unchanged}),
            flush=True,
        )
    except BaseException as exc:
        save_json(out / "status.json", {"status": "failed", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
