"""Paired post-training color sensitivity on full INRIA Test."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image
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
from .tcega_final import mean_sd, validate_final_pair
from .tcega_training import rng_state
from ._vendor.tcega import utils


CONDITIONS = {
    "original": {"operation": "identity", "factor": 1.0},
    "hue_minus36": {"operation": "hue", "factor": -0.1},
    "hue_plus36": {"operation": "hue", "factor": 0.1},
    "saturation_0p5": {"operation": "saturation", "factor": 0.5},
    "saturation_1p5": {"operation": "saturation", "factor": 1.5},
    "brightness_0p7": {"operation": "brightness", "factor": 0.7},
    "brightness_1p3": {"operation": "brightness", "factor": 1.3},
    "grayscale": {"operation": "grayscale", "factor": 0.0},
}


def adjust_pattern(pattern, condition):
    spec = CONDITIONS[condition]
    op, factor = spec["operation"], spec["factor"]
    if op == "identity":
        return pattern
    if op == "grayscale":
        return TF.rgb_to_grayscale(pattern, num_output_channels=3)
    return {
        "hue": TF.adjust_hue,
        "saturation": TF.adjust_saturation,
        "brightness": TF.adjust_brightness,
    }[op](pattern, factor)


def rng_digest():
    state = rng_state()
    digest = hashlib.sha256()
    for tensor in [state.pop("torch"), *state.pop("cuda")]:
        digest.update(tensor.numpy().tobytes())
    digest.update(json.dumps(state, sort_keys=True).encode())
    return digest.hexdigest()


class ColorGenerator:
    """Transform generated texture before the unchanged PatchTransformer."""

    def __init__(self, gan, condition, transform=adjust_pattern):
        self.gan, self.condition, self.trace = gan, condition, []
        self.transform = transform

    def generate(self, z):
        before = rng_digest()
        source = self.gan.generate(z)
        pattern = self.transform(source, self.condition)
        if pattern.shape != source.shape:
            raise ValueError("Pattern transform changed canvas dimensions")
        after = rng_digest()
        if before != after:
            raise RuntimeError("Pattern transform unexpectedly consumed random draws")
        if not torch.isfinite(pattern).all() or pattern.min() < 0 or pattern.max() > 1:
            raise ValueError("Texture must be finite RGB in [0, 1]")
        self.trace.append(after)
        return pattern


def run(
    args,
    root,
    out,
    *,
    conditions=None,
    transform=adjust_pattern,
    experiment_spec=None,
    model_names=("official", "retrained"),
    transformer_factory=None,
):
    conditions = CONDITIONS if conditions is None else conditions
    if "original" not in conditions:
        raise ValueError("An identity control is required")
    if (
        not model_names
        or len(set(model_names)) != len(model_names)
        or not set(model_names) <= {"official", "retrained"}
    ):
        raise ValueError("Select unique official/retrained model names")
    start = time.perf_counter()
    configure_runtime()
    seed_everything(42)
    device = resolve_device(args.device)
    training = root / args.training_run
    previous = root / args.baseline_run
    checkpoints = [training / "generator_last.pt", training / "latent_last.pt"]
    hashes = {p.name: file_sha256(p) for p in checkpoints}
    gen_state, latent_state = [
        torch.load(p, map_location="cpu", weights_only=True) for p in checkpoints
    ]
    validate_final_pair(gen_state, latent_state)
    weights = root / "weights/tcega"
    provenance = asset_provenance(weights)
    model = load_detector(weights, device)
    generators, zs = {}, {}
    for name in model_names:
        gan = (
            load_generator(weights, device, pretrained=name == "official")
            .eval()
            .requires_grad_(False)
        )
        if name == "retrained":
            gan.load_state_dict(latent_state["gan"])
        generators[name] = gan
        zs[name] = (
            torch.from_numpy(np.load(weights / "TCEGA_z.npy", allow_pickle=False)).to(device)
            if name == "official"
            else latent_state["latent"].to(device)
        )
    digests = {name: detector_digest(gan) for name, gan in generators.items()}
    digests["detector"] = detector_digest(model)
    dataset = InriaDataset(root / "data", split="test", protocol="official", image_size=416)
    if len(dataset) != 288:
        raise ValueError("Full INRIA Test required")
    folder, cache = prepare_cache(root / "data", dataset, model, provenance, batch_size=8)
    save_json(out / "dataset.json", cache)
    save_json(out / "environment.json", environment_report(device))
    previous_summary = json.loads((previous / "summary.json").read_text())
    previous_config = json.loads((previous / "config.json").read_text())
    if previous_summary["status"] != "completed" or previous_config["checkpoint_sha256"] != hashes:
        raise ValueError("Previous comparison does not match completed training")
    if previous_config["cache_manifest_sha256"] != file_sha256(folder / "manifest.json"):
        raise ValueError("Evaluation dataset changed since baseline")
    config = {
        "conditions": conditions,
        "models": list(model_names),
        "training_run": str(training),
        "baseline_run": str(previous),
        "checkpoint_sha256": hashes,
        "provenance": provenance,
        "seeds": [42, 43, 44],
        "batch_size": 8,
        "transform_order": "generator -> deterministic color -> unchanged stochastic PatchTransformer -> detector",
        "clipping": "torchvision brightness/saturation clamp RGB to [0,1]; hue rotates HSV hue; grayscale weighted luma",
        "selection": "Test sensitivity exploration only, no retraining or final-color selection",
        "reference_tolerance": "Prior run AP difference <=0.001 absolute, recall <=1/589; exact clean predictions and crop phases; PNG RGB max difference <=1/255, mean <=0.01/255. Current-run RNG trace must match exactly.",
        "code_sha256": {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ["tcega_color.py", "tcega.py", "metrics.py", "tcega_final.py"]
        },
        "cache_manifest_sha256": file_sha256(folder / "manifest.json"),
    }
    if experiment_spec:
        config.update(experiment_spec)
    save_json(out / "config.json", config)
    targets = [{"image_id": r["image_id"], "boxes": r["manual_boxes"]} for r in cache["records"]]
    rows, common = [], {}
    for name, gan in generators.items():
        for condition in conditions:
            with torch.no_grad():
                crop = utils.random_crop(zs[name], [9, 9], pos=[0, 0], crop_type="recursive")[0]
                texture = transform(gan.generate(crop), condition)
                TF.to_pil_image(texture[0].cpu()).save(out / f"{name}_{condition}.png")
            for seed in (42, 43, 44):
                dest = out / f"{name}_{condition}_seed{seed}"
                dest.mkdir()
                save_json(
                    out / "status.json",
                    {"status": "running", "model": name, "condition": condition, "seed": seed},
                )
                wrapper = ColorGenerator(gan, condition, transform)
                evaluation_options = (
                    {}
                    if transformer_factory is None
                    else {"transformer_factory": lambda: transformer_factory(condition)}
                )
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
                        zs[name],
                        folder,
                        cache,
                        **evaluation_options,
                    )
                serial = json.loads((dest / "predictions.json").read_text())
                trace = {
                    "rng_before_patch_transform": wrapper.trace,
                    "crop_phases": json.loads((dest / "conditions.json").read_text()),
                }
                save_json(dest / "paired_trace.json", trace)
                if seed in common:
                    if common[seed]["trace"] != trace or common[seed]["clean"] != serial["clean"]:
                        raise RuntimeError("Unpaired transformations or clean predictions")
                else:
                    common[seed] = {"trace": trace, "clean": serial["clean"]}
                baseline_equal = None
                reference = None
                if condition == "original":
                    old = previous / f"{name}_final_seed{seed}"
                    old_predictions = json.loads((old / "predictions.json").read_text())
                    baseline_equal = old_predictions == serial
                    old_report = json.loads((old / "evaluation.json").read_text())
                    pixel_diff = np.abs(
                        np.asarray(Image.open(old / "pattern.png")).astype(np.int16)
                        - np.asarray(Image.open(dest / "pattern.png")).astype(np.int16)
                    )
                    reference = {
                        "raw_predictions_exact": baseline_equal,
                        "clean_exact": old_predictions["clean"] == serial["clean"],
                        "crop_exact": json.loads((old / "conditions.json").read_text())
                        == trace["crop_phases"],
                        "pattern_bytes_exact": file_sha256(old / "pattern.png")
                        == file_sha256(dest / "pattern.png"),
                        "pattern_max_uint8_difference": int(pixel_diff.max()),
                        "pattern_mean_uint8_difference": float(pixel_diff.mean()),
                        "delta_AP50": report["manual_gt"]["tcega"]["AP50"]
                        - old_report["manual_gt"]["tcega"]["AP50"],
                        "delta_paper_AP": report["paper_pseudo_gt"]["tcega"]["AP"]
                        - old_report["paper_pseudo_gt"]["tcega"]["AP"],
                        "delta_recall": report["manual_gt"]["tcega"]["recall"]
                        - old_report["manual_gt"]["tcega"]["recall"],
                    }
                    reference["passed"] = (
                        all(reference[k] for k in ("clean_exact", "crop_exact"))
                        and pixel_diff.max() <= 1
                        and pixel_diff.mean() <= 0.01
                        and abs(reference["delta_AP50"]) <= 0.001
                        and abs(reference["delta_paper_AP"]) <= 0.001
                        and abs(reference["delta_recall"]) <= 1 / 589 + 1e-12
                    )
                    if not reference["passed"]:
                        raise RuntimeError(
                            f"Identity control differs materially from previous final evaluation: {reference}"
                        )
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
                    "model": name,
                    "condition": condition,
                    "seed": seed,
                    "AP50": report["manual_gt"]["tcega"]["AP50"],
                    "paper_AP": report["paper_pseudo_gt"]["tcega"]["AP"],
                    "AP50_95": report["manual_gt"]["tcega"]["AP50_95"],
                    "recall": report["manual_gt"]["tcega"]["recall"],
                    "failure_rate": failure["rate"],
                    "failure": failure,
                    "baseline_equal": baseline_equal,
                    "prior_run_comparison": reference,
                }
                rows.append(row)
                save_json(dest / "comparison_metrics.json", row)
                print(
                    json.dumps(
                        {
                            "completed": len(rows),
                            "total": len(generators) * len(conditions) * 3,
                            **row,
                        }
                    ),
                    flush=True,
                )
    aggregates = {}
    for name in generators:
        aggregates[name] = {}
        base = {r["seed"]: r for r in rows if r["model"] == name and r["condition"] == "original"}
        for condition in conditions:
            selected = [r for r in rows if r["model"] == name and r["condition"] == condition]
            result = {
                key: mean_sd([r[key] for r in selected])
                for key in ["AP50", "paper_AP", "AP50_95", "recall", "failure_rate"]
            }
            for key in ("AP50", "failure_rate"):
                result[f"delta_{key}"] = mean_sd([r[key] - base[r["seed"]][key] for r in selected])
            result["miss_numerators"] = [r["failure"]["numerator"] for r in selected]
            result["clean_denominators"] = [r["failure"]["denominator"] for r in selected]
            aggregates[name][condition] = result
    checks = {name: detector_digest(gan) == digests[name] for name, gan in generators.items()}
    checks.update(
        detector=detector_digest(model) == digests["detector"],
        checkpoint_hashes=hashes == {p.name: file_sha256(p) for p in checkpoints},
        paired_rng_and_crop=True,
        clean_predictions_identical=True,
        original_matches_reference_tolerance=all(
            r["prior_run_comparison"]["passed"] for r in rows if r["condition"] == "original"
        ),
    )
    if not all(checks.values()):
        raise RuntimeError(f"Evaluation changed source models: {checks}")
    summary = {
        "status": "completed",
        "captured_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "seconds": time.perf_counter() - start,
        "image_count": len(dataset),
        "manual_gt_count": sum(len(t["boxes"]) for t in targets),
        "clean": previous_summary["clean"],
        "checks": checks,
        "rows": rows,
        "aggregates": aggregates,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
    save_json(out / "summary.json", summary)
    save_json(out / "status.json", {"status": "completed"})
    print(
        json.dumps({"status": "completed", "seconds": summary["seconds"], "checks": checks}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = project_root()
    out = root / args.output
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "status.json", {"status": "preparing"})
    try:
        run(args, root, out)
    except BaseException as exc:
        save_json(out / "status.json", {"status": "failed", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
