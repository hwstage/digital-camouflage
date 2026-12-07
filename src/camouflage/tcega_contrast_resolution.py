"""Paired contrast/resolution sensitivity of the original retrained TC-EGA G+z."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import file_sha256, project_root, save_json
from .tcega_color import run

CONDITIONS = {"original": {"operation": "identity", "contrast": 1.0, "resolution": 324}}
CONDITIONS.update(
    {
        f"contrast_{str(factor).replace('.', 'p')}": {"operation": "contrast", "factor": factor}
        for factor in [0.0, 0.5, 0.75, 1.25, 1.5, 2.0]
    }
)
CONDITIONS.update(
    {f"resolution_{size}": {"operation": "resolution", "size": size} for size in [162, 81, 40, 20]}
)


def contrast(pattern, factor):
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("Contrast must be a finite nonnegative number")
    if factor == 1:
        return pattern
    mean = pattern.mean(dim=(-2, -1), keepdim=True)
    return (mean + factor * (pattern - mean)).clamp(0, 1)


def resolution(pattern, size):
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or not 1 <= size <= min(pattern.shape[-2:])
    ):
        raise ValueError("Resolution must be an integer between 1 and the source dimensions")
    if pattern.shape[-2:] == (size, size):
        return pattern
    low = F.interpolate(pattern, size=(size, size), mode="area")
    return F.interpolate(low, size=pattern.shape[-2:], mode="bilinear", align_corners=False)


def transform_pattern(pattern, condition):
    if pattern.ndim != 4 or pattern.shape[1] != 3 or not torch.isfinite(pattern).all():
        raise ValueError("Expected finite NCHW RGB pattern")
    spec = CONDITIONS[condition]
    if spec["operation"] == "identity":
        return pattern
    if spec["operation"] == "contrast":
        return contrast(pattern, spec["factor"])
    return resolution(pattern, spec["size"])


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
    spec = {
        "experiment": "contrast_and_internal_resolution_fixed_canvas",
        "model_selection": "original upstream-trained G2000+z2000; no repeat fine-tuning; no retraining",
        "transform_order": "generator -> deterministic contrast OR internal down/up sampling -> unchanged PatchTransformer -> detector",
        "contrast_definition": "per-image per-RGB-channel spatial mean mu; clamp(mu + factor*(RGB-mu),0,1); factor0 is mean-color control",
        "clipping": "contrast factors >1 can clip and change mean color; no extra clipping for area/bilinear resolution",
        "resolution_definition": "area downsample from 324x324 to size x size, then bilinear upsample to 324x324 with align_corners=False",
        "canvas": "324x324 in every condition; same patch placement and area; full photo/detector input remains 416x416",
        "condition_design": "7 contrast levels including original; 5 resolutions including the same original; 11 unique conditions x3 evaluation seeds",
        "selection": "predeclared Test sensitivity analysis; no Test-based tuning or checkpoint selection",
        "transform_code_sha256": file_sha256(Path(__file__)),
    }
    try:
        run(
            args,
            root,
            out,
            conditions=CONDITIONS,
            transform=transform_pattern,
            experiment_spec=spec,
            model_names=("retrained",),
        )
    except BaseException as error:
        save_json(out / "status.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
