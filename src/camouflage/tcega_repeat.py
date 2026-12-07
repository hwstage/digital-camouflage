"""Increase texture repetition while holding the patch canvas/placement fixed."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch.nn.functional as F

from .config import file_sha256, project_root, save_json
from .tcega_color import run


CONDITIONS = {
    "original" if n == 1 else f"repeat_{n}x{n}": {"repeats_per_axis": n} for n in (1, 2, 4, 8, 16)
}


def repeat_fixed_canvas(pattern, repeats):
    """Tile the full RGB image n*n times, then area-downsample to its old size.

    Exact integer-factor box averaging avoids rounding each tile to H//n,
    so dimensions also remain exact when H or W are not divisible by n.
    """
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if pattern.ndim != 4 or pattern.shape[1] != 3:
        raise ValueError("Expected NCHW RGB texture")
    if repeats == 1:
        return pattern
    tiled = pattern.repeat(1, 1, repeats, repeats)
    return F.avg_pool2d(tiled, kernel_size=repeats, stride=repeats)


def transform_pattern(pattern, condition):
    return repeat_fixed_canvas(pattern, CONDITIONS[condition]["repeats_per_axis"])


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
        "experiment": "repeat_count_at_fixed_canvas",
        "transform_order": "generator -> repeat full texture n*n -> area downsample to original H*W -> unchanged PatchTransformer -> detector",
        "unit": "entire generated 324x324 RGB texture, already containing TC-EGA internal repetitions",
        "canvas": "324x324 in every condition; unchanged placement scale and area",
        "resampling": "integer-factor box average (avg_pool2d); 324/n px per complete source tile, including fractional widths",
        "clipping": "no additional color adjustment or clipping; area averaging changes fine-scale contrast and colors",
        "selection": "Test sensitivity exploration only; no retraining or Test-based repeat selection",
        "repeat_code_sha256": file_sha256(Path(__file__)),
    }
    try:
        run(
            args,
            root,
            out,
            conditions=CONDITIONS,
            transform=transform_pattern,
            experiment_spec=spec,
        )
    except BaseException as exc:
        save_json(out / "status.json", {"status": "failed", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
