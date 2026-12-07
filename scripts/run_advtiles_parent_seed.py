"""Route immutable training runners to explicitly recorded same-seed parents."""

from pathlib import Path
import argparse
import importlib
import json
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["composition", "joint", "control"], required=True)
    parser.add_argument("--parents", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args, remaining = parser.parse_known_args()
    mapping = json.loads(Path(args.parents).read_text())
    if set(mapping) != {"baseline", "near", "middle", "far"} or len(set(mapping.values())) != 4:
        raise ValueError("Four distinct parents required")
    root = Path(__file__).resolve().parents[1]
    for folder in mapping.values():
        config = json.loads((root / folder / "config.json").read_text())
        if config["seed"] != args.seed:
            raise ValueError("Parent and continuation seeds differ")
    name = {
        "composition": "advtiles_crossbreed_train",
        "joint": "advtiles_crossbreed_joint_train",
        "control": "advtiles_seed_control_train",
    }[args.stage]
    # Seed 44 exposed CPU-vs-CUDA FP32 boundary drift before the first update.
    # Versioned runners retain the optimizer/loss while requiring exact CPU
    # initialization plus a separately bounded device check. Earlier runs stay intact.
    if args.seed == 44 and args.stage in ("joint", "control"):
        name = (
            "advtiles_checked_joint_train"
            if args.stage == "joint"
            else "advtiles_checked_control_train"
        )
    runner = importlib.import_module("camouflage." + name)
    runner.PARENTS = mapping
    sys.argv = [sys.argv[0]] + remaining + ["--seed", str(args.seed)]
    runner.main()


if __name__ == "__main__":
    main()
