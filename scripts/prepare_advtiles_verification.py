"""Freeze unused source backgrounds and checkpoints before new evaluation."""

from pathlib import Path
import argparse
import hashlib
import json
import random
import shutil
import sys
import urllib.request

from PIL import Image

from camouflage.config import file_sha256, save_json
from camouflage.advtiles_seed_report import METHODS, SEEDS, run_name

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/advtiles_verification_20261120"
BACKGROUNDS = ROOT / "data/processed/advtiles-holdout-20261120"


def pixel_hash(path):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "plan.json"
    if target.exists():
        raise FileExistsError("Evaluation plan already frozen")
    manifest = json.loads(
        (ROOT / "data/processed/advtiles-backgrounds-v2/manifest.json").read_text()
    )
    used = {r["source_sha256"]: ROOT / r["source_path"] for rows in manifest.values() for r in rows}
    used_pixels = {pixel_hash(p) for p in used.values()}
    candidates, seen_pixels, seen_stems = [], set(used_pixels), set()
    for p in sorted((ROOT / "data/raw/INRIAPerson").glob("*/neg/*")):
        if p.suffix.lower() not in {".jpg", ".png", ".jpeg", ".bmp"}:
            continue
        digest = file_sha256(p)
        if digest in used:
            continue
        pixels = pixel_hash(p)
        if pixels in seen_pixels or p.stem in seen_stems:
            continue
        seen_pixels.add(pixels)
        seen_stems.add(p.stem)
        candidates.append(
            {"path": p.relative_to(ROOT).as_posix(), "sha256": digest, "pixel_sha256": pixels}
        )
    random.Random(20261120).shuffle(candidates)
    if len(candidates) < 304:
        raise RuntimeError(f"Only {len(candidates)} unused sources; need 304")
    selected = candidates[:304]
    records = []
    for method in METHODS:
        for seed in SEEDS:
            folder = ROOT / "outputs" / run_name(method, seed)
            status = json.loads((folder / "status.json").read_text())
            if status["status"] != "completed" or status["epoch"] != 200:
                raise RuntimeError("Continuation not completed")
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "run": str(folder),
                    "checkpoint": str(folder / "best.pt"),
                    "sha256": file_sha256(folder / "best.pt"),
                    "best_epoch": status["best_epoch"],
                }
            )
    save_json(
        target,
        {
            "date": "2026-11-20",
            "source_seed": 20261120,
            "views_seed": 314159,
            "used_source_count": len(used),
            "eligible_unused_sources": len(candidates),
            "sources": selected,
            "checkpoints": records,
            "external_backgrounds": str(BACKGROUNDS),
            "background_protocol": "same IC-Light model revisions/parameters; 304 new INRIA negative sources x 4 conditions",
            "detectors": ["yolov5s", "yolov5m", "fasterrcnn"],
            "end_to_end_seeds": [42, 43, 44],
            "reuse_complete_seed42_chain": True,
            "parent_epochs": 800,
            "parent_min_delta": 0.001,
            "continuation_epochs": 200,
            "scope": "external to the prior split, not a new source dataset; no checkpoint selection on new Test",
        },
    )
    BACKGROUNDS.mkdir(exist_ok=False)
    shutil.copy2(
        ROOT / "data/processed/advtiles-backgrounds-v2/revisions.json",
        BACKGROUNDS / "revisions.json",
    )
    for seed in (43, 44):
        save_json(
            OUT / f"parents-s{seed}.json",
            {
                name: f"outputs/advtiles_e2e_s{seed}_{name}_20261120"
                for name in ("baseline", "near", "middle", "far")
            },
        )
    print(
        json.dumps(
            {
                "unused_candidates": len(candidates),
                "selected": len(selected),
                "frozen_checkpoints": len(records),
            }
        )
    )


def generate():
    plan = json.loads((OUT / "plan.json").read_text())
    for row in plan["sources"]:
        if file_sha256(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Source changed after freeze")
    import prepare_advtiles_backgrounds as generator

    generator.background_manifest = lambda root, seed: {
        "train": [],
        "validation": [],
        "test": plan["sources"],
    }
    sys.argv = [sys.argv[0], "--output", str(BACKGROUNDS), "--steps", "30"]
    generator.main()
    manifest = json.loads((BACKGROUNDS / "manifest.json").read_text())
    if len(manifest["test"]) != 1216:
        raise RuntimeError("Incomplete external backgrounds")
    if {r["source_sha256"] for r in manifest["test"]} != {r["sha256"] for r in plan["sources"]}:
        raise ValueError("External source set differs from frozen plan")


def weights():
    targets = {
        "yolov5m-v7.pt": "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5m.pt",
        "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth": "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
    }
    provenance = {}
    for name, url in targets.items():
        path = ROOT / "weights" / name
        if not path.exists():
            temporary = path.with_suffix(".download")
            urllib.request.urlretrieve(url, temporary)
            if temporary.stat().st_size < 10_000_000:
                raise RuntimeError("Unexpected weight download")
            if name.endswith(".pth") and not file_sha256(temporary).startswith("dd69338a"):
                raise ValueError("Torchvision release hash mismatch")
            temporary.replace(path)
        provenance[name] = {"url": url, "sha256": file_sha256(path), "bytes": path.stat().st_size}
    save_json(OUT / "detector-weights.json", provenance)
    print(json.dumps(provenance))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "generate", "weights"])
    globals()[parser.parse_args().stage]()
