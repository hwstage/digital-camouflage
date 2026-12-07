"""Safely unpack the original INRIA archive and inventory its official splits.

Download instructions and provenance: docs/2026-11-16/datasets.md.
This prepares source data only; it does not change the training configuration.
"""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar"
EXPECTED_BYTES = 1_016_094_720


def unpack(archive: Path, raw: Path) -> None:
    destination = raw / "INRIAPerson"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    with tarfile.open(archive, "r:") as tf:
        all_members = tf.getmembers()
        if len(all_members) > 50_000 or sum(m.size for m in all_members) > 2 * 1024**3:
            raise ValueError("Archive exceeds extraction limits")
        # Cropped classifier datasets contain case-colliding names and links.
        # Preserve those in the original TAR; TC-EGA uses full Train/Test images.
        members = [
            m
            for m in all_members
            if (
                len(PurePosixPath(m.name).parts) == 1
                or (len(PurePosixPath(m.name).parts) == 2 and m.isfile())
                or PurePosixPath(m.name).parts[1:2] in (("Train",), ("Test",))
            )
        ]
        seen = set()
        for member in members:
            path = PurePosixPath(member.name)
            if (
                not path.parts
                or path.parts[0] != "INRIAPerson"
                or path.is_absolute()
                or ".." in path.parts
                or PureWindowsPath(member.name).drive
                or "\\" in member.name
                or any(":" in p or p.endswith((".", " ")) for p in path.parts)
                or not (member.isdir() or member.isfile())
                or member.size < 0
            ):
                raise ValueError(f"Unsafe archive member: {member.name}")
            key = path.as_posix().casefold()
            if key in seen:
                raise ValueError(f"Duplicate archive member: {member.name}")
            seen.add(key)
        with tempfile.TemporaryDirectory(prefix=".inria-", dir=raw) as stage:
            staging = Path(stage)
            for member in members:
                target = staging.joinpath(*PurePosixPath(member.name).parts)
                if not target.resolve().is_relative_to(staging.resolve()):
                    raise ValueError("Archive member escapes staging directory")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
                    if target.stat().st_size != member.size:
                        raise ValueError(f"Incomplete extraction: {member.name}")
            (staging / "INRIAPerson").rename(destination)


def inventory(root: Path) -> dict:
    splits = {}
    for split in ("Train", "Test"):
        folder = root / split
        record = {}
        lists = {}
        for name in ("pos", "neg", "annotations"):
            list_file = folder / f"{name}.lst"
            entries = list_file.read_text(encoding="latin1").splitlines()
            entries = [e.strip().replace("\\", "/") for e in entries if e.strip()]
            if len(set(entries)) != len(entries):
                raise ValueError(f"Duplicate entries in {list_file}")
            for entry in entries:
                path = root / entry
                if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
                    raise ValueError(f"Missing or unsafe listed file: {entry}")
            lists[name] = entries
            record[name] = len(entries)
        if len(lists["pos"]) != len(lists["annotations"]):
            raise ValueError(f"Image/annotation count mismatch: {split}")
        if {Path(p).stem for p in lists["pos"]} != {Path(p).stem for p in lists["annotations"]}:
            raise ValueError(f"Image/annotation identifiers mismatch: {split}")
        image_sizes = {}
        for entry in lists["pos"] + lists["neg"]:
            with Image.open(root / entry) as im:
                image_sizes[entry] = im.size
                im.verify()
        boxes_total = 0
        warnings = []
        for entry in lists["annotations"]:
            text = (root / entry).read_text(encoding="latin1")
            image_match = re.search(r'Image filename\s*:\s*"([^"]+)"', text)
            count_match = re.search(r"Objects with ground truth\s*:\s*(\d+)", text)
            boxes = re.findall(
                r"Bounding box[^\n]*?:\s*\((-?\d+),\s*(-?\d+)\)\s*-\s*"
                r"\((-?\d+),\s*(-?\d+)\)",
                text,
            )
            if not image_match or not count_match or len(boxes) != int(count_match[1]):
                raise ValueError(f"Unrecognized or incomplete annotation: {entry}")
            image_path = image_match[1].replace("\\", "/")
            if image_path not in lists["pos"]:
                raise ValueError(f"Annotation references an unlisted positive: {entry}")
            width, height = image_sizes[image_path]
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Nonpositive bounding box: {entry}")
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    warnings.append({"annotation": entry, "box": list(map(int, box))})
            boxes_total += len(boxes)
        record.update(
            person_boxes=boxes_total,
            images_verified=len(image_sizes),
            out_of_bounds_boxes=warnings,
            lists=lists,
        )
        splits[split.lower()] = record
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/raw/INRIAPerson.tar")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--source-url", default=SOURCE)
    args = parser.parse_args()
    archive = args.archive.resolve()
    if archive.stat().st_size != EXPECTED_BYTES:
        raise ValueError("Archive size differs from the official server's Content-Length")
    with archive.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    raw = ROOT / "data/raw"
    if not args.verify_only:
        unpack(archive, raw)
    splits = inventory(raw / "INRIAPerson")
    if (splits["train"]["pos"], splits["test"]["pos"]) != (614, 288):
        raise ValueError("Positive image counts differ from TC-EGA")
    manifest = {
        "dataset": "INRIA Person",
        "source_url": args.source_url,
        "official_source_url": SOURCE,
        "source_reference": "https://github.com/WhoTHU/Adversarial_Texture",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256,
        "hash_note": "Locally computed; no publisher checksum was verified.",
        "split_policy": "Original Train/Test lists; no new split or coordinate conversion.",
        "extraction_policy": "Only full-image Train/Test and root files extracted. "
        "Cropped datasets and links remain preserved in the original TAR.",
        "integration": "Source data only; current Penn-Fudan loader is unchanged.",
        "splits": splits,
    }
    out = ROOT / "data/processed/inria/manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "manifest": str(out),
                "sha256": sha256,
                "splits": {
                    k: {a: b for a, b in v.items() if a != "lists"} for k, v in splits.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
