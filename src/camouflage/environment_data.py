"""Auditable OPEDD/INRIA environment subsets; manual boxes, fixed 416px framing."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from .config import file_sha256, project_root, save_json
from .inria import read_annotation


def extract_zip(archive: Path, destination: Path):
    """Validate all names before extracting, refuse links and path escapes."""
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names = set()
        for item in z.infolist():
            path = PurePosixPath(item.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in item.orig_filename
                or ":" in item.filename
                or (item.external_attr >> 16) & 0o170000 == 0o120000
                or item.filename.casefold() in names
            ):
                raise ValueError(f"Unsafe/duplicate ZIP member: {item.filename}")
            names.add(item.filename.casefold())
            if not (destination / item.filename).resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive escapes destination")
        if sum(i.file_size for i in z.infolist()) > 12 * 1024**3:
            raise ValueError("Archive too large")
        for item in z.infolist():
            target = destination / item.filename
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def opedd_boxes(regions, size):
    """Match devkit mask union, ascending-ID precedence, and negative-ID holes."""
    polygons = defaultdict(list)
    for region in regions:
        shape = region["shape_attributes"]
        if shape["name"] != "polygon":
            raise ValueError("Non-polygon OPEDD annotation")
        identifier = int(region["region_attributes"]["Person_id"])
        if identifier < -1:
            raise ValueError("Unknown OPEDD negative ID")
        xs, ys = shape["all_points_x"], shape["all_points_y"]
        if len(xs) != len(ys) or len(xs) < 3:
            raise ValueError("Invalid polygon")
        polygons[identifier].append(list(zip(xs, ys)))
    occupied = np.zeros((size[1], size[0]), dtype=bool)
    boxes = []
    for identifier, shapes in sorted(polygons.items()):
        mask = Image.new("1", size)
        draw = ImageDraw.Draw(mask)
        for vertices in shapes:
            draw.polygon(vertices, fill=1)
        pixels = np.asarray(mask) & ~occupied
        occupied |= pixels
        if identifier == -1:
            continue
        yy, xx = np.nonzero(pixels)
        if len(xx) and xx.max() > xx.min() and yy.max() > yy.min():
            boxes.append([int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())])
    return boxes


def frame(image, boxes):
    """Upstream pad RGB127 then bilinear resize; preserve published extrema."""
    w, h = image.size
    side = max(w, h)
    left, top = (side - w) // 2, (side - h) // 2
    canvas = Image.new("RGB", (side, side), (127, 127, 127))
    canvas.paste(image.convert("RGB"), (left, top))
    transformed = (np.asarray(boxes, dtype=np.float64).reshape(-1, 4) + [left, top, left, top]) * (
        416 / side
    )
    if len(transformed) and (
        not np.isfinite(transformed).all()
        or np.any(transformed[:, 2:] <= transformed[:, :2])
        or transformed.min() < 0
        or transformed.max() > 416
    ):
        raise ValueError("Invalid transformed boxes")
    labels = [
        [0, (a + c) / 832, (b + d) / 832, (c - a) / 416, (d - b) / 416]
        for a, b, c, d in transformed
    ]
    return canvas.resize((416, 416), Image.Resampling.BILINEAR), transformed.tolist(), labels


def verify_manifest(folder: Path, manifest: dict):
    seen, groups, hashes = set(), {}, {}
    if set(manifest["training_sets"]) != {"forest", "urban", "mixed"}:
        raise ValueError("All three training conditions are required")
    for record in manifest["records"]:
        identity, split = record["image_id"], record["split"]
        if split not in ("train", "val", "test", "external") or record["domain"] not in (
            "forest",
            "urban",
        ):
            raise ValueError("Unknown split/domain")
        if identity in seen:
            raise ValueError("Duplicate image ID")
        seen.add(identity)
        for key, book in (
            (record["group"], groups),
            (record["source_sha256"], hashes),
            (record["image_sha256"], hashes),
        ):
            if key in book and book[key] != split:
                raise ValueError("Scene or identical image leaks across splits")
            book[key] = split
        path = (folder / record["file"]).resolve()
        if not path.is_relative_to(folder.resolve()) or file_sha256(path) != record["image_sha256"]:
            raise ValueError("Cache hash/path mismatch")
        if not 0 < len(record["labels"]) <= 15 or len(record["labels"]) != len(
            record["manual_boxes"]
        ):
            raise ValueError("Invalid person label count")
        values = np.asarray(record["labels"], dtype=float)
        if (
            values.shape[1] != 5
            or not np.isfinite(values).all()
            or np.any(values[:, 0] != 0)
            or np.any(values[:, 1:] < 0)
            or np.any(values[:, 1:] > 1)
        ):
            raise ValueError("Invalid normalized person label")
    for split in ("train", "val", "test"):
        counts = Counter(r["domain"] for r in manifest["records"] if r["split"] == split)
        if counts["forest"] != counts["urban"] or counts["forest"] < 8:
            raise ValueError(f"Unbalanced/insufficient {split}: {counts}")
    train = {r["image_id"]: r for r in manifest["records"] if r["split"] == "train"}
    budgets = []
    for condition, ids in manifest["training_sets"].items():
        if len(set(ids)) != len(ids) or any(i not in train for i in ids):
            raise ValueError("Invalid training set")
        counts = Counter(train[i]["domain"] for i in ids)
        if condition == "mixed" and counts["forest"] != counts["urban"]:
            raise ValueError("Mixed set not 50:50")
        if condition != "mixed" and set(counts) != {condition}:
            raise ValueError("Wrong domain in single-domain training")
        budgets.append(len(ids))
    if len(set(budgets)) != 1:
        raise ValueError("Unequal training budgets")
    return {
        "passed": True,
        "records": len(seen),
        "groups": len(groups),
        "train_per_condition": budgets[0],
    }


def prepare(root: Path, review_path: Path, output: Path):
    if (output / "manifest.json").exists():
        raise FileExistsError("Prepared dataset is immutable; use a new output directory")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    if not review["opedd"] or not review["inria"]:
        raise ValueError("Both domains require explicit visual review")
    source = json.loads((root / "data/processed/inria/manifest.json").read_text())
    inria_index = {s: sorted(v["lists"]["pos"]) for s, v in source["splits"].items()}
    annotations = {}
    for part in source["splits"].values():
        for relative in part["lists"]["annotations"]:
            p = root / "data/raw/INRIAPerson" / relative
            name, boxes = read_annotation(p)
            annotations[name] = (p, boxes.tolist())
    opedd = {}
    for p in sorted((root / "data/raw/OPEDD/devkit").rglob("package_*.json")):
        for entry in json.loads(p.read_text())["_via_img_metadata"].values():
            name = entry["filename"]
            if name in opedd:
                raise ValueError("Duplicate OPEDD annotation")
            opedd[name] = (p, entry)
    opedd_images = {
        p.name: p for p in (root / "data/raw/OPEDD/left").rglob("*.png") if p.stem.isdigit()
    }
    if len(opedd_images) != 1018 or len(opedd) != 1018:
        raise ValueError(f"Incomplete OPEDD: {len(opedd_images)}, {len(opedd)}")
    output.mkdir(parents=True, exist_ok=True)
    candidates, excluded, reviewed = [], [], set()
    for dataset, domain in (("inria", "urban"), ("opedd", "forest")):
        for scene in review[dataset]:
            for first, last in scene["indices"]:
                for index in range(first, last + 1):
                    if dataset == "inria":
                        relative = inria_index[scene["partition"]][index]
                        image_path = root / "data/raw/INRIAPerson" / relative
                        annotation, boxes = annotations[relative]
                        if scene["partition"] == "test" and scene["split"] != "test":
                            raise ValueError("Official Test used for training")
                    else:
                        image_path = opedd_images[f"{index}.png"]
                        annotation, entry = opedd[image_path.name]
                        with Image.open(image_path) as image:
                            boxes = opedd_boxes(entry["regions"], image.size)
                    identity = dataset + "__" + image_path.stem
                    if identity in reviewed:
                        raise ValueError(f"Duplicate reviewed image {identity}")
                    reviewed.add(identity)
                    if not boxes:
                        excluded.append({"image_id": identity, "reason": "no_nonempty_person_mask"})
                        continue
                    if len(boxes) > 15:
                        raise ValueError("More than 15 people, refuse truncation")
                    with Image.open(image_path) as image:
                        size = list(image.size)
                        framed, manual, labels = frame(image, boxes)
                    file = f"images/{identity}.png"
                    (output / "images").mkdir(exist_ok=True)
                    framed.save(output / file)
                    candidates.append(
                        {
                            "image_id": identity,
                            "file": file,
                            "dataset": dataset,
                            "domain": domain,
                            "split": scene["split"],
                            "group": dataset + ":" + scene["group"],
                            "source_path": image_path.relative_to(root).as_posix(),
                            "source_sha256": file_sha256(image_path),
                            "original_size_wh": size,
                            "annotation_path": annotation.relative_to(root).as_posix(),
                            "annotation_sha256": file_sha256(annotation),
                            "original_boxes": boxes,
                            "manual_boxes": manual,
                            "labels": labels,
                            "image_sha256": file_sha256(output / file),
                        }
                    )
    records, counts = [], {}
    for split in ("train", "val", "test"):
        pools = {
            d: sorted(
                [r for r in candidates if r["domain"] == d and r["split"] == split],
                key=lambda r: r["image_id"],
            )
            for d in ("forest", "urban")
        }
        n = min(map(len, pools.values())) // 8 * 8
        if n < 16:
            raise ValueError(f"Insufficient data: {split} has {[len(p) for p in pools.values()]}")
        counts[split] = n
        for domain, pool in pools.items():
            # Round-robin scene selection avoids one long capture monopolizing the subset.
            by_group = defaultdict(list)
            for r in pool:
                by_group[r["group"]].append(r)
            rng = random.Random(f"20261117:{split}:{domain}")
            for values in by_group.values():
                rng.shuffle(values)
            chosen = []
            while len(chosen) < n:
                for group in sorted(by_group):
                    if by_group[group] and len(chosen) < n:
                        chosen.append(by_group[group].pop())
            records.extend(chosen)
            keep = {r["image_id"] for r in chosen}
            excluded.extend(
                {"image_id": r["image_id"], "reason": "equal_domain_budget"}
                for r in pool
                if r["image_id"] not in keep
            )
    training = {
        d: [r["image_id"] for r in records if r["split"] == "train" and r["domain"] == d]
        for d in ("forest", "urban")
    }
    training["mixed"] = (
        training["forest"][: counts["train"] // 2] + training["urban"][: counts["train"] // 2]
    )
    external_path = root / "data/processed/environments/mobima_external/manifest.json"
    external = json.loads(external_path.read_text())
    for record in external["records"]:
        source_image = external_path.parent / record["file"]
        if file_sha256(source_image) != record["image_sha256"] or record["split"] != "external":
            raise ValueError("External dataset cache changed")
        shutil.copyfile(source_image, output / record["file"])
        records.append(record)
    manifest = {
        "format": "environment_manual_v1",
        "review_sha256": file_sha256(review_path),
        "review": review,
        "counts_per_domain": counts,
        "training_sets": training,
        "records": sorted(records, key=lambda r: r["image_id"]),
        "exclusions": excluded,
        "annotation_source": "manual_gt; OPEDD visible-mask extrema, INRIA published bbox extrema",
        "placement": "all manual person boxes; upstream bbox patch approximation, not garment masks",
        "framing": "pad RGB127 to square; PIL bilinear 416; no physical distance inference",
        "selection": "explicit visual scenes, then round-robin grouped equal counts; no detector score filtering",
        "external_provenance": external,
        "limitations": [
            "environment and dataset/camera are confounded",
            "OPEDD split holds out camera views within ONE woodland clearing, not sites or people",
            "OPEDD visible-mask boxes and INRIA boxes have different annotation conventions",
            "only six Mobima positive images; external challenge is descriptive, not a strong benchmark",
            "fixed official G was pretrained on INRIA Train; validation is not unseen to G",
        ],
        "archives": {
            p.relative_to(root).as_posix(): file_sha256(p)
            for p in (root / "data/raw/OPEDD").glob("*.zip")
        },
    }
    manifest["verification"] = verify_manifest(output, manifest)
    save_json(output / "manifest.json", manifest)
    print(json.dumps({"counts": counts, "verification": manifest["verification"]}))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["extract", "prepare", "verify"])
    p.add_argument("--root", type=Path, default=project_root())
    p.add_argument("--review", type=Path, default=Path("configs/environment-scene-review.json"))
    p.add_argument("--output", type=Path, default=Path("data/processed/environments/v1"))
    args = p.parse_args()
    root = args.root.resolve()
    output = root / args.output
    if args.command == "extract":
        extract_zip(root / "data/raw/OPEDD/left.zip", root / "data/raw/OPEDD/left")
        extract_zip(root / "data/raw/OPEDD/devkit_opedd.zip", root / "data/raw/OPEDD/devkit")
    elif args.command == "prepare":
        prepare(root, root / args.review, output)
    else:
        print(
            json.dumps(verify_manifest(output, json.loads((output / "manifest.json").read_text())))
        )


if __name__ == "__main__":
    main()
