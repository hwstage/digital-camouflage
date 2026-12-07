"""INRIA full-image data, explicit manual GT, and preserved development splits."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .config import file_sha256, save_json
from .data import _torso_quads, _validate_quad


def contained(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or unsafe INRIA path: {relative}")
    return path


def read_annotation(path: Path) -> tuple[str, np.ndarray]:
    text = path.read_text(encoding="latin1")
    name = re.search(r'Image filename\s*:\s*"([^"]+)"', text)
    count = re.search(r"Objects with ground truth\s*:\s*(\d+)", text)
    matches = re.findall(
        r"Bounding box[^\n]*?:\s*\((-?\d+),\s*(-?\d+)\)\s*-\s*"
        r"\((-?\d+),\s*(-?\d+)\)",
        text,
    )
    if name is None or count is None or len(matches) != int(count[1]):
        raise ValueError(f"Invalid INRIA annotation: {path}")
    boxes = np.asarray(matches, dtype=np.float32).reshape(-1, 4)
    if np.any(boxes[:, 2:] <= boxes[:, :2]) or np.any(boxes < 0):
        raise ValueError(f"Invalid INRIA bounding boxes: {path}")
    # Preserve the published zero-origin extrema as continuous xyxy coordinates.
    # This auxiliary manual-GT convention does not affect paper pseudo-GT AP.
    return name[1].replace("\\", "/"), boxes


def prepare_inria_splits(data_root: Path, seed: int = 42) -> dict:
    source_path = data_root / "processed/inria/manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    destination = source_path.with_name("development-splits.json")
    source_hash = file_sha256(source_path)
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous["seed"] != seed or previous["source_manifest_sha256"] != source_hash:
            raise ValueError("INRIA development split is preserved; seed or source changed")
        return previous
    raw = data_root / "raw/INRIAPerson"
    splits = {name: {kind: [] for kind in ("pos", "neg")} for name in ("train", "val", "test")}
    hashes = {}
    for partition in ("train", "test"):
        for kind in ("pos", "neg"):
            for relative in source["splits"][partition]["lists"][kind]:
                hashes[relative] = file_sha256(contained(raw, relative))
    groups = {}
    for kind in ("pos", "neg"):
        for relative in source["splits"]["train"]["lists"][kind]:
            groups.setdefault(hashes[relative], []).append([kind, relative])
    groups = sorted(groups.values(), key=lambda group: sorted(group)[0])
    random.Random(seed).shuffle(groups)
    targets = {
        kind: round(len(source["splits"]["train"]["lists"][kind]) * 0.2) for kind in ("pos", "neg")
    }
    for group in groups:
        use_val = all(len(splits["val"][kind]) < targets[kind] for kind, _ in group)
        for kind, relative in group:
            splits["val" if use_val else "train"][kind].append(relative)
    for kind in ("pos", "neg"):
        splits["test"][kind] = source["splits"]["test"]["lists"][kind]
    for partition in splits.values():
        for values in partition.values():
            values.sort()
    train_hashes = {
        hashes[x] for k in ("pos", "neg") for x in source["splits"]["train"]["lists"][k]
    }
    test_hashes = {hashes[x] for k in ("pos", "neg") for x in source["splits"]["test"]["lists"][k]}
    result = {
        "format_version": 1,
        "seed": seed,
        "source_manifest_sha256": source_hash,
        "splits": splits,
        "file_sha256": hashes,
        "protocol": "20% development holdout inside official Train; exact byte duplicates grouped. "
        "Official Test preserved. Scene/identity independence and near-duplicate absence not guaranteed.",
        "audit": {
            "duplicate_train_groups": [g for g in groups if len(g) > 1],
            "official_train_test_shared_hashes": sorted(train_hashes & test_hashes),
        },
    }
    save_json(destination, result)
    return result


class InriaDataset(Dataset):
    """Manual-GT adapter. Paper preprocessing/labels are handled separately."""

    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        image_size: int = 640,
        limit: int | None = None,
        annotations_path: Path | None = None,
        protocol: str = "development",
        include_negatives: bool = False,
    ):
        if image_size < 32 or image_size % 32 or (limit is not None and limit < 1):
            raise ValueError("Invalid image_size or limit")
        if split not in ("train", "val", "test") or protocol not in ("development", "official"):
            raise ValueError("Invalid INRIA split/protocol")
        self.raw = Path(data_root) / "raw/INRIAPerson"
        self.source_path = Path(data_root) / "processed/inria/manifest.json"
        source = json.loads(self.source_path.read_text(encoding="utf-8"))
        if protocol == "official":
            if split == "val":
                raise ValueError("Official INRIA has no validation split; use development")
            records = source["splits"][split]["lists"]
            self.split_manifest_path = self.source_path
        else:
            self.split_manifest_path = self.source_path.with_name("development-splits.json")
            manifest = json.loads(self.split_manifest_path.read_text(encoding="utf-8"))
            if manifest["source_manifest_sha256"] != file_sha256(self.source_path):
                raise ValueError("INRIA source manifest changed")
            flattened = [
                p for group in manifest["splits"].values() for v in group.values() for p in v
            ]
            if len(set(flattened)) != len(flattened):
                raise ValueError("INRIA development splits overlap")
            records = manifest["splits"][split]
        self.paths = sorted(records["pos"] + (records["neg"] if include_negatives else []))
        self.paths = self.paths[:limit]
        self.image_ids = [p.replace("/", "__").rsplit(".", 1)[0] for p in self.paths]
        self.image_size, self.split, self.protocol = image_size, split, protocol
        self.annotation_paths = {}
        for partition in ("train", "test"):
            for relative in source["splits"][partition]["lists"]["annotations"]:
                path = contained(self.raw, relative)
                image_path, _ = read_annotation(path)
                if image_path in self.annotation_paths:
                    raise ValueError(f"Duplicate INRIA annotation: {image_path}")
                self.annotation_paths[image_path] = path
        self.positive_paths = {
            p for part in source["splits"].values() for p in part["lists"]["pos"]
        }
        self.annotations = (
            json.loads(Path(annotations_path).read_text(encoding="utf-8"))
            if annotations_path
            else {}
        )
        all_ids = {
            p.replace("/", "__").rsplit(".", 1)[0]
            for group in source["splits"].values()
            for kind in ("pos", "neg")
            for p in group["lists"][kind]
        }
        if not isinstance(self.annotations, dict) or set(self.annotations) - all_ids:
            raise ValueError("Invalid/unknown INRIA image IDs in manual quads")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        relative = self.paths[index]
        path = contained(self.raw, relative)
        with Image.open(path) as image:
            image = image.convert("RGB")
        width, height = image.size
        if relative in self.positive_paths:
            if relative not in self.annotation_paths:
                raise ValueError(f"Missing positive annotation: {relative}")
            _, original_boxes = read_annotation(self.annotation_paths[relative])
        else:
            original_boxes = np.empty((0, 4), dtype=np.float32)
        if np.any(original_boxes[:, 2:] > [width, height]):
            raise ValueError(f"Bounding box exceeds image bounds: {relative}")
        object_ids = np.arange(1, len(original_boxes) + 1, dtype=np.int64)
        original_quads = _torso_quads(original_boxes)
        sources = ["bbox_torso_heuristic"] * len(object_ids)
        supplied = self.annotations.get(self.image_ids[index], {})
        if set(supplied) - {str(x) for x in object_ids}:
            raise ValueError("Unknown INRIA object IDs in manual quads")
        for i, object_id in enumerate(object_ids):
            if str(object_id) in supplied:
                original_quads[i] = _validate_quad(supplied[str(object_id)], image.size, relative)
                sources[i] = "manual_quad"
        scale = min(self.image_size / width, self.image_size / height)
        new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.image_size - new_w) // 2, (self.image_size - new_h) // 2
        sx, sy = new_w / width, new_h / height
        canvas = Image.new("RGB", (self.image_size, self.image_size), (114, 114, 114))
        canvas.paste(image.resize((new_w, new_h), Image.Resampling.BILINEAR), (left, top))
        boxes = original_boxes * [sx, sy, sx, sy] + [left, top, left, top]
        quads = original_quads * [sx, sy] + [left, top]
        return {
            "image": torch.from_numpy(
                np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1).copy() / 255
            ),
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.zeros(len(object_ids), dtype=torch.long),
            "object_ids": torch.from_numpy(object_ids),
            "quads": torch.as_tensor(quads, dtype=torch.float32),
            "masks": None,
            "mask_source": "none_bbox_quad_only",
            "quad_sources": sources,
            "annotation_source": "manual_gt",
            "coordinate_convention": "published_extrema_as_continuous_xyxy",
            "dataset": "inria",
            "split": self.split,
            "image_id": self.image_ids[index],
            "image_path": str(path),
            "relative_path": relative,
            "original_size": (height, width),
            "original_boxes": torch.from_numpy(original_boxes),
            "original_quads": torch.from_numpy(original_quads),
            "scale_xy": (sx, sy),
            "padding_xy": (left, top),
        }
