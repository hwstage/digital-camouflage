"""Penn-Fudan acquisition, reproducible splits, and geometric preprocessing.

Person masks in this dataset include skin and limbs. They are *not* garment
masks. Default torso quadrilaterals are explicitly a bounding-box heuristic;
optional manually supplied quadrilaterals use original-image pixel coordinates.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import shutil
import ssl
import stat
import tempfile
from typing import Any
from urllib.request import Request, urlopen
import zipfile

import certifi
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


DATASET_URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
DATASET_PAGE = "https://www.cis.upenn.edu/~jshi/ped_html/"
SPLIT_NAMES = ("train", "val", "test")
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_EXTRACTED_BYTES = 1024 * 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    """Download completely before replacing the final archive path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "camouflage-research/0.1"})
    context = ssl.create_default_context(cafile=certifi.where())
    try:
        with (
            urlopen(request, timeout=60, context=context) as response,
            partial.open("wb") as output,
        ):
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise ValueError("Dataset archive exceeded the 512 MiB limit.")
                output.write(chunk)
        if not zipfile.is_zipfile(partial):
            raise ValueError("The dataset download is not a ZIP archive.")
        partial.replace(destination)
    finally:
        if partial.exists():
            partial.unlink()


def safe_extract_zip(archive: Path, destination: Path) -> None:
    """Reject traversal, absolute paths, links, and oversized ZIP archives."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        if sum(member.file_size for member in members) > MAX_EXTRACTED_BYTES:
            raise ValueError("Dataset archive exceeds the extraction size limit.")
        targets: list[tuple[zipfile.ZipInfo, Path]] = []
        for member in members:
            # ZIP normally uses '/', but '\\' is also a separator on Windows.
            normalized = member.filename.replace("\\", "/")
            relative = PurePosixPath(normalized)
            windows = PureWindowsPath(member.filename)
            if (
                relative.is_absolute()
                or windows.drive
                or ".." in relative.parts
                or ":" in normalized
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe archive member: {member.filename!r}")
            target = (destination / Path(*relative.parts)).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Archive member leaves destination: {member.filename!r}")
            targets.append((member, target))
        # Validate all names before writing any member.
        for member, target in targets:
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def make_splits(
    image_ids: list[str], seed: int = 42, ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
) -> dict[str, list[str]]:
    """Seeded image-level split; no unsupported claim of scene independence."""
    if len(ratios) != 3 or any(not math.isfinite(r) or r <= 0 for r in ratios):
        raise ValueError("Three finite, positive split ratios are required.")
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("Split ratios must add up to 1.")
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Image identifiers must be unique.")
    if len(image_ids) < 3:
        raise ValueError("At least three images are needed for train/val/test.")
    shuffled = sorted(image_ids)
    random.Random(seed).shuffle(shuffled)
    # Avoid losing a sample to values such as 170 * 0.7 == 118.9999999999.
    n_train = math.floor(len(shuffled) * ratios[0] + 1e-9)
    n_val = math.floor(len(shuffled) * ratios[1] + 1e-9)
    if min(n_train, n_val, len(shuffled) - n_train - n_val) < 1:
        raise ValueError("Split ratios produce an empty split for this dataset.")
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }


def _inventory(dataset_dir: Path) -> tuple[list[str], int]:
    image_dir = dataset_dir / "PNGImages"
    mask_dir = dataset_dir / "PedMasks"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise ValueError(f"Incomplete dataset at {dataset_dir}; existing files were preserved.")
    images = sorted(image_dir.glob("*.png"))
    if not images:
        raise ValueError(f"No images found in {image_dir}.")
    total_instances = 0
    for image_path in images:
        mask_path = mask_dir / f"{image_path.stem}_mask.png"
        if not mask_path.is_file():
            raise ValueError(f"Missing instance mask: {mask_path}")
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(f"Image/mask size mismatch: {image_path.stem}")
            mask_array = np.asarray(mask)
            if mask_array.ndim != 2:
                raise ValueError(f"Expected a one-channel instance mask: {mask_path}")
            total_instances += int(np.count_nonzero(np.unique(mask_array)))
    return [path.stem for path in images], total_instances


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def prepare_penn_fudan(
    data_root: Path,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, Any]:
    """Fetch the official archive once, preserve raw data, and persist splits.

    The recorded SHA-256 is a local provenance digest, not verification against
    a publisher-provided checksum. Existing split manifests are never silently
    changed when another seed or ratio is requested.
    """
    data_root = Path(data_root)
    raw_dir = data_root / "raw"
    dataset_dir = raw_dir / "PennFudanPed"
    archive = raw_dir / "PennFudanPed.zip"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not dataset_dir.exists():
        if not archive.exists():
            _download(DATASET_URL, archive)
        with tempfile.TemporaryDirectory(prefix="penn-fudan-", dir=raw_dir) as staging:
            safe_extract_zip(archive, Path(staging))
            staged_dataset = Path(staging) / "PennFudanPed"
            _inventory(staged_dataset)
            # Raw data are only installed into an absent destination.
            staged_dataset.rename(dataset_dir)

    image_ids, total_instances = _inventory(dataset_dir)
    proposed_splits = make_splits(image_ids, seed=seed, ratios=ratios)
    manifest_path = data_root / "processed" / "penn_fudan" / "splits.json"
    inventory_hash = hashlib.sha256("\n".join(image_ids).encode("utf-8")).hexdigest()
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("seed") != seed
            or manifest.get("ratios") != list(ratios)
            or manifest.get("inventory_sha256") != inventory_hash
            or manifest.get("splits") != proposed_splits
        ):
            raise ValueError(
                "Existing split manifest differs from the requested seed, ratios, or inventory. "
                "It was preserved; choose a separate data directory for a different split."
            )
        return manifest

    manifest = {
        "schema_version": 1,
        "dataset": "PennFudanPed",
        "source_url": DATASET_URL,
        "source_page": DATASET_PAGE,
        "archive_sha256": _sha256(archive) if archive.exists() else None,
        "inventory_sha256": inventory_hash,
        "seed": seed,
        "ratios": list(ratios),
        "split_protocol": "seeded_image_level; scene/identity independence is not guaranteed",
        "counts": {
            "images": len(image_ids),
            "instances": total_instances,
            **{name: len(ids) for name, ids in proposed_splits.items()},
        },
        "splits": proposed_splits,
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _boxes_from_masks(mask_array: np.ndarray, object_ids: np.ndarray) -> np.ndarray:
    boxes = []
    for object_id in object_ids:
        yy, xx = np.nonzero(mask_array == object_id)
        # Half-open coordinates preserve even a one-pixel annotation.
        boxes.append([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def _torso_quads(boxes: np.ndarray) -> np.ndarray:
    quads = []
    for x1, y1, x2, y2 in boxes:
        width, height = x2 - x1, y2 - y1
        left, right = x1 + 0.25 * width, x1 + 0.75 * width
        top, bottom = y1 + 0.20 * height, y1 + 0.55 * height
        quads.append([[left, top], [right, top], [right, bottom], [left, bottom]])
    return np.asarray(quads, dtype=np.float32).reshape(-1, 4, 2)


def _validate_quad(quad: Any, image_size: tuple[int, int], label: str) -> np.ndarray:
    result = np.asarray(quad, dtype=np.float32)
    if result.shape != (4, 2) or not np.isfinite(result).all():
        raise ValueError(f"{label}: quad must contain four finite [x, y] coordinates.")
    width, height = image_size
    if (result < 0).any() or (result[:, 0] > width).any() or (result[:, 1] > height).any():
        raise ValueError(f"{label}: quad coordinates must stay within the original image.")
    edges = np.roll(result, -1, axis=0) - result
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    if not np.all(cross > 1e-4):
        raise ValueError(f"{label}: expected a convex TL/TR/BR/BL quad in image coordinates.")
    return result


class PennFudanDataset(Dataset):
    """A square-letterboxed sample with all ground-truth person instances.

    ``annotations_path`` optionally points to a JSON object of the form
    ``{image_stem: {"1": [[x,y], [x,y], [x,y], [x,y]]}}``. Instance IDs are
    the original mask values. Points are TL/TR/BR/BL in original pixels.
    Unspecified instances receive the documented bounding-box heuristic.
    """

    def __init__(
        self,
        data_root: Path,
        split: str = "train",
        image_size: int = 640,
        limit: int | None = None,
        annotations_path: Path | None = None,
    ) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"Unknown split {split!r}; choose {SPLIT_NAMES}.")
        if image_size < 32 or image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32, at least 32.")
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive when supplied.")
        self.data_root = Path(data_root)
        self.dataset_dir = self.data_root / "raw" / "PennFudanPed"
        manifest_path = self.data_root / "processed" / "penn_fudan" / "splits.json"
        if not manifest_path.exists():
            raise FileNotFoundError("Dataset manifest is missing; run data preparation first.")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        all_ids = [image_id for name in SPLIT_NAMES for image_id in self.manifest["splits"][name]]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Split manifest contains duplicate or overlapping image IDs.")
        if any(
            Path(image_id).name != image_id or "/" in image_id or "\\" in image_id
            for image_id in all_ids
        ):
            raise ValueError("Manifest image IDs must be simple filename stems.")
        self.image_ids = self.manifest["splits"][split][:limit]
        self.image_size = int(image_size)
        self.split = split
        self.annotations: dict[str, Any] = {}
        if annotations_path is not None:
            self.annotations = json.loads(Path(annotations_path).read_text(encoding="utf-8"))
            if not isinstance(self.annotations, dict):
                raise ValueError("Quadrilateral annotations must be a JSON object.")
            unknown_images = set(self.annotations) - set(all_ids)
            if unknown_images:
                raise ValueError(f"Unknown images in quad annotations: {sorted(unknown_images)}")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_id = self.image_ids[index]
        image_path = self.dataset_dir / "PNGImages" / f"{image_id}.png"
        mask_path = self.dataset_dir / "PedMasks" / f"{image_id}_mask.png"
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(mask_path) as source:
            mask_array = np.array(source)
        width, height = image.size
        if mask_array.ndim != 2 or mask_array.shape != (height, width):
            raise ValueError(f"Invalid instance mask for {image_id}.")
        object_ids = np.unique(mask_array)
        object_ids = object_ids[object_ids != 0]
        original_boxes = _boxes_from_masks(mask_array, object_ids)
        original_quads = _torso_quads(original_boxes)
        quad_sources = ["bbox_torso_heuristic"] * len(object_ids)
        supplied = self.annotations.get(image_id, {})
        if not isinstance(supplied, dict):
            raise ValueError(f"{image_id}: expected instance-ID to quad mapping.")
        unknown_objects = set(supplied) - {str(int(value)) for value in object_ids}
        if unknown_objects:
            raise ValueError(f"{image_id}: unknown instance IDs {sorted(unknown_objects)}")
        for object_index, object_id in enumerate(object_ids):
            key = str(int(object_id))
            if key in supplied:
                original_quads[object_index] = _validate_quad(
                    supplied[key], image.size, f"{image_id}/{key}"
                )
                quad_sources[object_index] = "manual_quad"

        scale = min(self.image_size / width, self.image_size / height)
        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))
        left = (self.image_size - new_width) // 2
        top = (self.image_size - new_height) // 2
        sx, sy = new_width / width, new_height / height
        resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.image_size, self.image_size), (114, 114, 114))
        canvas.paste(resized, (left, top))
        resized_mask = np.array(
            Image.fromarray(mask_array).resize((new_width, new_height), Image.Resampling.NEAREST)
        )
        mask_canvas = np.zeros((self.image_size, self.image_size), dtype=mask_array.dtype)
        mask_canvas[top : top + new_height, left : left + new_width] = resized_mask
        masks = mask_canvas[None] == object_ids[:, None, None]
        boxes = original_boxes * np.array([sx, sy, sx, sy], dtype=np.float32)
        boxes += np.array([left, top, left, top], dtype=np.float32)
        quads = original_quads * np.array([sx, sy], dtype=np.float32)
        quads += np.array([left, top], dtype=np.float32)
        image_array = np.asarray(canvas, dtype=np.float32) / 255.0

        return {
            "image": torch.from_numpy(image_array.transpose(2, 0, 1).copy()),
            "boxes": torch.from_numpy(boxes),
            "labels": torch.zeros(len(object_ids), dtype=torch.long),
            "masks": torch.from_numpy(masks.copy()),
            "quads": torch.from_numpy(quads),
            "object_ids": torch.from_numpy(object_ids.astype(np.int64)),
            "quad_sources": quad_sources,
            "image_id": image_id,
            "image_path": str(image_path),
            "original_size": (height, width),
            "original_boxes": torch.from_numpy(original_boxes),
            "original_quads": torch.from_numpy(original_quads),
            "scale_xy": (sx, sy),
            "padding_xy": (left, top),
        }


def collate_samples(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep variable numbers of instances; the trainer stacks image tensors."""
    return samples
