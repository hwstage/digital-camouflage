"""Data-integrity and geometry checks using small local fixtures."""

import json
from pathlib import Path
import stat
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from camouflage.data import PennFudanDataset, make_splits, prepare_penn_fudan, safe_extract_zip


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    raw = tmp_path / "raw" / "PennFudanPed"
    (raw / "PNGImages").mkdir(parents=True)
    (raw / "PedMasks").mkdir()
    for index in range(10):
        image_id = f"Fixture{index:03d}"
        image = np.full((40, 80, 3), 200, dtype=np.uint8)
        mask = np.zeros((40, 80), dtype=np.uint8)
        mask[4:36, 8:24] = 1
        mask[10:30, 50:70] = 3
        Image.fromarray(image).save(raw / "PNGImages" / f"{image_id}.png")
        Image.fromarray(mask).save(raw / "PedMasks" / f"{image_id}_mask.png")
    prepare_penn_fudan(tmp_path, seed=42)
    return tmp_path


def test_split_is_deterministic_disjoint_and_complete():
    ids = [f"image_{i}" for i in range(170)]
    first = make_splits(ids, seed=17)
    assert first == make_splits(list(reversed(ids)), seed=17)
    assert first != make_splits(ids, seed=18)
    assert {key: len(value) for key, value in first.items()} == {
        "train": 119,
        "val": 25,
        "test": 26,
    }
    flattened = sum(first.values(), [])
    assert len(flattened) == len(set(flattened)) == len(ids)
    assert set(flattened) == set(ids)


def test_preparation_preserves_raw_data_and_split(dataset_root: Path):
    image_path = next((dataset_root / "raw" / "PennFudanPed" / "PNGImages").glob("*.png"))
    before = image_path.read_bytes()
    manifest = prepare_penn_fudan(dataset_root, seed=42)
    assert manifest["counts"]["instances"] == 20
    assert manifest["counts"]["images"] == 10
    assert image_path.read_bytes() == before
    manifest_path = dataset_root / "processed" / "penn_fudan" / "splits.json"
    manifest_bytes = manifest_path.read_bytes()
    with pytest.raises(ValueError, match="preserved"):
        prepare_penn_fudan(dataset_root, seed=43)
    assert manifest_path.read_bytes() == manifest_bytes


def test_prepare_installs_existing_archive_without_network(
    dataset_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    install_root = tmp_path / "installed"
    (install_root / "raw").mkdir(parents=True)
    archive = install_root / "raw" / "PennFudanPed.zip"
    source_root = dataset_root / "raw"
    with zipfile.ZipFile(archive, "w") as zipped:
        for file in (source_root / "PennFudanPed").rglob("*.png"):
            zipped.write(file, file.relative_to(source_root).as_posix())
    archive_before = archive.read_bytes()

    def unexpected_download(*args, **kwargs):
        pytest.fail("An existing archive must be reused without downloading.")

    monkeypatch.setattr("camouflage.data._download", unexpected_download)
    manifest = prepare_penn_fudan(install_root)
    assert manifest["counts"]["images"] == 10
    assert len(manifest["archive_sha256"]) == 64
    assert len(PennFudanDataset(install_root, split="test")) == 2
    assert not list((install_root / "raw").glob("penn-fudan-*"))
    assert archive.read_bytes() == archive_before
    assert prepare_penn_fudan(install_root) == manifest
    assert archive.read_bytes() == archive_before


def test_letterbox_keeps_boxes_masks_and_quads_in_same_coordinates(dataset_root: Path):
    sample = PennFudanDataset(dataset_root, image_size=64)[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["image"].dtype == torch.float32
    assert sample["image"].min() >= 0 and sample["image"].max() <= 1
    assert sample["masks"].shape == (2, 64, 64)
    assert sample["masks"].dtype == torch.bool
    assert sample["object_ids"].tolist() == [1, 3]
    assert sample["original_size"] == (40, 80)
    assert sample["padding_xy"] == (0, 16)
    torch.testing.assert_close(
        sample["boxes"], torch.tensor([[6.4, 19.2, 19.2, 44.8], [40.0, 24.0, 56.0, 40.0]])
    )
    torch.testing.assert_close(
        sample["quads"], sample["original_quads"] * 0.8 + torch.tensor([0, 16])
    )
    assert not sample["masks"][:, :16].any()
    assert not sample["masks"][:, 48:].any()
    for mask, box in zip(sample["masks"], sample["boxes"]):
        yy, xx = mask.nonzero(as_tuple=True)
        raster_box = torch.tensor([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1]).float()
        assert torch.max(torch.abs(raster_box - box)) <= 1


def test_manual_quad_transforms_and_fallback_remains_explicit(dataset_root: Path):
    image_id = PennFudanDataset(dataset_root)[0]["image_id"]
    annotations = dataset_root / "quads.json"
    original = [[10, 8], [20, 8], [20, 24], [10, 24]]
    annotations.write_text(json.dumps({image_id: {"1": original}}), encoding="utf-8")
    sample = PennFudanDataset(dataset_root, image_size=64, annotations_path=annotations)[0]
    assert sample["quad_sources"] == ["manual_quad", "bbox_torso_heuristic"]
    torch.testing.assert_close(
        sample["quads"][0], torch.tensor(original).float() * 0.8 + torch.tensor([0, 16])
    )


def test_invalid_manual_quad_rejected(dataset_root: Path):
    image_id = PennFudanDataset(dataset_root)[0]["image_id"]
    annotations = dataset_root / "quads.json"
    annotations.write_text(
        json.dumps({image_id: {"1": [[10, 8], [20, 24], [20, 8], [10, 24]]}}), encoding="utf-8"
    )
    dataset = PennFudanDataset(dataset_root, annotations_path=annotations)
    with pytest.raises(ValueError, match="convex"):
        dataset[0]


@pytest.mark.parametrize(
    "unsafe_name", ["../outside.txt", "/absolute.txt", "C:/escape.txt", "folder\\..\\escape.txt"]
)
def test_archive_traversal_is_rejected_before_any_file_written(tmp_path: Path, unsafe_name: str):
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("safe.txt", "safe")
        zipped.writestr(unsafe_name, "unsafe")
    destination = tmp_path / "extracted"
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract_zip(archive, destination)
    assert not (destination / "safe.txt").exists()


def test_archive_symlinks_are_rejected(tmp_path: Path):
    archive = tmp_path / "dataset.zip"
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr(info, "../../outside")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract_zip(archive, tmp_path / "extracted")


def test_modified_manifest_cannot_leak_images_between_splits(dataset_root: Path):
    manifest_path = dataset_root / "processed" / "penn_fudan" / "splits.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["splits"]["val"].append(manifest["splits"]["train"][0])
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        PennFudanDataset(dataset_root)
