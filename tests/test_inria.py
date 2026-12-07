"""INRIA geometry, empty images, split integrity, and dataset identity."""

import json
from PIL import Image
import pytest
import torch

from camouflage.inria import InriaDataset, prepare_inria_splits, read_annotation
from camouflage.patch import render_patch


@pytest.fixture
def inria_root(tmp_path):
    raw = tmp_path / "raw/INRIAPerson"
    splits = {}
    for offset, split in enumerate(("Train", "Test")):
        lists = {k: [] for k in ("pos", "neg", "annotations")}
        for kind in ("pos", "neg"):
            for i in range(5):
                relative = f"{split}/{kind}/image{i}.png"
                p = raw / relative
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new(
                    "RGB", (80, 40), (10 + offset * 100 + i, 40 if kind == "pos" else 100, 20)
                ).save(p)
                lists[kind].append(relative)
                if kind == "pos":
                    annotation = f"{split}/annotations/image{i}.txt"
                    p = raw / annotation
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(
                        f'Image filename : "{relative}"\nObjects with ground truth : 2\n'
                        "Bounding box for object 1 : (10, 4) - (30, 36)\n"
                        "Bounding box for object 2 : (50, 10) - (70, 30)\n",
                        encoding="latin1",
                    )
                    lists["annotations"].append(annotation)
        splits[split.lower()] = {"lists": lists}
    manifest = tmp_path / "processed/inria/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"splits": splits}), encoding="utf-8")
    return tmp_path


def test_development_split_preserved_disjoint_and_grouped(inria_root):
    raw = inria_root / "raw/INRIAPerson"
    (raw / "Train/neg/image1.png").write_bytes((raw / "Train/neg/image0.png").read_bytes())
    first = prepare_inria_splits(inria_root)
    assert first == prepare_inria_splits(inria_root)
    train = sum(first["splits"]["train"].values(), [])
    val = sum(first["splits"]["val"].values(), [])
    assert set(train).isdisjoint(val)
    assert len(first["audit"]["duplicate_train_groups"]) == 1
    pair = {"Train/neg/image0.png", "Train/neg/image1.png"}
    assert pair <= set(train) or pair <= set(val)
    with pytest.raises(ValueError, match="preserved"):
        prepare_inria_splits(inria_root, seed=43)


def test_manual_gt_geometry_and_no_fabricated_mask(inria_root):
    sample = InriaDataset(inria_root, protocol="official", image_size=64)[0]
    assert sample["masks"] is None
    assert sample["mask_source"] == "none_bbox_quad_only"
    assert sample["annotation_source"] == "manual_gt"
    torch.testing.assert_close(
        sample["boxes"], torch.tensor([[8.0, 19.2, 24.0, 44.8], [40.0, 24.0, 56.0, 40.0]])
    )
    torch.testing.assert_close(
        sample["quads"], sample["original_quads"] * 0.8 + torch.tensor([0, 16])
    )
    reconstructed = (sample["boxes"] - torch.tensor([0, 16, 0, 16])) / 0.8
    torch.testing.assert_close(reconstructed, sample["original_boxes"])


def test_negative_and_positive_compositing(inria_root):
    dataset = InriaDataset(inria_root, protocol="official", include_negatives=True, image_size=64)
    negative = next(dataset[i] for i in range(len(dataset)) if "/neg/" in dataset.paths[i])
    positive = next(dataset[i] for i in range(len(dataset)) if "/pos/" in dataset.paths[i])
    assert negative["boxes"].shape == (0, 4)
    pattern = torch.full((3, 16, 16), 0.5, requires_grad=True)
    out, coverage, meta = render_patch(negative["image"][None], pattern, [negative], min_box_size=0)
    assert torch.equal(out[0], negative["image"])
    assert coverage.sum() == 0 and meta[0]["applied_indices"] == []
    out, coverage, meta = render_patch(positive["image"][None], pattern, [positive], min_box_size=0)
    out.sum().backward()
    assert torch.isfinite(pattern.grad).all() and pattern.grad.abs().sum() > 0
    assert meta[0]["applied_indices"] == [0, 1]
    outside = coverage[0].expand(3, -1, -1) == 0
    assert torch.equal(out[0][outside], positive["image"][outside])


def test_annotation_count_mismatch_rejected(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text('Image filename : "Train/pos/a.png"\nObjects with ground truth : 1\n')
    with pytest.raises(ValueError, match="Invalid INRIA annotation"):
        read_annotation(p)


def test_official_has_no_val_and_modified_dev_overlap_rejected(inria_root):
    with pytest.raises(ValueError, match="no validation"):
        InriaDataset(inria_root, protocol="official", split="val")
    manifest = prepare_inria_splits(inria_root)
    manifest["splits"]["val"]["pos"].append(manifest["splits"]["train"]["pos"][0])
    p = inria_root / "processed/inria/development-splits.json"
    p.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        InriaDataset(inria_root)
