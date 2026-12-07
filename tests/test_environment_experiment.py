import json
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from camouflage.config import file_sha256
from camouflage.environment_data import extract_zip, frame, opedd_boxes, verify_manifest
from camouflage.environment_experiment import batches_for_epoch, shuffle_blocks, metric_report
from camouflage import environment_queue
from camouflage.environment_report import aggregate


def polygon(identifier, points):
    return {
        "shape_attributes": {
            "name": "polygon",
            "all_points_x": [p[0] for p in points],
            "all_points_y": [p[1] for p in points],
        },
        "region_attributes": {"Person_id": str(identifier)},
    }


def test_opedd_union_negative_holes_and_id_zero():
    regions = [
        polygon(0, [(0, 0), (4, 0), (4, 4), (0, 4)]),
        polygon(0, [(7, 7), (9, 7), (9, 9), (7, 9)]),
        polygon(-1, [(0, 0), (1, 0), (1, 9), (0, 9)]),
        polygon(1, [(2, 2), (6, 2), (6, 6), (2, 6)]),
    ]
    assert opedd_boxes(regions, (10, 10)) == [[2, 0, 9, 9], [2, 2, 6, 6]]
    assert opedd_boxes([], (10, 10)) == []


def test_framing_odd_padding_alignment():
    image = Image.new("RGB", (9, 4), "white")
    framed, boxes, labels = frame(image, [[0, 0, 9, 4]])
    assert framed.size == (416, 416)
    np.testing.assert_allclose(boxes, [[0, 2 * 416 / 9, 416, 6 * 416 / 9]])
    np.testing.assert_allclose(labels[0], [0, 0.5, 4 / 9, 1, 4 / 9])
    with pytest.raises(ValueError):
        frame(image, [[0, 0, 10, 4]])


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a\\b", "C:drive"])
def test_opedd_archive_rejects_unsafe_names(tmp_path, name):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as z:
        info = zipfile.ZipInfo("placeholder")
        info.filename = name
        z.writestr(info, "x")
    with pytest.raises(ValueError):
        extract_zip(archive, tmp_path / "out")


def make_manifest(tmp_path):
    records = []
    for split in ("train", "val", "test"):
        for domain in ("forest", "urban"):
            for i in range(8):
                identity = f"{split}_{domain}_{i}"
                p = tmp_path / (identity + ".png")
                p.write_text(identity)
                records.append(
                    {
                        "image_id": identity,
                        "file": p.name,
                        "domain": domain,
                        "split": split,
                        "group": split + domain,
                        "source_sha256": identity,
                        "image_sha256": file_sha256(p),
                        "labels": [[0, 0.5, 0.5, 0.2, 0.4]],
                        "manual_boxes": [[1, 2, 3, 4]],
                    }
                )
    training = {
        d: [r["image_id"] for r in records if r["split"] == "train" and r["domain"] == d]
        for d in ("forest", "urban")
    }
    training["mixed"] = training["forest"][:4] + training["urban"][:4]
    return {"records": records, "training_sets": training}


def test_manifest_checks_leakage_tampering_and_budget(tmp_path):
    manifest = make_manifest(tmp_path)
    assert verify_manifest(tmp_path, manifest)["passed"]
    manifest["records"][16]["group"] = "trainforest"
    with pytest.raises(ValueError, match="leaks"):
        verify_manifest(tmp_path, manifest)
    manifest["records"][16]["group"] = "valforest"
    manifest["training_sets"]["mixed"][0] = "test_forest_0"
    with pytest.raises(ValueError, match="training set"):
        verify_manifest(tmp_path, manifest)
    manifest["training_sets"]["mixed"][0] = "train_forest_0"
    (tmp_path / "train_forest_0.png").write_text("changed")
    with pytest.raises(ValueError, match="hash"):
        verify_manifest(tmp_path, manifest)


def test_mixed_epoch_visits_once_and_every_batch_is_balanced():
    records = [{"domain": d} for d in ("forest", "urban") for _ in range(44)]
    batches = batches_for_epoch(records, 8, 42, 1, "mixed")
    assert len(batches) == 11
    assert sorted(i for b in batches for i in b) == list(range(88))
    assert all(sum(records[i]["domain"] == "forest" for i in b) == 4 for b in batches)
    assert batches == batches_for_epoch(records, 8, 42, 1, "mixed")
    assert batches != batches_for_epoch(records, 8, 42, 2, "mixed")


def test_shuffle_preserves_rgb_pixels_not_only_channel_histograms():
    values = torch.arange(324 * 324).reshape(1, 1, 324, 324).float()
    pattern = torch.cat((values, values + 1, values + 2), dim=1)
    shuffled = shuffle_blocks(pattern, 42)
    assert not torch.equal(pattern, shuffled)
    torch.testing.assert_close(
        torch.sort(pattern[:, 0].flatten()).values, torch.sort(shuffled[:, 0].flatten()).values
    )
    assert torch.all(shuffled[:, 1] - shuffled[:, 0] == 1)
    assert torch.all(shuffled[:, 2] - shuffled[:, 0] == 2)


def test_clean_failure_excludes_already_missed_and_keeps_size_denominators():
    targets = [{"boxes": [[0, 0, 10, 50], [20, 0, 30, 150]]}]
    clean = [{"boxes": [[0, 0, 10, 50]], "scores": [0.9]}]
    patched = [{"boxes": [], "scores": []}]
    result = metric_report(clean, patched, targets)
    assert result["clean_conditioned_failure"]["denominator"] == 1
    assert result["clean_conditioned_failure"]["rate"] == 1
    assert result["size_conditioned_failure"]["large_ge128px"]["rate"] is None


def test_dependency_requires_process_exit_and_both_completed_stages(tmp_path, monkeypatch):
    dependency = {"summary": "summary.json", "pipeline_status": "pipeline.json"}
    monkeypatch.setattr(environment_queue, "process_matches", lambda d: True)
    assert not environment_queue.dependency_complete(tmp_path, dependency)
    monkeypatch.setattr(environment_queue, "process_matches", lambda d: False)
    with pytest.raises(RuntimeError, match="without completion"):
        environment_queue.dependency_complete(tmp_path, dependency)
    (tmp_path / "pipeline.json").write_text(json.dumps({"phase": "completed"}))
    summary = {
        "status": "completed",
        "all_checks_passed": True,
        "epochs": [{"stage": "generator", "epoch": 2000}],
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="stage budget"):
        environment_queue.dependency_complete(tmp_path, dependency)
    summary["epochs"].append({"stage": "latent", "epoch": 2000})
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert environment_queue.dependency_complete(tmp_path, dependency)


def test_aggregate_uses_training_seeds_not_eot_as_independent_samples(tmp_path):
    jobs = []
    for condition in ("forest", "urban", "mixed"):
        for seed in (42, 43, 44):
            name = f"{condition}_{seed}"
            folder = tmp_path / name
            folder.mkdir()
            repeats = [
                {
                    control: {
                        "AP50": 0.1 * (seed - 41),
                        "clean_conditioned_failure": {
                            "rate": None if control == "solid" else 0.1 * (seed - 41),
                            "denominator": 0 if control == "solid" else 10,
                            "numerator": seed - 41,
                        },
                    }
                    for control in ("clean", "solid", "shuffled", "learned")
                }
                for _ in range(3)
            ]
            summary = {
                "status": "completed",
                "evaluation": {"forest": repeats, "urban": repeats},
                "external_evaluation": {"forest": repeats},
            }
            (folder / "summary.json").write_text(json.dumps(summary))
            jobs.append({"id": name, "condition": condition, "seed": seed, "output": name})
    result = aggregate(tmp_path, {"jobs": jobs, "queue_directory": "queue"})
    assert result["rows"] == 36
    rows = json.loads((tmp_path / "queue/report/aggregate.json").read_text())["rows"]
    assert rows[0]["AP50"]["defined_seeds"] == 3
    assert rows[0]["AP50"]["mean"] == pytest.approx(0.2)
    assert rows[0]["AP50"]["std_across_training_seeds"] == pytest.approx(0.1)
    assert rows[1]["failure_rate"]["mean"] is None
