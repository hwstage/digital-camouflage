import torch
import pytest

from camouflage.pattern_sensitivity import (
    CONDITIONS,
    transform_tensor,
    transform_textures,
    transform_images,
)
from camouflage.pattern_sensitivity_eval import metrics, scenes, matched_scores


def test_identity_exact_and_no_randomness():
    image = torch.rand(3, 48, 112)
    rng = torch.random.get_rng_state().clone()
    assert transform_textures([image], "original")[0] is image
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_transforms_keep_canvas_finite_and_do_not_mutate(condition):
    image = torch.linspace(0, 1, 3 * 48 * 112).reshape(3, 48, 112)
    before = image.clone()
    rng = torch.random.get_rng_state().clone()
    output = transform_tensor(image, CONDITIONS[condition])
    assert output.shape == image.shape
    assert torch.isfinite(output).all() and output.min() >= 0 and output.max() <= 1
    assert torch.equal(image, before)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_domains_and_grayscale():
    image = torch.rand(3, 48, 112)
    assert transform_textures([image], "image_jpeg_20")[0] is image
    batch = image[None]
    assert transform_images(batch, "hue_0p1") is batch
    gray = transform_textures([image], "saturation_0")[0]
    assert torch.equal(gray[0], gray[1]) and torch.equal(gray[1], gray[2])


def test_clean_conditioned_metrics_ignore_clean_failures():
    result = metrics([0.9, 0.2, 0.8, 0.7], [0.1, 0.0, 0.6, 0.2], [3.0, 3.0, 4.5, 4.5])
    assert result["clean_detected"] == 3
    assert result["asr"] == 2 / 3
    assert result["by_distance"]["3.0"]["asr"] == 1
    assert result["by_distance"]["4.5"]["asr"] == 0.5
    assert result["by_distance"]["9.0"]["asr"] is None


def test_constant_texture_preserved_by_geometric_transforms():
    image = torch.full((3, 48, 112), 0.4)
    for key in ["repeat_2", "repeat_4", "rotate_30", "perspective_0p3", "resolution_16"]:
        torch.testing.assert_close(transform_textures([image], key)[0], image)


def test_subset_preserves_full_views_and_raw_control_pairing():
    full = [{"path": str(i)} for i in range(6)]
    plan = {
        "datasets": {
            "original_full": full,
            "coco_full": full,
            "coco_subset": full[:3],
            "original_subset": [full[i] for i in [4, 1]],
            "inria_raw_subset": [{"path": "raw4"}, {"path": "raw1"}],
        },
        "original_subset_indices": [4, 1],
        "views_seed": 314159,
    }
    _, original = scenes(plan, "original_full")
    _, subset = scenes(plan, "original_subset")
    _, raw = scenes(plan, "inria_raw_subset")
    assert subset == raw
    for key in original:
        assert subset[key] == original[key][20:25] + original[key][5:10]
    _, coco = scenes(plan, "coco_full")
    _, coco_sub = scenes(plan, "coco_subset")
    assert all(coco_sub[key] == values[:15] for key, values in coco.items())


def test_matched_confidence_ignores_background_boxes_and_empty_predictions():
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    predictions = [
        {"boxes": [[100.0, 100.0, 110.0, 110.0], [0.0, 0.0, 10.0, 10.0]], "scores": [0.99, 0.4]},
        {"boxes": [], "scores": []},
    ]
    values = matched_scores(predictions, gt)
    assert values == pytest.approx([0.4, 0.0])
