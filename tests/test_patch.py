from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from camouflage.patch import (
    DigitalCamouflagePatch,
    EOTConfig,
    baseline_pattern,
    parse_palette,
    render_patch,
)


def square_target(start=8.0, end=23.0, size=32):
    return {
        "boxes": torch.tensor([[0.0, 0.0, float(size), float(size)]]),
        "quads": torch.tensor([[[start, start], [end, start], [end, end], [start, end]]]),
        "image_id": "test",
    }


def test_hard_export_has_only_palette_colors_and_keeps_gradient(tmp_path: Path):
    patch = DigitalCamouflagePatch(grid_size=4, patch_size=16, seed=9)
    output = patch(hard=True)
    # A directional objective prevents palette/softmax symmetry from hiding a
    # disconnected straight-through path.
    output[0].sum().backward()
    assert patch.logits.grad is not None
    assert torch.isfinite(patch.logits.grad).all()
    assert patch.logits.grad.abs().sum() > 0
    path = patch.export_png(tmp_path / "pattern.png")
    exported = np.asarray(Image.open(path).convert("RGB"))
    expected = {tuple(color) for color in patch.palette.mul(255).round().byte().numpy()}
    actual = {tuple(color) for color in exported.reshape(-1, 3)}
    assert actual <= expected
    assert output.shape == (3, 16, 16)
    assert torch.equal(patch(hard=True), patch(hard=True))


def test_render_gradient_and_mask_intersection_preserve_background():
    image = torch.rand(1, 3, 32, 32)
    patch = DigitalCamouflagePatch(grid_size=4, patch_size=16)
    target = square_target()
    mask = torch.zeros(1, 32, 32, dtype=torch.bool)
    mask[:, :, 16:] = True  # deliberately remove the left half of the quad
    target["masks"] = mask
    result, coverage, metadata = render_patch(image, patch(hard=True), [target])
    outside = (coverage == 0).expand_as(image)
    assert torch.equal(result[outside], image[outside])
    assert coverage[0, 0, :, :16].count_nonzero() == 0
    assert coverage.sum() > 0
    result[:, 0].sum().backward()
    assert patch.logits.grad is not None
    assert patch.logits.grad.abs().sum() > 0
    assert metadata[0]["applied_indices"] == [0]


def test_identity_homography_reconstructs_pattern():
    image = torch.zeros(1, 3, 16, 16)
    pattern = torch.rand(3, 16, 16)
    target = square_target(start=0, end=15, size=16)
    result, coverage, _ = render_patch(image, pattern, [target], min_box_size=0)
    assert torch.allclose(result[0], pattern, atol=2e-5)
    assert torch.allclose(coverage, torch.ones_like(coverage), atol=2e-5)


def test_soft_boundary_has_no_double_alpha_darkening():
    image = torch.ones(1, 3, 32, 32)
    pattern = torch.ones(3, 8, 8)
    target = square_target(start=8.35, end=22.15)
    result, coverage, _ = render_patch(image, pattern, [target])
    assert ((coverage > 0) & (coverage < 1)).any()
    assert torch.allclose(result, image, atol=2e-6)


def test_baselines_use_same_geometry_and_reproducible_eot():
    image = torch.zeros(1, 3, 32, 32)
    target = square_target()
    transforms = EOTConfig(rotation_degrees=9, scale_range=(0.9, 1.1), brightness=0.1)
    coverage_list = []
    for kind in ("solid", "random", "camo"):
        pattern = baseline_pattern(kind, grid_size=4, patch_size=16)
        _, coverage, _ = render_patch(
            image,
            pattern,
            [target],
            transforms=transforms,
            generator=torch.Generator().manual_seed(12),
        )
        coverage_list.append(coverage)
    assert all(torch.equal(coverage_list[0], coverage) for coverage in coverage_list[1:])


def test_overlapping_objects_use_alpha_over_union():
    image = torch.zeros(1, 3, 16, 16)
    pattern = torch.ones(3, 16, 16)
    target = square_target(start=0, end=15, size=16)
    target["boxes"] = target["boxes"].repeat(2, 1)
    target["quads"] = target["quads"].repeat(2, 1, 1)
    result, coverage, meta = render_patch(image, pattern, [target], opacity=0.5, min_box_size=0)
    # Two half-opacity layers cover 1 - (1 - .5)^2 = .75, not 1.0.
    assert torch.allclose(coverage, torch.full_like(coverage, 0.75), atol=2e-5)
    assert torch.allclose(result, torch.full_like(result, 0.75), atol=2e-5)
    assert meta[0]["applied_indices"] == [0, 1]


def test_empty_and_invalid_targets_are_recorded_without_changing_image():
    image = torch.rand(2, 3, 32, 32)
    pattern = torch.ones(3, 8, 8)
    empty = {"boxes": torch.empty(0, 4)}
    crossed = square_target()
    crossed["quads"] = crossed["quads"][:, [0, 2, 1, 3]]
    result, coverage, meta = render_patch(image, pattern, [empty, crossed])
    assert torch.equal(result, image)
    assert coverage.sum() == 0
    assert meta[0]["applied_indices"] == []
    assert meta[1]["skipped"] == [{"index": 0, "reason": "invalid_quad"}]


def test_invalid_values_fail_early():
    with pytest.raises(ValueError):
        parse_palette(["#xyzxyz"])
    with pytest.raises(ValueError):
        EOTConfig(scale_range=(1.1, 0.9))
    with pytest.raises(ValueError):
        DigitalCamouflagePatch()(temperature=0)


def test_palette_distinguishes_dark_byte_colors_from_normalized_floats():
    palette = parse_palette([[0, 1, 0], [0.0, 1.0, 0.0]])
    assert palette[0, 1].item() == pytest.approx(1 / 255)
    assert palette[1, 1].item() == 1.0
