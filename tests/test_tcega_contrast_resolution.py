import pytest
import torch

from camouflage.tcega_contrast_resolution import CONDITIONS, contrast, resolution, transform_pattern


def test_contrast_mean_control_and_amplitude():
    x = torch.linspace(0.2, 0.8, 81).reshape(1, 1, 9, 9).repeat(1, 3, 1, 1)
    mean = x.mean((-2, -1), keepdim=True)
    assert contrast(x, 1) is x
    torch.testing.assert_close(contrast(x, 0), mean.expand_as(x))
    torch.testing.assert_close(contrast(x, 0.5) - mean, (x - mean) * 0.5)
    assert contrast(x, 2).min() == 0 and contrast(x, 2).max() == 1


def test_area_downsample_removes_high_frequency_without_repetition():
    x = (
        (torch.arange(8)[:, None] + torch.arange(8)[None, :])
        .remainder(2)
        .float()[None, None]
        .repeat(1, 3, 1, 1)
    )
    assert resolution(x, 8) is x
    torch.testing.assert_close(resolution(x, 4), torch.full_like(x, 0.5))
    with pytest.raises(ValueError):
        resolution(x, 9)


def test_conditions_preserve_canvas_input_and_rng():
    x = torch.rand(2, 3, 324, 324)
    original, rng = x.clone(), torch.get_rng_state().clone()
    assert len(CONDITIONS) == 11
    for condition in CONDITIONS:
        y = transform_pattern(x, condition)
        assert y.shape == x.shape and torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
    assert torch.equal(x, original) and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("factor", [-1.0, float("nan"), float("inf")])
def test_invalid_contrast_rejected(factor):
    with pytest.raises(ValueError):
        contrast(torch.zeros(1, 3, 8, 8), factor)
