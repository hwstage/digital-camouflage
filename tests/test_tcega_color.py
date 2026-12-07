import pytest
import torch

from camouflage.tcega_color import CONDITIONS, adjust_pattern, rng_digest


def test_color_controls_preserve_geometry_input_and_random_stream():
    x = torch.rand(2, 3, 9, 13)
    before = x.clone()
    state = rng_digest()
    for name in CONDITIONS:
        y = adjust_pattern(x, name)
        assert y.shape == x.shape and y.dtype == x.dtype
        assert torch.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
        assert torch.equal(x, before)
        assert rng_digest() == state
    assert torch.equal(adjust_pattern(x, "original"), x)


@pytest.mark.parametrize(
    "name,expected", [("hue_plus36", [1.0, 0.6, 0.0]), ("hue_minus36", [1.0, 0.0, 0.6])]
)
def test_known_hue_rotation_of_red(name, expected):
    red = torch.tensor([1.0, 0.0, 0.0]).reshape(1, 3, 1, 1)
    assert torch.allclose(adjust_pattern(red, name).flatten(), torch.tensor(expected), atol=1e-6)


def test_grayscale_is_achromatic_and_brightness_clips():
    x = torch.tensor([1.0, 0.5, 0.0]).reshape(1, 3, 1, 1)
    gray = adjust_pattern(x, "grayscale")
    assert torch.equal(gray[:, 0], gray[:, 1]) and torch.equal(gray[:, 1], gray[:, 2])
    assert torch.allclose(
        adjust_pattern(x, "brightness_1p3").flatten(), torch.tensor([1.0, 0.65, 0.0])
    )
