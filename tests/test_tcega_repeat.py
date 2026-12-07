import pytest
import torch

from camouflage.tcega_color import ColorGenerator, rng_digest
from camouflage.tcega_repeat import repeat_fixed_canvas


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_fixed_canvas_with_nondivisible_dimensions_and_mean_preservation(n):
    x = torch.rand(2, 3, 21, 25)
    original = x.clone()
    before = rng_digest()
    result = repeat_fixed_canvas(x, n)
    assert result.shape == x.shape and torch.equal(x, original)
    assert torch.allclose(result.mean((-1, -2)), x.mean((-1, -2)), atol=1e-6)
    assert result.min() >= 0 and result.max() <= 1
    assert before == rng_digest()
    if n == 1:
        assert torch.equal(result, x)


def test_two_by_two_repeats_preserve_known_quadrants():
    tile = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.25, 0.25, 0.75, 0.75],
            [0.25, 0.25, 0.75, 0.75],
        ]
    )
    x = tile.expand(1, 3, 4, 4)
    expected = torch.tensor([[0.0, 1.0], [0.25, 0.75]]).repeat(2, 2)
    assert torch.equal(repeat_fixed_canvas(x, 2), expected.expand_as(x))


def test_shared_wrapper_accepts_transform_and_rejects_canvas_changes():
    class Generator:
        def generate(self, z):
            return z

    x = torch.full((1, 3, 6, 7), 0.5)
    wrapper = ColorGenerator(Generator(), "repeat", lambda p, _: repeat_fixed_canvas(p, 2))
    assert torch.equal(wrapper.generate(x), x) and len(wrapper.trace) == 1
    invalid = ColorGenerator(Generator(), "invalid", lambda p, _: p[..., :-1])
    with pytest.raises(ValueError, match="dimensions"):
        invalid.generate(x)


@pytest.mark.parametrize("n", [2, 4])
def test_repeat_backward_matches_numerical_gradient(n):
    x = torch.rand(1, 3, 5, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p: repeat_fixed_canvas(p, n), (x,), fast_mode=True)
