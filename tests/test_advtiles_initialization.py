import pytest
import torch

from camouflage.advtiles_initialization import check_device_textures, verify_initial_textures
from test_advtiles_crossbreed_joint import fixture


def test_cpu_equivalence_check_preserves_parameters_and_rng():
    _, frozen, joint = fixture()
    before = {k: v.clone() for k, v in joint.state_dict().items()}
    rng = torch.get_rng_state().clone()
    result = verify_initial_textures(joint, frozen)
    assert result["cpu_initial_textures_exact"]
    assert result["max_abs_texture_error"] == [0.0, 0.0]
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in joint.state_dict().items())


def test_small_actual_input_corruption_is_rejected_even_with_device_tolerance():
    _, frozen, joint = fixture()
    with torch.no_grad():
        frozen.banks.add_(1e-6)
    with pytest.raises(AssertionError):
        verify_initial_textures(joint, frozen)


def test_device_bound_accepts_measured_roundoff_but_rejects_larger_errors():
    expected = [torch.zeros(2)]
    check_device_textures([torch.tensor([1.1429191e-5, 0.0])], expected)
    with pytest.raises(AssertionError):
        check_device_textures([torch.tensor([2.1e-5, 0.0])], expected)
    with pytest.raises(AssertionError):
        check_device_textures([torch.tensor([float("nan"), 0.0])], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_device_check_keeps_cuda_rng_and_cpu_equivalence():
    _, frozen, joint = fixture()
    joint.cuda()
    frozen.cuda()
    rng = torch.cuda.get_rng_state().clone()
    result = verify_initial_textures(joint, frozen)
    assert result["cpu_initial_textures_exact"]
    assert torch.equal(torch.cuda.get_rng_state(), rng)
