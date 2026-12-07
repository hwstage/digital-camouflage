"""Verify semantic initialization exactly on CPU before allowing CUDA FP32 drift."""

import copy

import torch

CUDA_TEXTURE_ATOL = 2e-5


def check_device_textures(new, old, atol=CUDA_TEXTURE_ATOL):
    if len(new) != len(old):
        raise ValueError("Texture count mismatch")
    for actual, expected in zip(new, old):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
    return [float((a - b).abs().max()) for a, b in zip(new, old)]


@torch.no_grad()
def verify_initial_textures(model, reference):
    """Read-only check; no weights, RNG, loss, optimizer or training state changed.

    Frozen expert tiles were originally computed on CPU. The live shape model
    recomputes nonlinear boundaries on CUDA. Require bit-identical CPU outputs,
    then impose a separate 2e-5 absolute bound on the actual device outputs.
    """
    cpu_actual = copy.deepcopy(model).cpu()
    cpu_expected = copy.deepcopy(reference).cpu()
    actual = cpu_actual(stochastic=False)[0]
    expected = cpu_expected(stochastic=False)[0]
    check_device_textures(actual, expected, atol=0)
    device_actual = model(stochastic=False)[0]
    device_expected = reference(stochastic=False)[0]
    errors = check_device_textures(device_actual, device_expected)
    return {
        "max_abs_texture_error": errors,
        "cpu_initial_textures_exact": True,
        "initialization_guard": {
            "cpu_atol": 0,
            "cpu_rtol": 0,
            "device_atol": CUDA_TEXTURE_ATOL,
            "device_rtol": 0,
            "reason": "CPU-generated frozen tiles versus live CUDA shape evaluation",
        },
    }
