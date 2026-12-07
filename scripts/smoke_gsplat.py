"""Force CUDA build and verify differentiable color rendering on the actual GPU."""

import json
import torch
from gsplat import rasterization

torch.manual_seed(2)
means = torch.tensor([[0.0, 0.0, 3.0]], device="cuda")
quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda")
scales = torch.full((1, 3), 0.1, device="cuda")
opacity = torch.tensor([0.9], device="cuda")
colors = torch.tensor([[0.8, 0.3, 0.1]], device="cuda", requires_grad=True)
view = torch.eye(4, device="cuda")[None]
K = torch.tensor([[[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]]], device="cuda")
rgb, alpha, _ = rasterization(means, quats, scales, opacity, colors, view, K, 64, 64, packed=False)
rgb.sum().backward()
assert colors.grad is not None and torch.isfinite(colors.grad).all() and colors.grad.norm() > 0
print(
    json.dumps(
        {
            "shape": list(rgb.shape),
            "alpha_max": float(alpha.max()),
            "color_gradient": colors.grad.tolist(),
            "gpu": torch.cuda.get_device_name(),
            "capability": torch.cuda.get_device_capability(),
        }
    )
)
