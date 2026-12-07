from types import SimpleNamespace

import pytest
import torch

from camouflage.tcega_repeat import repeat_fixed_canvas
from camouflage.tcega_repeat_joint import checked_joint_step


@pytest.mark.parametrize("repeats", [2, 4])
def test_joint_update_changes_g_and_z_but_preserves_frozen_networks_and_bn(repeats):
    torch.manual_seed(12)
    gan = SimpleNamespace(
        G=torch.nn.Sequential(
            torch.nn.Conv2d(3, 3, 1), torch.nn.BatchNorm2d(3), torch.nn.Sigmoid()
        ).eval(),
        D=torch.nn.Linear(3, 1).requires_grad_(False),
    )
    detector = torch.nn.Conv2d(3, 1, 1).requires_grad_(False)
    z = torch.rand(1, 3, 12, 12, requires_grad=True)
    original = {k: v.clone() for k, v in gan.G.state_dict().items()}
    old_z = z.detach().clone()
    frozen = {k: v.clone() for k, v in detector.state_dict().items()}
    optimizer = torch.optim.Adam(
        [{"params": gan.G.parameters(), "lr": 1e-5}, {"params": [z], "lr": 0.03}], amsgrad=True
    )
    loss = detector(repeat_fixed_canvas(gan.G(z), repeats)).square().mean()
    norms = checked_joint_step(loss, gan, z, detector, optimizer)
    assert all(n > 0 for n in norms)
    assert not torch.equal(z, old_z)
    assert any(not torch.equal(p, original[k]) for k, p in gan.G.named_parameters())
    assert all(torch.equal(v, original[k]) for k, v in gan.G.named_buffers())
    assert all(torch.equal(v, frozen[k]) for k, v in detector.state_dict().items())
    assert all(p.grad is None for net in [gan.D, detector] for p in net.parameters())


def test_bad_generator_gradient_prevents_both_optimizer_updates():
    gan = SimpleNamespace(G=torch.nn.Conv2d(3, 3, 1), D=torch.nn.Linear(3, 1).requires_grad_(False))
    model = torch.nn.Linear(3, 1).requires_grad_(False)
    z = torch.rand(1, 3, 2, 2, requires_grad=True)
    original = [p.clone() for p in gan.G.parameters()] + [z.clone()]
    optimizer = torch.optim.Adam(list(gan.G.parameters()) + [z], lr=0.01)
    gan.G.weight.register_hook(lambda grad: grad * float("nan"))
    with pytest.raises(RuntimeError, match="Non-finite/missing"):
        checked_joint_step(gan.G(z).mean(), gan, z, model, optimizer)
    assert all(torch.equal(p, q) for p, q in zip(list(gan.G.parameters()) + [z], original))
