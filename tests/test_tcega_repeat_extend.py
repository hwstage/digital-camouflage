import copy

import pytest
import torch

from camouflage.tcega_repeat_extend import restore_joint
from camouflage.tcega_training import rng_state
from camouflage.tcega_validation import EarlyStopping


class ToyGAN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.G = torch.nn.Linear(3, 3)
        self.D = torch.nn.Linear(3, 1)


def test_resume_preserves_adam_moments_and_matches_next_update():
    torch.manual_seed(1)
    gan = ToyGAN().eval()
    gan.D.requires_grad_(False)
    z = torch.rand(2, 3, requires_grad=True)
    opt = torch.optim.Adam(
        [{"params": gan.G.parameters(), "lr": 1e-7}, {"params": [z], "lr": 0.0003}], amsgrad=True
    )
    gan.G(z).square().mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    checkpoint = {
        "format": "tcega_repeat_joint_v1",
        "completed_epoch": 200,
        "gan": copy.deepcopy(gan.state_dict()),
        "latent": z.detach().clone(),
        "optimizer": copy.deepcopy(opt.state_dict()),
        "rng": rng_state(),
    }
    restored = ToyGAN()
    rz, ropt = restore_joint(checkpoint, restored, torch.device("cpu"))
    assert [g["lr"] for g in ropt.param_groups] == [1e-7, 0.0003]
    for net, latent, optimizer in [(gan, z, opt), (restored, rz, ropt)]:
        net.G(latent).square().mean().backward()
        optimizer.step()
    assert torch.equal(z, rz)
    assert all(torch.equal(p, q) for p, q in zip(gan.parameters(), restored.parameters()))
    assert all(not p.requires_grad for p in restored.D.parameters())
    assert all(p.requires_grad for p in restored.G.parameters())


def test_continuation_patience_includes_epoch_200_and_counts_epochs():
    stop = EarlyStopping(100, 0.0001)
    assert stop.update(200, 0.7) == (True, False)
    for epoch in range(210, 300, 10):
        assert stop.update(epoch, 0.69995) == (False, False)
    assert stop.update(300, 0.69995) == (False, True)
    assert stop.best_epoch == 200


def test_incorrect_parent_epoch_rejected():
    with pytest.raises(ValueError, match="200-epoch"):
        restore_joint(
            {"format": "tcega_repeat_joint_v1", "completed_epoch": 199},
            ToyGAN(),
            torch.device("cpu"),
        )
