"""Coverage and actual optimizer/RNG continuation at an epoch boundary."""

import random

import numpy as np
import pytest
import torch

from camouflage.tcega_epochs import epoch_batches, restore_checkpoint, save_checkpoint


def test_epoch_visits_all_614_images_once_and_keeps_partial_batch():
    batches = epoch_batches(614, 8, 42, "generator", 1)
    assert len(batches) == 77 and len(batches[-1]) == 6
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(614))
    assert batches == epoch_batches(614, 8, 42, "generator", 1)
    assert batches != epoch_batches(614, 8, 42, "generator", 2)
    assert batches != epoch_batches(614, 8, 42, "latent", 1)
    assert epoch_batches(1, 8, 42, "generator", 1) == [[0]]


def test_epoch_checkpoint_continues_adam_scheduler_and_rng(tmp_path):
    torch.manual_seed(123)
    gan = torch.nn.Linear(2, 2).requires_grad_(False)
    z = torch.randn(1, 2, requires_grad=True)
    optimizer = torch.optim.Adam([z], lr=0.03, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0)
    identity = {"data": "unchanged", "batch": 8}

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = (gan(z + torch.randn_like(z)) ** 2).sum()
        loss.backward()
        optimizer.step()
        scheduler.step(float(loss.detach()))

    update()
    path = tmp_path / "latent.pt"
    save_checkpoint(path, gan, z, [optimizer], scheduler, "latent", 1, 77, identity)
    expected_random = (random.random(), np.random.random())
    update()
    expected_z, expected_lr = z.detach().clone(), optimizer.param_groups[0]["lr"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    assert restore_checkpoint(saved, identity, gan, z, [optimizer], scheduler) == (1, 77)
    assert (random.random(), np.random.random()) == expected_random
    update()
    torch.testing.assert_close(z, expected_z, rtol=0, atol=0)
    assert optimizer.param_groups[0]["lr"] == expected_lr
    with pytest.raises(ValueError, match="mismatch"):
        restore_checkpoint(saved, {"data": "changed"}, gan, z, [optimizer], scheduler)


def test_epoch_checkpoint_rejects_old_smoke_format(tmp_path):
    gan = torch.nn.Linear(2, 2)
    with pytest.raises(ValueError, match="mismatch"):
        restore_checkpoint({"format_version": 1}, {}, gan, None, [], None)
