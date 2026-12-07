import torch
import torch.nn.functional as F

from camouflage.advtiles import (
    AdvTiles,
    compose,
    detection_loss,
    edge_catalog,
    regularizers,
    relaxed_assignment,
)


def test_catalog_rotation_and_coverage():
    keys = edge_catalog()
    values = {tuple(row) for row in keys.tolist()}
    assert len(values) == 76
    assert {tuple(row) for row in keys[:, [3, 2, 0, 1]].tolist()} == values
    for side in range(4):
        assert torch.equal(torch.bincount(keys[:, side]), torch.full((4,), 19))


def test_straight_through_is_hard_and_has_soft_gradient():
    logits = torch.randn(5, 2, 3, requires_grad=True)
    hard, soft = relaxed_assignment(logits, 0.8, False)
    assert torch.all((hard == 0) | (hard == 1))
    assert torch.equal(hard.sum(0), torch.ones(2, 3))
    weight = torch.randn_like(hard)
    a = torch.autograd.grad((hard * weight).sum(), logits, retain_graph=True)[0]
    b = torch.autograd.grad((soft * weight).sum(), logits)[0]
    assert torch.allclose(a, b)


def test_boundary_losses_against_explicit_pixel_definition():
    keys = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]])
    selection = torch.tensor([[0, 1, 0], [1, 0, 1]])
    assignment = F.one_hot(selection, 2).permute(2, 0, 1).float()
    tiles = torch.stack([torch.zeros(3, 4, 4), torch.ones(3, 4, 4)])
    texture = compose(tiles, assignment)
    losses = regularizers(assignment, texture, keys, 4)
    assert torch.allclose(losses["edge"], torch.tensor(1.0))
    assert torch.allclose(losses["diversity"], torch.tensor(0.0), atol=1e-7)
    assert torch.allclose(losses["seam"], torch.tensor(3.0))
    constant = assignment.clone()
    constant[0], constant[1] = 1, 0
    losses = regularizers(constant, compose(tiles, constant), keys, 4)
    assert losses["edge"] == 0 and losses["seam"] == 0
    assert torch.allclose(losses["diversity"], torch.tensor(1.0))


def test_detection_uses_max_iou_not_max_confidence_and_sums_images():
    decoded = torch.tensor(
        [[[5.0, 5.0, 10.0, 10.0, 0.5, 0.4], [5.0, 5.0, 1.0, 1.0, 0.99, 0.99]]] * 2,
        requires_grad=True,
    )
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]] * 2)
    loss, info = detection_loss(decoded, gt)
    assert torch.allclose(loss, torch.tensor(0.4))
    loss.backward()
    assert torch.all(decoded.grad[:, 1] == 0)
    assert torch.all(decoded.grad[:, 0, 4:] > 0)
    assert torch.all(info["selected_iou"] == 1)


def test_all_parameter_families_receive_texture_gradient():
    torch.manual_seed(5)
    model = AdvTiles(
        torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7], [0.1, 0.1, 0.1], [0.6, 0.3, 0.2]]),
        ((2, 3), (2, 2)),
        16,
    )
    textures, penalties, _ = model(stochastic=False)
    loss = sum((texture * torch.randn_like(texture)).mean() for texture in textures) + sum(
        penalties.values()
    )
    loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.norm() > 0, name
    assert all(not value.requires_grad for value in model.buffers())


def test_checkpoint_restores_adam_and_rng_for_next_update(tmp_path):
    from camouflage.advtiles_train import save_checkpoint, load_checkpoint
    from camouflage.tcega_validation import EarlyStopping

    palette = torch.tensor([[0.2, 0.3, 0.4], [0.5, 0.6, 0.7], [0.1, 0.1, 0.1], [0.6, 0.3, 0.2]])
    torch.manual_seed(9)
    model = AdvTiles(palette, ((2, 2), (2, 2)), 8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    stopper = EarlyStopping(100, 0.001, last_epoch=-1)
    stopper.update(0, 0.5)

    def step(net, opt):
        opt.zero_grad(set_to_none=True)
        textures, penalties, _ = net()
        loss = sum(t.square().mean() for t in textures) + sum(penalties.values())
        loss.backward()
        opt.step()

    step(model, optimizer)
    save_checkpoint(tmp_path / "state.pt", model, optimizer, 1, stopper, {"seed": 9})
    step(model, optimizer)
    restored = AdvTiles(palette, ((2, 2), (2, 2)), 8)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.8)
    restored_stopper = EarlyStopping(100, 0.001, last_epoch=-1)
    assert (
        load_checkpoint(
            tmp_path / "state.pt", restored, restored_optimizer, restored_stopper, {"seed": 9}
        )
        == 1
    )
    step(restored, restored_optimizer)
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name
    assert restored_optimizer.param_groups[0]["lr"] == 0.01
    assert restored_stopper.state_dict() == stopper.state_dict()


def test_generated_background_manifest_rejects_source_leakage(tmp_path):
    import hashlib
    import json
    import pytest
    from camouflage.advtiles_train import load_background_manifest

    groups = {}
    for split in ["train", "validation", "test"]:
        path = tmp_path / (split + ".png")
        path.write_bytes(split.encode())
        groups[split] = [
            {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_sha256": "same-source",
            }
        ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(groups))
    with pytest.raises(ValueError, match="Source leakage"):
        load_background_manifest(manifest, tmp_path)


def test_hdr_composite_respects_alpha_and_image_range():
    from camouflage.advtiles_render import composite_premultiplied

    alpha = torch.tensor([[[[0.25]]]])
    color = torch.tensor([[[[0.2, 0.1, 0.05]]]], requires_grad=True)
    background = torch.ones_like(color) * 0.8
    output = composite_premultiplied(color, alpha, torch.ones_like(color), background)
    assert torch.allclose(output, torch.tensor([[[[0.8, 0.7, 0.65]]]]))
    output.sum().backward()
    assert torch.equal(color.grad, torch.ones_like(color))
    bright = composite_premultiplied(color, alpha, torch.ones_like(color) * 10, background)
    assert torch.allclose(bright, torch.full_like(bright, 0.85))
    assert bool(((bright >= 0) & (bright <= 1)).all())


def test_distance_evaluation_pairs_background_and_all_other_views():
    from camouflage.advtiles_train import paired_distance_views

    indices, views = paired_distance_views(3, 22)
    assert indices == [0] * 5 + [1] * 5 + [2] * 5
    assert views["distance"] == [3.0, 4.5, 6.0, 7.5, 9.0] * 3
    for key, values in views.items():
        if key != "distance":
            for start in range(0, 15, 5):
                assert len(set(values[start : start + 5])) == 1
