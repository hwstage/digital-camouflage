import pytest
import torch
import torch.nn.functional as F

from camouflage.advtiles import compose, edge_catalog
from camouflage.advtiles_crossbreed import CrossbreedTiles, FixedExpertMap


def fixture_model():
    generator = torch.Generator().manual_seed(7)
    banks = torch.rand(3, 76, 3, 8, 8, generator=generator)
    layouts = [torch.tensor([[0, 1, 20], [30, 40, 75]]), torch.tensor([[10, 11], [12, 13]])]
    return CrossbreedTiles(banks, layouts, edge_catalog(), 42)


def test_same_key_cells_and_single_expert_exact_composition():
    model = fixture_model()
    for expert in range(3):
        result = FixedExpertMap(model, model.expert_maps(expert))(stochastic=False)[0]
        for i, texture in enumerate(result):
            layout = getattr(model, f"layout_{i}")
            expected = compose(model.banks[expert], F.one_hot(layout, 76).permute(2, 0, 1).float())
            assert torch.equal(texture, expected)


def test_hard_selection_has_no_rgb_blend_and_exposes_only_selectors():
    model = fixture_model()
    frozen = model.frozen_digest()
    textures, _, _ = model(stochastic=False)
    for i, texture in enumerate(textures):
        layout = getattr(model, f"layout_{i}")
        ids = model.logits[i].argmax(0)
        for y in range(layout.shape[0]):
            for x in range(layout.shape[1]):
                torch.testing.assert_close(
                    texture[:, y * 8 : (y + 1) * 8, x * 8 : (x + 1) * 8],
                    model.banks[ids[y, x], layout[y, x]],
                )
    assert set(dict(model.named_parameters())) == {"logits.0", "logits.1"}
    loss = sum((t * torch.linspace(0.1, 1, t.numel()).reshape_as(t)).mean() for t in textures)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in model.parameters()
    )
    assert all(not b.requires_grad for b in model.buffers())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    optimizer.step()
    assert frozen == model.frozen_digest()


def test_initial_random_control_matches_initial_model_and_does_not_consume_rng():
    model = fixture_model()
    state = torch.get_rng_state().clone()
    for actual, expected in zip(model.expert_maps("random", 42), model.expert_maps("learned")):
        assert torch.equal(actual, expected)
    assert torch.equal(state, torch.get_rng_state())
    assert any(
        not torch.equal(a, b)
        for a, b in zip(model.expert_maps("random", 42), model.expert_maps("random", 43))
    )


def test_key_regularizers_constant_but_seam_has_gradient():
    model = fixture_model()
    _, first, _ = model(stochastic=False)
    first["seam"].backward()
    assert all(p.grad.norm() > 0 for p in model.parameters())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    _, second, _ = model(stochastic=False)
    assert first["edge"] == second["edge"] and first["diversity"] == second["diversity"]


def test_checkpoint_resume_reproduces_next_optimizer_step(tmp_path):
    from camouflage.advtiles_crossbreed_train import checkpoint, restore

    model = fixture_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    def step(net, opt):
        opt.zero_grad(set_to_none=True)
        textures, penalties, _ = net(0.8)
        loss = sum(t.square().mean() for t in textures) + 0.3 * penalties["seam"]
        loss.backward()
        opt.step()

    step(model, optimizer)
    checkpoint(tmp_path / "last.pt", model, optimizer, 1, 0, 0.7, {"test": True})
    step(model, optimizer)
    expected_rng = torch.get_rng_state().clone()
    other = fixture_model()
    other_optimizer = torch.optim.AdamW(other.parameters(), lr=0.2)
    assert restore(tmp_path / "last.pt", other, other_optimizer, {"test": True}) == (1, 0, 0.7)
    step(other, other_optimizer)
    assert torch.equal(expected_rng, torch.get_rng_state())
    for key, value in model.state_dict().items():
        assert torch.equal(value, other.state_dict()[key])


def test_invalid_expert_map_rejected():
    model = fixture_model()
    maps = model.expert_maps(0)
    maps[0][0, 0] = 3
    with pytest.raises(ValueError):
        model(expert_maps=maps)
