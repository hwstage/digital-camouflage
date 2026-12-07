import torch

from camouflage.advtiles import TileBank
from camouflage.advtiles_crossbreed import CrossbreedTiles
from camouflage.advtiles_crossbreed_joint import JointCrossbreedTiles


def fixture():
    torch.manual_seed(23)
    palette = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.4, 0.3], [0.4, 0.3, 0.2], [0.7, 0.7, 0.6]])
    experts = [TileBank(palette, size=8) for _ in range(3)]
    with torch.no_grad():
        for bank in experts:
            for p in bank.parameters():
                p.add_(torch.randn_like(p) * 0.3)
    layouts = [torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8, 9], [10, 11, 12]])]
    frozen = CrossbreedTiles(torch.stack([b() for b in experts]), layouts, experts[0].keys)
    return experts, frozen, JointCrossbreedTiles(experts, frozen)


def step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    textures, penalties, _ = model(0.7)
    loss = (
        sum((t * torch.linspace(0.1, 1, t.numel()).reshape_as(t)).square().mean() for t in textures)
        + 0.3 * penalties["seam"]
    )
    loss.backward()
    optimizer.step()


def test_initialization_matches_frozen_crossover_and_preserves_inputs():
    experts, frozen, joint = fixture()
    for a, b in zip(frozen(stochastic=False)[0], joint(stochastic=False)[0]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert all(torch.equal(a, b) for a, b in zip(frozen.logits, joint.logits))
    source = {name: p.detach().clone() for name, p in frozen.named_parameters()}
    shapes = [[p.detach().clone() for p in e.parameters()] for e in experts]
    buffers = joint.frozen_digest()
    step(joint, joint.optimizer())
    assert joint.frozen_digest() == buffers
    for name, p in frozen.named_parameters():
        assert torch.equal(p, source[name])
    for bank, values in zip(experts, shapes):
        assert all(torch.equal(p, q) for p, q in zip(bank.parameters(), values))


def test_both_selectors_and_all_shape_families_get_gradients_and_change():
    _, _, joint = fixture()
    before = {name: p.detach().clone() for name, p in joint.named_parameters()}
    step(joint, joint.optimizer())
    assert sum(p.numel() for p in joint.experts.parameters()) == 3 * 76 * 9
    for name, p in joint.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0, name
        assert not torch.equal(p, before[name]), name
    # Shape changes are visible even with the same hard expert selection.
    for bank in joint.experts:
        rgb = bank()
        assert torch.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1


def test_joint_resume_restores_both_optimizer_groups_and_rng(tmp_path):
    from camouflage.advtiles_crossbreed_joint_train import checkpoint, restore

    _, _, joint = fixture()
    optimizer = joint.optimizer()
    step(joint, optimizer)
    checkpoint(tmp_path / "last.pt", joint, optimizer, 1, 0, 0.7, {"test": True})
    step(joint, optimizer)
    expected_rng = torch.get_rng_state().clone()
    _, _, other = fixture()
    other_optimizer = other.optimizer(0.5, 0.5)
    assert restore(tmp_path / "last.pt", other, other_optimizer, {"test": True}) == (1, 0, 0.7)
    assert [g["lr"] for g in other_optimizer.param_groups] == [0.01, 0.001]
    step(other, other_optimizer)
    assert torch.equal(expected_rng, torch.get_rng_state())
    for key, value in joint.state_dict().items():
        assert torch.equal(value, other.state_dict()[key]), key
