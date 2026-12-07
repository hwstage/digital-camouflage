import torch

from camouflage.advtiles import AdvTiles
from camouflage.advtiles_crossbreed import CrossbreedTiles
from camouflage.advtiles_crossbreed_joint import JointCrossbreedTiles
from camouflage.advtiles_control import (
    build_control,
    optimizer_for,
    trainable,
    frozen_digest,
    control_loss,
)


def fixture():
    torch.manual_seed(13)
    palette = torch.tensor([[0.1, 0.1, 0.1], [0.2, 0.4, 0.3], [0.4, 0.3, 0.2], [0.7, 0.7, 0.6]])
    parents = {
        k: AdvTiles(palette, ((2, 3), (2, 2)), 8) for k in ["baseline", "near", "middle", "far"]
    }
    with torch.no_grad():
        for model in parents.values():
            for p in model.bank.parameters():
                p.add_(torch.randn_like(p) * 0.2)
            model.requires_grad_(False)
    banks = torch.stack([parents[k].bank() for k in ["near", "middle", "far"]])
    crossover = CrossbreedTiles(
        banks, [p.argmax(0) for p in parents["baseline"].logits], parents["baseline"].bank.keys
    )
    return parents, crossover


def step(model, optimizer, mode):
    optimizer.zero_grad(set_to_none=True)
    textures, penalties, _ = model(0.7)
    detection = sum(t.square().mean() for t in textures)
    loss = control_loss(mode, detection, penalties)
    loss.backward()
    optimizer.step()
    return loss.detach()


def test_baseline_restart_exact_initialization_and_parameter_updates():
    parents, crossover = fixture()
    model = build_control("baseline_restart", parents, crossover)
    initial = {k: v.clone() for k, v in parents["baseline"].state_dict().items()}
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    digest = frozen_digest(model)
    step(model, optimizer_for(model, "baseline_restart"), "baseline_restart")
    assert frozen_digest(model) == digest
    assert all(not torch.equal(p, initial[name]) for name, p in trainable(model))
    assert all(torch.equal(v, initial[k]) for k, v in parents["baseline"].state_dict().items())


def test_selection_only_exact_joint_initialization_and_matched_first_update():
    parents, crossover = fixture()
    selection = build_control("selection_continue", parents, crossover)
    joint = JointCrossbreedTiles([parents[k].bank for k in ["near", "middle", "far"]], crossover)
    assert all(torch.equal(v, joint.state_dict()[k]) for k, v in selection.state_dict().items())
    digest = frozen_digest(selection)
    assert {name for name, _ in trainable(selection)} == {"logits.0", "logits.1"}
    torch.manual_seed(500)
    a = step(selection, optimizer_for(selection, "selection_continue"), "selection_continue")
    torch.manual_seed(500)
    b = step(joint, joint.optimizer(), "selection_continue")
    assert torch.equal(a, b)
    assert all(torch.equal(p, q) for p, q in zip(selection.logits, joint.logits))
    assert frozen_digest(selection) == digest
    assert all(p.grad is None for p in selection.experts.parameters())


def test_control_resume_exact_next_update(tmp_path):
    from camouflage.advtiles_control_train import checkpoint, restore

    parents, crossover = fixture()
    model = build_control("selection_continue", parents, crossover)
    optimizer = optimizer_for(model, "selection_continue")
    step(model, optimizer, "selection_continue")
    checkpoint(tmp_path / "last.pt", model, optimizer, 1, 0, 0.7, {"mode": "test"})
    step(model, optimizer, "selection_continue")
    expected_rng = torch.get_rng_state().clone()
    other = build_control("selection_continue", parents, crossover)
    opt = optimizer_for(other, "selection_continue")
    assert restore(tmp_path / "last.pt", other, opt, {"mode": "test"}) == (1, 0, 0.7)
    step(other, opt, "selection_continue")
    assert torch.equal(expected_rng, torch.get_rng_state())
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items())
