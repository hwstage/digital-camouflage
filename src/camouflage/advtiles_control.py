"""Warm-start controls for convergence checks and shape-learning ablation."""

import copy
import hashlib

import torch

from .advtiles_crossbreed_joint import JointCrossbreedTiles


def build_control(mode, parents, crossover):
    if mode == "baseline_restart":
        return copy.deepcopy(parents["baseline"]).requires_grad_(True)
    if mode == "selection_continue":
        model = JointCrossbreedTiles(
            [parents[k].bank for k in ("near", "middle", "far")], crossover
        )
        model.experts.requires_grad_(False)
        return model
    raise ValueError(f"Unknown control mode: {mode}")


def trainable(model):
    return [(name, p) for name, p in model.named_parameters() if p.requires_grad]


def frozen_digest(model):
    digest = hashlib.sha256()
    values = list(model.named_buffers()) + [
        (n, p) for n, p in model.named_parameters() if not p.requires_grad
    ]
    for name, value in values:
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def optimizer_for(model, mode, selector_lr=0.01, shape_lr=0.001):
    groups = [{"params": model.logits, "lr": selector_lr, "name": "selectors"}]
    if mode == "baseline_restart":
        groups.append({"params": model.bank.parameters(), "lr": shape_lr, "name": "shapes"})
    return torch.optim.AdamW(groups, weight_decay=0.01)


def control_loss(mode, detection, penalties):
    loss = detection + 0.3 * penalties["seam"]
    if mode == "baseline_restart":
        loss = loss + 0.5 * penalties["edge"] + 0.5 * penalties["diversity"]
    return loss


def assignments(model):
    return [p.argmax(0) for p in model.logits]
