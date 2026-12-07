"""Frozen distance-expert tiles, fixed key layout, learnable expert selection."""

from __future__ import annotations

import hashlib

import torch
from torch import nn
import torch.nn.functional as F

from .advtiles import relaxed_assignment, regularizers


class CrossbreedTiles(nn.Module):
    def __init__(self, banks, layouts, keys, seed=42):
        super().__init__()
        if banks.ndim != 5 or banks.shape[:3] != (3, 76, 3) or banks.shape[-1] != banks.shape[-2]:
            raise ValueError("Require three aligned [76,3,size,size] expert banks")
        if not torch.isfinite(banks).all() or banks.min() < 0 or banks.max() > 1:
            raise ValueError("Invalid expert RGB")
        if keys.shape != (76, 4) or len(layouts) != 2:
            raise ValueError("Require catalog and two clothing layouts")
        self.register_buffer("banks", banks.detach().clone())
        self.register_buffer("keys", keys.detach().long().clone())
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.logits = nn.ParameterList()
        for index, layout in enumerate(layouts):
            if layout.ndim != 2 or min(layout.shape) < 2 or layout.min() < 0 or layout.max() >= 76:
                raise ValueError("Invalid fixed layout")
            self.register_buffer(f"layout_{index}", layout.detach().long().clone())
            self.logits.append(
                nn.Parameter(0.01 * torch.randn(3, *layout.shape, generator=generator).to(banks))
            )

    def frozen_digest(self):
        digest = hashlib.sha256()
        for name, value in self.named_buffers():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def forward(self, temperature=1.0, stochastic=True, generator=None, expert_maps=None):
        textures, probabilities, penalties = [], [], []
        size = self.banks.shape[-1]
        for index, logits in enumerate(self.logits):
            layout = getattr(self, f"layout_{index}")
            if expert_maps is None:
                hard, soft = relaxed_assignment(logits, temperature, stochastic, generator)
            else:
                ids = expert_maps[index].to(layout.device)
                if ids.shape != layout.shape or ids.min() < 0 or ids.max() > 2:
                    raise ValueError("Invalid expert map")
                hard = F.one_hot(ids.long(), 3).permute(2, 0, 1).to(self.banks)
                soft = hard
            # Each cell retains its baseline tile index/key; only its source changes.
            cells = torch.einsum("eyx,eyxchw->yxchw", hard, self.banks[:, layout])
            gh, gw = layout.shape
            texture = cells.permute(2, 0, 3, 1, 4).reshape(3, gh * size, gw * size)
            fixed_assignment = F.one_hot(layout, 76).permute(2, 0, 1).to(texture)
            penalties.append(regularizers(fixed_assignment, texture, self.keys, size))
            textures.append(texture)
            probabilities.append(soft)
        losses = {key: torch.stack([p[key] for p in penalties]).mean() for key in penalties[0]}
        return textures, losses, probabilities

    def expert_maps(self, condition, seed=42):
        if condition == "learned":
            return [x.argmax(0) for x in self.logits]
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return [
            (
                torch.randn(3, *x.shape[1:], generator=generator).argmax(0).to(x.device)
                if condition == "random"
                else torch.full(x.shape[1:], int(condition), device=x.device, dtype=torch.long)
            )
            for x in self.logits
        ]


class FixedExpertMap(nn.Module):
    def __init__(self, model, maps):
        super().__init__()
        self.model, self.maps = model, maps

    def forward(self, temperature=1.0, stochastic=False):
        return self.model(temperature=temperature, stochastic=False, expert_maps=self.maps)
