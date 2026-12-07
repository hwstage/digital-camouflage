"""Continue crossover selection while adapting the three parametric tile banks."""

from __future__ import annotations

import copy

import torch
from torch import nn
import torch.nn.functional as F

from .advtiles import relaxed_assignment, regularizers
from .advtiles_crossbreed import CrossbreedTiles


class JointCrossbreedTiles(CrossbreedTiles):
    def __init__(self, experts, crossover):
        nn.Module.__init__(self)
        if len(experts) != 3:
            raise ValueError("Expected near/middle/far TileBank modules")
        self.experts = nn.ModuleList([copy.deepcopy(bank).requires_grad_(True) for bank in experts])
        self.register_buffer("keys", crossover.keys.detach().clone())
        self.logits = nn.ParameterList([nn.Parameter(p.detach().clone()) for p in crossover.logits])
        for i in range(2):
            self.register_buffer(f"layout_{i}", getattr(crossover, f"layout_{i}").detach().clone())
        for bank in self.experts:
            if not torch.equal(bank.keys, self.keys) or not torch.equal(
                bank.palette, self.experts[0].palette
            ):
                raise ValueError("Expert catalog/palette mismatch")
        with torch.no_grad():
            torch.testing.assert_close(self.banks, crossover.banks, atol=2e-6, rtol=1e-5)

    @property
    def banks(self):
        return torch.stack([bank() for bank in self.experts])

    def forward(self, temperature=1.0, stochastic=True, generator=None, expert_maps=None):
        banks = self.banks
        size = banks.shape[-1]
        textures, probabilities, penalties = [], [], []
        for index, logits in enumerate(self.logits):
            layout = getattr(self, f"layout_{index}")
            if expert_maps is None:
                hard, soft = relaxed_assignment(logits, temperature, stochastic, generator)
            else:
                ids = expert_maps[index].to(layout.device)
                if ids.shape != layout.shape or ids.min() < 0 or ids.max() > 2:
                    raise ValueError("Invalid expert map")
                hard = F.one_hot(ids.long(), 3).permute(2, 0, 1).to(banks)
                soft = hard
            cells = torch.einsum("eyx,eyxchw->yxchw", hard, banks[:, layout])
            gh, gw = layout.shape
            texture = cells.permute(2, 0, 3, 1, 4).reshape(3, gh * size, gw * size)
            fixed_assignment = F.one_hot(layout, 76).permute(2, 0, 1).to(texture)
            penalties.append(regularizers(fixed_assignment, texture, self.keys, size))
            textures.append(texture)
            probabilities.append(soft)
        losses = {key: torch.stack([p[key] for p in penalties]).mean() for key in penalties[0]}
        return textures, losses, probabilities

    def optimizer(self, selector_lr=0.01, shape_lr=0.001):
        return torch.optim.AdamW(
            [
                {"params": self.logits, "lr": selector_lr, "name": "selectors"},
                {"params": self.experts.parameters(), "lr": shape_lr, "name": "shapes"},
            ],
            weight_decay=0.01,
        )
