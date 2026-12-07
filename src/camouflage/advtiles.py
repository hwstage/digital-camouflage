"""AdvTiles equations 1--11; unspecified generator/catalog are explicit local choices.

This module is independent of gsplat and detectors so the discrete relaxation and
regularizers can be checked without a GPU. Edge key order is L, R, T, B.
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn
import torch.nn.functional as F


def edge_catalog() -> torch.Tensor:
    """76 rotation-closed keys: 72 proper four-cycles plus four monochromes.

    The paper does not publish its 76-key list. This is NOT the recovered list.
    Two-color alternating cycles are excluded from the 84 proper four-cycles.
    """
    keys = []
    for left, right, top, bottom in itertools.product(range(4), repeat=4):
        cycle = (left, top, right, bottom)
        proper = all(cycle[i] != cycle[(i + 1) % 4] for i in range(4))
        if len(set(cycle)) == 1 or (proper and len(set(cycle)) >= 3):
            keys.append((left, right, top, bottom))
    assert len(keys) == 76
    return torch.tensor(keys, dtype=torch.long)


class TileBank(nn.Module):
    """Four learned transformation families over a fixed, four-color palette."""

    def __init__(self, palette: torch.Tensor, size: int = 64):
        super().__init__()
        if palette.shape != (4, 3) or not ((palette >= 0) & (palette <= 1)).all():
            raise ValueError("Expected four RGB palette colors in [0,1]")
        self.size = size
        self.register_buffer("palette", palette.float().clone())
        self.register_buffer("keys", edge_catalog())
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij"
        )
        self.register_buffer("xy", torch.stack([x, y]))
        self.register_buffer("phase", torch.arange(76).float() * 2.399963229728653)
        self.alpha = nn.Parameter(torch.zeros(76, 2))
        self.sharpness = nn.Parameter(torch.full((76,), -1.5))
        self.frequency = nn.Parameter(torch.zeros(76, 2))
        self.beta = nn.Parameter(torch.zeros(76, 4))

    def forward(self):
        x, y = self.xy.unbind(0)
        gate = (1 - x.square()) * (1 - y.square())
        frequency = 0.5 + 3.5 * self.frequency.sigmoid()
        shift = 0.35 * self.alpha.tanh()
        phase = self.phase[:, None, None]
        u = x - gate * shift[:, 0, None, None]
        v = y - gate * shift[:, 1, None, None]
        u = u + 0.12 * gate * torch.sin(math.pi * frequency[:, 0, None, None] * y + phase)
        v = v + 0.12 * gate * torch.sin(math.pi * frequency[:, 1, None, None] * x - phase)
        regions = torch.stack([-u, u, -v, v], 1)
        regions = regions + 0.5 * gate * self.beta.tanh()[:, :, None, None]
        weights = (regions * (4 + 60 * self.sharpness.sigmoid())[:, None, None, None]).softmax(1)
        return torch.einsum("nkhw,nkc->nchw", weights, self.palette[self.keys])


def relaxed_assignment(logits, temperature, stochastic=True, generator=None):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    noise = torch.zeros_like(logits)
    if stochastic:
        uniform = torch.rand(logits.shape, device=logits.device, generator=generator).clamp(
            1e-7, 1 - 1e-7
        )
        noise = -torch.log(-torch.log(uniform))
    probabilities = ((logits + noise) / temperature).softmax(0)
    hard = F.one_hot(probabilities.argmax(0), logits.shape[0]).permute(2, 0, 1).to(logits)
    straight_through = (hard - probabilities).detach() + probabilities
    return straight_through, probabilities


def compose(bank, assignments):
    # [cell_y, cell_x, channel, tile_y, tile_x] -> [channel, texture_y, texture_x]
    cells = torch.einsum("nyx,nchw->yxchw", assignments, bank)
    gh, gw, channels, size, _ = cells.shape
    return cells.permute(2, 0, 3, 1, 4).reshape(channels, gh * size, gw * size)


def regularizers(probabilities, texture, keys, size):
    count, height, width = probabilities.shape
    if min(height, width) < 2:
        raise ValueError("Both grid dimensions must be >= 2 for the paper edge loss")
    usage = probabilities.mean((1, 2))
    diversity = 1 + (usage * (usage + 1e-8).log()).sum() / math.log(count)
    compatible_h = (keys[:, 1, None] == keys[None, :, 0]).to(probabilities)
    compatible_v = (keys[:, 3, None] == keys[None, :, 2]).to(probabilities)
    horizontal = torch.einsum(
        "iyx,ij,jyx->yx", probabilities[:, :, :-1], compatible_h, probabilities[:, :, 1:]
    )
    vertical = torch.einsum(
        "iyx,ij,jyx->yx", probabilities[:, :-1, :], compatible_v, probabilities[:, 1:, :]
    )
    edge = 1 - 0.5 * (horizontal.mean() + vertical.mean())
    # L1 is summed over RGB. Average over ALL boundary pixel pairs (Eq. 10).
    h_seams = (
        (texture[:, :, size::size] - texture[:, :, size - 1 : -1 : size]).abs().sum(0).flatten()
    )
    v_seams = (
        (texture[:, size::size, :] - texture[:, size - 1 : -1 : size, :]).abs().sum(0).flatten()
    )
    seam = torch.cat([h_seams, v_seams]).mean()
    return {"diversity": diversity, "edge": edge, "seam": seam}


class AdvTiles(nn.Module):
    def __init__(self, palette, grids=((6, 14), (8, 12)), tile_size=64):
        super().__init__()
        self.bank = TileBank(palette, tile_size)
        # A shared bank, separate shirt/pants layouts; grid sizes are local choices.
        self.logits = nn.ParameterList(
            [nn.Parameter(0.01 * torch.randn(76, *grid)) for grid in grids]
        )

    def forward(self, temperature=1.0, stochastic=True, generator=None):
        bank = self.bank()
        textures, probabilities, penalties = [], [], []
        for logits in self.logits:
            assignments, soft = relaxed_assignment(logits, temperature, stochastic, generator)
            texture = compose(bank, assignments)
            textures.append(texture)
            probabilities.append(soft)
            penalties.append(regularizers(soft, texture, self.bank.keys, self.bank.size))
        losses = {key: torch.stack([p[key] for p in penalties]).mean() for key in penalties[0]}
        return textures, losses, probabilities


def box_iou_to_gt(boxes, gt):
    """[B,A,4] xyxy versus one [B,4] foreground GT per composite."""
    upper = torch.maximum(boxes[..., :2], gt[:, None, :2])
    lower = torch.minimum(boxes[..., 2:], gt[:, None, 2:])
    intersection = (lower - upper).clamp_min(0).prod(-1)
    area = (boxes[..., 2:] - boxes[..., :2]).clamp_min(0).prod(-1)
    gt_area = (gt[:, 2:] - gt[:, :2]).clamp_min(0).prod(-1)
    return intersection / (area + gt_area[:, None] - intersection).clamp_min(1e-8)


def detection_loss(decoded, gt):
    """Eq.7: SUM of person score at the maximum-IoU proposal in each image.

    Local detector choice: all decoded pre-NMS YOLOv5 proposals; score=obj*cls0.
    The discrete argmax is detached, but selected confidence remains differentiable.
    """
    center, extent = decoded[..., :2], decoded[..., 2:4]
    boxes = torch.cat([center - extent / 2, center + extent / 2], -1)
    ious = box_iou_to_gt(boxes.detach(), gt)
    index = ious.argmax(-1)
    selected = decoded[torch.arange(len(decoded), device=decoded.device), index]
    scores = selected[:, 4] * selected[:, 5]
    return scores.sum(), {"selected_scores": scores.detach(), "selected_iou": ious.max(-1).values}
