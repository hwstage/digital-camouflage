"""Small palette-constrained patches and differentiable 2D torso compositing.

The default placement is a bounding-box heuristic. Intersecting it with a
person-instance mask does *not* turn that mask into a clothing segmentation.
Geometry comes from the original image/annotations, never from attacked output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from kornia.geometry.transform import get_perspective_transform, warp_perspective
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F


DEFAULT_PALETTE = ("#273A28", "#6B7651", "#A5A17C", "#31372D")


def parse_palette(colors: Sequence[str | Sequence[float]]) -> Tensor:
    """Return K x 3 RGB colors: hex, normalized floats, or integer byte RGB.

    An all-integer triplet always uses [0, 255], including dark colors such as
    [0, 1, 0]. Write [0.0, 1.0, 0.0] for normalized full-intensity green.
    """
    if not colors:
        raise ValueError("At least one palette color is required.")
    parsed = []
    for color in colors:
        if isinstance(color, str):
            value = color.lstrip("#")
            if len(value) != 6:
                raise ValueError(f"Expected #RRGGBB color, got {color!r}.")
            try:
                rgb = [int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
            except ValueError as error:
                raise ValueError(f"Invalid palette color {color!r}.") from error
        else:
            components = list(color)
            if len(components) != 3:
                raise ValueError("Each RGB color must have three components.")
            rgb = [float(component) for component in components]
            if all(isinstance(component, Integral) for component in components):
                if not all(0 <= component <= 255 for component in rgb):
                    raise ValueError("Integer RGB values must be in [0, 255].")
                rgb = [component / 255.0 for component in rgb]
        if not all(math.isfinite(component) and 0 <= component <= 1 for component in rgb):
            raise ValueError("Palette components must be finite RGB values in [0, 1].")
        parsed.append(rgb)
    return torch.tensor(parsed, dtype=torch.float32)


class DigitalCamouflagePatch(nn.Module):
    """A universal block pattern with trainable color-assignment logits only.

    ``hard=True`` displays one palette color per block while using the softmax
    derivative (straight-through estimator). ``hard=False`` displays a relaxed
    color mixture. PNG export is always deterministic, hard, and palette-bound.
    """

    def __init__(
        self,
        grid_size: int = 16,
        patch_size: int = 128,
        palette: Sequence[str | Sequence[float]] = DEFAULT_PALETTE,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if grid_size < 1 or patch_size < 2 or patch_size < grid_size:
            raise ValueError("Require patch_size >= grid_size >= 1 and patch_size >= 2.")
        self.grid_size = int(grid_size)
        self.patch_size = int(patch_size)
        self.register_buffer("palette", parse_palette(palette))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        logits = torch.randn(len(palette), grid_size, grid_size, generator=generator) * 0.1
        self.logits = nn.Parameter(logits)

    def forward(self, temperature: float = 1.0, hard: bool = False) -> Tensor:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite.")
        probabilities = (self.logits / temperature).softmax(dim=0)
        if hard:
            indices = probabilities.argmax(dim=0)
            assignment = F.one_hot(indices, self.palette.shape[0]).permute(2, 0, 1)
            probabilities = (
                assignment.to(probabilities.dtype) - probabilities.detach() + probabilities
            )
        blocks = torch.einsum("khw,kc->chw", probabilities, self.palette)
        return F.interpolate(
            blocks.unsqueeze(0), size=(self.patch_size, self.patch_size), mode="nearest"
        ).squeeze(0)

    @torch.no_grad()
    def export_png(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = self(hard=True).detach().clamp(0, 1).mul(255).round().to(torch.uint8)
        Image.fromarray(image.permute(1, 2, 0).cpu().numpy()).save(destination)
        return destination


def baseline_pattern(
    kind: str,
    *,
    grid_size: int = 16,
    patch_size: int = 128,
    palette: Sequence[str | Sequence[float]] = DEFAULT_PALETTE,
    seed: int = 42,
    device: str | torch.device | None = None,
) -> Tensor:
    """Make controlled, untrained palette baselines.

    ``solid`` uses palette[0], ``random`` samples colors independently per block,
    and ``camo`` uses spatially correlated random color fields. The latter is a
    procedural camouflage control, not a claim to reproduce a named uniform.
    """
    if grid_size < 1 or patch_size < 2 or patch_size < grid_size:
        raise ValueError("Require patch_size >= grid_size >= 1 and patch_size >= 2.")
    colors = parse_palette(palette)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "solid":
        indices = torch.zeros(grid_size, grid_size, dtype=torch.long)
    elif kind == "random":
        indices = torch.randint(len(colors), (grid_size, grid_size), generator=generator)
    elif kind == "camo":
        coarse_size = max(2, math.ceil(grid_size / 4))
        field = torch.rand(1, len(colors), coarse_size, coarse_size, generator=generator)
        field = F.interpolate(
            field, size=(grid_size, grid_size), mode="bilinear", align_corners=False
        )
        field = field + 0.15 * torch.rand(field.shape, generator=generator)
        indices = field.squeeze(0).argmax(dim=0)
    else:
        raise ValueError(f"Unknown baseline {kind!r}; choose solid, random, or camo.")
    blocks = colors[indices].permute(2, 0, 1)
    return F.interpolate(blocks[None], size=(patch_size, patch_size), mode="nearest")[0].to(
        device=device
    )


def torso_quads(boxes: Tensor) -> Tensor:
    """Heuristic inner torso quads from xyxy boxes, ordered TL, TR, BR, BL."""
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise ValueError("boxes must have shape [N, 4] in xyxy format.")
    fractions = boxes.new_tensor([[0.25, 0.20], [0.75, 0.20], [0.75, 0.55], [0.25, 0.55]])
    return boxes[:, None, :2] + fractions[None] * (boxes[:, None, 2:] - boxes[:, None, :2])


@dataclass(frozen=True)
class EOTConfig:
    """Optional bounded synthetic variations; not a physical cloth simulator.

    Rotation is sampled in +/- degrees. Brightness is an additive change sampled
    in +/- brightness. Scale/contrast use their two-element inclusive ranges.
    A CPU torch.Generator can make the same samples reproducible for controls.
    """

    rotation_degrees: float = 0.0
    scale_range: tuple[float, float] = (1.0, 1.0)
    brightness: float = 0.0
    contrast_range: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        if not math.isfinite(self.rotation_degrees) or self.rotation_degrees < 0:
            raise ValueError("rotation_degrees must be finite and nonnegative.")
        if not math.isfinite(self.brightness) or not 0 <= self.brightness <= 1:
            raise ValueError("brightness must be in [0, 1].")
        for name, bounds in (
            ("scale_range", self.scale_range),
            ("contrast_range", self.contrast_range),
        ):
            if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds):
                raise ValueError(f"{name} must be two finite numbers.")
            if bounds[0] <= 0 or bounds[1] < bounds[0]:
                raise ValueError(f"{name} must be positive and ordered.")


def _uniform(bounds: tuple[float, float], generator: torch.Generator | None) -> float:
    if bounds[0] == bounds[1]:
        return float(bounds[0])
    rng_device = generator.device if generator is not None else torch.device("cpu")
    sample = float(torch.rand((), generator=generator, device=rng_device).item())
    return bounds[0] + sample * (bounds[1] - bounds[0])


def _valid_quad(quad: Tensor) -> bool:
    if not bool(torch.isfinite(quad).all()):
        return False
    edges = quad.roll(-1, dims=0) - quad
    following = edges.roll(-1, dims=0)
    crosses = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    # Reject collinear, crossed, or tiny/near-degenerate quadrilaterals before
    # the homography solve, while accepting either polygon winding direction.
    return bool((crosses > 1e-3).all() or (crosses < -1e-3).all())


def render_patch(
    images: Tensor,
    pattern: Tensor,
    targets: Sequence[Mapping[str, Any]],
    *,
    opacity: float = 1.0,
    transforms: EOTConfig | Mapping[str, Any] | None = None,
    generator: torch.Generator | None = None,
    min_box_size: float = 24.0,
) -> tuple[Tensor, Tensor, list[dict[str, Any]]]:
    """Project one shared pattern into annotation-derived torso quadrilaterals.

    Inputs are images [B,3,H,W] and one pattern [3,P_H,P_W], both in [0,1].
    Each target contains boxes [N,4] (xyxy), optional quads [N,4,2] (TL,TR,BR,BL),
    optional masks [N,H,W] in [0,1], and optional eligible [N] booleans. Masks
    clip the rendered pattern; their semantic type remains the caller's choice.

    Returns composited images, the union alpha coverage [B,1,H,W], and per-image
    eligibility/application metadata. Object order defines overlap order. Warp
    RGB is already premultiplied by edge alpha, so alpha is not applied twice.
    Homographies and compositing use float32 even under mixed precision.
    """
    if images.ndim != 4 or images.shape[1] != 3 or not images.is_floating_point():
        raise ValueError("images must be a floating [B, 3, H, W] tensor.")
    if pattern.ndim != 3 or pattern.shape[0] != 3 or min(pattern.shape[1:]) < 2:
        raise ValueError("pattern must have shape [3, H, W] with H, W >= 2.")
    if len(targets) != images.shape[0]:
        raise ValueError("Provide exactly one target dictionary per image.")
    if not math.isfinite(opacity) or not 0 <= opacity <= 1:
        raise ValueError("opacity must be in [0, 1].")
    if not math.isfinite(min_box_size) or min_box_size < 0:
        raise ValueError("min_box_size must be finite and nonnegative.")
    transform = transforms if isinstance(transforms, EOTConfig) else EOTConfig(**(transforms or {}))
    height, width = images.shape[-2:]
    pattern_height, pattern_width = pattern.shape[-2:]
    source = torch.tensor(
        [
            [0, 0],
            [pattern_width - 1, 0],
            [pattern_width - 1, pattern_height - 1],
            [0, pattern_height - 1],
        ],
        dtype=torch.float32,
        device=images.device,
    )[None]
    outputs: list[Tensor] = []
    coverages: list[Tensor] = []
    metadata: list[dict[str, Any]] = []

    with torch.autocast(device_type=images.device.type, enabled=False):
        original_pattern = pattern.to(device=images.device, dtype=torch.float32)
        for image, target in zip(images.float(), targets):
            boxes = torch.as_tensor(target["boxes"], device=images.device, dtype=torch.float32)
            if boxes.ndim != 2 or boxes.shape[-1] != 4:
                raise ValueError("Each target boxes tensor must have shape [N, 4].")
            count = len(boxes)
            quads = target.get("quads")
            quads = (
                torso_quads(boxes)
                if quads is None
                else torch.as_tensor(quads, device=images.device, dtype=torch.float32)
            )
            if quads.shape != (count, 4, 2):
                raise ValueError("Each target quads tensor must have shape [N, 4, 2].")
            masks = target.get("masks")
            if masks is not None:
                masks = torch.as_tensor(masks, device=images.device, dtype=torch.float32)
                if masks.shape != (count, height, width):
                    raise ValueError("Each target masks tensor must have shape [N, H, W].")
                if not bool(torch.isfinite(masks).all()) or bool(((masks < 0) | (masks > 1)).any()):
                    raise ValueError("Target masks must contain finite values in [0, 1].")
            eligible = torch.as_tensor(
                target.get("eligible", [True] * count), device=images.device, dtype=torch.bool
            )
            if eligible.shape != (count,):
                raise ValueError("eligible must contain one boolean per object.")
            coverage = torch.zeros(1, height, width, device=images.device, dtype=torch.float32)
            result = image
            info: dict[str, Any] = {
                "image_id": str(target.get("image_id", "")),
                "total_targets": count,
                "eligible_indices": [],
                "applied_indices": [],
                "object_coverage_pixels": [],
                "skipped": [],
                "mask_semantics": target.get(
                    "mask_semantics",
                    "caller_supplied_instance_mask" if masks is not None else "none",
                ),
                "quad_source": target.get(
                    "quad_source",
                    "provided" if target.get("quads") is not None else "bbox_torso_heuristic",
                ),
                "quad_sources": target.get(
                    "quad_sources",
                    ["provided" if target.get("quads") is not None else "bbox_torso_heuristic"]
                    * count,
                ),
            }
            for object_index in range(count):
                reason = None
                box = boxes[object_index]
                quad = quads[object_index]
                if not bool(eligible[object_index]):
                    reason = "annotation_ineligible"
                elif not bool(torch.isfinite(box).all()) or bool(
                    ((box[2:] - box[:2]) < max(min_box_size, 1e-3)).any()
                ):
                    reason = "invalid_or_small_box"
                elif not _valid_quad(quad):
                    reason = "invalid_quad"
                if reason is not None:
                    info["skipped"].append({"index": object_index, "reason": reason})
                    continue
                info["eligible_indices"].append(object_index)
                scale = _uniform(transform.scale_range, generator)
                angle = math.radians(
                    _uniform((-transform.rotation_degrees, transform.rotation_degrees), generator)
                )
                rotation = quad.new_tensor(
                    [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
                )
                center = quad.mean(dim=0, keepdim=True)
                quad = (quad - center) @ rotation.T * scale + center
                contrast = _uniform(transform.contrast_range, generator)
                brightness = _uniform((-transform.brightness, transform.brightness), generator)
                transformed_pattern = (
                    (original_pattern - 0.5) * contrast + 0.5 + brightness
                ).clamp(0, 1)
                rgba = torch.cat(
                    (transformed_pattern, torch.ones_like(transformed_pattern[:1])), dim=0
                )[None]
                homography = get_perspective_transform(source, quad[None])
                warped = warp_perspective(
                    rgba,
                    homography,
                    (height, width),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )[0]
                clip = masks[object_index : object_index + 1] if masks is not None else 1.0
                alpha = warped[3:4].clamp(0, 1) * clip * opacity
                area = float(alpha.detach().sum().item())
                if area <= 1e-6:
                    info["skipped"].append({"index": object_index, "reason": "empty_visible_mask"})
                    continue
                # RGB from zero-padded bilinear sampling already contains edge
                # coverage; multiplying it by alpha again would darken borders.
                foreground = warped[:3] * clip * opacity
                result = result * (1 - alpha) + foreground
                coverage = 1 - (1 - coverage) * (1 - alpha)
                info["applied_indices"].append(object_index)
                info["object_coverage_pixels"].append(area)
            info["coverage_pixels"] = float(coverage.detach().sum().item())
            outputs.append(result)
            coverages.append(coverage)
            metadata.append(info)
    if not outputs:
        return (
            images.float().clone(),
            images.new_zeros((0, 1, height, width), dtype=torch.float32),
            metadata,
        )
    return torch.stack(outputs), torch.stack(coverages), metadata


def total_variation(pattern: Tensor) -> Tensor:
    """Mean absolute horizontal/vertical difference of a CHW pattern."""
    if pattern.ndim != 3 or min(pattern.shape[-2:]) < 2:
        raise ValueError("pattern must be CHW with height and width >= 2.")
    return (pattern[:, 1:, :] - pattern[:, :-1, :]).abs().mean() + (
        pattern[:, :, 1:] - pattern[:, :, :-1]
    ).abs().mean()
