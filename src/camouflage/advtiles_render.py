"""Frozen UV 3DGS person, real HDR diffuse relighting, and YOLOv5 v7 adapter."""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import nms

from .config import project_root, file_sha256


def configure_build():
    root = project_root()
    toolkit = root / ".cache/advtiles-build/cuda-12.8"
    if toolkit.exists():
        os.environ.setdefault("CUDA_HOME", str(toolkit))
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ["PATH"] = str(root / ".venv/bin") + os.pathsep + os.environ.get("PATH", "")


def sh_basis(normal):
    x, y, z = normal.unbind(-1)
    return torch.stack(
        [
            torch.full_like(x, 0.2820947918),
            0.4886025119 * y,
            0.4886025119 * z,
            0.4886025119 * x,
            1.0925484306 * x * y,
            1.0925484306 * y * z,
            0.3153915653 * (3 * z * z - 1),
            1.0925484306 * x * z,
            0.5462742153 * (x * x - y * y),
        ],
        -1,
    )


def hdr_coefficients(path):
    """Lambertian irradiance via order-2 real SH, normalized mean exposure.

    World Y is up; longitude starts along +X. Exposure is separately sampled.
    Relative luminance is retained; global HDR brightness is normalized because
    the paper's camera response/exposure calibration is not supplied.
    """
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.float32:
        raise ValueError(f"Cannot read floating HDR: {path}")
    image = cv2.resize(image[..., ::-1], (128, 64), interpolation=cv2.INTER_AREA)
    phi = (torch.arange(128) + 0.5) * (2 * math.pi / 128)
    theta = (torch.arange(64) + 0.5) * (math.pi / 64)
    theta, phi = torch.meshgrid(theta, phi, indexing="ij")
    directions = torch.stack([theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin()], -1)
    solid_angle = theta.sin() * (math.pi / 64) * (2 * math.pi / 128)
    rgb = torch.from_numpy(image.copy())
    coefficients = torch.einsum("hwk,hwc,hw->kc", sh_basis(directions), rgb, solid_angle)
    convolution = torch.tensor([math.pi] + [2 * math.pi / 3] * 3 + [math.pi / 4] * 5)
    coefficients = coefficients * convolution[:, None]
    # Mean radiance over all directions maps to mean irradiance/pi = 1.
    normalization = (rgb * solid_angle[..., None]).sum((0, 1)).mean() / 4
    return coefficients / normalization.clamp_min(1e-6)


def sample_views(count, seed, *, distances=None):
    rng = np.random.default_rng(seed)
    distance = rng.uniform(3.0, 9.0, count) if distances is None else np.resize(distances, count)
    return {
        "azimuth": rng.uniform(-180.0, 180.0, count).tolist(),
        "elevation": rng.uniform(0.0, 20.0, count).tolist(),
        "distance": distance.tolist(),
        "offset_x": rng.uniform(-0.08, 0.08, count).tolist(),
        "offset_y": rng.uniform(-0.03, 0.03, count).tolist(),
        "hdr_index": rng.integers(0, 3, count).tolist(),
        "exposure": rng.uniform(0.75, 1.25, count).tolist(),
    }


def camera_matrices(views, size, device):
    azimuth = torch.tensor(views["azimuth"], device=device) * math.pi / 180
    elevation = torch.tensor(views["elevation"], device=device) * math.pi / 180
    distance = torch.tensor(views["distance"], device=device)
    center = (
        torch.stack(
            [azimuth.sin() * elevation.cos(), elevation.sin(), azimuth.cos() * elevation.cos()], -1
        )
        * distance[:, None]
    )
    forward = F.normalize(-center, dim=-1)
    up = torch.tensor([0.0, 1.0, 0.0], device=device).expand_as(forward)
    right = F.normalize(torch.cross(forward, up, dim=-1), dim=-1)
    down = torch.cross(forward, right, dim=-1)
    rotation = torch.stack([right, down, forward], 1)
    view = torch.eye(4, device=device).repeat(len(center), 1, 1)
    view[:, :3, :3] = rotation
    view[:, :3, 3] = -torch.einsum("bij,bj->bi", rotation, center)
    intrinsics = torch.zeros(len(center), 3, 3, device=device)
    intrinsics[:, 0, 0] = intrinsics[:, 1, 1] = size / (2 * math.tan(math.radians(45) / 2))
    intrinsics[:, 0, 2] = size * (0.5 + torch.tensor(views["offset_x"], device=device))
    intrinsics[:, 1, 2] = size * (0.5 + torch.tensor(views["offset_y"], device=device))
    intrinsics[:, 2, 2] = 1
    return view, intrinsics


def composite_premultiplied(premultiplied, alpha, illumination, background):
    # Clip the relit UN-premultiplied color before alpha compositing, expressed
    # without division near alpha=0. Clipping premultiplied RGB to 1 would allow
    # foreground + background >1 at bright translucent boundary pixels.
    foreground = torch.minimum((premultiplied * illumination).clamp_min(0), alpha)
    return foreground + (1 - alpha) * background


class HumanRenderer(nn.Module):
    def __init__(self, root=None, device="cuda", size=416):
        super().__init__()
        configure_build()
        root = root or project_root()
        asset = root / "data/processed/advtiles/human_uv_gaussians.pt"
        payload = torch.load(asset, map_location="cpu", weights_only=True)
        for key, value in payload.items():
            self.register_buffer(key, value.to(device))
        hdr_paths = sorted((root / "data/raw/advtiles-hdr").glob("*.hdr"))
        if len(hdr_paths) != 3:
            raise ValueError("Exactly three recorded HDR maps required")
        self.register_buffer(
            "lighting", torch.stack([hdr_coefficients(p) for p in hdr_paths]).to(device)
        )
        self.size = size
        self.provenance = {
            "asset_sha256": file_sha256(asset),
            "hdr": {p.name: file_sha256(p) for p in hdr_paths},
        }

    def clothing_colors(self, textures=None):
        if textures is None:
            return self.colors
        colors = self.colors.clone()
        for part, texture in enumerate(textures, 1):
            select = self.part == part
            uv = self.uv[select]
            grid = torch.stack([uv[:, 0] * 2 - 1, 1 - uv[:, 1] * 2], -1)[None, None]
            sampled = F.grid_sample(
                texture[None], grid, mode="bilinear", padding_mode="border", align_corners=True
            )
            colors[select] = sampled[0, :, 0].T
        return colors

    def forward(self, textures, backgrounds, views):
        from gsplat import rasterization

        if backgrounds.shape[1:] != (3, self.size, self.size):
            raise ValueError("Background image dimensions do not match renderer")
        view, intrinsics = camera_matrices(views, self.size, self.means.device)
        # RGB and world normals share exactly the same visibility/alpha weights.
        features = torch.cat([self.clothing_colors(textures), self.normals], -1)
        rendered, alpha, _ = rasterization(
            self.means,
            self.quats,
            self.scales,
            self.opacity,
            features,
            view,
            intrinsics,
            self.size,
            self.size,
            packed=False,
            render_mode="RGB",
            rasterize_mode="classic",
        )
        premultiplied = rendered[..., :3]
        normals = F.normalize(rendered[..., 3:], dim=-1, eps=1e-6)
        coefficients = self.lighting[views["hdr_index"]]
        irradiance = torch.einsum("bhwk,bkc->bhwc", sh_basis(normals), coefficients).clamp(
            0.15, 3.0
        )
        exposure = torch.tensor(views["exposure"], device=rendered.device)[:, None, None, None]
        composite = composite_premultiplied(
            premultiplied, alpha, irradiance * exposure, backgrounds.permute(0, 2, 3, 1)
        )
        boxes = []
        for mask in alpha[..., 0] > 0.2:
            ys, xs = torch.where(mask)
            if len(xs) < 50:
                raise RuntimeError("Empty/tiny synthetic person")
            boxes.append(torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float())
        return composite.permute(0, 3, 1, 2), torch.stack(boxes), alpha.permute(0, 3, 1, 2)


class FrozenYOLOv5(nn.Module):
    def __init__(self, root=None, device="cuda"):
        super().__init__()
        root = root or project_root()
        source = root / "third_party/yolov5_v7"
        sys.path.insert(0, str(source))
        os.environ["YOLOv5_AUTOINSTALL"] = "false"
        weights = root / "weights/yolov5s-v7.pt"
        expected = "8b3b748c1e592ddd8868022e8732fde20025197328490623cc16c6f24d0782ee"
        if file_sha256(weights) != expected:
            raise ValueError("YOLOv5 weight hash differs from recorded official v7 release")
        # Official release contains model classes, rather than a pure state_dict.
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        self.model = checkpoint["model"].float().to(device).eval().requires_grad_(False)
        if self.model.names[0] != "person":
            raise ValueError("Expected COCO person class 0")

    def forward(self, images):
        return self.model(images)[0]

    @torch.no_grad()
    def predictions(self, decoded, threshold=0.001, iou=0.45):
        result = []
        for rows in decoded:
            scores = rows[:, 4] * rows[:, 5]
            # Person-only class filtering: require person to be the winning class.
            keep = (scores >= threshold) & (rows[:, 5:].argmax(-1) == 0)
            rows, scores = rows[keep], scores[keep]
            boxes = torch.cat([rows[:, :2] - rows[:, 2:4] / 2, rows[:, :2] + rows[:, 2:4] / 2], -1)
            indices = nms(boxes, scores, iou)[:300]
            result.append(
                {"boxes": boxes[indices].cpu().tolist(), "scores": scores[indices].cpu().tolist()}
            )
        return result


def load_backgrounds(paths, size=416, device="cuda"):
    images = []
    for path in paths:
        with Image.open(path) as image:
            image = ImageOps.fit(
                image.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS
            )
            images.append(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1))
    return torch.stack(images).to(device, dtype=torch.float32) / 255
