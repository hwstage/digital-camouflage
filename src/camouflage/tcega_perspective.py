"""Frozen TC-EGA planar homography sensitivity, with projected-area controls."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import file_sha256, project_root, save_json
from .tcega_color import run
from ._vendor.tcega.yolo2.load_data import PatchTransformer

CORNERS = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=torch.float64)


def homography(destination):
    """Solve H mapping normalized source square corners to destination corners."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(CORNERS.tolist(), destination.tolist()):
        rows.extend([[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]])
        rhs.extend([u, v])
    solution = torch.linalg.solve(
        torch.tensor(rows, dtype=torch.float64), torch.tensor(rhs, dtype=torch.float64)
    )
    return torch.cat([solution, torch.ones(1, dtype=torch.float64)]).reshape(3, 3)


def project(points, matrix):
    homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1) @ matrix.T
    return homogeneous[..., :2] / homogeneous[..., 2:]


def projected_corners(yaw, pitch, focal=3.0):
    """Square of half-side 1, center depth=focal; R=Ry(yaw) @ Rx(pitch)."""
    y, p = math.radians(yaw), math.radians(pitch)
    ry = torch.tensor(
        [[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]],
        dtype=torch.float64,
    )
    rx = torch.tensor(
        [[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]],
        dtype=torch.float64,
    )
    xyz = torch.cat([CORNERS, torch.zeros(4, 1, dtype=torch.float64)], dim=1) @ (ry @ rx).T
    return focal * xyz[:, :2] / (focal + xyz[:, 2:])


def area_ratio(corners):
    x, y = corners.T
    return float(abs((x * y.roll(-1) - y * x.roll(-1)).sum()) / 8)


def make_conditions():
    conditions = {
        "original": {
            "family": "original",
            "label": "Original",
            "H": torch.eye(3).tolist(),
            "corners": CORNERS.tolist(),
            "area_ratio": 1.0,
        }
    }

    def add(key, family, label, corners, **extra):
        conditions[key] = {
            "family": family,
            "label": label,
            "H": homography(corners).tolist(),
            "corners": corners.tolist(),
            "area_ratio": area_ratio(corners),
            **extra,
        }

    for axis in ("yaw", "pitch"):
        for angle in (-45, -30, -15, 15, 30, 45):
            add(
                f"{axis}_{'m' if angle < 0 else 'p'}{abs(angle)}",
                axis,
                f"{axis} {angle:+d} deg",
                projected_corners(angle if axis == "yaw" else 0, angle if axis == "pitch" else 0),
                angle=angle,
            )
    for angle in (-30, 30):
        add(
            f"combined_{'m' if angle < 0 else 'p'}30",
            "combined",
            f"yaw/pitch {angle:+d}/{angle:+d}",
            projected_corners(angle, angle),
            yaw=angle,
            pitch=angle,
        )
    for strength in (0.1, 0.2, 0.3):
        s = strength
        corners = torch.tensor(
            [[-1 + s, -1], [1 - 2 * s, -1 + s], [1, 1 - 2 * s], [-1 + s, 1]], dtype=torch.float64
        )
        add(f"corner_{str(s).replace('.', 'p')}", "corner", f"corner s={s}", corners, strength=s)
    controls = {}
    for key, spec in list(conditions.items())[1:]:
        ratio = round(spec["area_ratio"], 10)
        if ratio not in controls:
            control = f"area_{len(controls) + 1}"
            controls[ratio] = control
            add(control, "area_control", f"Area {100 * ratio:.1f}%", CORNERS * math.sqrt(ratio))
        spec["area_control"] = controls[ratio]
    return conditions


CONDITIONS = make_conditions()


def inverse_grid(grid, matrix):
    """Map image->placed plane->source; discard points behind projective horizon."""
    inverse = torch.linalg.inv(matrix.to(grid))
    q = torch.cat([grid, torch.ones_like(grid[..., :1])], -1) @ inverse.T
    valid = q[..., 2:] > 1e-7
    uv = q[..., :2] / q[..., 2:].clamp_min(1e-7)
    return torch.where(valid.expand_as(uv), uv, torch.full_like(uv, 1e6))


class HomographyTransformer(PatchTransformer):
    """Upstream evaluation branch, composing H into its one RGB/mask sampling grid.

    Median, photometric noise, rotation, scale, placement and RNG order follow
    vendored TC-EGA. Restricted to the actual evaluation flags. No vendor edits.
    """

    def __init__(self, condition):
        super().__init__()
        self.condition = condition
        self.register_buffer(
            "homography", torch.tensor(CONDITIONS[condition]["H"], dtype=torch.float32)
        )
        self.description = f"upstream placement/EOT with local planar homography {condition}; RGB and support warped together; no TPS"

    def forward(
        self,
        adv_patch,
        lab_batch,
        img_size,
        do_rotate=True,
        rand_loc=False,
        lc_scale=0.1,
        pooling="median",
        rand_sub=False,
        old_fasion=True,
    ):
        if rand_loc or rand_sub or pooling != "median" or not old_fasion:
            raise ValueError("Only the paired upstream evaluation branch is supported")
        if adv_patch.dim() == 3:
            adv_patch = adv_patch.unsqueeze(0)
        B, L, _ = lab_batch.shape
        _, C, H, W = adv_patch.shape
        SBS = B * L
        adv_patch = self.medianpooler(adv_patch).unsqueeze(1)
        adv_batch = adv_patch.expand(B, L, -1, -1, -1)
        contrast = adv_patch.new(torch.Size((B, L))).uniform_(self.min_contrast, self.max_contrast)[
            ..., None, None, None
        ]
        brightness = adv_patch.new(torch.Size((B, L))).uniform_(
            self.min_brightness, self.max_brightness
        )[..., None, None, None]
        noise = adv_patch.new(adv_batch.shape).uniform_(-1, 1) * self.noise_factor
        adv_batch = torch.clamp(adv_batch * contrast + brightness + noise, 0.000001, 0.99999)
        mask = (
            adv_patch.new(adv_batch.shape)
            .fill_(1)
            .logical_and((lab_batch[:, :, 0] == 0).view(B, L, 1, 1, 1))
        )
        angle = (
            adv_patch.new(SBS).uniform_(self.minangle, self.maxangle)
            if do_rotate
            else adv_patch.new(SBS).fill_(0)
        )
        scale = torch.sqrt(
            (lab_batch[:, :, 3].mul(0.2)) ** 2 + (lab_batch[:, :, 4].mul(0.2)) ** 2
        ).view(SBS)
        target_x = lab_batch[:, :, 1].view(SBS)
        target_y = lab_batch[:, :, 2].view(SBS) - 0.05
        tx, ty = (-target_x + 0.5) * 2, (-target_y + 0.5) * 2
        sin, cos = torch.sin(angle).to(adv_patch), torch.cos(angle).to(adv_patch)
        theta = adv_patch.new(SBS, 2, 3).fill_(0)
        theta[:, 0, 0], theta[:, 0, 1] = cos / scale, sin / scale
        theta[:, 0, 2] = tx * cos / scale + ty * sin / scale
        theta[:, 1, 0], theta[:, 1, 1] = -sin / scale, cos / scale
        theta[:, 1, 2] = -tx * sin / scale + ty * cos / scale
        grid = F.affine_grid(theta, [SBS, C, img_size, img_size], align_corners=False)
        if self.condition != "original":
            grid = inverse_grid(grid, self.homography)
        rgb = F.grid_sample(adv_batch.view(SBS, C, H, W), grid, align_corners=False)
        alpha = F.grid_sample(mask.view(SBS, C, H, W).to(adv_batch), grid, align_corners=False)
        return (torch.clamp(rgb, 0.000001, 0.999999) * alpha).view(B, L, C, img_size, img_size)


def identity_texture(pattern, condition):
    return pattern


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    root = project_root()
    out = root / args.output
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "status.json", {"status": "preparing"})
    spec = {
        "experiment": "planar_homography_fixed_retrained_TC_EGA",
        "model_selection": "original upstream-trained G2000+z2000; frozen; no retraining",
        "transform_order": "G -> upstream median/photometric EOT -> composed local homography + upstream placement/rotation -> joint RGB/support grid_sample -> upstream applier",
        "clipping": "upstream RGB clamp; no local canvas crop; projected polygon may extend beyond original square; full image clips at boundary",
        "camera": "synthetic pinhole f=3, center depth=3, patch half-side=1; R=Ry(yaw)@Rx(pitch); y increases downward; angles are simulation parameters, not calibrated poses",
        "geometry": "normalized source square [-1,1]^2; H maps source to local destination. Inverse H composed after upstream image-to-local affine grid. align_corners=False, bilinear, zero padding; no extra RGB resampling.",
        "area_controls": "centered axis-aligned squares with equal analytic projected polygon area; controls do not match aspect/centroid/interpolation or image-boundary clipping",
        "corner_definition": "TL=(-1+s,-1), TR=(1-2s,-1+s), BR=(1,1-2s), BL=(-1+s,1); s=0.1/0.2/0.3; deterministic non-camera homographies",
        "selection": "predeclared exploratory full Test; 3 paired evaluation seeds; not independent training repeats; no Test tuning",
        "pattern_png_note": "run pattern.png files are unchanged source textures; projected previews must be rendered from H; geometry is applied at compositing time",
        "transform_code_sha256": file_sha256(Path(__file__)),
    }
    try:
        run(
            args,
            root,
            out,
            conditions=CONDITIONS,
            transform=identity_texture,
            experiment_spec=spec,
            model_names=("retrained",),
            transformer_factory=HomographyTransformer,
        )
    except BaseException as error:
        save_json(out / "status.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
