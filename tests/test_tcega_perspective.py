import pytest
import torch
import torch.nn.functional as F

from camouflage.tcega_perspective import (
    CONDITIONS,
    CORNERS,
    HomographyTransformer,
    homography,
    inverse_grid,
    project,
    projected_corners,
    area_ratio,
)
from camouflage._vendor.tcega.yolo2.load_data import PatchTransformer, PatchApplier


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_homography_corner_mapping_and_area_controls():
    torch.testing.assert_close(projected_corners(0, 0), CORNERS)
    for spec in CONDITIONS.values():
        h = torch.tensor(spec["H"], dtype=torch.float64)
        destination = torch.tensor(spec["corners"], dtype=torch.float64)
        torch.testing.assert_close(project(CORNERS, h), destination, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            project(destination, torch.linalg.inv(h)), CORNERS, atol=1e-10, rtol=1e-10
        )
        assert torch.linalg.det(h) > 0 and area_ratio(destination) > 0
        if "area_control" in spec:
            assert abs(CONDITIONS[spec["area_control"]]["area_ratio"] - spec["area_ratio"]) < 1e-9


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch,people", [(1, 2), (2, 3)])
def test_identity_matches_upstream_and_rng_exactly(device, batch, people):
    patch = torch.linspace(0, 1, 3 * 32 * 32, device=device).reshape(1, 3, 32, 32)
    labels = torch.tensor([0, 0.5, 0.5, 0.4, 0.8], device=device).expand(batch, people, 5).clone()
    labels[:, 1] = -1
    upstream = PatchTransformer().to(device)
    replacement = HomographyTransformer("original").to(device)

    def apply(transformer):
        torch.manual_seed(42)
        out = transformer(
            patch, labels, 64, do_rotate=True, rand_loc=False, pooling="median", old_fasion=True
        )
        state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
        return out, state

    expected, state = apply(upstream)
    actual, actual_state = apply(replacement)
    assert torch.equal(expected, actual)
    assert torch.equal(state, actual_state)
    for condition in CONDITIONS:
        warped, warped_state = apply(HomographyTransformer(condition).to(device))
        assert torch.equal(state, warped_state)
        assert warped.shape == expected.shape and torch.isfinite(warped).all()
        assert warped.min() >= 0 and warped.max() <= 1
        assert torch.count_nonzero(warped[:, 1]) == 0


def test_inverse_warp_moves_content_and_keeps_exterior_transparent():
    # Translate source right by 0.5 in normalized coordinates (16px on 64px).
    h = homography(CORNERS + torch.tensor([0.5, 0.0]))
    grid = F.affine_grid(torch.eye(2, 3)[None], (1, 3, 64, 64), align_corners=False)
    warped = F.grid_sample(torch.ones(1, 3, 64, 64), inverse_grid(grid, h), align_corners=False)
    assert warped[..., :16].max() < 1e-5
    torch.testing.assert_close(warped[..., 17:], torch.ones_like(warped[..., 17:]))
    image = torch.full_like(warped, 0.25)
    result = PatchApplier()(image, warped[:, None])
    torch.testing.assert_close(result[..., :15], image[..., :15])


def test_projected_support_area_matches_polygon():
    # Wide preview avoids clipping near edges of tilted planes.
    n, extent = 512, 1.6
    grid = F.affine_grid((torch.eye(2, 3) * extent)[None], (1, 1, n, n), align_corners=False)
    for key in ["yaw_p45", "pitch_m30", "combined_p30", "corner_0p3"]:
        spec = CONDITIONS[key]
        support = F.grid_sample(
            torch.ones(1, 1, 128, 128),
            inverse_grid(grid, torch.tensor(spec["H"])),
            align_corners=False,
        )
        measured = float(support.mean()) * extent**2
        assert abs(measured - spec["area_ratio"]) < 0.003


def test_projective_horizon_is_not_rendered():
    h = torch.tensor([[1.0, 0, 0], [0, 1, 0], [0.5, 0, 1]])
    grid = torch.tensor([[[[3.0, 0.0], [0.0, 0.0]]]])
    mapped = inverse_grid(grid, h)
    assert (mapped[0, 0, 0] > 100).all()
    torch.testing.assert_close(mapped[0, 0, 1], torch.zeros(2))
