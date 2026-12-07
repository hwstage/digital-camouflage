"""Protocol-specific checks; no external weights are needed."""

import numpy as np
import pytest
import torch

from camouflage.tcega import paper_ap, person_prediction
from camouflage._vendor.tcega.utils import random_crop
from camouflage._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer


def test_toroidal_crop_preserves_values_and_gradient():
    z = torch.arange(16.0).reshape(1, 1, 4, 4).requires_grad_()
    crop, row, col = random_crop(z, [9, 9], pos=[3, 2], crop_type="recursive")
    expected = z.detach()[:, :, torch.arange(3, 12) % 4][:, :, :, torch.arange(2, 11) % 4]
    torch.testing.assert_close(crop, expected)
    assert (row, col) == (3, 2)
    crop.sum().backward()
    assert torch.all(z.grad > 0) and z.grad.sum() == 81


def test_paper_metric_perfect_duplicates_and_strict_iou():
    labels = [torch.tensor([[0.0, 0.5, 0.5, 0.25, 0.25]], dtype=torch.float64)]
    box = torch.tensor([[0.5, 0.5, 0.25, 0.25, 0.9, 0.9, 0.0]], dtype=torch.float64)
    result = paper_ap([box], labels)
    assert result["AP"] == 1 and result["pseudo_gt_count"] == 1
    duplicate = paper_ap([box.repeat(2, 1)], labels)
    assert duplicate["matched"] == [True, False]
    at_boundary = box.clone()
    at_boundary[:, 2] = 0.5  # IoU exactly .5 is NOT a paper-protocol match.
    assert paper_ap([at_boundary], labels)["matched"] == [False]


def test_paper_metric_not_interchangeable_with_envelope_ap():
    labels = [torch.tensor([[0.0, 0.25, 0.5, 0.2, 0.2], [0.0, 0.75, 0.5, 0.2, 0.2]])]
    boxes = [
        torch.tensor(
            [
                [0.25, 0.5, 0.2, 0.2, 0.9, 0.9, 0.0],
                [0.5, 0.1, 0.1, 0.1, 0.8, 0.9, 0.0],
                [0.75, 0.5, 0.2, 0.2, 0.7, 0.9, 0.0],
            ]
        )
    ]
    result = paper_ap(boxes, labels)
    # Upstream interp1d uses duplicate recall=.5's later precision for x=.5.
    expected = np.r_[np.ones(50), 0.5 + (np.arange(0.5, 1.0, 0.01) - 0.5) / 3].mean()
    assert result["AP"] == pytest.approx(expected)
    assert result["matched"] == [True, False, True]


def test_empty_labels_and_class_filtering():
    empty = torch.empty(0, 7)
    assert paper_ap([empty], [torch.empty(0, 5)])["AP"] is None
    boxes = torch.tensor(
        [[0.5, 0.5, 0.2, 0.2, 0.9, 0.1, 0.0], [0.5, 0.5, 0.2, 0.2, 0.99, 0.99, 1.0]]
    )
    p = person_prediction(boxes)
    assert len(p["scores"]) == 1
    assert p["scores"][0] == pytest.approx(0.9)  # objectness, not class product


def test_no_pseudo_person_leaves_image_unchanged():
    transformer = PatchTransformer()
    images = torch.rand(1, 3, 64, 64)
    patch = torch.rand(1, 3, 32, 32, requires_grad=True)
    labels = torch.full((1, 2, 5), -1.0)
    adv = transformer(patch, labels, 64, rand_loc=False)
    assert torch.equal(PatchApplier()(images, adv), images)
