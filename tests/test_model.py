import pytest
import torch

from camouflage.model import FrozenYOLO11, person_suppression_loss, xywh_to_xyxy


def test_decoded_box_conversion_preserves_gradient():
    box = torch.tensor([[10.0, 20.0, 4.0, 8.0]], requires_grad=True)
    corners = xywh_to_xyxy(box)
    torch.testing.assert_close(corners, torch.tensor([[8.0, 16.0, 12.0, 24.0]]))
    corners.sum().backward()
    assert box.grad is not None and torch.isfinite(box.grad).all()


def test_loss_uses_applied_targets_and_keeps_score_gradient():
    boxes = torch.tensor([[[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0], [20.0, 20.0, 30.0, 30.0]]])
    scores = torch.tensor([[0.8, 0.4, 0.99]], requires_grad=True)
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])}]
    loss = person_suppression_loss(boxes, scores, targets, [[0]], topk=2)
    assert loss.item() == pytest.approx(0.6)
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[0.5, 0.5, 0.0]]))


def test_loss_rejects_empty_applied_targets():
    with pytest.raises(ValueError, match="No eligible"):
        person_suppression_loss(
            torch.zeros(1, 2, 4), torch.ones(1, 2), [{"boxes": torch.zeros(0, 4)}], [[]]
        )


def test_prediction_uses_single_label_class_selection():
    model = FrozenYOLO11.__new__(FrozenYOLO11)
    torch.nn.Module.__init__(model)
    model.person_index = 0
    model.class_count = 2
    # Second anchor has a high person score, but another class wins.
    decoded = torch.tensor(
        [[[10.0, 30.0], [10.0, 30.0], [8.0, 8.0], [8.0, 8.0], [0.9, 0.8], [0.1, 0.95]]]
    )
    model._decoded = lambda _: decoded
    result = model.predict(torch.zeros(1, 3, 64, 64))[0]
    assert len(result["scores"]) == 1
    torch.testing.assert_close(result["scores"], torch.tensor([0.9]))
