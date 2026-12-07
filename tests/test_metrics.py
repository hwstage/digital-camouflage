"""Tests focus on metric interpretation and matching, not model performance."""

import json

import pytest

from camouflage.metrics import clean_conditioned_failure, summarize_detection


A = [0.0, 0.0, 10.0, 10.0]
B = [20.0, 20.0, 30.0, 30.0]
C = [40.0, 40.0, 50.0, 50.0]


def pred(boxes, scores, image_id="image"):
    return {"boxes": boxes, "scores": scores, "image_id": image_id}


def target(boxes, image_id="image"):
    return {"boxes": boxes, "image_id": image_id}


def test_perfect_detection_and_multiple_images():
    result = summarize_detection(
        [pred([A, B], [0.9, 0.8], "first"), pred([C], [0.7], "second")],
        [target([A, B], "first"), target([C], "second")],
    )
    assert result["AP50"] == 1.0
    assert result["AP50_95"] == 1.0
    assert result["precision"] == result["recall"] == 1.0
    assert (result["tp"], result["fp"], result["fn"], result["totalgt"]) == (3, 0, 0, 3)


def test_duplicate_detection_does_not_match_twice():
    result = summarize_detection([pred([A, A], [0.9, 0.8])], [target([A])])
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["precision"] == 0.5
    # A duplicate after complete recall does not reduce interpolated AP.
    assert result["AP50"] == 1.0


def test_false_positive_before_true_positive_reduces_ap():
    result = summarize_detection([pred([B, A], [0.9, 0.8])], [target([A])])
    assert result["AP50"] == pytest.approx(0.5)
    assert result["AP50_95"] == pytest.approx(0.5)


def test_missed_gt_and_101_point_interpolation():
    result = summarize_detection([pred([A], [0.9])], [target([A, B])])
    assert result["recall"] == 0.5
    assert result["fn"] == 1
    assert result["AP50"] == pytest.approx(51 / 101)


def test_iou_threshold_changes_ap_but_not_claimed_perfect_match():
    # IoU = 80 / 100 = 0.8: matches thresholds 0.50 through 0.80 inclusive.
    result = summarize_detection([pred([[0, 0, 8, 10]], [0.9])], [target([A])])
    assert result["AP50"] == 1.0
    assert result["AP50_95"] == pytest.approx(0.7)


def test_one_prediction_cannot_match_two_overlapping_people():
    second_gt = [1.0, 0.0, 11.0, 10.0]
    result = summarize_detection([pred([A], [0.9])], [target([A, second_gt])])
    assert (result["tp"], result["fn"]) == (1, 1)


def test_confidence_threshold_affects_recall_not_ap():
    predictions, targets = [pred([A], [0.1])], [target([A])]
    low = summarize_detection(predictions, targets, confidence_threshold=0.05)
    high = summarize_detection(predictions, targets, confidence_threshold=0.25)
    assert low["AP50"] == high["AP50"] == 1.0
    assert low["recall"] == 1.0
    assert high["recall"] == 0.0
    assert high["precision"] is None


def test_clean_conditioned_failure_excludes_original_misses_and_ineligible_people():
    result = clean_conditioned_failure(
        [pred([A, C], [0.9, 0.8])],
        [pred([B, C], [0.9, 0.8])],
        [target([A, B, C])],
        [[True, True, False]],
    )
    assert result["numerator"] == 1
    assert result["denominator"] == 1
    assert result["rate"] == 1.0
    assert result["eligible_total"] == 2
    assert result["newly_detected_eligible"] == 1


def test_matching_uses_all_gt_before_eligibility_filter():
    # A prediction belongs more strongly to the ineligible person. It must not
    # be reassigned to the overlapping eligible person when computing failure.
    second_gt = [1.0, 0.0, 11.0, 10.0]
    result = clean_conditioned_failure(
        [pred([second_gt], [0.9])],
        [pred([], [])],
        [target([A, second_gt])],
        [[True, False]],
    )
    assert result["denominator"] == 0
    assert result["rate"] is None


def test_empty_cases_are_json_safe_and_not_reported_as_success():
    no_predictions = summarize_detection([pred([], [])], [target([A])])
    assert no_predictions["AP50"] == 0
    assert no_predictions["recall"] == 0
    assert no_predictions["precision"] is None
    no_gt = summarize_detection([pred([A], [0.9])], [target([])])
    assert no_gt["AP50"] is None
    assert no_gt["recall"] is None
    assert no_gt["precision"] == 0
    empty = summarize_detection([], [])
    assert empty["AP50_95"] is None
    failure = clean_conditioned_failure([pred([], [])], [pred([], [])], [target([A])])
    assert failure["rate"] is None
    json.dumps([no_predictions, no_gt, empty, failure], allow_nan=False)


def test_confidence_boundary_is_inclusive_and_score_ties_are_stable():
    result = summarize_detection([pred([B, A], [0.25, 0.25])], [target([A])])
    assert (result["tp"], result["fp"]) == (1, 1)
    assert result["AP50"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "predictions, targets, message",
    [
        ([pred([A], [])], [target([A])], "scores"),
        ([pred([A], [float("nan")])], [target([A])], "nonfinite"),
        ([pred([[10, 0, 0, 10]], [0.9])], [target([A])], "reversed"),
        ([pred([A], [0.9], "wrong")], [target([A])], "image_id mismatch"),
        ([pred([A], [0.9])], [], "same number"),
    ],
)
def test_malformed_inputs_fail_explicitly(predictions, targets, message):
    with pytest.raises(ValueError, match=message):
        summarize_detection(predictions, targets)


def test_eligibility_length_is_validated():
    with pytest.raises(ValueError, match="align"):
        clean_conditioned_failure([pred([A], [0.9])], [pred([], [])], [target([A])], [[]])


def test_torch_tensor_inputs_detach_without_changing_metric_values():
    torch = pytest.importorskip("torch")
    prediction = {
        "boxes": torch.tensor([A], requires_grad=True),
        "scores": torch.tensor([0.9], requires_grad=True),
    }
    truth = {"boxes": torch.tensor([A])}
    result = summarize_detection([prediction], [truth])
    assert result["AP50"] == 1.0
    failure = clean_conditioned_failure([prediction], [prediction], [truth], [torch.tensor([True])])
    assert failure["rate"] == 0.0
    assert prediction["boxes"].grad is None
