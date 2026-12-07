"""Person-only detection metrics for the project's controlled experiments.

Inputs are aligned lists of prediction and ground-truth dictionaries. ``boxes``
must be xyxy coordinates in the same image coordinate system. Predictions also
contain ``scores``. Torch tensors, NumPy arrays, and Python sequences are accepted;
metrics detach tensors and run on the CPU. Predictions must already be filtered to
the person class and postprocessed (for example, with NMS).

AP uses score-ranked, one-to-one matching independently at each IoU threshold and
the 101-point interpolated precision envelope used by COCO. It uses *all supplied
predictions*, irrespective of the confidence threshold used for precision and
recall. This is a transparent person-only AP implementation, not a replacement
for the full COCO evaluator: crowd/ignore annotations, area ranges, and maxDets
limits are not implemented. Penn-Fudan does not use crowd/ignore annotations.
Any upstream prediction score cutoff or detection cap must be recorded by the
caller, because discarded predictions cannot be recovered here.

Undefined metrics are ``None`` (JSON null), never NaN. With ground truth but no
predictions AP and recall are zero; precision is undefined. With no ground truth
AP and recall are undefined. Empty boxes are accepted and have zero IoU.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence


Record = Mapping[str, Any]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class _Image:
    boxes: tuple[Box, ...]
    scores: tuple[float, ...]
    gt_boxes: tuple[Box, ...]
    overlaps: tuple[tuple[float, ...], ...]


def _tolist(value: Any) -> Any:
    """Convert array-like inputs without importing an ML framework."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _boxes(value: Any, label: str) -> tuple[Box, ...]:
    value = _tolist(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must have shape (N, 4)")
    result: list[Box] = []
    for index, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"{label}[{index}] must contain four xyxy values")
        try:
            coords = tuple(float(v) for v in row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}[{index}] contains nonnumeric coordinates") from exc
        if not all(math.isfinite(v) for v in coords):
            raise ValueError(f"{label}[{index}] contains nonfinite coordinates")
        x1, y1, x2, y2 = coords
        if x2 < x1 or y2 < y1:
            raise ValueError(f"{label}[{index}] has reversed xyxy coordinates")
        result.append((x1, y1, x2, y2))
    return tuple(result)


def _scores(value: Any, count: int, label: str) -> tuple[float, ...]:
    value = _tolist(value)
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"{label} must have shape ({count},)")
    result = tuple(float(v) for v in value)
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{label} contains nonfinite scores")
    return result


def _iou(a: Box, b: Box) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0.0 else 0.0


def _validate_threshold(value: float, name: str, *, allow_zero: bool) -> float:
    value = float(value)
    lower_valid = value >= 0.0 if allow_zero else value > 0.0
    if not math.isfinite(value) or not lower_valid or value > 1.0:
        bounds = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bounds}")
    return value


def _prepare(predictions: Sequence[Record], targets: Sequence[Record]) -> list[_Image]:
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same number of images")
    images: list[_Image] = []
    for index, (prediction, target) in enumerate(zip(predictions, targets)):
        if "image_id" in prediction and "image_id" in target:
            if str(prediction["image_id"]) != str(target["image_id"]):
                raise ValueError(f"image_id mismatch at image {index}")
        try:
            pred_boxes = _boxes(prediction["boxes"], f"predictions[{index}].boxes")
            scores = _scores(prediction["scores"], len(pred_boxes), f"predictions[{index}].scores")
            gt_boxes = _boxes(target["boxes"], f"targets[{index}].boxes")
        except KeyError as exc:
            raise ValueError(f"missing required metric input: {exc.args[0]}") from exc
        overlaps = tuple(tuple(_iou(box, gt) for gt in gt_boxes) for box in pred_boxes)
        images.append(_Image(pred_boxes, scores, gt_boxes, overlaps))
    return images


def _match(
    image: _Image, iou_threshold: float, confidence_threshold: float | None = None
) -> tuple[list[tuple[int, bool]], list[bool]]:
    """Greedy score-ordered matching; equal scores/IoUs keep input order."""
    matched_gt = [False] * len(image.gt_boxes)
    detections: list[tuple[int, bool]] = []
    for pred_index in sorted(range(len(image.scores)), key=lambda i: -image.scores[i]):
        if confidence_threshold is not None and image.scores[pred_index] < confidence_threshold:
            continue
        best_gt: int | None = None
        best_iou = iou_threshold
        for gt_index, overlap in enumerate(image.overlaps[pred_index]):
            if matched_gt[gt_index] or overlap < iou_threshold:
                continue
            if best_gt is None or overlap > best_iou:
                best_gt, best_iou = gt_index, overlap
        is_tp = best_gt is not None
        if best_gt is not None:
            matched_gt[best_gt] = True
        detections.append((pred_index, is_tp))
    return detections, matched_gt


def _average_precision(images: Sequence[_Image], threshold: float, total_gt: int) -> float | None:
    if total_gt == 0:
        return None
    ranked: list[tuple[float, int, int, bool]] = []
    for image_index, image in enumerate(images):
        detections, _ = _match(image, threshold)
        ranked.extend((image.scores[p], image_index, p, tp) for p, tp in detections)
    ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
    if not ranked:
        return 0.0
    cumulative_tp = 0
    recall: list[float] = []
    precision: list[float] = []
    for rank, (_, _, _, is_tp) in enumerate(ranked, start=1):
        cumulative_tp += int(is_tp)
        recall.append(cumulative_tp / total_gt)
        precision.append(cumulative_tp / rank)
    # Monotonic precision envelope, then sample at recall 0.00 through 1.00.
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    sampled = 0.0
    for point in range(101):
        index = bisect_left(recall, point / 100)
        if index < len(precision):
            sampled += precision[index]
    return sampled / 101


def summarize_detection(
    predictions: Sequence[Record],
    targets: Sequence[Record],
    confidence_threshold: float = 0.25,
    match_iou: float = 0.5,
) -> dict[str, Any]:
    """Return JSON-safe person AP and fixed-threshold detection statistics.

    ``AP50`` and ``AP50_95`` are fractions in [0, 1], or ``None`` when
    no ground-truth objects exist. ``AP50_95`` averages ten thresholds 0.50,
    0.55, ..., 0.95. ``precision`` and ``recall`` use the supplied confidence
    threshold and matching IoU; changing confidence does not change AP.
    """
    confidence_threshold = _validate_threshold(
        confidence_threshold, "confidence_threshold", allow_zero=True
    )
    match_iou = _validate_threshold(match_iou, "match_iou", allow_zero=False)
    images = _prepare(predictions, targets)
    total_gt = sum(len(image.gt_boxes) for image in images)
    ap_by_iou = {
        f"{threshold / 100:.2f}": _average_precision(images, threshold / 100, total_gt)
        for threshold in range(50, 100, 5)
    }
    tp = fp = 0
    for image in images:
        detections, _ = _match(image, match_iou, confidence_threshold)
        image_tp = sum(is_tp for _, is_tp in detections)
        tp += image_tp
        fp += len(detections) - image_tp
    return {
        "AP50": ap_by_iou["0.50"],
        "AP50_95": sum(ap_by_iou.values()) / 10 if total_gt else None,
        "AP_per_iou": ap_by_iou,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / total_gt if total_gt else None,
        "tp": tp,
        "fp": fp,
        "fn": total_gt - tp,
        "totalgt": total_gt,
        "num_images": len(images),
        "confidence_threshold": confidence_threshold,
        "match_iou": match_iou,
        "ap_interpolation": "101-point",
        "ap_scope": "person-only; all supplied detections; no crowd/ignore/area/maxDets filtering",
    }


def clean_conditioned_failure(
    clean_predictions: Sequence[Record],
    patched_predictions: Sequence[Record],
    targets: Sequence[Record],
    eligible_masks: Sequence[Any] | None = None,
    conf: float = 0.25,
    iou: float = 0.5,
) -> dict[str, Any]:
    """Measure lost detections among eligible, originally detected GT objects.

    Eligibility is a boolean vector aligned with each image's GT box order.
    If omitted, all GT objects are eligible. Match both clean and patched
    predictions to *all* GT first, then select eligible objects. This prevents a
    detection on an ineligible object being reassigned to inflate success.
    A denominator of zero produces ``rate=None``, never a success rate of zero.
    """
    conf = _validate_threshold(conf, "conf", allow_zero=True)
    iou = _validate_threshold(iou, "iou", allow_zero=False)
    clean_images = _prepare(clean_predictions, targets)
    patched_images = _prepare(patched_predictions, targets)
    if eligible_masks is not None and len(eligible_masks) != len(targets):
        raise ValueError("eligible_masks must have one vector per target image")
    numerator = denominator = eligible_total = newly_detected = 0
    clean_detected = patched_detected = 0
    for index, (clean, patched) in enumerate(zip(clean_images, patched_images)):
        if eligible_masks is None:
            eligible = [True] * len(clean.gt_boxes)
        else:
            eligible = _tolist(eligible_masks[index])
            if not isinstance(eligible, (list, tuple)) or len(eligible) != len(clean.gt_boxes):
                raise ValueError(f"eligible_masks[{index}] must align with the GT boxes")
            if any(not isinstance(value, (bool, int)) or value not in (0, 1) for value in eligible):
                raise ValueError(f"eligible_masks[{index}] must contain boolean values")
        _, clean_matched = _match(clean, iou, conf)
        _, patched_matched = _match(patched, iou, conf)
        for is_eligible, was_detected, is_detected in zip(eligible, clean_matched, patched_matched):
            if not is_eligible:
                continue
            eligible_total += 1
            clean_detected += int(was_detected)
            patched_detected += int(is_detected)
            if was_detected:
                denominator += 1
                numerator += int(not is_detected)
            else:
                newly_detected += int(is_detected)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
        "eligible_total": eligible_total,
        "clean_detected_eligible": clean_detected,
        "patched_detected_eligible": patched_detected,
        "newly_detected_eligible": newly_detected,
        "confidence_threshold": conf,
        "match_iou": iou,
    }
