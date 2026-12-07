"""Frozen YOLO11n with a differentiable raw forward and separate evaluation NMS."""

from __future__ import annotations

import urllib.request
import ssl
from pathlib import Path

import certifi
import torch
from torch import Tensor, nn
from torchvision.ops import box_iou, nms

from .config import configure_runtime, file_sha256, save_json

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def prepare_weights(path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".pt.part")
        request = urllib.request.Request(
            WEIGHTS_URL, headers={"User-Agent": "digital-camouflage/0.1"}
        )
        with (
            urllib.request.urlopen(
                request, timeout=120, context=ssl.create_default_context(cafile=certifi.where())
            ) as response,
            temporary.open("wb") as stream,
        ):
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
        if temporary.stat().st_size < 1024 * 1024:
            raise RuntimeError("Unexpectedly small YOLO weight download")
        temporary.replace(path)
    info = {
        "path": str(path),
        "source": WEIGHTS_URL,
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
    }
    save_json(path.with_suffix(".json"), info)
    return info


def xywh_to_xyxy(boxes: Tensor) -> Tensor:
    return torch.cat((boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2), -1)


class FrozenYOLO11(nn.Module):
    def __init__(self, weights: str | Path, device: torch.device | str = "cpu"):
        super().__init__()
        configure_runtime()
        from ultralytics import YOLO

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Missing {weights}; run python -m camouflage prepare first")
        wrapper = YOLO(str(weights), task="detect")
        self.detector = wrapper.model.float().to(device).eval()
        for parameter in self.detector.parameters():
            parameter.requires_grad_(False)
        names = self.detector.names
        self.person_index = next(int(k) for k, name in names.items() if name == "person")
        self.class_count = len(names)
        self.weights_path = weights
        self.weights_sha256 = file_sha256(weights)

    def train(self, mode: bool = True):
        # Never update BatchNorm running statistics during pattern optimization.
        super().train(False)
        self.detector.eval()
        return self

    def _decoded(self, images: Tensor) -> Tensor:
        self.detector.eval()
        output = self.detector(images)
        prediction = output[0] if isinstance(output, tuple) else output
        expected = 4 + self.class_count
        if (
            not isinstance(prediction, Tensor)
            or prediction.ndim != 3
            or prediction.shape[1] != expected
        ):
            raise RuntimeError(
                "Expected YOLO11 decoded [B,4+classes,anchors] output; incompatible detector/version"
            )
        return prediction

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        prediction = self._decoded(images)
        return xywh_to_xyxy(prediction[:, :4].transpose(1, 2)), prediction[:, 4 + self.person_index]

    @torch.no_grad()
    def predict(
        self,
        images: Tensor,
        *,
        score_floor: float = 0.001,
        nms_iou: float = 0.7,
        max_detections: int = 100,
    ) -> list[dict]:
        prediction = self._decoded(images)
        boxes = xywh_to_xyxy(prediction[:, :4].transpose(1, 2))
        scores = prediction[:, 4 + self.person_index]
        person_wins = prediction[:, 4:].argmax(dim=1) == self.person_index
        results = []
        height, width = images.shape[-2:]
        for image_boxes, image_scores, image_person_wins in zip(
            boxes.float(), scores.float(), person_wins
        ):
            image_boxes = image_boxes.clone()
            image_boxes[:, 0::2].clamp_(0, width)
            image_boxes[:, 1::2].clamp_(0, height)
            valid = (
                image_person_wins
                & (image_scores >= score_floor)
                & (image_boxes[:, 2] > image_boxes[:, 0])
                & (image_boxes[:, 3] > image_boxes[:, 1])
            )
            image_boxes, image_scores = image_boxes[valid], image_scores[valid]
            # Bound NMS work on CPU fallback without changing high-scoring detections.
            if image_scores.numel() > 30000:
                keep = image_scores.topk(30000).indices
                image_boxes, image_scores = image_boxes[keep], image_scores[keep]
            keep = nms(image_boxes, image_scores, nms_iou)[:max_detections]
            results.append({"boxes": image_boxes[keep].cpu(), "scores": image_scores[keep].cpu()})
        return results


def person_suppression_loss(
    boxes: Tensor,
    scores: Tensor,
    targets: list[dict],
    applied_indices: list[list[int]],
    topk: int = 20,
) -> Tensor:
    """Mean of top person scores near each eligible GT. Selection is detached.

    The detector is frozen, but its input graph remains intact. Unlike YOLOv2,
    YOLO11 has no independent objectness channel: use decoded person scores.
    This is an explicitly documented surrogate, not an existing paper's exact loss.
    """
    terms = []
    for image_boxes, image_scores, target, indices in zip(boxes, scores, targets, applied_indices):
        detached = image_boxes.detach().float()
        centers = (detached[:, :2] + detached[:, 2:]) / 2
        for object_index in indices:
            gt = target["boxes"][object_index].to(detached)
            inside = ((centers >= gt[:2]) & (centers <= gt[2:])).all(dim=1)
            overlaps = box_iou(detached, gt[None]).squeeze(1)
            candidates = inside | (overlaps > 0.1)
            if not candidates.any():
                nearest = ((centers - (gt[:2] + gt[2:]) / 2) ** 2).sum(1).argmin()
                selected = image_scores[nearest : nearest + 1]
            else:
                selected = image_scores[candidates]
            terms.append(selected.topk(min(topk, selected.numel())).values.mean())
    if not terms:
        raise ValueError("No eligible person received a patch in this batch")
    return torch.stack(terms).mean()
