"""Offline photo preparation, mask-constrained compositing, and paired evaluation.

Extracted from the photo experiments without their private paths or photo IDs.
The CLI never sends images to a remote service. Masks are reviewed inputs: white
means editable clothing, black means pixels that must remain unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_mask(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    if mask.size != size:
        raise ValueError("Mask dimensions must match the orientation-corrected photograph")
    mask = mask.convert("L")
    values = np.asarray(mask)
    if not np.isin(values, [0, 255]).all():
        raise ValueError("Use a reviewed binary mask: 0 outside, 255 inside clothing")
    if not np.any(values):
        raise ValueError("The clothing mask is empty")
    return mask


def prepare_inputs(image: Image.Image, mask: Image.Image, canvas: tuple[int, int]):
    """Pad without rescaling. Return API input, transparent edit mask, and crop."""
    mask = validate_mask(mask, image.size)
    width, height = canvas
    if width < image.width or height < image.height:
        raise ValueError("Canvas must contain the full image; resize and review masks first")
    left, top = (width - image.width) // 2, (height - image.height) // 2
    crop = [left, top, left + image.width, top + image.height]
    padded = Image.new("RGB", canvas, (114, 114, 114))
    padded.paste(image.convert("RGB"), (left, top))
    alpha = Image.new("L", canvas, 255)
    alpha.paste(ImageOps.invert(mask), (left, top))
    api_mask = Image.new("RGBA", canvas, (255, 255, 255, 255))
    api_mask.putalpha(alpha)
    return padded, api_mask, crop


def compose_edit(
    original: Image.Image,
    generated: Image.Image,
    mask: Image.Image,
    crop: list[int],
    feather: float = 0.5,
):
    """Feather inward only, so pixels outside the reviewed mask stay exact."""
    mask = validate_mask(mask, original.size)
    if not math.isfinite(feather) or feather < 0:
        raise ValueError("Feather radius must be finite and non-negative")
    if len(crop) != 4 or any(type(value) is not int for value in crop):
        raise ValueError("Crop must contain four integer pixel coordinates")
    x1, y1, x2, y2 = crop
    if not (0 <= x1 < x2 <= generated.width and 0 <= y1 < y2 <= generated.height):
        raise ValueError("Crop is outside the generated image")
    if (x2 - x1, y2 - y1) != original.size:
        raise ValueError("Generated crop dimensions differ from the original")
    support = np.asarray(mask)
    alpha = np.minimum(np.asarray(mask.filter(ImageFilter.GaussianBlur(feather))), support)
    result = Image.composite(
        generated.convert("RGB").crop(crop), original.convert("RGB"), Image.fromarray(alpha)
    )
    changed = np.any(np.asarray(result) != np.asarray(original.convert("RGB")), axis=2)
    outside = int(changed[support == 0].sum())
    if outside:
        raise RuntimeError("Compositing changed pixels outside the reviewed mask")
    return result, {"outside_mask_changed_pixels": outside, "changed_pixels": int(changed.sum())}


def validate_box(box, size=None):
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Expected four finite xyxy coordinates")
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Box must have positive width and height")
    if size and not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
        raise ValueError("Target box is outside the oriented image")


def box_iou(box, target):
    x1, y1 = max(box[0], target[0]), max(box[1], target[1])
    x2, y2 = min(box[2], target[2]), min(box[3], target[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    target_area = (target[2] - target[0]) * (target[3] - target[1])
    return intersection / (area + target_area - intersection)


def match_target(boxes, scores, target, match_iou=0.5):
    """Keep full-target matching separate from a center-inside diagnostic."""
    validate_box(target)
    if not 0 < match_iou <= 1 or len(boxes) != len(scores):
        raise ValueError("Invalid IoU threshold or mismatched boxes and scores")
    candidates = []
    for box, score in zip(boxes, scores):
        validate_box(box)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Confidence must be finite and in [0, 1]")
        candidates.append(
            {"box": list(box), "confidence": float(score), "iou": box_iou(box, target)}
        )
    matched = [row for row in candidates if row["iou"] >= match_iou]
    local = [
        row
        for row in candidates
        if target[0] <= (row["box"][0] + row["box"][2]) / 2 <= target[2]
        and target[1] <= (row["box"][1] + row["box"][3]) / 2 <= target[3]
    ]

    def best(rows):
        return max(rows, key=lambda row: row["confidence"]) if rows else None

    match = best(matched)
    return {
        "matched": match,
        "center_inside_candidate": best(local),
        "aggregate_score": match["confidence"] if match else 0.0,
        "no_match": match is None,
    }


def letterbox(image: Image.Image, size=416):
    """Use the historical OpenCV linear resize, preserving actual x/y scales."""
    import cv2

    if size < 32 or size % 32:
        raise ValueError("Detector size must be a positive multiple of 32")
    ratio = min(size / image.width, size / image.height)
    width, height = max(1, round(image.width * ratio)), max(1, round(image.height * ratio))
    left, top = (size - width) // 2, (size - height) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + height, left : left + width] = cv2.resize(
        np.asarray(image.convert("RGB")), (width, height), interpolation=cv2.INTER_LINEAR
    )
    return canvas, {
        "left": left,
        "top": top,
        "scale_x": width / image.width,
        "scale_y": height / image.height,
        "resized_width": width,
        "resized_height": height,
    }


def transform_box(box, geometry, inverse=False):
    sx, sy = geometry["scale_x"], geometry["scale_y"]
    x, y = geometry["left"], geometry["top"]
    if inverse:
        return [(box[0] - x) / sx, (box[1] - y) / sy, (box[2] - x) / sx, (box[3] - y) / sy]
    return [box[0] * sx + x, box[1] * sy + y, box[2] * sx + x, box[3] * sy + y]


def annotate(image, boxes, scores, target, diagnostic, threshold):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=max(12, round(image.width / 70)))
    draw.rectangle(target, outline="#999999", width=2)
    match = diagnostic["matched"]
    local = diagnostic["center_inside_candidate"] if match is None else None
    for box, score in zip(boxes, scores):
        is_match = match is not None and box == match["box"]
        is_local = local is not None and box == local["box"]
        if score < threshold and not is_match and not is_local:
            continue
        color = "#c43dba" if is_local else "#00a870" if score >= threshold else "#e49000"
        draw.rectangle(box, outline=color, width=3)
        label = f"{'center candidate' if is_local else 'person'} {score:.4f}"
        position = (max(0, box[0]), max(0, box[1] - font.size - 6))
        draw.rectangle(draw.textbbox(position, label, font=font), fill="white")
        draw.text(position, label, fill=color, font=font)
    return result


def evaluate_pair(args):
    import torch
    from .advtiles_render import FrozenYOLOv5

    original, edited = read_rgb(args.original), read_rgb(args.edited)
    if original.size != edited.size:
        raise ValueError("Original and edited frames must have identical dimensions")
    validate_box(args.target_box, original.size)
    if not 0 < args.confidence <= 1:
        raise ValueError("Confidence threshold must be in (0, 1]")
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory")
    detector = FrozenYOLOv5(device=args.device)
    args.output.mkdir(parents=True)
    rows = {}
    for label, image in (("original", original), ("edited", edited)):
        pixels, geometry = letterbox(image, args.size)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(args.device).float() / 255
        with torch.inference_mode():
            prediction = detector.predictions(detector(tensor), threshold=0.001, iou=0.45)[0]
        boxes = [transform_box(box, geometry, inverse=True) for box in prediction["boxes"]]
        diagnostic = match_target(boxes, prediction["scores"], args.target_box)
        rows[label] = {
            **diagnostic,
            "boxes": boxes,
            "scores": prediction["scores"],
            "letterbox": geometry,
        }
        annotate(
            image, boxes, prediction["scores"], args.target_box, diagnostic, args.confidence
        ).save(args.output / f"{label}-detections.png")
    eligible = rows["original"]["aggregate_score"] >= args.confidence
    edited_row = rows["edited"]
    local = edited_row["center_inside_candidate"]
    write_json(
        args.output / "evaluation.json",
        {
            "detector": "YOLOv5s v7 (pinned weights)",
            "input_size": args.size,
            "confidence_threshold": args.confidence,
            "candidate_floor": 0.001,
            "nms_iou": 0.45,
            "match_iou": 0.5,
            "target_box": args.target_box,
            "original_sha256": sha256(args.original),
            "edited_sha256": sha256(args.edited),
            "eligible": eligible,
            "below_threshold_on_eligible_pair": eligible
            and edited_row["aggregate_score"] < args.confidence,
            "unmatched_center_candidate_above_threshold": bool(
                edited_row["no_match"] and local and local["confidence"] >= args.confidence
            ),
            "score_note": "No match is encoded as aggregate_score=0, not a predicted confidence of zero.",
            "rows": rows,
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Pad a photograph and reviewed mask; no API call")
    prepare.add_argument("--image", type=Path, required=True)
    prepare.add_argument("--mask", type=Path, required=True)
    prepare.add_argument("--canvas", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), required=True)
    prepare.add_argument("--output", type=Path, required=True)
    compose = commands.add_parser("compose", help="Restore the original outside a reviewed mask")
    compose.add_argument("--prepared", type=Path, required=True)
    compose.add_argument("--generated", type=Path, required=True)
    compose.add_argument("--feather", type=float, default=0.5)
    compose.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser(
        "evaluate", help="Compare a pair using the pinned YOLOv5s adapter"
    )
    evaluate.add_argument("--original", type=Path, required=True)
    evaluate.add_argument("--edited", type=Path, required=True)
    evaluate.add_argument("--target-box", type=float, nargs=4, required=True)
    evaluate.add_argument("--size", type=int, default=416)
    evaluate.add_argument("--confidence", type=float, default=0.5)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        evaluate_pair(args)
    elif args.command == "prepare":
        image = read_rgb(args.image)
        with Image.open(args.mask) as source:
            mask = validate_mask(source, image.size)
        padded, api_mask, crop = prepare_inputs(image, mask, tuple(args.canvas))
        args.output.mkdir(parents=True, exist_ok=False)
        image.save(args.output / "original.png")
        mask.save(args.output / "garment-mask.png")
        padded.save(args.output / "input.png")
        api_mask.save(args.output / "api-mask.png")
        names = ("original.png", "garment-mask.png", "input.png", "api-mask.png")
        write_json(
            args.output / "preparation.json",
            {
                "format": "camouflage-photo-input-v1",
                "crop_xyxy": crop,
                "canvas_size": args.canvas,
                "original_size": list(image.size),
                "hashes": {name: sha256(args.output / name) for name in names},
            },
        )
    else:
        metadata = json.loads((args.prepared / "preparation.json").read_text(encoding="utf-8"))
        for name in ("original.png", "garment-mask.png", "input.png", "api-mask.png"):
            if sha256(args.prepared / name) != metadata["hashes"][name]:
                raise ValueError(f"Prepared input changed: {name}")
        original = read_rgb(args.prepared / "original.png")
        generated = read_rgb(args.generated)
        if list(generated.size) != metadata["canvas_size"]:
            raise ValueError("Generated dimensions differ from the prepared canvas")
        with Image.open(args.prepared / "garment-mask.png") as mask:
            result, integrity = compose_edit(
                original, generated, mask, metadata["crop_xyxy"], args.feather
            )
        args.output.mkdir(parents=True, exist_ok=False)
        result.save(args.output / "edited.png")
        write_json(
            args.output / "integrity.json",
            {
                **integrity,
                "generated_sha256": sha256(args.generated),
                "edited_sha256": sha256(args.output / "edited.png"),
                "feather": args.feather,
            },
        )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
