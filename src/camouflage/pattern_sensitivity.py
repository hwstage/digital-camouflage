"""Deterministic frozen-texture and image-domain sensitivity transforms."""

import io
import math

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF


def conditions():
    result = {"original": {"domain": "texture", "op": "identity", "value": 1}}
    families = {
        "hue": [-0.1, -0.05, 0.05, 0.1],
        "saturation": [0.0, 0.5, 1.5],
        "brightness": [0.7, 1.3],
        "contrast": [0.5, 1.5, 2.0],
        "gamma": [0.7, 1.4],
        "resolution": [2, 4, 8, 16],
        "blur": [1.0, 2.0],
        "repeat": [2, 4],
        "rotate": [-30.0, -15.0, 15.0, 30.0],
        "perspective": [-0.3, -0.15, 0.15, 0.3],
    }
    for op, values in families.items():
        for value in values:
            key = f"{op}_{value:g}".replace("-", "minus").replace(".", "p")
            result[key] = {"domain": "texture", "op": op, "value": value}
    for name, gains in [("warm", [1.1, 1.0, 0.9]), ("cool", [0.9, 1.0, 1.1])]:
        result[name] = {"domain": "texture", "op": "rgb_gain", "value": gains}
    for op, values in [("jpeg", [90, 50, 20]), ("blur", [1.0, 2.0]), ("resolution", [2, 4])]:
        for value in values:
            result[f"image_{op}_{value:g}"] = {"domain": "image", "op": op, "value": value}
    return result


CONDITIONS = conditions()
TRANSFER_CONDITIONS = [
    "original",
    "hue_0p1",
    "saturation_0",
    "contrast_0p5",
    "resolution_8",
    "rotate_30",
    "perspective_0p3",
    "image_jpeg_20",
]


def warp_uv(texture, op, value):
    """Inverse map in normalized UV space; periodic padding preserves coverage.

    Perspective forward map: u=x/(1+k*x), v=y/(1+k*x).
    This distorts the texture coordinates, not the 3D camera or silhouette.
    """
    h, w = texture.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=texture.device),
        torch.linspace(-1, 1, w, device=texture.device),
        indexing="ij",
    )
    if op == "rotate":
        a = math.radians(value)
        x, y = math.cos(a) * xx + math.sin(a) * yy, -math.sin(a) * xx + math.cos(a) * yy
    elif op == "perspective":
        denominator = 1 - value * xx
        x, y = xx / denominator, yy / denominator
    else:
        raise ValueError(op)
    # Repeat 3x3 then sample the central copy, retaining bilinear wrap at borders.
    x, y = torch.remainder(x + 1, 2) - 1, torch.remainder(y + 1, 2) - 1
    grid = torch.stack(
        [
            ((x + 1) * 0.5 * (w - 1) + w) / (3 * w - 1) * 2 - 1,
            ((y + 1) * 0.5 * (h - 1) + h) / (3 * h - 1) * 2 - 1,
        ],
        -1,
    )[None]
    return F.grid_sample(texture.repeat(1, 3, 3)[None], grid, align_corners=True)[0]


def transform_tensor(image, spec):
    op, value = spec["op"], spec["value"]
    if op == "identity":
        return image
    if op in ("hue", "saturation", "brightness", "contrast", "gamma"):
        out = getattr(TF, "adjust_" + op)(image, value)
    elif op == "rgb_gain":
        out = image * image.new_tensor(value)[:, None, None]
    elif op == "resolution":
        h, w = image.shape[-2:]
        small = F.interpolate(
            image[None], (max(1, round(h / value)), max(1, round(w / value))), mode="area"
        )
        out = F.interpolate(small, (h, w), mode="bilinear", align_corners=False)[0]
    elif op == "blur":
        kernel = 2 * math.ceil(3 * value) + 1
        out = TF.gaussian_blur(image, [kernel, kernel], [value, value])
    elif op == "repeat":
        h, w = image.shape[-2:]
        small = F.interpolate(image[None], (max(1, h // value), max(1, w // value)), mode="area")[0]
        out = F.interpolate(
            small.repeat(1, value, value)[None], (h, w), mode="bilinear", align_corners=False
        )[0]
    elif op in ("rotate", "perspective"):
        out = warp_uv(image, op, value)
    elif op == "jpeg":
        stream = io.BytesIO()
        TF.to_pil_image(image.detach().cpu()).save(
            stream, format="JPEG", quality=value, subsampling=2
        )
        stream.seek(0)
        with Image.open(stream) as decoded:
            out = TF.to_tensor(decoded.convert("RGB")).to(image)
    else:
        raise ValueError(op)
    return out.clamp(0, 1)


def transform_textures(textures, condition):
    spec = CONDITIONS[condition]
    if spec["domain"] != "texture":
        return textures
    return [transform_tensor(texture, spec) for texture in textures]


def transform_images(images, condition):
    spec = CONDITIONS[condition]
    if spec["domain"] != "image":
        return images
    return torch.stack([transform_tensor(image, spec) for image in images])
