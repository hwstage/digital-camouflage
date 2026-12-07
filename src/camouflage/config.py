"""Configuration and reproducible, project-local runtime paths."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def project_root() -> Path:
    # Editable installation is the documented development setup.
    return Path(__file__).resolve().parents[2]


def configure_runtime(root: Path | None = None) -> None:
    root = root or project_root()
    for name, relative in {
        "YOLO_CONFIG_DIR": ".cache/ultralytics",
        "TORCH_HOME": ".cache/torch",
        "MPLCONFIGDIR": ".cache/matplotlib",
    }.items():
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(directory))


def load_config(path: str | Path | None = None) -> dict:
    root = project_root()
    source = Path(path).resolve() if path else root / "configs/base.yaml"
    with source.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    for key in ("data_root", "weights", "output_root", "annotations_path"):
        if config.get(key) is not None:
            value = Path(config[key])
            config[key] = str(value if value.is_absolute() else root / value)
    if config["image_size"] < 32 or config["image_size"] % 32:
        raise ValueError("image_size must be a positive multiple of 32")
    if config["batch_size"] < 1:
        raise ValueError("batch_size must be >= 1")
    if config["patch"]["opacity"] <= 0 or config["patch"]["opacity"] > 1:
        raise ValueError("patch.opacity must be in (0, 1]")
    config["config_source"] = str(source)
    return config


def seed_everything(seed: int, cpu_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(cpu_threads)
    torch.backends.cudnn.benchmark = False


def resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable; use doctor or explicitly set --device cpu"
        )
    return device


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)
