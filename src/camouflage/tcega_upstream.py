"""Pinned upstream training labels, including original empty-file sentinels."""

import hashlib
import json
from pathlib import Path

from torchvision.transforms.functional import to_pil_image

from .config import file_sha256, project_root, save_json
from .tcega import COMMIT, VENDOR
from ._vendor.tcega.yolo2.load_data import InriaDataset


def prepare_upstream_cache(data_root, upstream):
    upstream = Path(upstream)
    labels = upstream / "data/train_labels"
    raw = Path(data_root) / "raw/INRIAPerson/Train/pos"
    pins = json.loads((VENDOR / "upstream_training_sha256.json").read_text(encoding="utf-8"))
    for relative, expected in pins.items():
        if file_sha256(upstream / relative) != expected:
            raise ValueError("Pinned upstream training asset changed: " + relative)
    dataset = InriaDataset(str(raw), str(labels), 15, 416, shuffle=True)
    if len(dataset) != 614:
        raise ValueError("Upstream reproduction requires all 614 Train positives")
    definition = {
        "format_version": 1,
        "label_source": "upstream_provided",
        "commit": COMMIT,
        "image_order": dataset.img_names,
        "images": {p.name: file_sha256(p) for p in sorted(raw.iterdir()) if p.is_file()},
        "labels": {p.name: file_sha256(p) for p in sorted(labels.glob("*.txt"))},
        "loader": file_sha256(VENDOR / "yolo2/load_data.py"),
        "adapter": file_sha256(Path(__file__)),
    }
    key = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path(data_root) / "processed/inria/tcega" / key
    manifest = folder / "manifest.json"
    if manifest.exists():
        cache = json.loads(manifest.read_text(encoding="utf-8"))
        if cache["definition"] != definition:
            raise ValueError("Upstream cache identity mismatch")
        for record in cache["records"]:
            if file_sha256(folder / record["file"]) != record["image_sha256"]:
                raise ValueError("Upstream cached image changed")
        return folder, cache
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(len(dataset)):
        image, label = dataset[i]
        if label.shape != (15, 5):
            raise ValueError("Unexpected upstream padded label shape")
        image_id = "Train__pos__" + Path(dataset.img_names[i]).stem
        name = image_id + ".png"
        to_pil_image(image).save(folder / name)
        # Keep the complete padded tensor: empty upstream files use a class-1
        # all-ones dummy row, which must not be replaced by an empty label set.
        records.append(
            {
                "image_id": image_id,
                "file": name,
                "labels": label.tolist(),
                "relative_path": "Train/pos/" + dataset.img_names[i],
                "image_sha256": file_sha256(folder / name),
            }
        )
    cache = {"definition": definition, "records": records}
    save_json(manifest, cache)
    return folder, cache


def default_upstream():
    return project_root() / "third_party" / ("Adversarial_Texture-" + COMMIT)
