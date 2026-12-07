"""Prepare all six person-positive Mobima images as an external-only challenge."""

from collections import Counter
import json

from PIL import Image, ImageDraw, ImageOps

from camouflage.config import file_sha256, project_root, save_json
from camouflage.environment_data import frame


def main():
    root = project_root()
    folder = root / "data/raw/MobimaWoodlands/images/MobimaWoodlands"
    out = root / "data/processed/environments/mobima_external"
    (out / "images").mkdir(parents=True, exist_ok=True)
    records, inventory = [], []
    for annotation in sorted(folder.rglob("*.json")):
        data = json.loads(annotation.read_text())
        if not any(c["id"] == 4 and c["name"] == "person" for c in data["categories"]):
            raise ValueError("Person category changed")
        positives = Counter(a["image_id"] for a in data["annotations"] if a["category_id"] == 4)
        inventory.append(
            {
                "season": annotation.parent.name,
                "official_split": annotation.stem,
                "images": len(data["images"]),
                "person_positive_images": len(positives),
                "person_instances": sum(positives.values()),
            }
        )
        for entry in data["images"]:
            if entry["id"] not in positives:
                continue
            path = annotation.parent / entry["file_name"]
            boxes = []
            for a in data["annotations"]:
                if a["image_id"] == entry["id"] and a["category_id"] == 4:
                    x, y, w, h = a["bbox"]
                    if a.get("iscrowd", 0):
                        raise ValueError("Crowd unsupported")
                    boxes.append([x, y, x + w, y + h])
            identity = "mobima__" + annotation.parent.name + "__" + path.stem
            with Image.open(path) as image:
                size = list(image.size)
                transformed, manual, labels = frame(image, boxes)
            file = f"images/{identity}.png"
            transformed.save(out / file)
            records.append(
                {
                    "image_id": identity,
                    "file": file,
                    "domain": "forest",
                    "split": "external",
                    "dataset": "mobima",
                    "group": "mobima:" + annotation.parent.name,
                    "source_path": path.relative_to(root).as_posix(),
                    "source_sha256": file_sha256(path),
                    "annotation_path": annotation.relative_to(root).as_posix(),
                    "annotation_sha256": file_sha256(annotation),
                    "original_size_wh": size,
                    "original_boxes": boxes,
                    "manual_boxes": manual,
                    "labels": labels,
                    "image_sha256": file_sha256(out / file),
                    "official_split": annotation.stem,
                }
            )
    save_json(
        out / "manifest.json",
        {
            "records": records,
            "inventory": inventory,
            "source": "https://doi.org/10.35097/1749",
            "license": "CC BY-SA 4.0",
            "authors": "Lukas Michiels; Emilio Rivera Cedeno; Manuel Westermann; Marcus Geimer",
            "archive_sha256": file_sha256(root / "data/raw/MobimaWoodlands/dataset.tar"),
            "official_archive_md5_verified": "a4c0a8c3993ea015fac9bf96a2f18d76",
            "policy": "All person-positive images, external evaluation only; no train/test reuse in this experiment",
        },
    )
    canvas = Image.new("RGB", (6 * 240, 260), "white")
    draw = ImageDraw.Draw(canvas)
    for i, record in enumerate(records):
        image = Image.open(out / record["file"]).convert("RGB")
        d = ImageDraw.Draw(image)
        for box in record["manual_boxes"]:
            d.rectangle(box, outline="red", width=2)
        canvas.paste(ImageOps.contain(image, (238, 238)), (i * 240, 0))
        draw.text((i * 240 + 2, 240), record["image_id"], fill="black")
    canvas.save(out / "preview.jpg", quality=92)
    print(json.dumps({"inventory": inventory, "external_images": len(records)}))


if __name__ == "__main__":
    main()
