"""Actual 3D person + YOLOv5 + tile/layout detector gradients, before long training."""

from pathlib import Path
import argparse
import json
import time

import torch
from torchvision.utils import save_image

from camouflage.advtiles import AdvTiles, detection_loss, box_iou_to_gt
from camouflage.advtiles_render import HumanRenderer, FrozenYOLOv5, load_backgrounds, sample_views
from camouflage.config import seed_everything, save_json
from camouflage.engine import detector_digest

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--background-root")
parser.add_argument("--output", default="outputs/advtiles-smoke")
args = parser.parse_args()
out = root / args.output
out.mkdir(exist_ok=True)
seed_everything(42)
renderer = HumanRenderer()
detector = FrozenYOLOv5()
model = AdvTiles(renderer.palette).cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
if args.background_root:
    folder = root / args.background_root
    protocol = json.loads((folder / "protocol.json").read_text())
    paths = [
        folder / "train" / Path(source["path"]).stem / (condition + ".png")
        for source in protocol["source_manifest"]["train"][:8]
        for condition in ["sun", "rain", "dusk", "night"]
    ]
else:
    paths = sorted((root / "data/raw/INRIAPerson/Train/neg").glob("*.png"))[:8]
backgrounds = load_backgrounds(paths)
views = sample_views(len(paths), 144, distances=[3, 4.5, 6, 9])
views["azimuth"] = [0, 45, 90, 180, 225, 270, 315, 0] * (len(paths) // 8)
frozen = {"renderer": detector_digest(renderer), "detector": detector_digest(detector)}
started = time.perf_counter()
with torch.no_grad():
    clean, gt, alpha = renderer(None, backgrounds, views)
    clean_raw = detector(clean)
    predictions = detector.predictions(clean_raw, 0.25)
    clean_detected = 0
    for index, prediction in enumerate(predictions):
        boxes = torch.tensor(prediction["boxes"], device="cuda").reshape(1, -1, 4)
        scores = torch.tensor(prediction["scores"], device="cuda")
        overlaps = box_iou_to_gt(boxes, gt[index : index + 1])[0]
        clean_detected += int(((overlaps >= 0.5) & (scores >= 0.5)).any())
    assert clean_detected >= len(paths) // 2, (clean_detected, len(paths))
save_image(clean, out / "clean.png", nrow=4)
save_image(alpha, out / "alpha.png", nrow=4)
textures, penalties, _ = model()
patched, gt2, _ = renderer(textures, backgrounds, views)
raw = detector(patched)
det_loss, info = detection_loss(raw, gt)
gradients = torch.autograd.grad(det_loss, tuple(model.parameters()), retain_graph=True)
gradient_report = {
    name: float(grad.norm()) for (name, _), grad in zip(model.named_parameters(), gradients)
}
assert all(value > 0 for value in gradient_report.values()), gradient_report
loss = det_loss + 0.5 * penalties["edge"] + 0.5 * penalties["diversity"] + 0.3 * penalties["seam"]
loss.backward()
before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
optimizer.step()
assert torch.equal(gt, gt2)
assert all(not torch.equal(before[name], parameter) for name, parameter in model.named_parameters())
assert frozen == {"renderer": detector_digest(renderer), "detector": detector_digest(detector)}
assert all(p.grad is None for p in detector.parameters())
save_image(patched, out / "patched.png", nrow=4)
for i, texture in enumerate(textures):
    save_image(texture, out / f"texture_{i}.png")
save_json(
    out / "smoke.json",
    {
        "seconds": time.perf_counter() - started,
        "det_loss": float(det_loss.detach()),
        "background_paths": [str(path) for path in paths],
        "batch_size": len(paths),
        "clean_detected": clean_detected,
        "regularizers": {key: float(value.detach()) for key, value in penalties.items()},
        "detector_only_gradient_norms": gradient_report,
        "selected_iou": info["selected_iou"].tolist(),
        "selected_scores": info["selected_scores"].tolist(),
        "clean_predictions": predictions,
        "gt": gt.tolist(),
        "frozen": frozen,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "views": views,
    },
)
print(json.dumps(json.loads((out / "smoke.json").read_text())), flush=True)
