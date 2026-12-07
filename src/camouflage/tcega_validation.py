"""Fixed-seed validation and epoch-counted early stopping (lower AP is better)."""

from dataclasses import asdict, dataclass
import math

import torch

from .config import seed_everything
from .metrics import summarize_detection
from .tcega import apply_pattern, cache_batch, decode, person_prediction
from .tcega_training import restore_rng, rng_state
from ._vendor.tcega import utils
from ._vendor.tcega.yolo2.load_data import PatchApplier, PatchTransformer


@dataclass
class EarlyStopping:
    patience: int
    min_delta: float
    best_score: float | None = None
    best_epoch: int = 0
    last_epoch: int = 0

    def update(self, epoch, score):
        if not math.isfinite(score) or epoch <= self.last_epoch:
            raise ValueError("Validation must have a finite score and increasing epoch")
        improved = self.best_score is None or score < self.best_score - self.min_delta
        if improved:
            self.best_score, self.best_epoch = score, epoch
        self.last_epoch = epoch
        return improved, epoch - self.best_epoch >= self.patience

    def state_dict(self):
        return asdict(self)


@torch.no_grad()
def validate(gan, z, model, folder, records, batch_size, seed, device):
    """Manual-GT AP50 on held-out Train; no TPS, fixed random inputs/EOT each call."""
    saved_rng, was_training = rng_state(), gan.training
    gan.eval()
    try:
        seed_everything(seed)
        transformer, applier = PatchTransformer().to(device), PatchApplier().to(device)
        predictions, targets = [], []
        for start in range(0, len(records), batch_size):
            subset = records[start : start + batch_size]
            images, labels = cache_batch(folder, subset, device)
            latent = (
                torch.randn(len(subset), 128, 9, 9, device=device)
                if z is None
                else utils.random_crop(z, [9, 9], crop_type="recursive")[0]
            )
            patched = apply_pattern(images, labels, gan.generate(latent), transformer, applier)
            predictions.extend(person_prediction(b) for b in decode(model, model(patched), 0.01))
            targets.extend(
                {"image_id": r["image_id"], "boxes": torch.tensor(r["manual_boxes"]).reshape(-1, 4)}
                for r in subset
            )
        result = summarize_detection(predictions, targets, 0.5, 0.5)
        return {
            "metric": "manual_gt_AP50",
            "direction": "min",
            "score": result["AP50"],
            "images": len(records),
            "seed": seed,
            "metrics": result,
        }
    finally:
        gan.train(was_training)
        restore_rng(saved_rng)
