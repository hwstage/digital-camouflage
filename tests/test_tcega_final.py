import copy

import pytest
import torch

from camouflage.tcega_final import validate_final_pair


def pair():
    generator = {
        "format": "tcega_epoch_v2",
        "stage": "generator",
        "completed_epoch": 2000,
        "identity": {"protocol": "upstream", "seed": 42},
        "gan": {"weight": torch.ones(2)},
    }
    latent = copy.deepcopy(generator)
    latent.update(stage="latent", latent=torch.zeros(1, 128, 4, 4))
    return generator, latent


def test_final_pair_rejects_wrong_generator_or_run():
    generator, latent = pair()
    assert validate_final_pair(generator, latent)
    latent["gan"]["weight"][0] = 2
    with pytest.raises(ValueError, match="preserve"):
        validate_final_pair(generator, latent)
    generator, latent = pair()
    latent["identity"]["seed"] = 43
    with pytest.raises(ValueError, match="identity"):
        validate_final_pair(generator, latent)


def test_final_pair_rejects_incomplete_or_invalid_latent():
    generator, latent = pair()
    latent["completed_epoch"] = 1999
    with pytest.raises(ValueError, match="2000"):
        validate_final_pair(generator, latent)
    generator, latent = pair()
    latent["latent"][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="latent"):
        validate_final_pair(generator, latent)
