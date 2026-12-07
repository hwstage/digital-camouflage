import copy
import numpy as np
import pytest
import torch
import importlib.util
from pathlib import Path
import sys

from camouflage.advtiles import AdvTiles
from camouflage.advtiles_crossbreed import CrossbreedTiles
from camouflage.advtiles_crossbreed_joint import JointCrossbreedTiles
from camouflage.advtiles_verification_eval import detected, load_model, summarize
from camouflage.advtiles_verification_stats import cluster_bootstrap, paired_arrays


def test_cluster_bootstrap_keeps_duplicated_observations_together():
    num = np.array([[1.0, 2.0], [-1.0, -2.0], [3.0, 6.0]])
    den = np.array([[5.0, 10.0], [7.0, 14.0], [9.0, 18.0]])
    result = cluster_bootstrap(num, den, repeats=1000)
    np.testing.assert_allclose(result["ci95_percentile_pp"][0], result["ci95_percentile_pp"][1])
    assert result["point_pp"][0] == pytest.approx(100 * 3 / 21)


def test_pairing_rejects_clean_or_gt_mismatch():
    a = [
        {
            "image": "x",
            "distance_m": 3.0,
            "gt": [0, 0, 1, 1],
            "clean_detected": True,
            "clean_predictions": {},
            "patched_detected": False,
        }
    ]
    b = copy.deepcopy(a)
    b[0]["clean_detected"] = False
    with pytest.raises(ValueError, match="Unpaired"):
        paired_arrays(a, b, {"x": "source"})


def test_detection_uses_both_confidence_and_foreground_overlap():
    gt = torch.tensor([0.0, 0.0, 10.0, 10.0])
    assert detected({"boxes": [[0, 0, 10, 10]], "scores": [0.5]}, gt)
    assert not detected({"boxes": [[0, 0, 10, 10]], "scores": [0.49]}, gt)
    assert not detected({"boxes": [[50, 50, 60, 60]], "scores": [0.99]}, gt)
    assert not detected({"boxes": [], "scores": []}, gt)


def test_zero_clean_denominator_is_not_success():
    rows = [{"distance_m": 3.0, "clean_detected": False, "patched_detected": False}]
    assert summarize(rows)["clean_conditioned_asr"] is None


@pytest.mark.parametrize("kind", ["baseline", "composition", "joint"])
def test_checkpoint_loader_preserves_hard_textures(tmp_path, kind):
    palette = torch.tensor([[0.1, 0.1, 0.1], [0.3, 0.4, 0.1], [0.5, 0.6, 0.5], [0.9, 0.9, 0.9]])
    base = AdvTiles(palette, ((2, 2), (2, 2)), 64)
    experts = [copy.deepcopy(base.bank) for _ in range(3)]
    with torch.no_grad():
        frozen = torch.stack([b() for b in experts])
    composition = CrossbreedTiles(frozen, [p.argmax(0) for p in base.logits], base.bank.keys, 43)
    model = {
        "baseline": base,
        "composition": composition,
        "joint": JointCrossbreedTiles(experts, composition),
    }[kind]
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict()}, path)
    restored = load_model(path, "cpu")
    with torch.no_grad():
        for a, b in zip(model(stochastic=False)[0], restored(stochastic=False)[0]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_queue_has_complete_parent_chains_and_matched_branches():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "verification_queue_test", scripts / "run_advtiles_verification_queue.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        jobs = module.jobs()
    finally:
        sys.path.remove(str(scripts))
    training = [j for j in jobs if j.get("training")]
    assert len(training) == 16
    assert sum(j["epochs"] for j in training) == 8000
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)) == 26
    for seed in (43, 44):
        before = ids.index(f"s{seed}-composition")
        assert all(
            ids.index(f"s{seed}-{name}") < before for name in ("baseline", "near", "middle", "far")
        )
        assert before < ids.index(f"s{seed}-joint") < ids.index(f"s{seed}-selection_continue")
        for name in ("joint", "selection_continue"):
            job = next(j for j in training if j["id"] == f"s{seed}-{name}")
            assert job["command"][job["command"].index("--crossover") + 1].endswith(
                f"advtiles_e2e_s{seed}_composition_20261120"
            )
