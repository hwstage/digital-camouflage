import pytest

from camouflage.advtiles_seed_report import sample_stats, paired_stats, run_name


def test_sample_sd_is_across_seeds_and_not_population_or_standard_error():
    result = sample_stats([90.0, 92.0, 94.0])
    assert result == {"n": 3, "mean": 92.0, "sample_sd": 2.0, "min": 90.0, "max": 94.0}
    assert sample_stats([93.0])["sample_sd"] is None
    with pytest.raises(ValueError):
        sample_stats([])


def test_paired_effect_uses_matching_seed_not_order_or_difference_of_unpaired_means():
    result = paired_stats({44: 96.0, 42: 94.0, 43: 95.0}, {43: 91.0, 42: 90.0})
    assert result["seeds"] == [42, 43]
    assert result["differences_pp"] == {"42": 4.0, "43": 4.0}
    assert result["mean"] == 4 and result["sample_sd"] == 0
    assert paired_stats({42: 90.0}, {43: 90.0}) == {"seeds": []}


def test_existing_runs_reused_only_for_seed42_and_new_paths_unique():
    paths = [
        run_name(method, seed)
        for method in ["baseline_restart", "selection_continue", "joint"]
        for seed in [42, 43, 44]
    ]
    assert len(set(paths)) == 9
    assert run_name("joint", 42) == "advtiles_crossbreed_joint_20261119"
    assert "_s43_" in run_name("joint", 43)
    with pytest.raises(ValueError):
        run_name("joint", 45)
