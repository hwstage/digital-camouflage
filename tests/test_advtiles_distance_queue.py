import importlib.util
import json
from pathlib import Path

import pytest

from camouflage.advtiles_render import sample_views
from camouflage.advtiles_distance_train import training_views, paired_distance_views
from camouflage.advtiles_train import paired_distance_views as baseline_evaluation

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "distance_queue", ROOT / "scripts/run_advtiles_distance_queue.py"
)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_only_training_distance_changes_with_shared_percentiles():
    original = sample_views(200, 42)
    assert training_views(200, 42, 3.0, 9.0) == original
    previous = None
    for low, high in [(3.0, 5.0), (5.0, 7.0), (7.0, 9.0)]:
        current = training_views(200, 42, low, high)
        assert all(low <= value <= high for value in current["distance"])
        for key in original:
            if key != "distance":
                assert original[key] == current[key]
        percentiles = [(v - low) / (high - low) for v in current["distance"]]
        if previous is not None:
            assert percentiles == pytest.approx(previous)
        previous = percentiles
    assert paired_distance_views(4, 9) == baseline_evaluation(4, 9)


def test_queue_does_not_start_until_process_and_test_are_finished(tmp_path):
    folder = tmp_path / "baseline"
    folder.mkdir()
    (folder / "status.json").write_text(json.dumps({"status": "completed", "epoch": 800, "pid": 5}))
    (tmp_path / "baseline-queue.json").write_text(
        json.dumps({"phase": "completed", "child_pid": 5})
    )
    assert queue.dependency_state(tmp_path, "baseline", lambda pid: True)[0] == "waiting"
    assert queue.dependency_state(tmp_path, "baseline", lambda pid: False)[0] == "failed"
    for name in ["test_initial", "test_best"]:
        (folder / name).mkdir()
        (folder / name / "metrics.json").write_text(json.dumps({"count": 6080}))
    assert queue.dependency_state(tmp_path, "baseline", lambda pid: False)[0] == "ready"


def test_failed_parent_never_releases_jobs(tmp_path):
    (tmp_path / "baseline").mkdir()
    (tmp_path / "baseline/status.json").write_text(
        json.dumps({"status": "running", "epoch": 400, "pid": 5})
    )
    assert queue.dependency_state(tmp_path, "baseline", lambda pid: False)[0] == "failed"


def test_job_command_preserves_full_budget_and_no_early_stop():
    command = queue.command_for(
        {"distance_m": [5.0, 7.0], "output": "outputs/example"}, "manifest.json"
    )
    assert command[command.index("--epochs") + 1] == "800"
    assert command[command.index("--patience") + 1] == "801"
    assert "--resume" not in command
    assert command[command.index("--seed") + 1] == "42"
