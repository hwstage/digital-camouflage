"""Durable, serial environment experiment queue; waits for verified parent completion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from .config import file_sha256, project_root
from .environment_data import verify_manifest
from .environment_experiment import atomic_json


def process_matches(dependency):
    try:
        process = psutil.Process(dependency["pid"])
        return (
            process.is_running()
            and process.status() != psutil.STATUS_ZOMBIE
            and abs(process.create_time() - dependency["create_time"]) < 0.01
        )
    except psutil.NoSuchProcess:
        return False


def dependency_complete(root, dependency):
    """Do not infer completion from a stale status file or an absent PID alone."""
    if process_matches(dependency):
        return False
    path = root / dependency["summary"]
    pipeline = root / dependency["pipeline_status"]
    if not path.exists() or not pipeline.exists():
        raise RuntimeError("Dependency process ended without completion evidence")
    summary = json.loads(path.read_text())
    pipeline_state = json.loads(pipeline.read_text())
    if (
        summary.get("status") != "completed"
        or not summary.get("all_checks_passed")
        or pipeline_state.get("phase") != "completed"
    ):
        raise RuntimeError("Dependency did not complete successfully; queue held")
    maximum = {}
    for row in summary.get("epochs", []):
        maximum[row["stage"]] = max(maximum.get(row["stage"], 0), row["epoch"])
    if maximum != {"generator": 2000, "latent": 2000}:
        raise RuntimeError(f"Dependency stage budget mismatch: {maximum}")
    return True


def validate(root, config):
    if config.get("format") != "environment_queue_v1" or len(config["jobs"]) != 9:
        raise ValueError("Expected 3 conditions x 3 seeds")
    seen, combinations = set(), set()
    for relative, expected in config["input_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or file_sha256(path) != expected:
            raise ValueError(f"Queued input changed: {relative}")
    folder = root / config["dataset"]
    manifest = json.loads((folder / "manifest.json").read_text())
    verification = verify_manifest(folder, manifest)
    for job in config["jobs"]:
        output = (root / job["output"]).resolve()
        if not output.is_relative_to((root / "outputs").resolve()) or job["output"] in seen:
            raise ValueError("Unsafe or duplicate output path")
        seen.add(job["output"])
        combinations.add((job["condition"], job["seed"]))
        if job["epochs"] != config["epochs"] or job["batch_size"] != 8 or job["eval_repeats"] != 3:
            raise ValueError("Unequal job budget/evaluation")
    if combinations != {(c, s) for c in ("forest", "urban", "mixed") for s in (42, 43, 44)}:
        raise ValueError("Missing condition/seed combination")
    return verification


def completed_job(root, job, config):
    folder = root / job["output"]
    summary = json.loads((folder / "summary.json").read_text())
    identity = summary["identity"]
    if (
        summary.get("status") != "completed"
        or not all(summary["checks"].values())
        or summary["epochs_completed"] != job["epochs"]
        or summary["evaluation_split"] != "test"
        or identity["manifest_sha256"]
        != config["input_sha256"][config["dataset"] + "/manifest.json"]
        or identity["condition"] != job["condition"]
        or identity["seed"] != job["seed"]
        or file_sha256(folder / "last.pt") != summary["checkpoint_sha256"]
    ):
        raise RuntimeError("Job completion evidence mismatch")
    if (
        not (folder / "test/evaluation.json").exists()
        or not (folder / "external/evaluation.json").exists()
    ):
        raise RuntimeError("Test evaluation missing")
    return summary


def run(config_path, validate_only=False):
    root = project_root()
    config_path = (root / config_path).resolve()
    config = json.loads(config_path.read_text())
    validation = validate(root, config)
    if validate_only:
        print(json.dumps({"passed": True, "dataset": validation, "jobs": len(config["jobs"])}))
        return
    import fcntl  # Linux worker only; the OS releases this lock when the worker exits.

    directory = root / config["queue_directory"]
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "status": "waiting_dependency",
        "pid": psutil.Process().pid,
        "create_time": psutil.Process().create_time(),
        "config_sha256": file_sha256(config_path),
        "jobs": [dict(job, status="pending") for job in config["jobs"]],
        "validation": validation,
    }

    def publish():
        state["heartbeat_unix"] = time.time()
        atomic_json(directory / "status.json", state)

    publish()
    try:
        while not dependency_complete(root, config["dependency"]):
            publish()
            time.sleep(30)
        state["status"] = "running"
        publish()
        for entry in state["jobs"]:
            validate(root, config)
            output = root / entry["output"]
            if (output / "summary.json").exists():
                completed_job(root, entry, config)
                entry["status"] = "completed"
                publish()
                continue
            if output.exists() and any(output.iterdir()):
                raise RuntimeError(
                    f"Incomplete prior output requires explicit audited resume: {output}"
                )
            command = [
                sys.executable,
                "-u",
                "-m",
                "camouflage.environment_experiment",
                "--dataset",
                config["dataset"],
                "--output",
                entry["output"],
                "--condition",
                entry["condition"],
                "--seed",
                str(entry["seed"]),
                "--epochs",
                str(entry["epochs"]),
                "--batch-size",
                str(entry["batch_size"]),
                "--eval-repeats",
                str(entry["eval_repeats"]),
                "--device",
                "cuda:0",
            ]
            entry.update(status="running", started_unix=time.time(), command=command)
            with (directory / (entry["id"] + ".log")).open("a") as log:
                child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
                entry["pid"] = child.pid
                publish()
                while child.poll() is None:
                    publish()
                    time.sleep(10)
                entry["returncode"] = child.returncode
            if child.returncode:
                entry["status"] = "failed"
                raise RuntimeError(f"Job {entry['id']} failed with {child.returncode}")
            completed_job(root, entry, config)
            entry.update(status="completed", finished_unix=time.time())
            publish()
        state["status"] = "completed"
        from .environment_report import aggregate

        state["report"] = aggregate(root, config)
        publish()
    except BaseException as exc:
        state.update(status="failed", error=repr(exc))
        publish()
        raise
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    run(args.config, args.validate_only)


if __name__ == "__main__":
    main()
