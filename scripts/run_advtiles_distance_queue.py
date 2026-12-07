"""Wait for baseline + Test completion, then run distance experiments sequentially."""

from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import time

import psutil

from camouflage.config import file_sha256, save_json

ROOT = Path(__file__).resolve().parents[1]


def process_alive(pid):
    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def dependency_state(root, run, alive=process_alive):
    folder = root / run
    status_path = folder / "status.json"
    if not status_path.exists():
        return "failed", "Dependency status missing"
    status = json.loads(status_path.read_text())
    queue_path = Path(str(folder) + "-queue.json")
    queue = json.loads(queue_path.read_text()) if queue_path.exists() else {}
    child_pid = queue.get("child_pid", status.get("pid"))
    if child_pid and alive(child_pid):
        return "waiting", f"Dependency process {child_pid} is running"
    if status.get("status") != "completed" or status.get("epoch") != 800:
        return "failed", "Dependency process ended before completing 800 epochs and Test"
    for condition in ["test_initial", "test_best"]:
        path = folder / condition / "metrics.json"
        if not path.exists() or json.loads(path.read_text()).get("count") != 6080:
            return "failed", f"Missing or incomplete {condition}"
    if queue.get("phase") != "completed":
        if queue.get("pid") and alive(queue["pid"]):
            return "waiting", "Dependency controller is finalizing"
        return "failed", "Dependency controller did not finish successfully"
    return "ready", "Baseline training and both Test evaluations completed"


def command_for(job, manifest):
    minimum, maximum = job["distance_m"]
    if not 3.0 <= minimum < maximum <= 9.0:
        raise ValueError("Distance range outside approved protocol")
    return [
        sys.executable,
        "-m",
        "camouflage.advtiles_distance_train",
        "--output",
        job["output"],
        "--background-manifest",
        manifest,
        "--distance-min",
        str(minimum),
        "--distance-max",
        str(maximum),
        "--epochs",
        "800",
        "--batch-size",
        "32",
        "--seed",
        "42",
        "--patience",
        "801",
        "--min-delta",
        "0.001",
    ]


def verify_pins(plan):
    for relative, digest in plan["source_sha256"].items():
        if file_sha256(ROOT / relative) != digest:
            raise RuntimeError(f"Queued source changed: {relative}")
    if file_sha256(ROOT / plan["background_manifest"]) != plan["background_manifest_sha256"]:
        raise RuntimeError("Background manifest changed after enqueue")


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--state-dir", default="outputs/advtiles_distance_queue_20261118")
    args = parser.parse_args()
    directory = ROOT / args.state_dir
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((ROOT / args.plan).read_text())
    verify_pins(plan)
    if any((ROOT / job["output"]).exists() for job in plan["jobs"]):
        raise RuntimeError(
            "A queued output already exists; refusing duplicate or accidental overwrite"
        )
    save_json(directory / "plan.json", plan)

    def record(phase, **values):
        value = {
            "phase": phase,
            "pid": os.getpid(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            **values,
        }
        save_json(directory / "state.json", value)
        print(json.dumps(value), flush=True)

    try:
        reason = None
        while True:
            phase, message = dependency_state(ROOT, plan["depends_on"])
            if phase == "failed":
                raise RuntimeError(message)
            if phase == "ready":
                break
            if message != reason:
                record("waiting", depends_on=plan["depends_on"], reason=message, jobs=plan["jobs"])
                reason = message
            time.sleep(10)
        for index, job in enumerate(plan["jobs"]):
            verify_pins(plan)
            command = command_for(job, plan["background_manifest"])
            with (directory / (job["id"] + ".log")).open("a") as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                record("training", job_index=index, job=job, child_pid=process.pid, command=command)
                queue_path = Path(str(ROOT / job["output"]) + "-queue.json")
                save_json(
                    queue_path,
                    {
                        "phase": "training",
                        "pid": os.getpid(),
                        "child_pid": process.pid,
                        "command": command,
                    },
                )
                code = process.wait()
                if code:
                    raise RuntimeError(
                        f"{job['id']} exited with {code}; remaining jobs not started"
                    )
            status = json.loads((ROOT / job["output"] / "status.json").read_text())
            if status.get("status") != "completed" or status.get("epoch") != 800:
                raise RuntimeError(f"{job['id']} did not finish the declared budget")
            for name in ["test_initial", "test_best"]:
                if (
                    json.loads((ROOT / job["output"] / name / "metrics.json").read_text())["count"]
                    != 6080
                ):
                    raise RuntimeError(f"Incomplete Test evaluation for {job['id']}")
            save_json(queue_path, {"phase": "completed", "pid": os.getpid(), "result": status})
            record("job_completed", job_index=index, job=job, result=status)
        record("completed", jobs=plan["jobs"])
    except Exception as error:
        record("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
