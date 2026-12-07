"""Run all four authorized checks serially, fail closed and preserve old outputs."""

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import traceback

from camouflage.config import file_sha256, save_json
from report_advtiles_verification import report

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/advtiles_verification_20261120"


def jobs():
    py = sys.executable
    result = [
        {
            "id": "external-backgrounds",
            "command": [py, "scripts/prepare_advtiles_verification.py", "generate"],
            "status": "data/processed/advtiles-holdout-20261120/status.json",
            "field": "phase",
        }
    ]

    def evaluation(cohort, seed, dataset, detector):
        command = [
            py,
            "-m",
            "camouflage.advtiles_verification_eval",
            "--dataset",
            dataset,
            "--detector",
            detector,
            "--cohort",
            cohort,
        ]
        if seed:
            command += ["--seed", str(seed)]
        result.append(
            {
                "id": f"{cohort}{seed or ''}-{dataset}-{detector}",
                "command": command,
                "status": str(
                    BASE / f"evaluations/{cohort}{seed or ''}/{dataset}-{detector}/status.json"
                ),
                "field": "phase",
            }
        )

    evaluation("fixed", None, "external", "yolov5s")
    evaluation("fixed", None, "original", "yolov5m")
    evaluation("fixed", None, "original", "fasterrcnn")
    for seed in (43, 44):
        parent_file = str(BASE / f"parents-s{seed}.json")
        for name, minimum, maximum in [
            ("baseline", 3, 9),
            ("near", 3, 5),
            ("middle", 5, 7),
            ("far", 7, 9),
        ]:
            output = str(ROOT / f"outputs/advtiles_e2e_s{seed}_{name}_20261120")
            command = [
                py,
                "-m",
                "camouflage.advtiles_distance_train",
                "--output",
                output,
                "--background-manifest",
                str(ROOT / "data/processed/advtiles-backgrounds-v2/manifest.json"),
                "--epochs",
                "800",
                "--batch-size",
                "32",
                "--seed",
                str(seed),
                "--patience",
                "801",
                "--min-delta",
                ".001",
                "--distance-min",
                str(minimum),
                "--distance-max",
                str(maximum),
            ]
            result.append(
                {
                    "id": f"s{seed}-{name}",
                    "command": command,
                    "training": True,
                    "epochs": 800,
                    "status": output + "/status.json",
                    "field": "status",
                }
            )
        composition = str(ROOT / f"outputs/advtiles_e2e_s{seed}_composition_20261120")
        joint = str(ROOT / f"outputs/advtiles_e2e_s{seed}_joint_20261120")
        for stage in ("composition", "joint", "baseline_restart", "selection_continue"):
            output = str(ROOT / f"outputs/advtiles_e2e_s{seed}_{stage}_20261120")
            wrapper_stage = stage if stage in ("composition", "joint") else "control"
            command = [
                py,
                "scripts/run_advtiles_parent_seed.py",
                "--stage",
                wrapper_stage,
                "--parents",
                parent_file,
                "--output",
                output,
                "--epochs",
                "200",
                "--batch-size",
                "32",
                "--seed",
                str(seed),
            ]
            if stage != "composition":
                command += ["--crossover", composition]
            if wrapper_stage == "control":
                command += ["--mode", stage, "--joint-reference", joint]
            result.append(
                {
                    "id": f"s{seed}-{stage}",
                    "command": command,
                    "training": True,
                    "epochs": 200,
                    "status": output + "/status.json",
                    "field": "status",
                }
            )
        evaluation("e2e", seed, "external", "yolov5s")
        evaluation("e2e", seed, "original", "yolov5m")
        evaluation("e2e", seed, "original", "fasterrcnn")
    return result


def main():
    import fcntl

    lock = (BASE / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    tasks = jobs()
    plan_path = BASE / "queue-plan.json"
    if plan_path.exists():
        queued = json.loads(plan_path.read_text())
        if queued["jobs"] != tasks:
            raise ValueError("Queue commands changed")
        pins = queued["pins"]
    else:
        pins = {
            str(p.relative_to(ROOT)): file_sha256(p)
            for folder, pattern in [("src/camouflage", "*.py"), ("scripts", "*advtiles*.py")]
            for p in (ROOT / folder).glob(pattern)
        }
        for p in [
            BASE / "plan.json",
            BASE / "parents-s43.json",
            BASE / "parents-s44.json",
            BASE / "detector-weights.json",
            ROOT / "data/processed/advtiles-backgrounds-v2/manifest.json",
            ROOT / "data/processed/advtiles-backgrounds-v2/protocol.json",
            ROOT / "weights/yolov5s-v7.pt",
        ]:
            pins[str(p.relative_to(ROOT))] = file_sha256(p)
        save_json(
            plan_path,
            {"jobs": tasks, "pins": pins, "new_training_runs": 16, "new_training_epochs": 8000},
        )

    def record(phase, **kwargs):
        value = {
            "phase": phase,
            "pid": os.getpid(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            **kwargs,
        }
        save_json(BASE / "state.json", value)
        print(json.dumps(value), flush=True)

    def verify():
        for p, digest in pins.items():
            if file_sha256(ROOT / p) != digest:
                raise ValueError(f"Pinned source/input changed: {p}")
        if shutil.disk_usage(ROOT).free < 8 * 2**30:
            raise RuntimeError("Less than 8 GiB free disk")

    def execute(task, extra, phase):
        verify()
        log_path = BASE / (task["id"] + "-" + phase + ".log")
        with log_path.open("a") as log:
            child = subprocess.Popen(
                task["command"] + extra,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            record(
                phase,
                job=task["id"],
                index=tasks.index(task) + 1,
                total=len(tasks),
                child_pid=child.pid,
            )
            code = child.wait()
        if code:
            raise RuntimeError(f"{task['id']} {phase} failed ({code}); see {log_path.name}")

    try:
        for task in tasks:
            verify()
            status_path = ROOT / task["status"]
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if status.get(task["field"]) == "completed":
                if task.get("training") and status.get("epoch") != task["epochs"]:
                    raise ValueError("Completed epoch mismatch")
                continue
            if task.get("training"):
                folder = status_path.parent
                if folder.exists() and not (folder / "last.pt").exists():
                    raise RuntimeError(
                        "Existing incomplete run without checkpoint; inspect before retry"
                    )
                if not folder.exists():
                    execute(task, ["--profile-epochs", "1"], "profile")
                    profile = json.loads(status_path.read_text())
                    if profile.get("status") != "profile_completed" or profile.get("epoch") != 1:
                        raise ValueError("First epoch profile did not complete")
                execute(task, ["--resume"], "training")
            else:
                execute(
                    task, [], "evaluation" if task["id"] != "external-backgrounds" else "generation"
                )
            status = json.loads(status_path.read_text())
            if status.get(task["field"]) != "completed":
                raise ValueError("Process exited without completed status")
            record("job_completed", job=task["id"], index=tasks.index(task) + 1, total=len(tasks))
            report()
        record("completed", completed_jobs=len(tasks))
        if not report():
            raise ValueError("Missing final end-to-end results")
    except Exception as error:
        record("failed", error=repr(error), traceback=traceback.format_exc())
        report()
        raise


if __name__ == "__main__":
    main()
