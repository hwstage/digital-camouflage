"""Sample process RAM and device-wide NVIDIA memory without CUDA thread calls."""

import json
import subprocess
import threading
import time

import psutil


class ResourceSampler:
    def __init__(self, path, interval=0.5):
        self.path, self.interval = path, interval
        self.phase = "setup"
        self.samples = []
        self.stop_event = threading.Event()
        self.process = psutil.Process()
        self.started = time.perf_counter()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def sample(self):
        phase = self.phase
        ram = psutil.virtual_memory()
        row = {
            "elapsed_seconds": time.perf_counter() - self.started,
            "phase": phase,
            "process_rss_mib": self.process.memory_info().rss / 2**20,
            "system_ram_available_mib": ram.available / 2**20,
            "gpus": [],
        }
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for line in result.stdout.strip().splitlines():
                index, uuid, name, total, used, utilization = [v.strip() for v in line.split(",")]
                row["gpus"].append(
                    {
                        "index": int(index),
                        "uuid": uuid,
                        "name": name,
                        "total_mib": float(total),
                        "used_mib": float(used),
                        "utilization_percent": float(utilization),
                    }
                )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            row["gpu_sample_error"] = type(exc).__name__
        self.samples.append(row)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.sample()

    def summary(self):
        phases = {}
        for phase in sorted({r["phase"] for r in self.samples}):
            rows = [r for r in self.samples if r["phase"] == phase]
            gpu_indices = {g["index"] for r in rows for g in r["gpus"]}
            phases[phase] = {
                "samples": len(rows),
                "process_rss_peak_mib": max(r["process_rss_mib"] for r in rows),
                "system_ram_available_min_mib": min(r["system_ram_available_mib"] for r in rows),
                "gpu_total_used_peak_mib": {
                    str(i): max(g["used_mib"] for r in rows for g in r["gpus"] if g["index"] == i)
                    for i in sorted(gpu_indices)
                },
                "gpu_sample_errors": sum("gpu_sample_error" in r for r in rows),
            }
        return {
            "requested_interval_seconds": self.interval,
            "sampling_note": "interval plus nvidia-smi query latency; sampled maxima, not exact peaks; "
            "GPU used is whole-device memory including other processes",
            "phases": phases,
        }
