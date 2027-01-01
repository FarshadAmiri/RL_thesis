"""Best-effort GPU telemetry for one training process. No additional GPU workload."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Event, Lock, Thread
from time import monotonic

MIB = 1024 ** 2
INTERVAL = 5


def query_smi(kind, fields):
    result = subprocess.run(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=3, check=True,
    )
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def number(value):
    try:
        return float(value)
    except ValueError:
        return None


def driver_stats(pid):
    """Match by UUID because CUDA_VISIBLE_DEVICES can reorder the cards."""
    cards = {}
    for uuid, used, gpu, memory in query_smi("gpu", "uuid,memory.used,utilization.gpu,utilization.memory"):
        cards[uuid.lower()] = {
            "device_mib": number(used), "gpu_percent": number(gpu), "memory_percent": number(memory),
        }
    try:
        processes = query_smi("compute-apps", "gpu_uuid,pid,used_memory")
        for uuid, owner, used in processes:
            if owner == str(pid) and uuid.lower() in cards:
                cards[uuid.lower()]["process_mib"] = number(used)
    except (OSError, ValueError, subprocess.SubprocessError):
        # Some environments disallow process enumeration but still expose card utilization.
        pass
    return cards


class GPUTrace:
    """Sample through patient checks, model loading, training and validation."""

    def __init__(self, cfg, cuda):
        self.cuda = cuda
        self.folder = cfg.log_dir
        self.pid = os.getpid()
        self.roles = {cfg.device: ("educator", cfg.educator_model_id)}
        if cfg.patient_backend == "local":
            self.roles[cfg.patient_device] = ("patient", cfg.patient_local_model)
        self.stop = Event()
        self.lock = Lock()
        self.worker = None
        self.stream = None
        self.stage = "setup"
        self.next_driver_attempt = 0

    def __enter__(self):
        try:
            self.devices = []
            for index in range(self.cuda.device_count()):
                device = f"cuda:{index}"
                props = self.cuda.get_device_properties(index)
                uuid = str(getattr(props, "uuid", "")).lower().removeprefix("gpu-")
                role, model = self.roles.get(device, ("unused", None))
                self.devices.append(dict(device=device, uuid=f"gpu-{uuid}", name=props.name,
                                         role=role, model=model, total_mib=props.total_memory / MIB))
                self.cuda.reset_peak_memory_stats(index)
            self.stream = (self.folder / "gpu_usage.jsonl").open("x", encoding="utf-8")
            self.started = monotonic()
            self.sample()
            self.worker = Thread(target=self._poll, name="gpu-monitor", daemon=True)
            self.worker.start()
            print(f"[gpu] Logging every {INTERVAL}s to {self.stream.name}", flush=True)
        except Exception as exc:
            self._warn(exc)
            self.stop.set()
        return self

    def _warn(self, exc):
        print(f"[gpu] Monitoring unavailable: {type(exc).__name__}: {exc}", flush=True)

    def _poll(self):
        while not self.stop.wait(INTERVAL):
            self.sample()

    def sample(self):
        if self.stop.is_set() or self.stream is None:
            return
        try:
            with self.lock:
                elapsed = monotonic() - self.started
                stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                cards = {}
                if elapsed >= self.next_driver_attempt:
                    try:
                        cards = driver_stats(self.pid)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        print(f"[gpu] Driver counters unavailable ({type(exc).__name__}). "
                              "Using CUDA memory counters, retrying in 60s.", flush=True)
                        self.next_driver_attempt = elapsed + 60
                for index, info in enumerate(self.devices):
                    stats = self.cuda.memory_stats(index)
                    row = dict(info, utc=stamp, elapsed_s=round(elapsed, 3), phase=self.stage, pid=self.pid,
                               allocated_mib=stats.get("allocated_bytes.all.current", 0) / MIB,
                               reserved_mib=stats.get("reserved_bytes.all.current", 0) / MIB,
                               peak_allocated_mib=stats.get("allocated_bytes.all.peak", 0) / MIB,
                               peak_reserved_mib=stats.get("reserved_bytes.all.peak", 0) / MIB)
                    row.update(cards.get(info["uuid"], {}))
                    if row.get("device_mib") is None:
                        free, total = self.cuda.mem_get_info(index)
                        row["device_mib"] = (total - free) / MIB
                        row["source"] = "cuda"
                    else:
                        row["source"] = "nvidia-smi"
                    self.stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                self.stream.flush()
        except Exception as exc:
            self.stop.set()
            self._warn(exc)

    def phase(self, stage):
        self.stage = stage
        self.sample()

    def __exit__(self, exc_type, exc, traceback):
        if self.stream is None:
            return
        try:
            self.phase("failed" if exc_type else "finished")
            self.stop.set()
            if self.worker and self.worker.is_alive():
                self.worker.join()
            self.stream.close()
            from view_gpu import write_report
            source = Path(__file__).resolve().parents[1] / "view_gpu.py"
            shutil.copyfile(source, self.folder / "view_gpu.py")
            print(f"[gpu] Report: {write_report(self.folder)}", flush=True)
        except Exception as error:
            self._warn(error)
