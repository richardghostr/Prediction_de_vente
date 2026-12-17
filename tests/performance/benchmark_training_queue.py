"""Reproducible scheduler-only load benchmark; no ML model is trained.

Run from the repository root with:
    python tests/performance/benchmark_training_queue.py
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import TrainingQueue

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None


def _peak_rss_kib() -> int | None:
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value / 1024 if sys.platform == "darwin" else value)


def _child_process_count() -> int | None:
    children_file = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children")
    if not children_file.exists():
        return None
    contents = children_file.read_text(encoding="utf-8").strip()
    return len(contents.split()) if contents else 0


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def run_scenario(job_count: int, capacity: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="horizon-queue-load-") as temp_dir:
        root = Path(temp_dir)
        queue = TrainingQueue(root / "queue.sqlite", max_pending=job_count, history_limit=100)
        submitted: dict[str, float] = {}
        latencies: list[float] = []
        active = 0
        peak_active = 0
        lock = threading.Lock()

        for index in range(job_count):
            workspace = root / "spaces" / f"space-{index:04d}"
            workspace.mkdir(parents=True)
            config = workspace / "config.json"
            config.write_text("{}", encoding="utf-8")
            enqueue_started = time.perf_counter()
            job_id = queue.enqueue(workspace, config)
            submitted[job_id] = enqueue_started
            submitted.setdefault("__enqueue_seconds__", 0.0)
            submitted["__enqueue_seconds__"] += time.perf_counter() - enqueue_started

        def execute(job: dict) -> None:
            nonlocal active, peak_active
            with lock:
                active += 1
                peak_active = max(peak_active, active)
            time.sleep(0.005)
            with lock:
                latencies.append(time.perf_counter() - submitted[job["id"]])
                active -= 1

        stop = threading.Event()
        dispatcher_errors: list[Exception] = []

        def serve() -> None:
            try:
                Dispatcher(queue, execute, limit=capacity).serve(stop, poll_seconds=0.002)
            except Exception as exc:  # surfaced to the caller after joining
                dispatcher_errors.append(exc)

        started_at = time.perf_counter()
        cpu_started = time.process_time()
        dispatcher_thread = threading.Thread(target=serve, name="queue-load-dispatcher")
        dispatcher_thread.start()
        deadline = started_at + 60
        while time.perf_counter() < deadline:
            if queue.counts().get("done", 0) == job_count:
                break
            if dispatcher_errors:
                break
            time.sleep(0.005)
        elapsed = time.perf_counter() - started_at
        cpu_seconds = time.process_time() - cpu_started
        stop.set()
        dispatcher_thread.join(timeout=10)
        if dispatcher_thread.is_alive():
            raise RuntimeError("Benchmark dispatcher did not stop within 10 seconds")
        if dispatcher_errors:
            raise RuntimeError(f"Benchmark dispatcher failed: {dispatcher_errors[0]}")
        final_counts = queue.counts()
        if final_counts.get("done", 0) != job_count:
            raise RuntimeError(f"Not all jobs completed: {final_counts}")

        return {
            "jobs": job_count,
            "capacity": capacity,
            "elapsed_seconds": round(elapsed, 4),
            "enqueue_seconds_total": round(submitted["__enqueue_seconds__"], 4),
            "throughput_jobs_per_second": round(job_count / elapsed, 2),
            "job_latency_p50_seconds": round(_percentile(latencies, 0.50), 4),
            "job_latency_p95_seconds": round(_percentile(latencies, 0.95), 4),
            "cpu_seconds": round(cpu_seconds, 4),
            "process_peak_rss_kib": _peak_rss_kib(),
            "dispatcher_worker_peak": peak_active,
            "scheduler_processes": 1,
            "child_processes": _child_process_count(),
            "terminal_counts": final_counts,
        }


def main() -> None:
    scenarios = [(40, 1), (80, 2), (160, 4)]
    report = {
        "scope": "SQLite dispatcher with deterministic 5 ms tasks; no ML training or subprocess worker",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "scenarios": [run_scenario(jobs, capacity) for jobs, capacity in scenarios],
        "notes": [
            "RSS is the scheduler process peak only; it excludes unrelated host services.",
            "The dispatcher callback is an I/O wait surrogate, not a model-training workload.",
            "No pass/fail performance threshold is imposed; compare results on the same host.",
        ],
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
