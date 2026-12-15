"""Opt-in process adapter for the persistent, single-host dispatcher."""
import datetime
import os
import signal
import threading
import time
from pathlib import Path

from src.workspace import jobs
from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import TrainingQueue
from src.workspace.store import workspaces_dir


def execute_training(job, queue_path: Path):
    """Spawn one process with the durable job ID and fenced queue lease."""
    config = Path(job["config"])
    if not config.is_file():
        raise FileNotFoundError("Training configuration is unavailable")
    queue_context = {"database": str(queue_path), "token": job["token"],
                     "input_fingerprint": job.get("input_fingerprint")}
    job_id = jobs.start_job(config, resume=job["resume"], job_id=job["id"], queue_context=queue_context)
    while True:
        state = jobs.job_status_by_id(config, job_id)
        if state is None:
            raise RuntimeError("Training worker status is unavailable")
        if state["state"] == "done":
            return
        if state["state"] in ("failed", "stale", "interrupted"):
            raise RuntimeError(state.get("error") or "Training worker stopped before completion")
        try:
            age = (datetime.datetime.now() -
                   datetime.datetime.fromisoformat(state["heartbeat"])).total_seconds()
        except (KeyError, TypeError, ValueError):
            age = jobs.STALE_S + 1
        if age > jobs.STALE_S and not jobs.pid_alive(state.get("pid")):
            raise RuntimeError("Training worker disappeared")
        time.sleep(0.5)


def _queue():
    queue_limit = int(os.environ.get("HORIZON_MAX_QUEUE_LENGTH", "100"))
    history_limit = int(os.environ.get("HORIZON_QUEUE_HISTORY_LIMIT", "5000"))
    return TrainingQueue(workspaces_dir() / ".training-queue.sqlite", max_pending=queue_limit,
                         history_limit=history_limit)


def main():
    queue = _queue()
    if os.environ.get("HORIZON_WORKER_HEALTHCHECK") == "1":
        return 0 if queue.dispatcher_healthy() else 1

    stop = threading.Event()

    def shutdown(*_args):
        stop.set()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    limit = int(os.environ.get("HORIZON_MAX_WORKERS", "2"))
    Dispatcher(queue, lambda job: execute_training(job, queue.path), limit=limit).serve(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
