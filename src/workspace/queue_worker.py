"""Opt-in process adapter for the persistent, single-host dispatcher."""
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
    """Revalidate the requester before a worker slot or child process is consumed."""
    from src.security.auth import assert_training_authorized

    config = Path(job["config"])
    if not config.is_file():
        raise FileNotFoundError("Training configuration is unavailable")
    assert_training_authorized(job["id"], config)
    queue_context = {"database": str(queue_path), "token": job["token"],
                     "input_fingerprint": job.get("input_fingerprint"),
                     "security_context_id": job["id"]}
    job_id, process = jobs.start_job_with_process(
        config, resume=job["resume"], job_id=job["id"], queue_context=queue_context
    )

    while process.poll() is None:
        time.sleep(0.1)
    process.wait()

    state = jobs.job_status_by_id(config, job_id)
    if state is None:
        raise RuntimeError("Training worker status is unavailable")
    if state["state"] in ("done", "cancelled"):
        return
    if state["state"] in ("failed", "stale", "interrupted"):
        raise RuntimeError(state.get("error") or "Training worker stopped before completion")
    raise RuntimeError(
        f"Training worker exited with code {process.returncode} before recording a terminal state"
    )


def _queue(settings):
    return TrainingQueue(workspaces_dir() / ".training-queue.sqlite",
                         max_pending=settings.max_queue_length,
                         history_limit=settings.queue_history_limit)


def main():
    from src.workspace.resources import training_settings

    settings = training_settings()
    if not settings.persistent_queue:
        raise RuntimeError("training-worker requires HORIZON_PERSISTENT_QUEUE=1")
    queue = _queue(settings)
    if os.environ.get("HORIZON_WORKER_HEALTHCHECK") == "1":
        return 0 if queue.dispatcher_status()["ready"] else 1

    stop = threading.Event()

    def shutdown(*_args):
        stop.set()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    Dispatcher(queue, lambda job: execute_training(job, queue.path), limit=settings.max_workers).serve(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
