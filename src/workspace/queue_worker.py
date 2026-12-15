"""Opt-in execution adapter for the persistent dispatcher."""
import subprocess
import sys
import time
from pathlib import Path

from src.workspace import jobs


def execute_training(job):
    """Wait for the existing training worker; propagate terminal failures."""
    config = Path(job["config"])
    if not config.is_file():
        raise FileNotFoundError(config)
    job_id = jobs.start_job(config, resume=job["resume"])
    path = jobs.jobs_dir(config) / f"{job_id}.json"
    while True:
        state = jobs._read(path)
        if state["state"] == "done":
            return
        if state["state"] == "failed":
            raise RuntimeError(state.get("error", "Training failed"))
        age = (jobs.datetime.datetime.now() -
               jobs.datetime.datetime.fromisoformat(state["heartbeat"])).total_seconds()
        if age > jobs.STALE_S and not jobs.pid_alive(state.get("pid")):
            raise RuntimeError("Training worker disappeared")
        time.sleep(0.5)


def main():
    import os
    import signal
    import threading
    from src.workspace.dispatcher import Dispatcher
    from src.workspace.queue import TrainingQueue
    from src.workspace.store import workspaces_dir

    stop = threading.Event()
    def shutdown(*_args):
        stop.set()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    queue = TrainingQueue(workspaces_dir() / ".training-queue.sqlite")
    Dispatcher(queue, execute_training,
               limit=int(os.environ.get("HORIZON_MAX_WORKERS", "2"))).serve(stop)


if __name__ == "__main__":
    main()
