"""Single-host dispatcher for the persistent SQLite training queue."""
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import threading
import time
import uuid

from src.workspace.queue import TrainingQueue

logger = logging.getLogger(__name__)


class Dispatcher:
    def __init__(self, queue: TrainingQueue, execute, limit: int = 2):
        if not 1 <= limit <= 64:
            raise ValueError("Worker limit must be between 1 and 64")
        self.queue = queue
        self.execute = execute
        self.limit = limit
        self.owner_id = uuid.uuid4().hex

    def _execute(self, job):
        job_id, token = job["id"], job["token"]
        if not self.queue.transition(job_id, token, "running", step="démarrage du worker"):
            return
        try:
            self.execute(job)
        except Exception as exc:
            logger.exception("Training failed: %s", job_id)
            self.queue.transition(job_id, token, "failed", error=f"{type(exc).__name__}: {exc}")
        else:
            self.queue.transition(job_id, token, "done")

    def serve(self, stop: threading.Event, poll_seconds: float = 0.5):
        """Run one dispatcher per queue; drain accepted jobs before graceful shutdown."""
        if poll_seconds <= 0:
            raise ValueError("Polling interval must be positive")
        with self.queue.dispatcher_lease() as acquired:
            if not acquired:
                raise RuntimeError("A dispatcher already owns this training queue")
            self.queue.recover_orphans(self.owner_id)
            self.queue.heartbeat_dispatcher(self.owner_id, os.getpid())
            pending = set()
            last_heartbeat = time.monotonic()
            last_recovery = last_heartbeat
            try:
                with ThreadPoolExecutor(max_workers=self.limit) as pool:
                    while not stop.is_set():
                        now = time.monotonic()
                        if now - last_heartbeat >= 10:
                            self.queue.heartbeat_dispatcher(self.owner_id, os.getpid())
                            last_heartbeat = now
                        if now - last_recovery >= 10:
                            self.queue.recover_orphans(self.owner_id)
                            last_recovery = now
                        finished = {future for future in pending if future.done()}
                        for future in finished:
                            future.result()
                        pending -= finished
                        while len(pending) < self.limit and not stop.is_set():
                            job = self.queue.claim(self.limit, self.owner_id)
                            if job is None:
                                break
                            try:
                                pending.add(pool.submit(self._execute, job))
                            except Exception as exc:
                                self.queue.transition(job["id"], job["token"], "failed",
                                                      error=f"{type(exc).__name__}: {exc}")
                                raise
                        stop.wait(poll_seconds)
                    for future in pending:
                        future.result()
            finally:
                self.queue.heartbeat_dispatcher(self.owner_id, os.getpid(), status="stopped")
