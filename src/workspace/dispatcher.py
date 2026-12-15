"""Dispatcher primitives for the persistent queue (not yet wired to FastAPI)."""
from concurrent.futures import ThreadPoolExecutor
import logging
import threading

from src.workspace.queue import TrainingQueue

logger = logging.getLogger(__name__)


class Dispatcher:
    def __init__(self, queue: TrainingQueue, execute, limit: int = 2):
        if not 1 <= limit <= 64:
            raise ValueError("Worker limit must be between 1 and 64")
        self.queue = queue
        self.execute = execute
        self.limit = limit

    def _execute(self, job):
        job_id, token = job["id"], job["token"]
        if not self.queue.transition(job_id, token, "running"):
            return
        try:
            self.execute(job)
        except Exception:
            logger.exception("Training failed: %s", job_id)
            self.queue.transition(job_id, token, "failed")
        else:
            self.queue.transition(job_id, token, "done")

    def serve(self, stop: threading.Event, poll_seconds: float = 0.5):
        """Stop accepting jobs on shutdown; wait for already submitted jobs."""
        if poll_seconds <= 0:
            raise ValueError("Polling interval must be positive")
        pending = set()
        with ThreadPoolExecutor(max_workers=self.limit) as pool:
            while not stop.is_set():
                finished = {future for future in pending if future.done()}
                for future in finished:
                    future.result()
                pending -= finished
                while len(pending) < self.limit and not stop.is_set():
                    job = self.queue.claim(self.limit)
                    if job is None:
                        break
                    try:
                        pending.add(pool.submit(self._execute, job))
                    except Exception:
                        self.queue.transition(job["id"], job["token"], "failed")
                        raise
                stop.wait(poll_seconds)
            for future in pending:
                future.result()
