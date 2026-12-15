import threading

from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import TrainingQueue


def test_dispatcher_drains_jobs(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    first = queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    second = queue.enqueue(tmp_path / "b", tmp_path / "b/config.yaml")
    stop = threading.Event()
    seen = []

    def execute(job):
        seen.append(job["id"])
        if job["id"] == first:
            raise RuntimeError("training failure")
        stop.set()

    dispatcher = Dispatcher(queue, execute, limit=1)
    timer = threading.Timer(5, stop.set)
    timer.start()
    try:
        dispatcher.serve(stop, poll_seconds=0.01)
    finally:
        timer.cancel()
    assert seen == [first, second]
    # Both workspaces can submit again after terminal transitions.
    queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    queue.enqueue(tmp_path / "b", tmp_path / "b/config.yaml")


def test_stopped_dispatcher_does_not_claim(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    job_id = queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    stop = threading.Event()
    stop.set()
    Dispatcher(queue, lambda job: None).serve(stop)
    assert queue.claim(1)["id"] == job_id
