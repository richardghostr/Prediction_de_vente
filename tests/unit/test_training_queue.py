from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from src.workspace.queue import TrainingQueue


def test_fifo_persistence_and_capacity(tmp_path):
    path = tmp_path / "queue.sqlite"
    queue = TrainingQueue(path)
    first = queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    second = queue.enqueue(tmp_path / "b", tmp_path / "b/config.yaml")
    queue = TrainingQueue(path)
    job = queue.claim(1)
    assert job["id"] == first
    assert queue.claim(1) is None
    assert not queue.transition(first, "wrong", "running")
    assert queue.transition(first, job["token"], "running")
    assert queue.transition(first, job["token"], "done")
    assert queue.claim(1)["id"] == second


def test_duplicate_workspace_and_cancellation(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    first = queue.enqueue(workspace, workspace / "config.yaml")
    with pytest.raises(sqlite3.IntegrityError):
        queue.enqueue(workspace, workspace / "config.yaml")
    assert queue.cancel(first)
    assert not queue.cancel(first)
    assert queue.enqueue(workspace, workspace / "config.yaml") != first


def test_concurrent_claims(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    for i in range(8):
        workspace = tmp_path / str(i)
        queue.enqueue(workspace, workspace / "config.yaml")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: queue.claim(2), range(8)))
    claimed = [job["id"] for job in results if job is not None]
    assert len(claimed) == len(set(claimed)) == 2


def test_latest_workspace_and_counts(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    a, b = tmp_path / "a", tmp_path / "b"
    first = queue.enqueue(a, a / "config.yaml")
    second = queue.enqueue(b, b / "config.yaml")
    assert queue.latest(tmp_path / "unknown") is None
    assert queue.latest(a)["id"] == first
    assert queue.latest(b)["id"] == second
    assert queue.counts() == {"queued": 2}
    claimed = queue.claim(1)
    assert claimed["id"] == first
    assert "token" not in queue.latest(a)
    assert queue.counts() == {"claimed": 1, "queued": 1}
    assert queue.cancel(second)
    assert queue.counts() == {"claimed": 1, "cancelled": 1}
