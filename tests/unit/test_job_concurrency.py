import multiprocessing
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.workspace import jobs


def _increment(path, counter):
    with jobs._process_lock(Path(path)):
        value = int(Path(counter).read_text())
        import time
        time.sleep(0.05)
        Path(counter).write_text(str(value + 1))


def test_process_lock_serializes_updates(tmp_path):
    counter = tmp_path / "counter"
    counter.write_text("0")
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_increment, args=(str(tmp_path / "lock"), str(counter)))
               for _ in range(4)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
            assert worker.exitcode == 0
        assert counter.read_text() == "4"
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


def test_spawn_failure_is_not_left_queued(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "jobs_dir", lambda config: tmp_path)
    monkeypatch.setattr(jobs.subprocess, "Popen", Mock(side_effect=OSError("spawn failed")))
    config = tmp_path / "pipeline.yaml"
    with pytest.raises(RuntimeError, match="Impossible"):
        jobs.start_job(config)
    assert jobs.job_status(config)["state"] == "failed"


def _update_state(path, index):
    jobs._write(Path(path), **{f"worker_{index}": index})


def test_concurrent_state_writes_preserve_fields(tmp_path):
    path = tmp_path / "job.json"
    jobs._write(path, state="running")
    ctx = multiprocessing.get_context("spawn")
    workers = [ctx.Process(target=_update_state, args=(str(path), i))
               for i in range(4)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
            assert worker.exitcode == 0
        state = jobs._read(path)
        assert state["state"] == "running"
        assert all(state[f"worker_{i}"] == i for i in range(4))
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
