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


def _occupy_slot(active, peak):
    import time
    with jobs._worker_slot():
        with active.get_lock():
            active.value += 1
            peak.value = max(peak.value, active.value)
        try:
            time.sleep(0.3)
        finally:
            with active.get_lock():
                active.value -= 1


def test_worker_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "2")
    ctx = multiprocessing.get_context("spawn")
    active, peak = ctx.Value("i", 0), ctx.Value("i", 0)
    workers = [ctx.Process(target=_occupy_slot, args=(active, peak))
               for _ in range(5)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
        assert 1 <= peak.value <= 2
        assert active.value == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()


@pytest.mark.parametrize("initial, expected", [
    ("queued", "failed"), ("running", "failed"),
    ("done", "done"), ("failed", "failed"),
])
def test_worker_exit_preserves_terminal_state(tmp_path, initial, expected):
    path = tmp_path / "job.json"
    jobs._write(path, state=initial)
    jobs._watch_worker(Mock(wait=Mock(return_value=1)), path)
    assert jobs._read(path)["state"] == expected
