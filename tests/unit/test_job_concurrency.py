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
    ("queued", "failed"), ("running", "failed"), ("cancelling", "failed"),
    ("done", "done"), ("failed", "failed"), ("cancelled", "cancelled"),
])
def test_worker_exit_preserves_terminal_state(tmp_path, initial, expected):
    path = tmp_path / "job.json"
    jobs._write(path, state=initial)
    jobs._watch_worker(Mock(wait=Mock(return_value=1)), path)
    assert jobs._read(path)["state"] == expected


def test_submission_applies_backpressure_before_spawning(tmp_path, monkeypatch):
    from src.workspace import store

    job_dir = tmp_path / "job-data"
    job_dir.mkdir()
    config = tmp_path / "space" / "pipeline.yaml"
    config.parent.mkdir()
    monkeypatch.setattr(jobs, "jobs_dir", lambda _config: job_dir)
    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    popen = Mock()
    monkeypatch.setattr(jobs.subprocess, "Popen", popen)

    with jobs._worker_slot(blocking=False):
        with pytest.raises(jobs.WorkerCapacityFull):
            jobs.start_job(config)

    popen.assert_not_called()
    assert not list(job_dir.glob("*.json"))


def test_public_job_status_redacts_paths_and_secrets():
    error = jobs._sanitize_public_text("API_KEY=private-value at /srv/private/pipeline.yaml")
    status = jobs._public_job_status({
        "id": "job-1", "state": "failed", "error": error,
        "config": "/srv/private/pipeline.yaml", "pid": 9876, "token": "private-value",
    })
    assert "private-value" not in status["error"]
    assert "/srv/private" not in status["error"]
    assert "config" not in status and "pid" not in status and "token" not in status


def test_worker_slot_handoff_keeps_capacity_reserved(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from src.workspace import store
    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")

    with jobs._worker_slot(blocking=False) as reservation:
        if os.name == "nt":
            os.set_inheritable(reservation.fileno(), True)
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(0.5)"], close_fds=False,
            )
        else:
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(0.5)"],
                pass_fds=(reservation.fileno(),),
            )
        reservation.handoff()
    try:
        with pytest.raises(jobs.WorkerCapacityFull):
            with jobs._worker_slot(blocking=False):
                pass
    finally:
        assert child.wait(timeout=10) == 0
    with jobs._worker_slot(blocking=False):
        pass


def test_cancel_before_production_save_preserves_previous_model(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pandas as pd
    import src.models.train as train
    from src.workspace.jobs import TrainingCancelled

    run_dir = tmp_path / "runs" / "job-1"
    (run_dir / "candidates").mkdir(parents=True)
    production = run_dir / "model_production.pkl"
    production.write_bytes(b"previous-valid-model")
    cfg = SimpleNamespace()
    run = {"test_evaluated": True, "data_checksums": {"sales": "same"}, "selected": "ets"}
    dataset = SimpleNamespace(checksums={"sales": "same"}, df=pd.DataFrame())
    model = Mock(refit=Mock(return_value=object()))
    save_model = Mock()
    monkeypatch.setattr(train, "get_run", lambda *_args: run_dir)
    monkeypatch.setattr(train, "load_json", lambda *_args: run.copy())
    monkeypatch.setattr(train, "load_sales", lambda *_args: dataset)
    monkeypatch.setattr(train, "load_model", lambda *_args: model)
    monkeypatch.setattr(train, "save_model", save_model)
    monkeypatch.setattr(train, "save_json", Mock())

    with pytest.raises(TrainingCancelled):
        train.fit_production(cfg, "job-1", before_publish=lambda: (_ for _ in ()).throw(TrainingCancelled()))

    save_model.assert_not_called()
    assert production.read_bytes() == b"previous-valid-model"


def test_bounded_job_log_keeps_a_recent_tail(tmp_path):
    from src.workspace.jobs import _BoundedTextWriter

    path = tmp_path / "job.log"
    with path.open("a", encoding="utf-8") as stream:
        writer = _BoundedTextWriter(stream, path, max_bytes=1024)
        for index in range(100):
            writer.write(f"{index:04d} " + "x" * 100 + "\n")
    contents = path.read_text()
    assert path.stat().st_size <= 1280
    assert "0099" in contents
    assert "0000" not in contents


def test_job_history_prunes_only_old_terminal_records(tmp_path, monkeypatch):
    import json
    import os

    monkeypatch.setenv("HORIZON_JOB_HISTORY_LIMIT", "1")
    records = {"old": "done", "new": "failed", "active": "running"}
    for index, (job_id, state) in enumerate(records.items(), start=1):
        status = tmp_path / f"{job_id}.json"
        status.write_text(json.dumps({"id": job_id, "state": state}))
        status.with_suffix(".log").write_text(f"{job_id} log")
        os.utime(status, ns=(index, index))
    jobs._prune_job_history(tmp_path)
    assert (tmp_path / "old.json").exists() is False
    assert (tmp_path / "old.log").exists() is False
    assert (tmp_path / "new.json").exists()
    assert (tmp_path / "active.json").exists()


def test_job_timeout_defaults_to_disabled_and_accepts_valid_value(monkeypatch):
    monkeypatch.delenv("HORIZON_JOB_TIMEOUT_SECONDS", raising=False)
    assert jobs._job_timeout_seconds() == 0
    monkeypatch.setenv("HORIZON_JOB_TIMEOUT_SECONDS", "3600")
    assert jobs._job_timeout_seconds() == 3600


@pytest.mark.parametrize("value", ["invalid", "-1", "31536001"])
def test_job_timeout_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("HORIZON_JOB_TIMEOUT_SECONDS", value)
    with pytest.raises(RuntimeError):
        jobs._job_timeout_seconds()
