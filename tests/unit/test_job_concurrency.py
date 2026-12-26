import multiprocessing
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.config import ROOT
from src.workspace import jobs


_SLOT_CHILD_SCRIPT = r"""
import os
from pathlib import Path
import sys
import threading
import time
from contextlib import nullcontext
from src.workspace import jobs

started, acquired, release = map(Path, sys.argv[1:4])
outcome = sys.argv[4]
done = Path(sys.argv[5])
aborted = Path(sys.argv[6])

def watchdog():
    deadline = time.monotonic() + 20
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    if not acquired.exists() or time.monotonic() >= deadline:
        aborted.touch()
        os._exit(5)

threading.Thread(target=watchdog, daemon=True).start()
started.touch()
if os.name != "nt" and os.environ.get("HORIZON_SLOT_PRECLAIMED") == "1":
    slot = nullcontext()
else:
    slot = jobs._worker_slot(blocking=True)
with slot:
    acquired.touch()
    while not release.exists():
        time.sleep(0.01)
    if outcome == "crash":
        os._exit(17)
done.touch()
"""


def _wait_for_path(path, *, alive=None, timeout=10):
    import time

    deadline = time.monotonic() + timeout
    while not path.exists():
        if alive is not None and not alive():
            raise AssertionError(f"Process exited before creating {path}")
        if time.monotonic() >= deadline:
            raise AssertionError(f"Timed out waiting for {path}")
        time.sleep(0.01)


def _hold_worker_slot_until_terminated(ready_path):
    import time

    with jobs._worker_slot(blocking=False):
        Path(ready_path).touch()
        while True:
            time.sleep(0.02)


def _spawn_child_then_crash_launcher(started, acquired, release, done, aborted):
    import os
    import subprocess
    import sys
    import time

    options = {
        "cwd": jobs.ROOT,
        "env": dict(os.environ),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.STDOUT,
    }
    options["env"].pop("HORIZON_SLOT_PRECLAIMED", None)
    options["env"].pop("HORIZON_WORKER_MUTEX_HANDLE", None)
    child = subprocess.Popen(
        [sys.executable, "-c", _SLOT_CHILD_SCRIPT, str(started), str(acquired), str(release),
         "normal", str(done), str(aborted)],
        **options,
    )
    _wait_for_path(Path(started), alive=lambda: child.poll() is None)
    os._exit(0)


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


@pytest.mark.skipif(os.name != "nt", reason="Windows startup mutex acquisition contract")
def test_windows_parent_probe_is_released_before_process_start(tmp_path, monkeypatch):
    from src.workspace import store

    monkeypatch.setattr(jobs, "jobs_dir", lambda _config: tmp_path)
    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    config = tmp_path / "pipeline.yaml"

    def fail_after_confirming_probe_released(*_args, **_kwargs):
        with jobs._worker_slot(blocking=False):
            pass
        raise OSError("spawn failed after admission probe")

    monkeypatch.setattr(jobs.subprocess, "Popen", fail_after_confirming_probe_released)
    with pytest.raises(RuntimeError, match="Impossible"):
        jobs.start_job(config)
    assert jobs.job_status(config)["state"] == "failed"
    with jobs._worker_slot(blocking=False):
        pass


def test_spawn_failure_is_not_left_queued(tmp_path, monkeypatch):
    from src.workspace import store

    monkeypatch.setattr(jobs, "jobs_dir", lambda config: tmp_path)
    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setattr(jobs.subprocess, "Popen", Mock(side_effect=OSError("spawn failed")))
    config = tmp_path / "pipeline.yaml"
    with pytest.raises(RuntimeError, match="Impossible"):
        jobs.start_job(config)
    assert jobs.job_status(config)["state"] == "failed"
    with jobs._worker_slot(blocking=False):
        pass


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


def _occupy_slot(active, peak, release):
    with jobs._worker_slot():
        with active.get_lock():
            active.value += 1
            peak.value = max(peak.value, active.value)
        try:
            if not release.wait(timeout=30):
                raise AssertionError("Timed out waiting for the capacity test release")
        finally:
            with active.get_lock():
                active.value -= 1


def test_worker_process_acquires_its_own_slot(tmp_path, monkeypatch):
    import subprocess
    import sys

    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    started = tmp_path / "direct-worker-started"
    acquired = tmp_path / "direct-worker-acquired"
    release = tmp_path / "release-direct-worker"
    done = tmp_path / "direct-worker-done"
    aborted = tmp_path / "direct-worker-aborted"
    env = dict(os.environ)
    env.pop("HORIZON_SLOT_PRECLAIMED", None)
    env.pop("HORIZON_WORKER_MUTEX_HANDLE", None)
    child = None
    try:
        with jobs._worker_slot(blocking=False):
            child = subprocess.Popen(
                [sys.executable, "-c", _SLOT_CHILD_SCRIPT, str(started), str(acquired), str(release),
                 "normal", str(done), str(aborted)],
                cwd=jobs.ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
            )
            _wait_for_path(started, alive=lambda: child.poll() is None)
            assert not acquired.exists()
        _wait_for_path(acquired, alive=lambda: child.poll() is None)
        with pytest.raises(jobs.WorkerCapacityFull):
            with jobs._worker_slot(blocking=False):
                pass
        release.touch()
        assert child.wait(timeout=10) == 0
        assert done.exists()
        with jobs._worker_slot(blocking=False):
            pass
    finally:
        release.touch()
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=10)


def test_worker_slots_are_isolated_by_installation(tmp_path, monkeypatch):
    from src.workspace import store

    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    install_one = tmp_path / "install-one"
    install_two = tmp_path / "install-two"
    monkeypatch.setattr(store, "workspaces_dir", lambda: install_one)
    with jobs._worker_slot(blocking=False):
        monkeypatch.setattr(store, "workspaces_dir", lambda: install_two)
        with jobs._worker_slot(blocking=False):
            pass


def test_worker_capacity(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "2")
    ctx = multiprocessing.get_context("spawn")
    active, peak = ctx.Value("i", 0), ctx.Value("i", 0)
    release = ctx.Event()
    workers = [ctx.Process(target=_occupy_slot, args=(active, peak, release))
               for _ in range(5)]
    try:
        for worker in workers:
            worker.start()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            with active.get_lock():
                current = active.value
            if current == 2:
                break
            if any(worker.exitcode not in (None, 0) for worker in workers):
                raise AssertionError("A worker failed before acquiring a capacity slot")
            time.sleep(0.01)
        assert current == 2
        with peak.get_lock():
            assert peak.value == 2
        release.set()
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
        with active.get_lock():
            assert active.value == 0
        with peak.get_lock():
            assert peak.value <= 2
    finally:
        release.set()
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

    # The slot must be held by *another owner*. A Windows mutex is re-entrant for the thread that owns
    # it, so holding it in the test thread let the admission probe re-acquire it (WIN-SUITE-01). In
    # production the holders are worker processes; a separate thread is a distinct owner everywhere.
    with _slot_held_elsewhere():
        with pytest.raises(jobs.WorkerCapacityFull):
            jobs.start_job(config)

    popen.assert_not_called()
    assert not list(job_dir.glob("*.json"))


@contextmanager
def _slot_held_elsewhere():
    acquired, release, errors = threading.Event(), threading.Event(), []

    def hold():
        try:
            with jobs._worker_slot(blocking=False):
                acquired.set()
                release.wait(10)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)
            acquired.set()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert acquired.wait(10), "holder thread did not acquire the slot"
    assert not errors, errors
    try:
        yield
    finally:
        release.set()
        holder.join(10)


def test_worker_slot_is_exclusive_across_threads_and_reusable_after_release(tmp_path, monkeypatch):
    from src.workspace import store

    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    with _slot_held_elsewhere():
        with pytest.raises(jobs.WorkerCapacityFull):
            with jobs._worker_slot(blocking=False):
                pass
    with jobs._worker_slot(blocking=False):
        pass


def test_worker_slot_is_exclusive_across_processes(tmp_path, monkeypatch):
    """Real production shape: a worker process owns the slot, the API process probes it."""
    import subprocess
    import sys

    from src.workspace import store

    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    code = (
        "import sys\n"
        "from src.workspace import jobs\n"
        "with jobs._worker_slot(blocking=False):\n"
        "    print('held', flush=True)\n"
        "    sys.stdin.readline()\n"
    )
    env = dict(os.environ, WORKSPACES_DIR=str(tmp_path), HORIZON_MAX_WORKERS="1")
    child = subprocess.Popen([sys.executable, "-c", code], cwd=str(ROOT), env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(jobs.WorkerCapacityFull):
            with jobs._worker_slot(blocking=False):
                pass
    finally:
        child.stdin.close()
        assert child.wait(20) == 0
    with jobs._worker_slot(blocking=False):
        pass


def test_public_job_status_redacts_paths_and_secrets():
    error = jobs._sanitize_public_text("API_KEY=private-value at /srv/private/pipeline.yaml")
    status = jobs._public_job_status({
        "id": "job-1", "state": "failed", "error": error,
        "config": "/srv/private/pipeline.yaml", "pid": 9876, "token": "private-value",
    })
    assert "private-value" not in status["error"]
    assert "/srv/private" not in status["error"]
    assert "config" not in status and "pid" not in status and "token" not in status


@pytest.mark.skipif(os.name == "nt", reason="Windows workers acquire their own mutex")
@pytest.mark.parametrize("outcome, expected_exit", [("normal", 0), ("crash", 17)])
def test_worker_slot_handoff_keeps_capacity_reserved(tmp_path, monkeypatch, outcome, expected_exit):
    import os
    import subprocess
    import sys

    from src.workspace import store
    monkeypatch.setattr(store, "workspaces_dir", lambda: tmp_path)
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")

    started = tmp_path / "child-started"
    acquired = tmp_path / "child-acquired"
    release = tmp_path / "release-child"
    done = tmp_path / "child-done"
    aborted = tmp_path / "child-aborted"
    child = None
    returncode = None
    try:
        with jobs._worker_slot(blocking=False) as reservation:
            options = {
                "cwd": jobs.ROOT,
                "env": dict(os.environ),
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.STDOUT,
            }
            child = jobs._popen_worker_with_slot(
                reservation,
                [sys.executable, "-c", _SLOT_CHILD_SCRIPT, str(started), str(acquired), str(release),
                 outcome, str(done), str(aborted)],
                options,
            )
            _wait_for_path(started, alive=lambda: child.poll() is None)
            assert child.poll() is None

            reservation.handoff()
            assert reservation.transferred
            _wait_for_path(acquired, alive=lambda: child.poll() is None)
            assert child.poll() is None

            with pytest.raises(jobs.WorkerCapacityFull):
                with jobs._worker_slot(blocking=False):
                    pass

            release.touch()
            returncode = child.wait(timeout=10)
    finally:
        release.touch()
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=10)

    assert returncode == expected_exit
    if expected_exit == 0:
        assert done.exists()
    with jobs._worker_slot(blocking=False):
        pass


def test_worker_slot_owner_crash_releases_capacity(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    ready = tmp_path / "owner-ready"
    owner = multiprocessing.get_context("spawn").Process(
        target=_hold_worker_slot_until_terminated, args=(str(ready),)
    )
    try:
        owner.start()
        _wait_for_path(ready, alive=owner.is_alive)
        assert owner.is_alive()
        with pytest.raises(jobs.WorkerCapacityFull):
            with jobs._worker_slot(blocking=False):
                pass
        owner.terminate()
        owner.join(timeout=10)
        assert not owner.is_alive()
        with jobs._worker_slot(blocking=False):
            pass
    finally:
        if owner.is_alive():
            owner.terminate()
            owner.join(timeout=10)


def test_worker_slot_owner_survives_launcher_crash(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "1")
    started = tmp_path / "orphan-started"
    acquired = tmp_path / "orphan-acquired"
    release = tmp_path / "release-orphan"
    done = tmp_path / "orphan-done"
    aborted = tmp_path / "orphan-aborted"
    owner = multiprocessing.get_context("spawn").Process(
        target=_spawn_child_then_crash_launcher,
        args=(str(started), str(acquired), str(release), str(done), str(aborted)),
    )
    try:
        owner.start()
        _wait_for_path(started, alive=owner.is_alive)
        owner.join(timeout=10)
        assert owner.exitcode == 0
        _wait_for_path(acquired)
        with pytest.raises(jobs.WorkerCapacityFull):
            with jobs._worker_slot(blocking=False):
                pass

        release.touch()
        _wait_for_path(done)
        deadline = time.monotonic() + 10
        while True:
            try:
                with jobs._worker_slot(blocking=False):
                    break
            except jobs.WorkerCapacityFull:
                if time.monotonic() >= deadline:
                    raise AssertionError("Worker slot was not released after orphan exit")
                time.sleep(0.01)
    finally:
        release.touch()
        if owner.is_alive():
            owner.terminate()
            owner.join(timeout=10)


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
    from src.forecasting.target import TargetPolicy        # M04-L01 : politique de cible du run (défaut)
    dataset = SimpleNamespace(checksums={"sales": "same"}, df=pd.DataFrame(),
                              target_report={"policy_sha256": TargetPolicy().fingerprint()})
    model = Mock(refit=Mock(return_value=object()))
    save_model = Mock()
    monkeypatch.setattr(train, "get_run", lambda *_args: run_dir)
    monkeypatch.setattr(train, "load_json", lambda *_args: run.copy())
    monkeypatch.setattr(train, "load_sales", lambda *_args, **_kw: dataset)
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
        # Whole seconds: NTFS stores mtimes in 100 ns units, so 1/2/3 ns all read back as 0 and the
        # order silently fell back to file names (WIN-SUITE-01).
        stamp = 1_700_000_000 + index
        os.utime(status, (stamp, stamp))
    mtimes = [(tmp_path / f"{job_id}.json").stat().st_mtime_ns for job_id in records]
    assert mtimes == sorted(set(mtimes)), "test precondition: distinct, increasing mtimes"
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
