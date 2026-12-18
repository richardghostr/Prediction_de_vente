from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Event

import pytest

from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import SCHEMA_VERSION, QueueConflict, QueueFull, TrainingQueue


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
    with pytest.raises(QueueConflict):
        queue.enqueue(workspace, workspace / "config.yaml")
    assert queue.cancel(first)
    assert not queue.cancel(first)
    assert queue.enqueue(workspace, workspace / "config.yaml") != first


def test_claimed_job_can_be_cancelled_before_execution(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    job = queue.claim(1)
    assert queue.cancel(job_id, workspace=workspace)
    assert queue.latest(workspace)["state"] == "cancelled"
    assert not queue.transition(job_id, job["token"], "running")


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
    assert queue.latest(a)["position"] == 1
    assert queue.latest(b)["position"] == 2
    assert queue.counts() == {"queued": 2}
    claimed = queue.claim(1)
    assert claimed["id"] == first
    assert "token" not in queue.latest(a)
    assert queue.counts() == {"claimed": 1, "queued": 1}
    assert queue.cancel(second, workspace=b)
    assert not queue.cancel(second, workspace=a)
    assert queue.counts() == {"claimed": 1, "cancelled": 1}


def test_global_queue_limit_and_progress_metadata(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite", max_pending=1)
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    with pytest.raises(QueueFull):
        queue.enqueue(tmp_path / "b", tmp_path / "b/config.yaml")

    job = queue.claim(1, owner_id="dispatcher-a")
    assert queue.transition(job_id, job["token"], "running")
    assert queue.worker_started(job_id, job["token"], 123, "worker-identity")
    assert queue.record_progress(job_id, job["token"], "validation 2/4", [["t", "validation 2/4"]])
    public = queue.latest(workspace)
    assert public["step"] == "validation 2/4"
    assert public["steps"] == [["t", "validation 2/4"]]
    assert "token" not in public and "config" not in public
    assert queue.transition(job_id, job["token"], "done", run_id="run-1")


def test_v1_active_jobs_are_preserved_conservatively(tmp_path):
    path = tmp_path / "queue.sqlite"
    workspace = str((tmp_path / "legacy").resolve())
    db = sqlite3.connect(path)
    db.execute("""
        CREATE TABLE training_queue (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            workspace TEXT NOT NULL,
            config TEXT NOT NULL,
            resume TEXT,
            state TEXT NOT NULL CHECK(state IN ('queued','claimed','running','done','failed','cancelled')),
            created REAL NOT NULL,
            token TEXT,
            step TEXT,
            error TEXT,
            run_id TEXT
        )
    """)
    db.execute("CREATE UNIQUE INDEX one_active_workspace ON training_queue(workspace) WHERE state IN ('queued','claimed','running')")
    db.execute("""
        INSERT INTO training_queue(id,workspace,config,state,created,token)
        VALUES ('legacy-job', ?, ?, 'running', 1, 'legacy-token')
    """, (workspace, str(Path(workspace) / "config.yaml")))
    db.commit()
    db.close()

    queue = TrainingQueue(path)
    assert queue.latest(Path(workspace))["state"] == "running"
    with pytest.raises(QueueConflict):
        queue.enqueue(Path(workspace), Path(workspace) / "config.yaml")


def test_orphan_recovery_requires_worker_lock_evidence(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    job = queue.claim(1, owner_id="old-dispatcher")
    assert queue.transition(job_id, job["token"], "running")

    with queue.worker_lease(job_id):
        # A stale/reused PID cannot prove ownership; the held OS lock is authoritative.
        assert queue.worker_started(job_id, job["token"], 1, "worker-lock-holder")
        assert queue.recover_orphans("new-dispatcher") == 0
        assert queue.latest(workspace)["state"] == "running"

    assert queue.recover_orphans("new-dispatcher") == 1
    assert queue.latest(workspace)["state"] == "interrupted"
    assert queue.enqueue(workspace, workspace / "config.yaml") != job_id


def test_dispatcher_health_requires_fresh_heartbeat(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    assert not queue.dispatcher_healthy()
    queue.heartbeat_dispatcher("dispatcher-a", 123, "running")
    assert queue.dispatcher_healthy()
    queue.heartbeat_dispatcher("dispatcher-a", 123, "stopped")
    assert not queue.dispatcher_healthy()


def test_dispatcher_status_distinguishes_protocol_and_build_mismatch(tmp_path):
    from src.workspace.queue import WORKER_PROTOCOL_VERSION

    queue = TrainingQueue(tmp_path / "queue.sqlite")
    queue.heartbeat_dispatcher(
        "worker-a", 123, protocol=WORKER_PROTOCOL_VERSION, build_id="worker-build"
    )
    matching_protocol = queue.dispatcher_status(expected_build_id="api-build")
    assert matching_protocol["available"]
    assert matching_protocol["compatible"]
    assert not matching_protocol["artifact_consistent"]
    assert matching_protocol["reason"] == "runtime_build_mismatch"

    queue.heartbeat_dispatcher("worker-a", 123, protocol=2, build_id="api-build")
    incompatible = queue.dispatcher_status(expected_build_id="api-build")
    assert not incompatible["compatible"]
    assert incompatible["reason"] == "worker_protocol_mismatch"


def test_training_settings_validate_modes_and_numeric_limits(monkeypatch):
    from src.workspace.resources import training_settings

    monkeypatch.delenv("HORIZON_PERSISTENT_QUEUE", raising=False)
    assert training_settings().persistent_queue is False
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "0")
    assert training_settings().persistent_queue is False
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    assert training_settings().persistent_queue is True
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "true")
    with pytest.raises(RuntimeError, match="must be 0 or 1"):
        training_settings()

    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "0")
    with pytest.raises(RuntimeError, match="HORIZON_MAX_WORKERS"):
        training_settings()


def test_project_dotenv_file_does_not_enable_persistent_queue(tmp_path):
    (tmp_path / ".env").write_text("HORIZON_PERSISTENT_QUEUE=1\n", encoding="utf-8")
    project_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment.pop("HORIZON_PERSISTENT_QUEUE", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(project_root), environment.get("PYTHONPATH")) if value
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from src.workspace.resources import training_settings; "
            "print(training_settings().persistent_queue)",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False"


def test_queue_errors_redact_credentials_and_paths(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    claimed = queue.claim(1)
    assert queue.transition(
        job_id, claimed["token"], "failed",
        error="Authorization: Bearer opaque-secret /srv/private/config.yaml",
    )
    status = queue.latest(workspace)
    assert "opaque-secret" not in status["error"]
    assert "/srv/private" not in status["error"]
    assert "[REDACTED]" in status["error"] and "[path]" in status["error"]


def test_running_cancel_is_cooperative_and_fences_publication(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    job = queue.claim(1)
    assert queue.transition(job_id, job["token"], "running")
    assert queue.worker_started(job_id, job["token"], 1, "worker")

    assert queue.cancel(job_id, workspace=workspace)
    status = queue.latest(workspace)
    assert status["state"] == "cancelling"
    assert queue.cancellation_requested(job_id, job["token"])
    assert not queue.begin_publication(job_id, job["token"])
    assert queue.transition(job_id, job["token"], "cancelled", step="annulé")
    assert queue.latest(workspace)["state"] == "cancelled"


def test_publication_barrier_rejects_late_cancel(tmp_path):
    from src.workspace.queue import PUBLICATION_STEP

    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    job = queue.claim(1)
    assert queue.transition(job_id, job["token"], "running")
    assert queue.begin_publication(job_id, job["token"])
    assert queue.latest(workspace)["step"] == PUBLICATION_STEP
    assert not queue.cancel(job_id, workspace=workspace)
    assert queue.latest(workspace)["state"] == "running"


def test_publication_barrier_survives_concurrent_progress_and_cancel(tmp_path):
    from src.workspace.queue import PUBLICATION_STEP

    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "config.yaml")
    job = queue.claim(1)
    assert queue.transition(job_id, job["token"], "running")
    assert queue.begin_publication(job_id, job["token"])
    progress_written = Event()

    def heartbeat_progress():
        try:
            return queue.record_progress(job_id, job["token"], "heartbeat: final fit")
        finally:
            progress_written.set()

    def concurrent_cancel():
        assert progress_written.wait(timeout=5)
        return queue.cancel(job_id, workspace=workspace)

    with ThreadPoolExecutor(max_workers=2) as pool:
        progress = pool.submit(heartbeat_progress)
        cancellation = pool.submit(concurrent_cancel)
        assert progress.result(timeout=5)
        assert cancellation.result(timeout=5) is False

    status = queue.latest(workspace)
    assert status["state"] == "running"
    assert status["publication_started"] is True
    assert status["step"] == PUBLICATION_STEP


def test_schema_v2_migration_preserves_publication_state(tmp_path):
    path = tmp_path / "queue.sqlite"
    workspace = str((tmp_path / "legacy").resolve())
    db = sqlite3.connect(path)
    db.execute("""
        CREATE TABLE training_queue (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            workspace TEXT NOT NULL,
            config TEXT NOT NULL,
            resume TEXT,
            state TEXT NOT NULL,
            created REAL NOT NULL,
            token TEXT,
            protocol INTEGER NOT NULL DEFAULT 2,
            owner_id TEXT,
            claimed_at REAL,
            started_at REAL,
            heartbeat REAL,
            finished_at REAL,
            worker_pid INTEGER,
            worker_identity TEXT,
            step TEXT,
            steps TEXT NOT NULL DEFAULT '[]',
            run_id TEXT,
            error TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0
        )
    """)
    db.execute("PRAGMA user_version=2")
    db.execute("""
        INSERT INTO training_queue(id,workspace,config,state,created,token,step)
        VALUES ('publishing-job', ?, ?, 'running', 1, 'lease', ?)
    """, (workspace, str(Path(workspace) / "pipeline.yaml"),
          "modèle de production (publication)"))
    db.commit()
    db.close()

    queue = TrainingQueue(path)
    status = queue.latest(Path(workspace))
    assert status["state"] == "running"
    assert status["publication_started"] is True
    assert not queue.cancel("publishing-job", workspace=Path(workspace))
    with sqlite3.connect(path) as migrated:
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 6
        # M03-L06 : colonne de version de données ajoutée, vide pour les tâches existantes (jamais devinée)
        assert "dataset_version_id" in {row[1] for row in migrated.execute("PRAGMA table_info(training_queue)")}


def test_schema_v4_migration_adds_dispatcher_runtime_metadata(tmp_path):
    path = tmp_path / "queue.sqlite"
    db = sqlite3.connect(path)
    db.execute("""
        CREATE TABLE training_dispatchers (
            owner_id TEXT PRIMARY KEY,
            pid INTEGER NOT NULL,
            heartbeat REAL NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('running','stopped'))
        )
    """)
    db.execute("PRAGMA user_version=4")
    db.commit()
    db.close()

    TrainingQueue(path)
    with sqlite3.connect(path) as migrated:
        columns = {row[1] for row in migrated.execute("PRAGMA table_info(training_dispatchers)")}
        assert {"protocol", "build_id", "persistent_mode"}.issubset(columns)
        assert migrated.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 6
        # M03-L06 : colonne de version de données ajoutée, vide pour les tâches existantes (jamais devinée)
        assert "dataset_version_id" in {row[1] for row in migrated.execute("PRAGMA table_info(training_queue)")}


def test_queue_fingerprint_tracks_config_and_data_manifest(fresh_env, tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    job_id = queue.enqueue(tmp_path / "company", fresh_env.source_file)
    with sqlite3.connect(queue.path) as db:
        submitted = db.execute(
            "SELECT input_fingerprint FROM training_queue WHERE id=?", (job_id,)
        ).fetchone()[0]
    assert submitted and len(submitted) == 64
    assert queue.input_fingerprint(fresh_env.source_file) == submitted

    fresh_env.source_file.write_text(fresh_env.source_file.read_text(encoding="utf-8") + "\n# revised\n",
                                     encoding="utf-8")
    assert queue.input_fingerprint(fresh_env.source_file) != submitted


@pytest.mark.parametrize("boundary", [
    "after_reservation_before_launch",
    "after_launch_before_pid_record",
    "during_training",
    "during_publication",
    "after_publication_before_terminal",
])
def test_worker_crash_boundaries_are_fenced_and_preserve_registry(boundary, tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / boundary
    job_id = queue.enqueue(workspace, workspace / "pipeline.yaml")
    job = queue.claim(1, owner_id=f"crashed-{boundary}")
    assert job["id"] == job_id

    production = tmp_path / "model_production.pkl"
    production.write_bytes(b"last-valid-model")
    if boundary != "after_reservation_before_launch":
        assert queue.transition(job_id, job["token"], "running")

    if boundary in ("during_training", "during_publication", "after_publication_before_terminal"):
        with queue.worker_lease(job_id):
            assert queue.worker_started(job_id, job["token"], os.getpid(), f"worker-{boundary}")
            if boundary in ("during_publication", "after_publication_before_terminal"):
                assert queue.begin_publication(job_id, job["token"])
            if boundary == "after_publication_before_terminal":
                replacement = production.with_suffix(".tmp")
                replacement.write_bytes(b"new-valid-model")
                os.replace(replacement, production)
            assert queue.recover_orphans("restarted-dispatcher") == 0

    assert queue.recover_orphans("restarted-dispatcher") == 1
    assert queue.latest(workspace)["state"] == "interrupted"
    assert not queue.worker_started(job_id, job["token"], os.getpid(), "late-worker")
    assert not queue.transition(job_id, job["token"], "running")
    assert queue.claim(1) is None
    expected_model = b"new-valid-model" if boundary == "after_publication_before_terminal" else b"last-valid-model"
    assert production.read_bytes() == expected_model


def test_worker_rejects_config_changed_after_queue_admission(fresh_env, tmp_path, monkeypatch):
    from src.workspace import jobs

    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "company"
    job_id = queue.enqueue(workspace, fresh_env.source_file)
    job = queue.claim(1)
    assert queue.transition(job_id, job["token"], "running")
    monkeypatch.setenv("HORIZON_QUEUE_DB", str(queue.path))
    monkeypatch.setenv("HORIZON_QUEUE_TOKEN", job["token"])
    monkeypatch.setenv("HORIZON_QUEUE_FINGERPRINT", job["input_fingerprint"])
    fresh_env.source_file.write_text(fresh_env.source_file.read_text(encoding="utf-8") + "\n# changed while queued\n",
                                     encoding="utf-8")

    with pytest.raises(RuntimeError, match="ont changé depuis la mise en file"):
        jobs.run_job(fresh_env.source_file, job_id)
    assert queue.latest(workspace)["state"] == "failed"
    assert not fresh_env.runs_dir.exists()


def _dispatcher_claim_then_crash(queue_path, workspace):
    import os

    queue = TrainingQueue(Path(queue_path))
    with queue.dispatcher_lease() as acquired:
        if not acquired or queue.claim(1, owner_id="crashed-dispatcher") is None:
            os._exit(2)
        os._exit(0)


def test_dispatcher_process_crash_releases_lease_without_redelivery(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspace = tmp_path / "a"
    job_id = queue.enqueue(workspace, workspace / "pipeline.yaml")
    process = multiprocessing.get_context("spawn").Process(
        target=_dispatcher_claim_then_crash, args=(str(queue.path), str(workspace))
    )
    process.start()
    process.join(timeout=20)
    assert not process.is_alive()
    assert process.exitcode == 0

    stop = Event()
    stop.set()
    Dispatcher(queue, lambda _job: pytest.fail("recovered reservation must not be redelivered"), limit=1).serve(stop)
    assert queue.get(job_id)["state"] == "interrupted"
    assert queue.claim(1) is None
