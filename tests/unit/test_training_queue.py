from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3

import pytest

from src.workspace.queue import QueueConflict, QueueFull, TrainingQueue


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
