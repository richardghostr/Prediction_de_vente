"""Real API-to-model-registry acceptance through SQLite, dispatcher and worker processes."""
from concurrent.futures import ThreadPoolExecutor
import secrets
import shutil
import sqlite3
import threading
import time

from fastapi.testclient import TestClient
import yaml

from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import TrainingQueue


def _grant_training_consent(client, sid):
    """M03-L10 : tout nouvel entraînement exige l'autorisation explicite de la version active (ou, pour un espace
    antérieur sans version, la création tracée d'une version historique)."""
    st = client.get(f"/api/spaces/{sid}/training-consent").json()
    body = ({"dataset_version_id": st["dataset_version_id"], "confirm": True} if st["dataset_version_id"]
            else {"dataset_version_id": None, "confirm": True, "initialize_historical": True})
    r = client.post(f"/api/spaces/{sid}/training-consent", json=body)
    assert r.status_code == 200 and r.json()["granted"] is True, r.text

def _create_training_workspace(client, fresh_env, name, organization_id):
    response = client.post("/api/spaces", json={"name": name, "organization_id": organization_id})
    assert response.status_code == 201, response.text
    from src.workspace.store import get_workspace

    workspace = get_workspace(response.json()["id"])
    shutil.copytree(fresh_env.data.original_dir, workspace.path / "data/original", dirs_exist_ok=True)
    shutil.copytree(fresh_env.data.sources_dir, workspace.path / "data/sources", dirs_exist_ok=True)

    raw = yaml.safe_load(fresh_env.source_file.read_text(encoding="utf-8"))
    old_root = rf"C:\Users\legacy\Prediction_de_vente\workspaces\{workspace.slug}"
    raw["data"]["original_dir"] = old_root + r"\data\original"
    raw["data"]["sources_dir"] = old_root + r"\data\sources"
    raw["paths"]["runs_dir"] = old_root + r"\runs"
    raw["paths"]["reports_dir"] = old_root + r"\reports"
    raw["models"] = {
        "naive": {},
        "seasonal_naive": {},
        "lightgbm": {"params": {
            "objective": "poisson", "n_estimators": 40, "learning_rate": 0.1,
            "num_leaves": 7, "min_child_samples": 10,
        }},
    }
    raw["selection"]["complexity_order"] = ["naive", "seasonal_naive", "lightgbm"]
    raw["selection"].pop("reference", None)
    raw["selection"].pop("reference_margin", None)
    workspace.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    from src.workspace.migrate_paths import migrate_workspace
    assert migrate_workspace(workspace, apply=True)["status"] == "migrated"
    return workspace


def test_api_to_registry_runs_real_ml_for_two_concurrent_companies(
    fresh_env, tmp_path, monkeypatch, panel_factory, authenticated_client_factory, security_account,
):
    from src.serve import service, web
    from src.serve.api import app
    from src.security import auth
    from src.workspace import jobs
    from src.workspace.queue_worker import execute_training
    from src.workspace.store import workspaces_dir

    root = tmp_path / "training-workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(root))
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setenv("HORIZON_ENFORCE_TRAINING_CONTEXT", "1")
    monkeypatch.setenv("HORIZON_MAX_WORKERS", "2")
    monkeypatch.setenv("HORIZON_JOB_TIMEOUT_SECONDS", "600")
    root.mkdir(parents=True)
    queue = TrainingQueue(root / ".training-queue.sqlite", max_pending=10)
    monkeypatch.setattr(jobs, "persistent_queue", lambda: queue)
    monkeypatch.setattr(web, "persistent_queue", lambda: queue)
    service.invalidate()

    admin_client = authenticated_client_factory(app)
    organizations = [
        auth.create_organization(f"Acceptance Alpha {time.time_ns()}"),
        auth.create_organization(f"Acceptance Beta {time.time_ns()}"),
    ]
    for organization_id in organizations:
        auth.add_membership(security_account["user_id"], organization_id, "org_admin")
    workspaces = [
        _create_training_workspace(
            admin_client, fresh_env, f"Acceptance Alpha {time.time_ns()}", organizations[0],
        ),
        _create_training_workspace(
            admin_client, fresh_env, f"Acceptance Beta {time.time_ns()}", organizations[1],
        ),
    ]
    ids = [workspace.slug for workspace in workspaces]

    analysts = []
    for index, organization_id in enumerate(organizations):
        email = f"acceptance-analyst-{index}-{time.time_ns()}@example.invalid"
        invitation = admin_client.post(
            f"/api/security/organizations/{organization_id}/invitations",
            json={"email": email, "role": "analyst"},
        )
        assert invitation.status_code == 201, invitation.text
        analyst = TestClient(app)
        accepted = analyst.post("/api/auth/invitations/accept", json={
            "token": invitation.json()["invitation_token"],
            "display_name": f"Acceptance Analyst {index}",
            "password": secrets.token_urlsafe(32),
        })
        assert accepted.status_code == 200, accepted.text
        csrf = analyst.cookies.get("horizon_csrf")
        assert csrf
        analyst.headers.update({"X-CSRF-Token": csrf})
        analysts.append(analyst)

    for analyst, space in zip(analysts, ids):
        _grant_training_consent(analyst, space)

    # Submit from separate tenant identities at the same barrier.
    submit_barrier = threading.Barrier(2)

    def submit(item):
        analyst, space = item
        submit_barrier.wait(timeout=10)
        return analyst.post(f"/api/spaces/{space}/train")

    with ThreadPoolExecutor(max_workers=2) as submitters:
        responses = list(submitters.map(submit, zip(analysts, ids)))
    assert [response.status_code for response in responses] == [202, 202], [r.text for r in responses]
    job_ids = [response.json()["id"] for response in responses]
    assert len(set(job_ids)) == 2
    assert all(queue.get(job_id)["state"] == "queued" for job_id in job_ids)

    active = 0
    peak = 0
    active_lock = threading.Lock()

    def execute(job):
        nonlocal active, peak
        with active_lock:
            active += 1
            peak = max(peak, active)
        try:
            return execute_training(job, queue.path)
        finally:
            with active_lock:
                active -= 1

    stop = threading.Event()
    dispatcher = Dispatcher(queue, execute, limit=2)
    failures = []

    def serve():
        try:
            dispatcher.serve(stop, poll_seconds=0.02)
        except BaseException as exc:  # preserve the dispatcher thread's failure for the test
            failures.append(exc)

    dispatcher_thread = threading.Thread(target=serve, name="acceptance-dispatcher", daemon=True)
    dispatcher_thread.start()
    process_peak = 0
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        with sqlite3.connect(queue.path) as db:
            running_processes = db.execute(
                "SELECT COUNT(DISTINCT worker_pid) FROM training_queue "
                "WHERE id IN (?, ?) AND state='running' AND worker_pid IS NOT NULL",
                job_ids,
            ).fetchone()[0]
        process_peak = max(process_peak, running_processes)
        states = [queue.get(job_id)["state"] for job_id in job_ids]
        if all(state in ("done", "failed", "cancelled", "interrupted") for state in states):
            break
        time.sleep(0.1)
    else:
        stop.set()
        raise AssertionError("Timed out waiting for two real training jobs")

    stop.set()
    dispatcher_thread.join(timeout=30)
    assert not dispatcher_thread.is_alive(), "dispatcher did not stop after jobs finished"
    assert not failures, failures
    assert peak == 2, f"two dispatcher executions did not overlap (observed peak={peak})"
    assert process_peak == 2, f"two worker PIDs did not overlap (observed peak={process_peak})"
    assert all(queue.get(job_id)["state"] == "done" for job_id in job_ids)

    from src.config import load_config
    from src.models.registry import get_run, load_json

    for index, (workspace, job_id) in enumerate(zip(workspaces, job_ids)):
        status = queue.latest(workspace.path)
        assert status["id"] == job_id and status["state"] == "done"
        assert status["run_id"]
        cfg = load_config(workspace.config_path)
        run_dir = get_run(cfg, status["run_id"])
        run = load_json(run_dir / "run.json")
        assert run["stage"] == "production" and run["test_evaluated"]
        assert (run_dir / "model_production.pkl").is_file()
        assert (cfg.reports_dir / run_dir.name / "metrics_test.json").is_file()
        assert "lightgbm" in run["candidates"]
        worker_status = jobs.job_status_by_id(workspace.config_path, job_id)
        assert worker_status["state"] == "done" and worker_status["run_id"] == status["run_id"]
        api_status = analysts[index].get(f"/api/spaces/{workspace.slug}/job")
        assert api_status.status_code == 200
        assert api_status.json()["state"] == "done"
        assert api_status.json()["run_id"] == status["run_id"]
        visible_spaces = analysts[index].get("/api/spaces")
        assert visible_spaces.status_code == 200
        assert {space["id"] for space in visible_spaces.json()} == {workspace.slug}
        other_workspace = workspaces[1 - index]
        cross_tenant_status = analysts[index].get(f"/api/spaces/{other_workspace.slug}/job")
        assert cross_tenant_status.status_code == 404

    # Reopening the same database retains the terminal results and their registry links.
    reopened = TrainingQueue(queue.path)
    assert all(reopened.get(job_id)["state"] == "done" for job_id in job_ids)
    assert workspaces_dir() == root
