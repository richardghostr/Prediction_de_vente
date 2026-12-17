import json
import pickle
import shutil

from src.security import auth
from src.workspace.queue import TrainingQueue
from src.workspace.store import create_workspace, get_workspace


def test_cold_backup_restore_keeps_synthetic_horizon_state_portable(tmp_path, monkeypatch):
    live = tmp_path / "live"
    workspaces = live / "workspaces"
    models = live / "models"
    reports = live / "reports"
    for directory in (workspaces, models, reports):
        directory.mkdir(parents=True)

    identity_db = workspaces / ".horizon-security.sqlite"
    queue_db = workspaces / ".training-queue.sqlite"
    monkeypatch.setenv("WORKSPACES_DIR", str(workspaces))
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(identity_db))
    monkeypatch.setenv("HORIZON_ENFORCE_TRAINING_CONTEXT", "1")
    auth.initialize_database()

    admin_id = auth.create_initial_platform_admin(
        "restore-admin@example.invalid", "Synthetic Restore Admin", "restore test passphrase",
    )
    admin = auth.Principal(admin_id, "restore-admin@example.invalid", "Synthetic Restore Admin", True)
    organization_id = auth.create_organization("Synthetic Restore Tenant")
    auth.add_membership(admin_id, organization_id, "org_admin")
    workspace = create_workspace("Synthetic Restore Workspace")
    auth.create_workspace_binding(workspace.slug, organization_id, admin_id)

    source = workspace.path / "data" / "sources" / "synthetic.csv"
    source.write_text("date,product,quantity\n2024-01-01,A,3\n", encoding="utf-8")
    run_dir = workspace.path / "runs" / "synthetic-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({"run_id": "synthetic-run"}), encoding="utf-8")
    model_path = models / "model_production.pkl"
    model_path.write_bytes(pickle.dumps({"marker": "synthetic-model"}))
    (models / "registry.json").write_text(json.dumps({"current": "synthetic-run"}), encoding="utf-8")
    (reports / "quality.json").write_text(json.dumps({"marker": "synthetic-report"}), encoding="utf-8")

    queue = TrainingQueue(queue_db)
    job_id = queue.enqueue(workspace.path, workspace.config_path)
    auth.register_training_context(job_id, admin, organization_id, workspace.slug)
    auth.audit_event(
        actor_id=admin_id, action="restore.synthetic_checkpoint", result="success",
        organization_id=organization_id, resource_type="workspace", resource_id=workspace.slug,
        details={"marker": "synthetic-audit"},
    )

    invite, _expires_at = auth.create_invitation(
        admin, organization_id, "revoked-viewer@example.invalid", "viewer",
    )
    accepted = auth.accept_invitation(invite, "Revoked Viewer", "restore viewer passphrase")
    viewer_id = accepted["user"]["id"]
    viewer_token, _csrf = auth.create_session(viewer_id)
    auth.change_membership(admin, organization_id, viewer_id, remove=True)
    assert auth.authenticate_session(viewer_token) is None

    backup = tmp_path / "cold-backup"
    shutil.copytree(live, backup)
    restored = tmp_path / "restored"
    shutil.copytree(backup, restored)
    restored_workspaces = restored / "workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(restored_workspaces))
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(restored_workspaces / ".horizon-security.sqlite"))
    auth.initialize_database()

    restored_workspace = get_workspace(workspace.slug)
    assert auth.authorize_workspace(admin, restored_workspace.slug, "read")["organization_id"] == organization_id
    with auth.connection() as db:
        assert db.execute(
            "SELECT 1 FROM workspace_bindings WHERE workspace_slug=? AND organization_id=?",
            (workspace.slug, organization_id),
        ).fetchone()
        assert db.execute(
            "SELECT 1 FROM memberships WHERE user_id=? AND organization_id=?",
            (viewer_id, organization_id),
        ).fetchone() is None
    assert auth.authenticate_session(viewer_token) is None
    auth.assert_training_authorized(job_id, restored_workspace.config_path)
    events = auth.audit_events(admin, organization_id)
    assert any(event["action"] == "restore.synthetic_checkpoint" for event in events)

    restored_queue = TrainingQueue(restored_workspaces / ".training-queue.sqlite")
    assert restored_queue.get(job_id)["id"] == job_id
    assert restored_queue.latest(restored_workspace.path)["id"] == job_id
    assert (restored_workspace.path / "data" / "sources" / "synthetic.csv").read_text(
        encoding="utf-8",
    ).endswith("2024-01-01,A,3\n")
    assert pickle.loads((restored / "models" / "model_production.pkl").read_bytes()) == {
        "marker": "synthetic-model",
    }
    assert json.loads((restored / "models" / "registry.json").read_text(encoding="utf-8"))["current"] == "synthetic-run"
    assert json.loads((restored / "reports" / "quality.json").read_text(encoding="utf-8"))["marker"] == "synthetic-report"
    assert json.loads((restored_workspace.path / "runs" / "synthetic-run" / "run.json").read_text(
        encoding="utf-8",
    ))["run_id"] == "synthetic-run"
