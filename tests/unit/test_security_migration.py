import json
import os
import sqlite3
import stat
import sys

from src.security.migrate import _restore, _snapshot, main


def test_security_snapshot_preserves_database_and_restricts_permissions(tmp_path):
    source = tmp_path / "security.sqlite"
    snapshot = tmp_path / "backups" / "before-migration.sqlite"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE identities(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO identities VALUES('synthetic-user')")

    _snapshot(source, snapshot)
    with sqlite3.connect(snapshot) as db:
        assert db.execute("SELECT id FROM identities").fetchone() == ("synthetic-user",)
    if os.name != "nt":
        assert stat.S_IMODE(snapshot.stat().st_mode) == 0o600
        assert stat.S_IMODE(snapshot.parent.stat().st_mode) == 0o700

    restored = tmp_path / "restored.sqlite"
    with sqlite3.connect(restored) as db:
        db.execute("CREATE TABLE prior_state(value TEXT)")
        db.execute("INSERT INTO prior_state VALUES('replace-me')")
    _restore(snapshot, restored)
    with sqlite3.connect(restored) as db:
        assert db.execute("SELECT id FROM identities").fetchone() == ("synthetic-user",)


def test_legacy_mapping_is_dry_run_by_default_apply_is_idempotent_and_rollbackable(tmp_path, monkeypatch, capsys):
    from src.security import auth
    from src.workspace.store import create_workspace

    workspaces = tmp_path / "workspaces"
    database = workspaces / ".horizon-security.sqlite"
    monkeypatch.setenv("WORKSPACES_DIR", str(workspaces))
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(database))
    auth.initialize_database()
    admin_id = auth.create_initial_platform_admin(
        "migration-admin@example.invalid", "Synthetic Migration Admin", "test migration passphrase",
    )
    organization_id = auth.create_organization("Synthetic Migration Tenant")
    auth.add_membership(admin_id, organization_id, "org_admin")
    workspace = create_workspace("Synthetic Legacy Workspace")
    mapping = tmp_path / "assignments.json"
    mapping.write_text(json.dumps({workspace.slug: organization_id}), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["migrate", "--mapping-file", str(mapping)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["workspaces"][0]["status"] == "ready"
    with auth.connection() as db:
        assert db.execute(
            "SELECT 1 FROM workspace_bindings WHERE workspace_slug=?", (workspace.slug,),
        ).fetchone() is None

    monkeypatch.setattr(sys, "argv", [
        "migrate", "--mapping-file", str(mapping), "--apply", "--confirm", "ASSIGN WORKSPACES",
    ])
    assert main() == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["status"] == "applied"
    assert applied["applied"] == [workspace.slug]
    snapshot = tmp_path / applied["backup"]
    assert snapshot.is_file()

    monkeypatch.setattr(sys, "argv", ["migrate", "--mapping-file", str(mapping)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["workspaces"][0]["status"] == "already_assigned"

    monkeypatch.setattr(sys, "argv", [
        "migrate", "--rollback-from", str(snapshot), "--confirm-rollback", "RESTORE SECURITY DATABASE",
    ])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "restored"
    with auth.connection() as db:
        assert db.execute(
            "SELECT 1 FROM workspace_bindings WHERE workspace_slug=?", (workspace.slug,),
        ).fetchone() is None


def test_legacy_mapping_dry_run_blocks_unassigned_unknown_and_conflicts(tmp_path, monkeypatch, capsys):
    import secrets

    from src.security import auth
    from src.workspace.store import create_workspace

    workspaces = tmp_path / "workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(workspaces))
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(workspaces / ".horizon-security.sqlite"))
    auth.initialize_database()
    admin_id = auth.create_initial_platform_admin(
        "migration-matrix@example.invalid", "Synthetic Migration Admin", secrets.token_urlsafe(24),
    )
    organization_a = auth.create_organization("Synthetic Migration A")
    organization_b = auth.create_organization("Synthetic Migration B")
    auth.add_membership(admin_id, organization_a, "org_admin")

    ready = create_workspace("Synthetic Ready Workspace")
    unassigned = create_workspace("Synthetic Unassigned Workspace")
    conflict = create_workspace("Synthetic Conflict Workspace")
    invalid = create_workspace("Synthetic Invalid Organization Workspace")
    auth.assign_workspace(conflict.slug, organization_a, actor_id=admin_id)
    mapping = tmp_path / "ambiguous-assignments.json"
    mapping.write_text(json.dumps({
        ready.slug: organization_a,
        conflict.slug: organization_b,
        invalid.slug: "unknown-organization",
        "missing-legacy-workspace": organization_a,
    }), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["migrate", "--mapping-file", str(mapping)])
    assert main() == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "blocked"
    assert report["unknown_workspaces"] == ["missing-legacy-workspace"]
    assert report["unknown_organizations"] == ["unknown-organization"]
    statuses = {row["workspace"]: row["status"] for row in report["workspaces"]}
    assert statuses[ready.slug] == "ready"
    assert statuses[unassigned.slug] == "unassigned_blocked"
    assert statuses[conflict.slug] == "conflict_reassignment_requires_admin_api"
    assert statuses[invalid.slug] == "invalid_organization"
    with auth.connection() as db:
        bindings = {row["workspace_slug"]: row["organization_id"] for row in db.execute(
            "SELECT workspace_slug,organization_id FROM workspace_bindings"
        )}
    assert ready.slug not in bindings and unassigned.slug not in bindings and invalid.slug not in bindings
    assert bindings[conflict.slug] == organization_a
