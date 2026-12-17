from concurrent.futures import ThreadPoolExecutor
import json
import secrets
import sqlite3
import threading

import pytest

from src.security import auth


@pytest.fixture
def security_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(tmp_path / "security.sqlite"))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    monkeypatch.setenv("HORIZON_ENV", "test")
    monkeypatch.setenv("HORIZON_ENFORCE_TRAINING_CONTEXT", "1")
    auth.initialize_database()
    return auth


def _platform_admin(auth_module, password=None):
    password = password or secrets.token_urlsafe(24)   # synthetic, generated per run
    email = f"platform-{secrets.token_hex(6)}@example.invalid"
    user_id = auth_module.create_initial_platform_admin(email, "Platform Administrator", password)
    return auth_module.Principal(user_id, email, "Platform Administrator", True), password


def _invited_user(auth_module, platform_admin, organization_id, role):
    email = f"{role}-{secrets.token_hex(6)}@example.invalid"
    password = secrets.token_urlsafe(24)
    token, _ = auth_module.create_invitation(platform_admin, organization_id, email, role)
    accepted = auth_module.accept_invitation(token, f"{role.title()} User", password)
    assert accepted["organization_id"] == organization_id
    authenticated = auth_module.authenticate_credentials(email.upper(), password, "127.0.0.1")
    principal = auth_module.Principal(
        authenticated["id"], authenticated["email"], authenticated["display_name"],
        authenticated["is_platform_admin"],
    )
    return principal, password, token


def test_bootstrap_password_hashing_and_session_rotation(security_store):
    admin, password = _platform_admin(security_store)
    with security_store.connection() as db:
        stored_hash = db.execute("SELECT password_hash FROM users WHERE id=?", (admin.id,)).fetchone()[0]
    assert stored_hash != password
    assert security_store.verify_password(password, stored_hash)
    with pytest.raises(security_store.SecurityError):
        security_store.create_initial_platform_admin("second@example.invalid", "Second Admin", password)

    token, csrf = security_store.create_session(admin.id)
    session = security_store.authenticate_session(token)
    assert session and session.principal.id == admin.id
    assert security_store.csrf_token_valid(token, csrf)
    assert not security_store.csrf_token_valid(token, "wrong-token")

    rotated_token, rotated_csrf = security_store.change_password(
        admin.id, password, "replacement password with enough length",
    )
    assert security_store.authenticate_session(token) is None
    assert not security_store.csrf_token_valid(token, csrf)
    assert security_store.authenticate_session(rotated_token).principal.id == admin.id
    assert security_store.csrf_token_valid(rotated_token, rotated_csrf)
    security_store.revoke_session(rotated_token)
    assert security_store.authenticate_session(rotated_token) is None


def test_session_absolute_and_idle_expiration_use_controlled_clock(security_store, monkeypatch):
    admin, _ = _platform_admin(security_store)
    clock = [1_700_000_000.0]
    monkeypatch.setattr(security_store.time, "time", lambda: clock[0])

    absolute_token, _ = security_store.create_session(admin.id)
    clock[0] += security_store.SESSION_ABSOLUTE_SECONDS
    assert security_store.authenticate_session(absolute_token) is None

    idle_token, _ = security_store.create_session(admin.id)
    clock[0] += security_store.SESSION_IDLE_SECONDS
    assert security_store.authenticate_session(idle_token) is None


def test_session_ids_are_server_generated_and_not_stored_in_cleartext(security_store):
    admin, _ = _platform_admin(security_store)
    first, _ = security_store.create_session(admin.id)
    second, _ = security_store.create_session(admin.id)
    with security_store.connection() as db:
        stored = {row[0] for row in db.execute("SELECT session_hash FROM auth_sessions")}
    assert first != second
    assert first not in stored and second not in stored


def test_login_failures_are_generic_and_rate_limited(security_store, monkeypatch):
    admin, _ = _platform_admin(security_store)
    clock = [1_700_000_000.0]
    monkeypatch.setattr(security_store.time, "time", lambda: clock[0])
    for _ in range(security_store.AUTH_MAX_FAILURES):
        with pytest.raises(security_store.InvalidCredentials, match="Invalid email or password"):
            security_store.authenticate_credentials(admin.email, "wrong password", "198.51.100.25")
    with pytest.raises(security_store.RateLimitExceeded) as blocked:
        security_store.authenticate_credentials(admin.email, "wrong password", "198.51.100.25")
    assert blocked.value.retry_after == security_store.AUTH_WINDOW_SECONDS
    clock[0] += 40
    with pytest.raises(security_store.RateLimitExceeded) as still_blocked:
        security_store.authenticate_credentials(admin.email, "wrong password", "198.51.100.25")
    assert still_blocked.value.retry_after == security_store.AUTH_WINDOW_SECONDS - 40

    organization_id = security_store.create_organization("Authentication Test Tenant")
    other_user, other_password, _ = _invited_user(security_store, admin, organization_id, "analyst")
    authenticated = security_store.authenticate_credentials(
        other_user.email, other_password, "198.51.100.25",
    )
    assert authenticated["id"] == other_user.id
    peer_bucket = security_store._digest("peer:198.51.100.25")
    with security_store.connection() as db:
        remaining_peer_failures = db.execute(
            "SELECT COUNT(*) FROM auth_attempts WHERE bucket_hash=?", (peer_bucket,),
        ).fetchone()[0]
    assert remaining_peer_failures == security_store.AUTH_MAX_FAILURES

    monkeypatch.setattr(security_store, "AUTH_IP_MAX_FAILURES", security_store.AUTH_MAX_FAILURES)
    with pytest.raises(security_store.RateLimitExceeded):
        security_store.authenticate_credentials(other_user.email, other_password, "198.51.100.25")

    with pytest.raises(security_store.InvalidCredentials) as unknown:
        security_store.authenticate_credentials("absent@example.invalid", "wrong password", "203.0.113.4")
    with pytest.raises(security_store.InvalidCredentials) as incorrect:
        security_store.authenticate_credentials(other_user.email, other_password + "x", "203.0.113.5")
    assert str(unknown.value) == str(incorrect.value)


def test_concurrent_login_attempts_reserve_rate_limit_slots(security_store, monkeypatch):
    admin, _ = _platform_admin(security_store)
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(security_store, "AUTH_MAX_FAILURES", 1)

    def delayed_verification(_password, _encoded):
        started.set()
        assert release.wait(timeout=5)
        return False

    monkeypatch.setattr(security_store, "verify_password", delayed_verification)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            security_store.authenticate_credentials, admin.email, "wrong", "198.51.100.29",
        )
        assert started.wait(timeout=5)
        with pytest.raises(security_store.RateLimitExceeded):
            security_store.authenticate_credentials(admin.email, "wrong", "198.51.100.29")
        release.set()
        with pytest.raises(security_store.InvalidCredentials):
            pending.result(timeout=5)


def test_tenant_rbac_invitation_and_training_revocation(security_store):
    platform_admin, _ = _platform_admin(security_store)
    org_a = security_store.create_organization("Tenant Alpha")
    org_b = security_store.create_organization("Tenant Beta")
    viewer_a, _, invite_token = _invited_user(security_store, platform_admin, org_a, "viewer")
    analyst_a, _, _ = _invited_user(security_store, platform_admin, org_a, "analyst")
    analyst_b, _, _ = _invited_user(security_store, platform_admin, org_b, "analyst")

    with pytest.raises(security_store.InvalidInvitation):
        security_store.accept_invitation(invite_token, "Repeated Acceptance", secrets.token_urlsafe(24))

    from src.workspace.store import create_workspace

    workspace_a = create_workspace("Alpha Workspace")
    workspace_b = create_workspace("Beta Workspace")
    security_store.create_workspace_binding(workspace_a.slug, org_a, platform_admin.id)
    security_store.create_workspace_binding(workspace_b.slug, org_b, platform_admin.id)

    assert security_store.authorize_workspace(viewer_a, workspace_a.slug, "read")["organization_id"] == org_a
    with pytest.raises(security_store.PermissionDenied):
        security_store.authorize_workspace(viewer_a, workspace_a.slug, "train")
    assert security_store.authorize_workspace(analyst_a, workspace_a.slug, "train")["organization_id"] == org_a
    with pytest.raises(security_store.WorkspaceNotVisible):
        security_store.authorize_workspace(analyst_a, workspace_b.slug, "read")
    with pytest.raises(security_store.WorkspaceNotVisible):
        security_store.authorize_workspace(analyst_b, workspace_a.slug, "read")
    with pytest.raises(security_store.WorkspaceNotVisible):
        security_store.authorize_workspace(platform_admin, workspace_a.slug, "read")
    assert {space["id"] for space in security_store.accessible_spaces(viewer_a)} == {workspace_a.slug}

    job_id = secrets.token_hex(16)
    security_store.register_training_context(job_id, analyst_a, org_a, workspace_a.slug)
    security_store.assert_training_authorized(job_id, workspace_a.config_path)
    session_token, _csrf = security_store.create_session(analyst_a.id)
    security_store.change_membership(platform_admin, org_a, analyst_a.id, "viewer")
    assert security_store.authenticate_session(session_token) is None
    with pytest.raises(security_store.TrainingAuthorizationRevoked):
        security_store.assert_training_authorized(job_id, workspace_a.config_path)

    security_store.change_membership(platform_admin, org_a, viewer_a.id, remove=True)
    with pytest.raises(security_store.WorkspaceNotVisible):
        security_store.authorize_workspace(viewer_a, workspace_a.slug, "read")


def test_publication_lease_serializes_concurrent_membership_revocation(security_store, monkeypatch):
    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Publication Lease Tenant")
    analyst, _, _ = _invited_user(security_store, platform_admin, organization_id, "analyst")

    from src.workspace.store import create_workspace

    workspace = create_workspace("Publication Lease Workspace")
    security_store.create_workspace_binding(workspace.slug, organization_id, platform_admin.id)
    job_id = secrets.token_hex(16)
    security_store.register_training_context(job_id, analyst, organization_id, workspace.slug)
    original_open = security_store._open

    def no_wait_open(path):
        connection = original_open(path)
        connection.execute("PRAGMA busy_timeout=0")
        return connection

    monkeypatch.setattr(security_store, "_open", no_wait_open)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with security_store.training_publication_lease(job_id, workspace.config_path):
            security_store.assert_training_authorized(job_id, workspace.config_path)
            revoke = pool.submit(
                security_store.change_membership,
                platform_admin, organization_id, analyst.id, "viewer",
            )
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                revoke.result(timeout=5)
            security_store.assert_training_authorized(job_id, workspace.config_path)

    security_store.change_membership(platform_admin, organization_id, analyst.id, "viewer")
    with pytest.raises(security_store.TrainingAuthorizationRevoked):
        security_store.assert_training_authorized(job_id, workspace.config_path)


def test_running_training_cannot_publish_after_membership_revocation(security_store, monkeypatch):
    import yaml

    from src import pipeline
    from src.workspace import jobs
    from src.workspace.queue import PUBLICATION_STEP
    from src.workspace.store import create_workspace

    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Active Training Revocation Tenant")
    analyst, _, _ = _invited_user(security_store, platform_admin, organization_id, "analyst")
    workspace = create_workspace("Active Training Revocation Workspace")
    security_store.create_workspace_binding(workspace.slug, organization_id, platform_admin.id)
    job_id = secrets.token_hex(16)
    security_store.register_training_context(job_id, analyst, organization_id, workspace.slug)
    workspace.config_path.write_text(yaml.safe_dump({
        "seed": 42,
        "data": {
            "original_dir": str(workspace.path / "data" / "original"),
            "sources_dir": str(workspace.path / "data" / "sources"),
            "files": {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"},
            "date_col": "date", "series_cols": ["store_id"], "target": "quantity", "known_future": [],
        },
        "quality": {}, "forecast": {"horizon": 1}, "features": {"lags": [1], "windows": [1]},
        "validation": {"step_days": 1, "inner_holdout_days": 1},
        "selection": {"metric": "WAPE", "tolerance": 0.0, "complexity_order": ["naive"]},
        "models": {"naive": {}},
        "paths": {"runs_dir": str(workspace.path / "runs"), "reports_dir": str(workspace.path / "reports")},
    }, allow_unicode=True), encoding="utf-8")
    status_path = jobs.jobs_dir(workspace.config_path) / f"{job_id}.json"
    status_path.write_text(json.dumps({
        "id": job_id, "state": "queued", "step": "démarrage", "heartbeat": jobs._now(),
    }), encoding="utf-8")
    publication_reached = []

    def revoke_during_pipeline(_config, progress, resume=None, _managed=False):
        progress("validation")
        security_store.change_membership(platform_admin, organization_id, analyst.id, "viewer")
        progress(PUBLICATION_STEP)
        publication_reached.append(True)
        return "must-not-publish"

    monkeypatch.setattr(pipeline, "run_pipeline", revoke_during_pipeline)
    monkeypatch.setenv("HORIZON_SECURITY_JOB_ID", job_id)
    monkeypatch.delenv("HORIZON_QUEUE_DB", raising=False)
    monkeypatch.delenv("HORIZON_QUEUE_TOKEN", raising=False)
    monkeypatch.delenv("HORIZON_PERSISTENT_QUEUE", raising=False)
    with pytest.raises(security_store.TrainingAuthorizationRevoked):
        jobs.run_job(workspace.config_path, job_id)

    assert publication_reached == []
    assert jobs.job_status_by_id(workspace.config_path, job_id)["state"] == "failed"
    assert not (workspace.path / "models" / "model_production.pkl").exists()
    with jobs._worker_slot(blocking=False):
        pass


def test_multi_organization_membership_and_disabled_organization(security_store):
    platform_admin, _ = _platform_admin(security_store)
    org_a = security_store.create_organization("Membership Tenant A")
    org_b = security_store.create_organization("Membership Tenant B")
    user, _, _ = _invited_user(security_store, platform_admin, org_a, "analyst")
    security_store.add_membership(user.id, org_b, "viewer")

    from src.workspace.store import create_workspace

    workspace_a = create_workspace("Membership Workspace A")
    workspace_b = create_workspace("Membership Workspace B")
    security_store.create_workspace_binding(workspace_a.slug, org_a, platform_admin.id)
    security_store.create_workspace_binding(workspace_b.slug, org_b, platform_admin.id)
    assert security_store.authorize_workspace(user, workspace_a.slug, "train")["organization_id"] == org_a
    assert security_store.authorize_workspace(user, workspace_b.slug, "read")["organization_id"] == org_b
    with pytest.raises(security_store.PermissionDenied):
        security_store.authorize_workspace(user, workspace_b.slug, "train")

    security_store.change_membership(platform_admin, org_b, user.id, remove=True)
    with pytest.raises(security_store.WorkspaceNotVisible):
        security_store.authorize_workspace(user, workspace_b.slug, "read")
    job_id = secrets.token_hex(16)
    security_store.register_training_context(job_id, user, org_a, workspace_a.slug)
    with security_store.connection(write=True) as db:
        db.execute("UPDATE organizations SET status='disabled' WHERE id=?", (org_a,))
    with pytest.raises(security_store.WorkspaceNotVisible):
        security_store.authorize_workspace(user, workspace_a.slug, "read")
    with pytest.raises(security_store.TrainingAuthorizationRevoked):
        security_store.assert_training_authorized(job_id, workspace_a.config_path)


def test_action_matrix_isolation_for_every_role_and_action(security_store):
    platform_admin, _ = _platform_admin(security_store)
    org_a = security_store.create_organization("Action Matrix Tenant A")
    org_b = security_store.create_organization("Action Matrix Tenant B")
    admin_a, _, _ = _invited_user(security_store, platform_admin, org_a, "org_admin")
    analyst_a, _, _ = _invited_user(security_store, platform_admin, org_a, "analyst")
    viewer_a, _, _ = _invited_user(security_store, platform_admin, org_a, "viewer")

    from src.workspace.store import create_workspace

    workspace_b = create_workspace("Action Matrix Private Workspace")
    security_store.create_workspace_binding(workspace_b.slug, org_b, platform_admin.id)
    actions = ("read", "write", "simulate", "export", "train", "delete")
    for principal in (platform_admin, admin_a, analyst_a, viewer_a):
        for action in actions:
            with pytest.raises(security_store.WorkspaceNotVisible):
                security_store.authorize_workspace(principal, workspace_b.slug, action)


def test_same_tenant_permission_matrix_is_least_privilege(security_store):
    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Role Matrix Tenant")
    org_admin, _, _ = _invited_user(security_store, platform_admin, organization_id, "org_admin")
    analyst, _, _ = _invited_user(security_store, platform_admin, organization_id, "analyst")
    viewer, _, _ = _invited_user(security_store, platform_admin, organization_id, "viewer")

    from src.workspace.store import create_workspace

    workspace = create_workspace("Role Matrix Workspace")
    security_store.create_workspace_binding(workspace.slug, organization_id, platform_admin.id)
    allowed = {
        "org_admin": {"read", "write", "simulate", "export", "train", "delete"},
        "analyst": {"read", "write", "simulate", "export", "train"},
        "viewer": {"read"},
    }
    for principal, role in ((org_admin, "org_admin"), (analyst, "analyst"), (viewer, "viewer")):
        for action in ("read", "write", "simulate", "export", "train", "delete"):
            if action in allowed[role]:
                assert security_store.authorize_workspace(principal, workspace.slug, action)
            else:
                with pytest.raises(security_store.PermissionDenied):
                    security_store.authorize_workspace(principal, workspace.slug, action)


def test_platform_admin_role_cannot_be_granted_through_membership(security_store):
    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Role Escalation Tenant")
    target, _, _ = _invited_user(security_store, platform_admin, organization_id, "viewer")
    with pytest.raises(ValueError, match="Unknown organization role"):
        security_store.change_membership(platform_admin, organization_id, target.id, "platform_admin")


def test_expired_invitation_and_disabled_account_are_rejected(security_store, monkeypatch):
    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Expiration Test Tenant")
    clock = [1_700_000_000.0]
    monkeypatch.setattr(security_store.time, "time", lambda: clock[0])
    token, expires_at = security_store.create_invitation(
        platform_admin, organization_id, "expires@example.invalid", "analyst",
    )
    assert expires_at == clock[0] + security_store.INVITATION_TTL_SECONDS
    clock[0] = expires_at
    with pytest.raises(security_store.InvalidInvitation):
        security_store.accept_invitation(token, "Expired User", secrets.token_urlsafe(24))

    user, password, _ = _invited_user(security_store, platform_admin, organization_id, "viewer")
    session, _ = security_store.create_session(user.id)
    security_store.disable_user(user.id)
    assert security_store.authenticate_session(session) is None
    with pytest.raises(security_store.InvalidCredentials):
        security_store.authenticate_credentials(user.email, password, "203.0.113.9")


def test_existing_user_resumes_only_their_invitation(security_store):
    platform_admin, _ = _platform_admin(security_store)
    invited_org = security_store.create_organization("Existing Invite Tenant")
    other_org = security_store.create_organization("Existing User Tenant")
    invited_user, _password, _ = _invited_user(security_store, platform_admin, other_org, "analyst")
    other_user, _other_password, _ = _invited_user(security_store, platform_admin, other_org, "viewer")
    token, _expires_at = security_store.create_invitation(
        platform_admin, invited_org, invited_user.email, "viewer",
    )

    with pytest.raises(security_store.InvitationRequiresSignIn):
        security_store.accept_invitation(token, "Other Account", None, principal=other_user)
    with security_store.connection() as db:
        invitation = db.execute(
            "SELECT accepted_at FROM invitations WHERE token_hash=?",
            (security_store._digest(token),),
        ).fetchone()
    assert invitation["accepted_at"] is None

    accepted = security_store.accept_invitation(
        token, "Existing Display Name", None, principal=invited_user,
    )
    assert accepted["user"]["id"] == invited_user.id
    assert accepted["organization_id"] == invited_org
    with security_store.connection() as db:
        role = db.execute(
            "SELECT role FROM memberships WHERE user_id=? AND organization_id=?",
            (invited_user.id, invited_org),
        ).fetchone()["role"]
    assert role == "viewer"


def test_last_active_organization_admin_cannot_be_removed(security_store):
    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Protected Tenant")
    only_admin, _, _ = _invited_user(security_store, platform_admin, organization_id, "org_admin")
    with pytest.raises(security_store.SecurityError, match="at least one active administrator"):
        security_store.change_membership(platform_admin, organization_id, only_admin.id, remove=True)


def test_audit_details_allowlist_and_request_scope(security_store):
    platform_admin, _ = _platform_admin(security_store)
    organization_id = security_store.create_organization("Audited Tenant")
    security_store.audit_event(
        actor_id=platform_admin.id,
        action="membership.role_change",
        result="success",
        organization_id=organization_id,
        details={"role": "analyst", "email": "private@example.invalid", "token": "secret-value"},
    )
    events = security_store.audit_events(platform_admin, organization_id)
    assert events[0]["details"] == {"role": "analyst"}
    assert "private@example.invalid" not in str(events)
    assert "secret-value" not in str(events)
