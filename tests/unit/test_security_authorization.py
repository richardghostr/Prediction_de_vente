import secrets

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


def _platform_admin(auth_module, password="correct horse battery staple"):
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
    assert security_store.authenticate_session(rotated_token).principal.id == admin.id
    assert security_store.csrf_token_valid(rotated_token, rotated_csrf)
    security_store.revoke_session(rotated_token)
    assert security_store.authenticate_session(rotated_token) is None


def test_login_failures_are_generic_and_rate_limited(security_store):
    admin, _ = _platform_admin(security_store)
    for _ in range(security_store.AUTH_MAX_FAILURES):
        with pytest.raises(security_store.InvalidCredentials, match="Invalid email or password"):
            security_store.authenticate_credentials(admin.email, "wrong password", "198.51.100.25")
    with pytest.raises(security_store.RateLimitExceeded):
        security_store.authenticate_credentials(admin.email, "wrong password", "198.51.100.25")
    with pytest.raises(security_store.InvalidCredentials) as unknown:
        security_store.authenticate_credentials("absent@example.invalid", "wrong password", "203.0.113.4")
    organization_id = security_store.create_organization("Authentication Test Tenant")
    known_user, known_password, _ = _invited_user(
        security_store, admin, organization_id, "analyst",
    )
    with pytest.raises(security_store.InvalidCredentials) as incorrect:
        security_store.authenticate_credentials(known_user.email, known_password + "x", "203.0.113.5")
    assert str(unknown.value) == str(incorrect.value)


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
