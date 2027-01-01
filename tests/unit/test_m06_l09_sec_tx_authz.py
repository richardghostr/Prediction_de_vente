"""M06-L09-SEC finalisation — SEC-L09-D (droits revérifiés à l'écriture) et SEC-L09-E (audit transactionnel).

SEC-L09-D : `change_membership` et `create_invitation` contrôlaient le rôle de l'auteur AVANT leur transaction
d'écriture. Les tests ci-dessous retirent le droit « pendant » l'action (entre le contrôle initial et l'écriture) de
façon déterministe : le contrôle initial réussit, puis l'état change, puis l'écriture doit être refusée sans aucune
modification partielle.

SEC-L09-E : chaque écriture administrative M02 écrit son événement d'audit dans la même transaction que la donnée ;
si l'événement ne peut pas être écrit, rien n'est appliqué (`AuditUnavailable`, 503 par HTTP).

Comptes, organisations et mots de passe synthétiques générés à l'exécution."""
import json
import secrets
import sqlite3
import threading

import pytest


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.security import auth
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(tmp_path / "sec.sqlite"))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "ws"))
    auth.initialize_database()
    pw = secrets.token_urlsafe(20)
    uid = auth.create_initial_platform_admin("plat@example.invalid", "Plateforme", pw)
    root = auth.Principal(uid, "plat@example.invalid", "Plateforme", True)
    return auth, root, pw


def _member(auth, root, org, role, pw):
    email = f"m-{role}-{secrets.token_hex(4)}@example.invalid"
    tok, _ = auth.create_invitation(root, org, email, role)
    user = auth.accept_invitation(tok, f"Membre {role}", pw)["user"]
    return auth.Principal(user["id"], email, f"Membre {role}", False)


def _role(auth, org, user_id):
    with auth.connection() as db:
        row = db.execute("SELECT role FROM memberships WHERE organization_id=? AND user_id=?",
                         (org, user_id)).fetchone()
    return row["role"] if row else None


def _count(auth, sql, *args):
    with auth.connection() as db:
        return db.execute(sql, args).fetchone()[0]


def _events(auth, action, org=None):
    with auth.connection() as db:
        if org:
            rows = db.execute("SELECT * FROM audit_events WHERE action=? AND organization_id=? ORDER BY rowid",
                              (action, org)).fetchall()
        else:
            rows = db.execute("SELECT * FROM audit_events WHERE action=? ORDER BY rowid", (action,)).fetchall()
    return [dict(r) for r in rows]


@pytest.fixture
def patch():
    """Patcheur distinct de celui de `env` : `patch.undo()` ne doit pas annuler `HORIZON_SECURITY_DB`."""
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


# Changements d'état appliqués « pendant » l'action, entre le contrôle initial et l'écriture.
def _demote(auth, actor, org):
    with auth.connection(write=True) as db:
        db.execute("UPDATE memberships SET role='viewer' WHERE user_id=? AND organization_id=?", (actor.id, org))


def _remove(auth, actor, org):
    with auth.connection(write=True) as db:
        db.execute("DELETE FROM memberships WHERE user_id=? AND organization_id=?", (actor.id, org))


def _disable(auth, actor, org):
    with auth.connection(write=True) as db:
        db.execute("UPDATE users SET status='disabled' WHERE id=?", (actor.id,))


def _disable_org(auth, actor, org):
    with auth.connection(write=True) as db:
        db.execute("UPDATE organizations SET status='disabled' WHERE id=?", (org,))


CHANGES = {"demoted": _demote, "removed": _remove, "account_disabled": _disable, "organization_disabled": _disable_org}


def _during(monkeypatch, auth, change, actor, org):
    real = auth.require_organization_admin

    def passes_then_changes(principal, organization_id):
        role = real(principal, organization_id)
        change(auth, actor, org)
        return role
    monkeypatch.setattr(auth, "require_organization_admin", passes_then_changes)


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_change_membership_refused_when_right_lost_during_action(env, patch, change):
    auth, root, pw = env
    org = auth.create_organization("D membres")
    actor = _member(auth, root, org, "org_admin", pw)
    _member(auth, root, org, "org_admin", pw)                      # un autre administrateur reste toujours
    target = _member(auth, root, org, "viewer", pw)
    _during(patch, auth, CHANGES[change], actor, org)
    with pytest.raises((auth.PermissionDenied, auth.WorkspaceNotVisible)):
        auth.change_membership(actor, org, target.id, "analyst")
    with pytest.raises((auth.PermissionDenied, auth.WorkspaceNotVisible)):
        auth.change_membership(actor, org, target.id, remove=True)
    patch.undo()
    assert _role(auth, org, target.id) == "viewer"                  # aucune modification partielle
    assert _events(auth, "membership.role_change", org) == []
    assert _events(auth, "membership.revoke", org) == []


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_create_invitation_refused_when_right_lost_during_action(env, patch, change):
    auth, root, pw = env
    org = auth.create_organization("D invitations")
    actor = _member(auth, root, org, "org_admin", pw)
    _member(auth, root, org, "org_admin", pw)
    before = _count(auth, "SELECT COUNT(*) FROM invitations WHERE organization_id=?", org)
    audited = len(_events(auth, "membership.invitation_create", org))
    _during(patch, auth, CHANGES[change], actor, org)
    with pytest.raises((auth.PermissionDenied, auth.WorkspaceNotVisible)):
        auth.create_invitation(actor, org, f"n-{secrets.token_hex(3)}@example.invalid", "viewer")
    patch.undo()
    assert _count(auth, "SELECT COUNT(*) FROM invitations WHERE organization_id=?", org) == before
    assert len(_events(auth, "membership.invitation_create", org)) == audited


def test_platform_admin_losing_platform_role_during_action_is_refused(env, patch):
    auth, root, pw = env
    org = auth.create_organization("D plateforme")
    _member(auth, root, org, "org_admin", pw)
    target = _member(auth, root, org, "viewer", pw)
    real = auth.require_organization_admin

    def passes_then_loses(principal, organization_id):
        role = real(principal, organization_id)
        with auth.connection(write=True) as db:
            db.execute("DELETE FROM platform_admins WHERE user_id=?", (root.id,))
        return role
    patch.setattr(auth, "require_organization_admin", passes_then_loses)
    with pytest.raises((auth.PermissionDenied, auth.WorkspaceNotVisible)):
        auth.change_membership(root, org, target.id, "analyst")
    with pytest.raises((auth.PermissionDenied, auth.WorkspaceNotVisible)):
        auth.create_invitation(root, org, "p@example.invalid", "viewer")
    patch.undo()
    assert _role(auth, org, target.id) == "viewer"


def test_other_organization_is_never_reached(env):
    auth, root, pw = env
    org_a = auth.create_organization("D A")
    org_b = auth.create_organization("D B")
    admin_a = _member(auth, root, org_a, "org_admin", pw)
    victim = _member(auth, root, org_b, "viewer", pw)
    _member(auth, root, org_b, "org_admin", pw)
    with pytest.raises(auth.WorkspaceNotVisible):
        auth.change_membership(admin_a, org_b, victim.id, "analyst")
    with pytest.raises(auth.WorkspaceNotVisible):
        auth.create_invitation(admin_a, org_b, "x@example.invalid", "viewer")
    with pytest.raises(auth.WorkspaceNotVisible):                   # membre de B visé depuis A : inconnu dans A
        auth.change_membership(admin_a, org_a, victim.id, "analyst")
    assert _role(auth, org_b, victim.id) == "viewer"
    assert _count(auth, "SELECT COUNT(*) FROM audit_events WHERE organization_id=? AND actor_id=?",
                  org_b, admin_a.id) == 0


@pytest.mark.parametrize("round_", range(4))
def test_concurrent_demotion_and_invitation_are_serialized(env, round_):
    """A rétrograde B pendant que B invite : si l'invitation existe, elle a été validée AVANT la rétrogradation."""
    auth, root, pw = env
    org = auth.create_organization(f"D concurrence {round_}")
    a = _member(auth, root, org, "org_admin", pw)
    b = _member(auth, root, org, "org_admin", pw)
    barrier = threading.Barrier(2)
    out = {}

    def demote():
        barrier.wait()
        auth.change_membership(a, org, b.id, "viewer")
        out["demote"] = "ok"

    def invite():
        barrier.wait()
        try:
            auth.create_invitation(b, org, f"c-{secrets.token_hex(3)}@example.invalid", "viewer")
            out["invite"] = "ok"
        except auth.SecurityError as exc:
            out["invite"] = type(exc).__name__
    ts = [threading.Thread(target=demote), threading.Thread(target=invite)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out["demote"] == "ok"
    created = [e for e in _events(auth, "membership.invitation_create", org) if e["actor_id"] == b.id]
    changed = _events(auth, "membership.role_change", org)
    assert len(changed) == 1
    if out["invite"] == "ok":
        assert len(created) == 1 and created[0]["occurred_at"] <= changed[0]["occurred_at"]
        with auth.connection() as db:                                # ordre de validation = ordre d'insertion
            order = [r["action"] for r in db.execute(
                "SELECT action FROM audit_events WHERE organization_id=? AND actor_id IN (?,?) AND action IN (?,?) "
                "ORDER BY rowid", (org, a.id, b.id, "membership.invitation_create", "membership.role_change"))]
        assert order == ["membership.invitation_create", "membership.role_change"]
    else:
        assert created == [] and out["invite"] == "PermissionDenied"


# ---------------------------------------------------------------- SEC-L09-E : audit dans la même transaction
def _broken_audit(patch, auth):
    def broken(*_a, **_k):
        raise sqlite3.OperationalError("simulated audit failure")
    patch.setattr(auth, "_insert_audit", broken)


def test_role_change_and_removal_audited_atomically(env, patch):
    auth, root, pw = env
    org = auth.create_organization("E membres")
    admin = _member(auth, root, org, "org_admin", pw)
    target = _member(auth, root, org, "viewer", pw)
    auth.change_membership(admin, org, target.id, "analyst", request_id="req-role")
    ev = _events(auth, "membership.role_change", org)
    assert len(ev) == 1 and ev[0]["request_id"] == "req-role" and ev[0]["resource_id"] == target.id
    assert json.loads(ev[0]["details_json"]) == {"role": "analyst"}
    _broken_audit(patch, auth)
    with pytest.raises(auth.AuditUnavailable):
        auth.change_membership(admin, org, target.id, "viewer")
    with pytest.raises(auth.AuditUnavailable):
        auth.change_membership(admin, org, target.id, remove=True)
    patch.undo()
    assert _role(auth, org, target.id) == "analyst"
    auth.change_membership(admin, org, target.id, remove=True)
    assert _role(auth, org, target.id) is None
    assert len(_events(auth, "membership.revoke", org)) == 1


def test_invitation_creation_audited_atomically_without_token(env, patch):
    auth, root, pw = env
    org = auth.create_organization("E invitations")
    admin = _member(auth, root, org, "org_admin", pw)
    token, _ = auth.create_invitation(admin, org, "e1@example.invalid", "analyst", request_id="req-inv")
    ev = [e for e in _events(auth, "membership.invitation_create", org) if e["actor_id"] == admin.id]
    assert len(ev) == 1 and ev[0]["request_id"] == "req-inv"
    with auth.connection() as db:
        dump = "\n".join(str(tuple(r)) for r in db.execute("SELECT * FROM audit_events"))
        digest = db.execute("SELECT token_hash FROM invitations WHERE email=?", ("e1@example.invalid",)).fetchone()[0]
    assert token not in dump and digest not in dump
    assert ev[0]["resource_id"] == auth.invitation_public_id(digest)
    _broken_audit(patch, auth)
    with pytest.raises(auth.AuditUnavailable):
        auth.create_invitation(admin, org, "e2@example.invalid", "viewer")
    patch.undo()
    assert _count(auth, "SELECT COUNT(*) FROM invitations WHERE email=?", "e2@example.invalid") == 0


def test_invitation_acceptance_audited_atomically(env, patch):
    auth, root, pw = env
    org = auth.create_organization("E acceptation")
    token, _ = auth.create_invitation(root, org, "acc@example.invalid", "viewer")
    _broken_audit(patch, auth)
    with pytest.raises(auth.AuditUnavailable):
        auth.accept_invitation(token, "Acc", pw)
    patch.undo()
    assert _count(auth, "SELECT COUNT(*) FROM users WHERE email=?", "acc@example.invalid") == 0
    assert _count(auth, "SELECT COUNT(*) FROM invitations WHERE accepted_at IS NOT NULL") == 0
    user = auth.accept_invitation(token, "Acc", pw, request_id="req-acc")["user"]   # invitation toujours utilisable
    ev = _events(auth, "auth.invitation_accept", org)
    assert len(ev) == 1 and ev[0]["actor_id"] == user["id"] and ev[0]["request_id"] == "req-acc"


def test_organization_creation_and_user_disable_audited_atomically(env, patch):
    auth, root, pw = env
    _broken_audit(patch, auth)
    before = _count(auth, "SELECT COUNT(*) FROM organizations")
    with pytest.raises(auth.AuditUnavailable):
        auth.create_organization("E org", actor_id=root.id)
    assert _count(auth, "SELECT COUNT(*) FROM organizations") == before
    patch.undo()
    org = auth.create_organization("E org", actor_id=root.id, request_id="req-org")
    assert len(_events(auth, "organization.create", org)) == 1
    user = _member(auth, root, org, "viewer", pw)
    _broken_audit(patch, auth)
    with pytest.raises(auth.AuditUnavailable):
        auth.disable_user(user.id, actor_id=root.id)
    patch.undo()
    assert _count(auth, "SELECT COUNT(*) FROM users WHERE id=? AND status='active'", user.id) == 1
    auth.disable_user(user.id, actor_id=root.id, request_id="req-dis")
    ev = _events(auth, "user.disable")
    assert len(ev) == 1 and ev[0]["resource_id"] == user.id


def test_platform_only_writes_recheck_platform_role_in_transaction(env):
    auth, root, pw = env
    org = auth.create_organization("E plateforme", actor_id=root.id)
    user = _member(auth, root, org, "viewer", pw)
    with auth.connection(write=True) as db:
        db.execute("DELETE FROM platform_admins WHERE user_id=?", (root.id,))
    with pytest.raises(auth.PermissionDenied):
        auth.create_organization("E refus", actor_id=root.id)
    with pytest.raises(auth.PermissionDenied):
        auth.disable_user(user.id, actor_id=root.id)
    assert _count(auth, "SELECT COUNT(*) FROM users WHERE id=? AND status='active'", user.id) == 1


def test_password_change_success_audited_atomically(env, patch):
    auth, root, pw = env
    org = auth.create_organization("E mot de passe")
    user = _member(auth, root, org, "viewer", pw)
    new = secrets.token_urlsafe(20)
    _broken_audit(patch, auth)
    with pytest.raises(auth.AuditUnavailable):
        auth.change_password(user.id, pw, new)
    patch.undo()
    auth.authenticate_credentials(user.email, pw, "127.0.0.9")      # l'ancien mot de passe reste valable
    auth.change_password(user.id, pw, new, request_id="req-pw")
    ev = _events(auth, "auth.password_change")
    assert len(ev) == 1 and ev[0]["actor_id"] == user.id and ev[0]["result"] == "success"
    with auth.connection() as db:
        dump = "\n".join(str(tuple(r)) for r in db.execute("SELECT * FROM audit_events"))
    assert pw not in dump and new not in dump


def test_workspace_creation_binding_audited(env, tmp_path):
    auth, root, pw = env
    org = auth.create_organization("E espace")
    (tmp_path / "ws").mkdir(exist_ok=True)
    from src.workspace.store import create_workspace
    ws = create_workspace("e-espace")
    auth.create_workspace_binding(ws.slug, org, root.id, request_id="req-ws")
    ev = _events(auth, "workspace.assign", org)
    assert len(ev) == 1 and ev[0]["workspace_slug"] == ws.slug
    assert json.loads(ev[0]["details_json"]) == {"state": "created"}


# ---------------------------------------------------------------- HTTP : 503 sans modification, un seul événement métier
def test_http_admin_writes_single_event_and_503_without_change(authenticated_client_factory, security_account, patch):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    root = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    platform = authenticated_client_factory(app)
    r = platform.post("/api/security/organizations", json={"name": "E HTTP"})
    assert r.status_code == 201, r.text
    org = r.json()["id"]
    assert len(_events(auth, "organization.create", org)) == 1
    r = platform.post(f"/api/security/organizations/{org}/invitations",
                      json={"email": "h1@example.invalid", "role": "viewer"})
    assert r.status_code == 201
    token = r.json()["invitation_token"]
    assert len(_events(auth, "membership.invitation_create", org)) == 1
    user = auth.accept_invitation(token, "H1", secrets.token_urlsafe(20))["user"]
    r = platform.patch(f"/api/security/organizations/{org}/members/{user['id']}", json={"role": "analyst"})
    assert r.status_code == 200
    ev = _events(auth, "membership.role_change", org)
    assert len(ev) == 1 and ev[0]["request_id"]                       # identifiant de requête propagé

    _broken_audit(patch, auth)
    broken = TestClient(app, raise_server_exceptions=False)
    broken.cookies = platform.cookies
    broken.headers.update(platform.headers)
    calls = [
        ("patch", f"/api/security/organizations/{org}/members/{user['id']}", {"json": {"role": "viewer"}}),
        ("delete", f"/api/security/organizations/{org}/members/{user['id']}", {}),
        ("post", f"/api/security/organizations/{org}/invitations", {"json": {"email": "h2@example.invalid",
                                                                              "role": "viewer"}}),
        ("post", "/api/security/organizations", {"json": {"name": "E HTTP refus"}}),
        ("post", f"/api/security/users/{user['id']}/disable", {}),
    ]
    for method, url, kw in calls:
        r = getattr(broken, method)(url, **kw)
        assert r.status_code == 503, (url, r.status_code, r.text)
        assert "aucune modification" in r.json()["detail"].lower()
        assert r.headers.get("cache-control") == "no-store"
    patch.undo()
    assert _role(auth, org, user["id"]) == "analyst"
    assert _count(auth, "SELECT COUNT(*) FROM invitations WHERE email=?", "h2@example.invalid") == 0
    assert _count(auth, "SELECT COUNT(*) FROM organizations WHERE name=?", "E HTTP refus") == 0
    assert _count(auth, "SELECT COUNT(*) FROM users WHERE id=? AND status='active'", user["id"]) == 1
    assert root.id
