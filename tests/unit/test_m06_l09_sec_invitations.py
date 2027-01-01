"""M06-L09-SEC / SEC-C : révocation d'une invitation en attente.

- `POST /api/security/organizations/{o}/invitations/{id}/revoke` : administrateur de l'organisation ; 404 pour une
  invitation inconnue ou d'une autre organisation ; 409 (état renvoyé) si acceptée, expirée ou déjà révoquée.
- Une invitation révoquée est refusée par le serveur à l'acceptation (pas seulement masquée).
- Acceptation et révocation concurrentes : un seul état final, cohérent.
- Schéma d'identité v1 → v2 additif, vérifié sur une copie synthétique : invitations historiques intactes.
Comptes synthétiques (`example.invalid`) ; aucun message envoyé ; jetons jamais écrits hors de la mémoire du test."""
from concurrent.futures import ThreadPoolExecutor
import secrets
import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
PASS = "member passphrase for M06 L09 SEC tests"


def _login(email, password=PASS):
    from src.serve.api import app
    c = TestClient(app)
    r = c.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    c.headers.update({"X-CSRF-Token": c.cookies.get("horizon_csrf")})
    return c


def _member(root, org, role):
    from src.security import auth
    email = f"inv-{role}-{secrets.token_hex(4)}@example.invalid"
    token, _ = auth.create_invitation(root, org, email, role)
    user = auth.accept_invitation(token, f"Membre {role}", PASS)["user"]
    return {"email": email, "id": user["id"], "client": _login(email)}


@pytest.fixture(scope="module")
def world(security_account):
    from src.security import auth
    root = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    org = auth.create_organization("SEC-C Organisation")
    other = auth.create_organization("SEC-C Autre")
    return {"root": root, "org": org, "other": other, "admin": _member(root, org, "org_admin"),
            "viewer": _member(root, org, "viewer"), "foreign": _member(root, other, "org_admin")}


def _invite(w, client=None, role="analyst"):
    """Crée une invitation par HTTP ; renvoie (jeton, identifiant public, adresse)."""
    client = client or w["admin"]["client"]
    email = f"invite-{secrets.token_hex(4)}@example.invalid"
    r = client.post(f"/api/security/organizations/{w['org']}/invitations", json={"email": email, "role": role})
    assert r.status_code == 201, r.text
    token = r.json()["invitation_token"]
    rows = client.get(f"/api/admin/organizations/{w['org']}/invitations", params={"q": email}).json()["invitations"]
    assert len(rows) == 1 and rows[0]["status"] == "pending" and rows[0]["revocable"] is True
    return token, rows[0]["id"], email


def _revoke(client, org, iid):
    return client.post(f"/api/security/organizations/{org}/invitations/{iid}/revoke")


def _accept(token, client=None):
    from src.serve.api import app
    c = client or TestClient(app)
    return c.post("/api/auth/invitations/accept", json={"token": token, "display_name": "Invité", "password": PASS})


def test_revoke_then_token_is_refused_by_server(world):
    token, iid, email = _invite(world)
    r = _revoke(world["admin"]["client"], world["org"], iid)
    assert r.status_code == 200, r.text
    assert r.json() == {"status": "revoked", "invitation": {"id": iid, "email": email, "role": "analyst"}}
    assert _accept(token).status_code == 400                    # refus côté serveur, pas un simple masquage
    assert _accept(token).status_code == 400                    # nouvel essai après révocation
    from src.security import auth
    with auth.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM users WHERE email=?", (email,)).fetchone()[0] == 0
    # historique conservé, avec l'auteur et la date
    rows = world["admin"]["client"].get(f"/api/admin/organizations/{world['org']}/invitations",
                                        params={"status": "revoked", "q": email}).json()
    assert rows["total"] == 1
    row = rows["invitations"][0]
    assert row["status"] == "revoked" and row["revoked_at"] and row["revoked_by"] == "Membre org_admin"
    assert row["revocable"] is False
    # audit : un événement, sans jeton ni empreinte
    with auth.connection() as db:
        ev = db.execute("SELECT actor_id,organization_id,resource_type,resource_id,details_json FROM audit_events "
                        "WHERE action='membership.invitation_revoke' AND resource_id=?", (iid,)).fetchall()
    assert len(ev) == 1
    assert ev[0]["actor_id"] == world["admin"]["id"] and ev[0]["organization_id"] == world["org"]
    assert token not in str(tuple(ev[0])) and auth._digest(token) not in str(tuple(ev[0]))
    act = world["admin"]["client"].get(f"/api/admin/organizations/{world['org']}/activity").json()["events"]
    assert any(e["action"] == "Invitation révoquée" and e["target"] == email for e in act)


def test_states_that_cannot_be_revoked(world, monkeypatch):
    from src.security import auth
    c = world["admin"]["client"]
    # déjà révoquée
    _, iid, _ = _invite(world)
    assert _revoke(c, world["org"], iid).status_code == 200
    r = _revoke(c, world["org"], iid)
    assert r.status_code == 409 and r.json()["detail"]["state"] == "revoked"
    # acceptée : jamais révoquée, et le compte n'est jamais touché
    token, iid, email = _invite(world)
    assert _accept(token).status_code == 200
    r = _revoke(c, world["org"], iid)
    assert r.status_code == 409 and r.json()["detail"]["state"] == "accepted"
    assert "retirez le membre" in r.json()["detail"]["message"]
    members = c.get(f"/api/security/organizations/{world['org']}/members").json()["members"]
    assert any(m["email"] == email for m in members)
    row = c.get(f"/api/admin/organizations/{world['org']}/invitations", params={"q": email}).json()["invitations"][0]
    assert row["status"] == "accepted" and row["membership_active"] is True
    # acceptée puis membre retiré : l'invitation reste « acceptée », l'accès n'est plus actif
    uid = next(m["id"] for m in members if m["email"] == email)
    assert c.delete(f"/api/security/organizations/{world['org']}/members/{uid}").status_code == 200
    row = c.get(f"/api/admin/organizations/{world['org']}/invitations", params={"q": email}).json()["invitations"][0]
    assert row["status"] == "accepted" and row["membership_active"] is False
    # expirée (horloge contrôlée)
    token, iid, _ = _invite(world)
    real = auth.time.time
    monkeypatch.setattr(auth.time, "time", lambda: real() + auth.INVITATION_TTL_SECONDS + 1)
    with pytest.raises(auth.InvitationNotPending) as exc:
        auth.revoke_invitation(world["root"], world["org"], iid)
    assert exc.value.state == "expired"


def test_permissions_isolation_and_csrf(world):
    from src.serve.api import app
    _, iid, _ = _invite(world)
    path = f"/api/security/organizations/{world['org']}/invitations/{iid}/revoke"
    assert world["viewer"]["client"].post(path).status_code == 403
    # administrateur d'une autre organisation : 404, rien n'est révélé
    assert world["foreign"]["client"].post(path).status_code == 404
    assert _revoke(world["foreign"]["client"], world["other"], iid).status_code == 404   # id d'ailleurs
    # inconnue, mal formée, organisation inexistante
    assert _revoke(world["admin"]["client"], world["org"], "0" * 24).status_code == 404
    assert _revoke(world["admin"]["client"], world["org"], "pas-un-id").status_code == 404
    assert _revoke(world["admin"]["client"], "org-inexistante", iid).status_code == 404
    # sans session, sans CSRF
    assert TestClient(app).post(path).status_code == 401
    bare = TestClient(app)
    bare.cookies = world["admin"]["client"].cookies
    assert bare.post(path).status_code == 403
    # toujours en attente après tous ces refus
    row = world["admin"]["client"].get(f"/api/admin/organizations/{world['org']}/invitations",
                                       params={"status": "pending"}).json()["invitations"]
    assert any(r["id"] == iid for r in row)


def test_concurrent_revocations_single_winner(world):
    _, iid, _ = _invite(world)
    from src.security import auth
    barrier = threading.Barrier(6)

    def go(_):
        barrier.wait()
        try:
            auth.revoke_invitation(world["root"], world["org"], iid)
            return "won"
        except auth.InvitationNotPending as exc:
            return exc.state
    with ThreadPoolExecutor(max_workers=6) as pool:
        out = list(pool.map(go, range(6)))
    assert out.count("won") == 1 and out.count("revoked") == 5   # 1 réussite + 5 « déjà révoquée »
    with auth.connection() as db:
        n = db.execute("SELECT COUNT(*) FROM audit_events WHERE action='membership.invitation_revoke' AND resource_id=?",
                       (iid,)).fetchone()[0]
    assert n == 1


@pytest.mark.parametrize("round_", range(4))
def test_concurrent_accept_and_revoke_single_final_state(world, round_):
    from src.security import auth
    token, iid, email = _invite(world)
    barrier = threading.Barrier(2)
    results = {}

    def accept():
        barrier.wait()
        try:
            auth.accept_invitation(token, "Invité", PASS)
            results["accept"] = "ok"
        except auth.InvalidInvitation:
            results["accept"] = "refused"

    def revoke():
        barrier.wait()
        try:
            auth.revoke_invitation(world["root"], world["org"], iid)
            results["revoke"] = "ok"
        except auth.InvitationNotPending as exc:
            results["revoke"] = exc.state
    threads = [threading.Thread(target=accept), threading.Thread(target=revoke)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    with auth.connection() as db:
        row = db.execute("SELECT i.accepted_at, r.revoked_at FROM invitations i LEFT JOIN invitation_revocations r "
                         "ON r.token_hash=i.token_hash WHERE i.email=?", (email,)).fetchone()
        member = db.execute("SELECT COUNT(*) FROM memberships m JOIN users u ON u.id=m.user_id WHERE u.email=?",
                            (email,)).fetchone()[0]
    accepted, revoked = row["accepted_at"] is not None, row["revoked_at"] is not None
    assert accepted != revoked                                     # exactement un état final
    if accepted:
        assert results == {"accept": "ok", "revoke": "accepted"} and member == 1
    else:
        assert results == {"accept": "refused", "revoke": "ok"} and member == 0


def test_listing_filters_search_pagination_and_no_secret(world):
    c = world["admin"]["client"]
    tokens = [_invite(world)[0] for _ in range(3)]
    base = f"/api/admin/organizations/{world['org']}/invitations"
    all_ = c.get(base, params={"size": 100}).json()
    assert set(all_["counts"]) == {"pending", "accepted", "expired", "revoked"}
    assert all_["total"] == sum(all_["counts"].values())
    statuses = [r["status"] for r in all_["invitations"]]
    # en attente d'abord
    assert statuses == sorted(statuses, key=lambda s: s != "pending")
    p1 = c.get(base, params={"size": 2, "page": 1}).json()
    p2 = c.get(base, params={"size": 2, "page": 2}).json()
    assert len(p1["invitations"]) == 2 and p1["total"] == all_["total"]
    assert {r["id"] for r in p1["invitations"]}.isdisjoint({r["id"] for r in p2["invitations"]})
    assert c.get(base, params={"status": "inconnu"}).status_code == 422
    assert c.get(base, params={"q": "aucune-adresse-de-ce-genre"}).json()["total"] == 0
    text = c.get(base, params={"size": 100}).text
    for t in tokens:
        from src.security import auth
        assert t not in text and auth._digest(t) not in text
    assert "token_hash" not in text


def test_schema_v1_to_v2_migration_on_synthetic_copy(tmp_path, monkeypatch):
    """Copie synthétique d'une base v1 (sans table de révocation) : migration additive, invitation historique
    toujours acceptable et révocable, version plus récente refusée."""
    from src.security import auth
    db_path = tmp_path / "v1.sqlite"
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(db_path))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "ws"))
    auth.initialize_database()
    admin_pw = secrets.token_urlsafe(20)
    uid = auth.create_initial_platform_admin("v1-admin@example.invalid", "Admin v1", admin_pw)
    root = auth.Principal(uid, "v1-admin@example.invalid", "Admin v1", True)
    org = auth.create_organization("Historique v1")
    old_token, _ = auth.create_invitation(root, org, "ancienne@example.invalid", "viewer")
    second, _ = auth.create_invitation(root, org, "seconde@example.invalid", "viewer")
    # ramène la base à l'état v1 exact (avant SEC-C)
    raw = sqlite3.connect(db_path)
    raw.execute("DROP TABLE invitation_revocations")
    raw.execute("PRAGMA user_version=1")
    raw.commit()
    before = raw.execute("SELECT * FROM invitations ORDER BY email").fetchall()
    raw.close()
    auth._INITIALIZED.discard(str(db_path.resolve()))
    auth.initialize_database()
    raw = sqlite3.connect(db_path)
    assert raw.execute("PRAGMA user_version").fetchone()[0] == 2
    assert raw.execute("SELECT * FROM invitations ORDER BY email").fetchall() == before   # format inchangé
    assert raw.execute("SELECT COUNT(*) FROM invitation_revocations").fetchone()[0] == 0
    raw.close()
    assert auth.accept_invitation(old_token, "Ancienne", PASS)["organization_id"] == org
    with auth.connection() as db:
        th = db.execute("SELECT token_hash FROM invitations WHERE email='seconde@example.invalid'").fetchone()[0]
    auth.revoke_invitation(root, org, auth.invitation_public_id(th))
    with pytest.raises(auth.InvalidInvitation):
        auth.accept_invitation(second, "Seconde", PASS)
    # base plus récente que l'application : refus explicite (comportement M02 conservé)
    raw = sqlite3.connect(db_path)
    raw.execute("PRAGMA user_version=3")
    raw.commit()
    raw.close()
    auth._INITIALIZED.discard(str(db_path.resolve()))
    with pytest.raises(RuntimeError, match="newer"):
        auth.initialize_database()


def test_role_removed_during_action_is_refused(world, monkeypatch):
    """Rôle retiré entre le contrôle initial et l'écriture : la révocation est refusée, l'invitation reste en attente."""
    from src.security import auth
    _, iid, email = _invite(world)
    extra = _member(world["root"], world["org"], "org_admin")
    actor = auth.Principal(extra["id"], extra["email"], "x", False)
    real = auth.require_organization_admin

    def passes_then_demoted(principal, organization_id):
        role = real(principal, organization_id)
        with auth.connection(write=True) as db:                                          # retiré « pendant » l'action
            db.execute("UPDATE memberships SET role='viewer' WHERE user_id=? AND organization_id=?",
                       (principal.id, organization_id))
        return role
    monkeypatch.setattr(auth, "require_organization_admin", passes_then_demoted)
    with pytest.raises(auth.PermissionDenied):
        auth.revoke_invitation(actor, world["org"], iid)
    monkeypatch.undo()
    rows = world["admin"]["client"].get(f"/api/admin/organizations/{world['org']}/invitations",
                                        params={"q": email}).json()["invitations"]
    assert rows[0]["status"] == "pending"
