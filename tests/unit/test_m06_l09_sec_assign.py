"""M06-L09-SEC / SEC-A : rattachement d'un espace à une organisation (`POST /api/security/workspaces/{slug}/assign`).

Défaut reproduit (L09) : le rattachement était appliqué, puis `_audit` recevait un paramètre `workspace_slug` qu'il ne
déclarait pas : réponse 500, aucun événement d'audit, alors que la modification était effective.

Contrat vérifié ici : le rattachement et son événement d'audit sont écrits dans la même transaction SQLite ; si
l'événement ne peut pas être écrit, rien n'est appliqué (503, message explicite). Comptes synthétiques uniquement."""
import secrets
import sqlite3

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


def _invite(root, org, role):
    from src.security import auth
    email = f"sec-{role}-{secrets.token_hex(4)}@example.invalid"
    token, _ = auth.create_invitation(root, org, email, role)
    user = auth.accept_invitation(token, f"Membre {role}", PASS)["user"]
    return {"email": email, "id": user["id"], "client": _login(email)}


@pytest.fixture(scope="module")
def world(authenticated_client_factory, security_account):
    from src.security import auth
    from src.serve.api import app
    root = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    org_a = auth.create_organization("SEC-A Organisation A")
    org_b = auth.create_organization("SEC-A Organisation B")
    platform = authenticated_client_factory(app)
    admin_a = _invite(root, org_a, "org_admin")
    viewer_b = _invite(root, org_b, "viewer")
    spaces = {}
    for name in ("sec-a-un", "sec-a-deux", "sec-a-trois", "sec-a-quatre", "sec-a-cinq"):
        r = platform.post("/api/spaces", json={"name": name, "organization_id": org_a})
        assert r.status_code == 201, r.text
        spaces[name] = r.json()["id"]
    # SEC-L09-E : la création d'un espace par l'API trace son rattachement initial (état « created »), une fois.
    # Base d'identité partagée par la suite complète : seuls les événements de l'organisation A (ce module) comptent.
    with auth.connection() as db:
        creation = db.execute("SELECT event_id,resource_id,details_json FROM audit_events "
                              "WHERE action='workspace.assign' AND organization_id=?", (org_a,)).fetchall()
    assert sorted(r["resource_id"] for r in creation) == sorted(spaces.values())
    assert {r["details_json"] for r in creation} == {'{"state":"created"}'}
    _CREATION.update(r["event_id"] for r in creation)
    return {"root": root, "org_a": org_a, "org_b": org_b, "platform": platform, "admin_a": admin_a,
            "viewer_b": viewer_b, "spaces": spaces, "app": app}


def _binding(slug):
    from src.security import auth
    with auth.connection() as db:
        row = db.execute("SELECT organization_id,assigned_by FROM workspace_bindings WHERE workspace_slug=?",
                         (slug,)).fetchone()
    return dict(row) if row else None


_CREATION: set = set()      # événements écrits à la création des espaces du module, exclus des contrôles de la route


def _events(slug):
    """Événements écrits par la route de rattachement (hors création initiale de l'espace)."""
    from src.security import auth
    with auth.connection() as db:
        rows = db.execute("SELECT event_id,actor_id,organization_id,workspace_slug,action,resource_type,resource_id,result,"
                          "details_json FROM audit_events WHERE action='workspace.assign' AND resource_id=? "
                          "ORDER BY occurred_at", (slug,)).fetchall()
    return [{k: r[k] for k in r.keys() if k != "event_id"} for r in rows if r["event_id"] not in _CREATION]


def test_reproduction_assign_returns_success_and_writes_audit(world):
    """Reproduction du défaut L09 : avant correction, cette requête répondait 500 sans audit."""
    slug = world["spaces"]["sec-a-un"]
    r = world["platform"].post(f"/api/security/workspaces/{slug}/assign",
                               json={"organization_id": world["org_b"], "reassign": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "assigned" and body["organization_id"] == world["org_b"]
    assert body["outcome"] == "reassigned"
    assert _binding(slug)["organization_id"] == world["org_b"]
    assert _binding(slug)["assigned_by"] == world["root"].id
    events = _events(slug)
    # deux événements : l'organisation d'arrivée et l'organisation de départ voient chacune le mouvement
    by_org = {e["organization_id"]: e for e in events}
    assert set(by_org) == {world["org_a"], world["org_b"]}
    for e in events:
        assert e["actor_id"] == world["root"].id
        assert e["workspace_slug"] == slug and e["resource_type"] == "workspace" and e["result"] == "success"
    assert '"state":"reassigned"' in by_org[world["org_b"]]["details_json"]
    assert '"state":"transferred_out"' in by_org[world["org_a"]]["details_json"]
    # l'organisation de départ ne voit pas l'identifiant de l'organisation d'arrivée
    assert world["org_b"] not in by_org[world["org_a"]]["details_json"]


def test_existing_binding_same_org_is_unchanged_and_audited(world):
    slug = world["spaces"]["sec-a-deux"]
    r = world["platform"].post(f"/api/security/workspaces/{slug}/assign", json={"organization_id": world["org_a"]})
    assert r.status_code == 200, r.text
    assert r.json()["outcome"] == "unchanged"
    assert _binding(slug)["organization_id"] == world["org_a"]
    events = _events(slug)
    assert len(events) == 1 and '"state":"unchanged"' in events[0]["details_json"]


def test_reassignment_requires_explicit_confirmation(world):
    slug = world["spaces"]["sec-a-trois"]
    r = world["platform"].post(f"/api/security/workspaces/{slug}/assign", json={"organization_id": world["org_b"]})
    assert r.status_code == 409
    assert _binding(slug)["organization_id"] == world["org_a"]
    assert _events(slug) == []


def test_double_submission_is_idempotent(world):
    slug = world["spaces"]["sec-a-quatre"]
    body = {"organization_id": world["org_b"], "reassign": True}
    first = world["platform"].post(f"/api/security/workspaces/{slug}/assign", json=body)
    second = world["platform"].post(f"/api/security/workspaces/{slug}/assign", json=body)
    assert (first.status_code, second.status_code) == (200, 200)
    assert (first.json()["outcome"], second.json()["outcome"]) == ("reassigned", "unchanged")
    assert _binding(slug)["organization_id"] == world["org_b"]
    states = [e["details_json"] for e in _events(slug)]
    assert sum('"state":"reassigned"' in s for s in states) == 1
    assert sum('"state":"transferred_out"' in s for s in states) == 1
    assert sum('"state":"unchanged"' in s for s in states) == 1


def test_refusals_do_not_modify_binding(world):
    from src.serve.api import app
    slug = world["spaces"]["sec-a-trois"]
    path = f"/api/security/workspaces/{slug}/assign"
    body = {"organization_id": world["org_b"], "reassign": True}
    # non administrateur de plateforme (même administrateur d'organisation) : 403
    assert world["admin_a"]["client"].post(path, json=body).status_code == 403
    assert world["viewer_b"]["client"].post(path, json=body).status_code == 403
    # session absente : 401 ; session expirée (jeton inconnu) : 401
    anon = TestClient(app)
    assert anon.post(path, json=body).status_code == 401
    expired = TestClient(app)
    expired.cookies.set("horizon_session", "x" * 43)
    expired.cookies.set("horizon_csrf", "y" * 43)
    assert expired.post(path, json=body, headers={"X-CSRF-Token": "y" * 43}).status_code == 401
    # CSRF absent ou faux : 403
    no_csrf = TestClient(app)
    no_csrf.cookies = world["platform"].cookies
    assert no_csrf.post(path, json=body).status_code == 403
    assert no_csrf.post(path, json=body, headers={"X-CSRF-Token": "z" * 43}).status_code == 403
    # espace inexistant, organisation inexistante : 404
    assert world["platform"].post("/api/security/workspaces/absent-sec-a/assign", json=body).status_code == 404
    assert world["platform"].post(path, json={"organization_id": "inconnue", "reassign": True}).status_code == 404
    # validation : identifiant d'organisation vide, slug invalide
    assert world["platform"].post(path, json={"organization_id": ""}).status_code == 422
    assert world["platform"].post("/api/security/workspaces/..%2Fx/assign", json=body).status_code in (404, 422)
    assert _binding(slug)["organization_id"] == world["org_a"]
    assert _events(slug) == []


def test_audit_failure_leaves_nothing_applied(world, monkeypatch):
    """Échec contrôlé de journalisation : la transaction est annulée, la réponse le dit (503)."""
    from src.security import auth
    from src.serve.api import app
    slug = world["spaces"]["sec-a-cinq"]

    def broken(*_a, **_k):
        raise sqlite3.OperationalError("simulated audit failure")
    monkeypatch.setattr(auth, "_insert_audit", broken)
    client = TestClient(app, raise_server_exceptions=False)
    client.cookies = world["platform"].cookies
    client.headers.update(world["platform"].headers)
    r = client.post(f"/api/security/workspaces/{slug}/assign",
                    json={"organization_id": world["org_b"], "reassign": True})
    assert r.status_code == 503
    assert "aucune modification" in r.json()["detail"].lower()
    assert _binding(slug)["organization_id"] == world["org_a"]
    monkeypatch.undo()
    assert _events(slug) == []


def test_assignment_invalidates_caches_and_access(world, monkeypatch):
    """Après réaffectation, l'ancienne organisation perd l'accès et le cache de l'espace est purgé."""
    from src.serve import service
    slug = world["spaces"]["sec-a-deux"]
    admin_a = world["admin_a"]["client"]
    assert admin_a.get(f"/api/spaces/{slug}/imports").status_code == 200
    assert any(s["id"] == slug for s in admin_a.get("/api/spaces").json())
    purged = []
    real = service.invalidate
    monkeypatch.setattr(service, "invalidate", lambda space_id=None: (purged.append(space_id), real(space_id)))
    r = world["platform"].post(f"/api/security/workspaces/{slug}/assign",
                               json={"organization_id": world["org_b"], "reassign": True})
    assert r.status_code == 200, r.text
    assert purged == [slug]
    assert not any(s["id"] == slug for s in admin_a.get("/api/spaces").json())
    assert admin_a.get(f"/api/spaces/{slug}/imports").status_code == 404
    # un lecteur de l'organisation d'arrivée voit l'espace, avec son rôle d'arrivée
    spaces = world["viewer_b"]["client"].get("/api/spaces").json()
    assert next(s for s in spaces if s["id"] == slug)["role"] == "viewer"
