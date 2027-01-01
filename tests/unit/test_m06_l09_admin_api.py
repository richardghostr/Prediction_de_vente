"""M06-L09 : lectures de l'administration et du compte, matrice des droits.

- La matrice (`src/serve/permissions.py`) est vérifiée route par route contre les dépendances FastAPI réelles, puis
  contre les réponses du serveur pour chaque rôle (permission affichée = réponse réelle).
- Les lectures d'organisation : 401 sans session, 403 pour un membre non administrateur, 404 pour une organisation
  étrangère ou inexistante ; jamais de jeton, d'empreinte, d'identifiant de requête ni de chemin local.
- Les protections M02 existantes sont rejouées (dernier administrateur, sessions fermées après un changement de rôle,
  invitation répétée, rôle invalide, CSRF) : aucune n'est modifiée par L09.
Comptes synthétiques uniquement (`example.invalid`)."""
import json
import re
import secrets

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
PASS = "member passphrase for M06 L09 tests"
SEED = 6409                                   # graine d'interface M06 (hors graines réservées)
FORBIDDEN_KEYS = re.compile(r'"(token|token_hash|invitation_token|session_hash|csrf_hash|password|password_hash|'
                            r'request_id|event_id|details_json|path)"')


def _login(email, password=PASS):
    from src.serve.api import app
    c = TestClient(app)
    r = c.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    c.headers.update({"X-CSRF-Token": c.cookies.get("horizon_csrf")})
    return c


def _invite(admin, org, role, name=None):
    from src.security import auth
    email = f"l09-{role}-{secrets.token_hex(4)}@example.invalid"
    token, _ = auth.create_invitation(admin, org, email, role)
    user = auth.accept_invitation(token, name or f"Membre {role}", PASS)["user"]
    return {"email": email, "id": user["id"], "client": _login(email)}


@pytest.fixture(scope="module")
def world(authenticated_client_factory, security_account):
    from src.security import auth
    from src.serve.api import app
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    root = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    org = auth.create_organization("M06 L09 Société Ñandú — 東京")
    other = auth.create_organization("M06 L09 Société Ñandú — 東京")        # même nom, autre organisation
    long_org = auth.create_organization("L" * 120)
    admin = _invite(root, org, "org_admin", "Admin L09")
    analyst = _invite(root, org, "analyst", "Analyste L09")
    viewer = _invite(root, org, "viewer", "Lecteur L09")
    foreign = _invite(root, other, "org_admin", "Admin autre")
    # même personne, rôles différents selon l'organisation
    auth.add_membership(viewer["id"], long_org, "org_admin")
    r = admin["client"].post("/api/spaces", json={"name": "L09 données", "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    r = admin["client"].post("/api/spaces", json={"name": "L09 vide", "organization_id": org})
    empty = r.json()["id"]
    r = foreign["client"].post("/api/spaces", json={"name": "L09 données", "organization_id": other})
    foreign_sid = r.json()["id"]
    rng = np.random.default_rng(SEED)
    raw = pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p, "Quantite": str(int(rng.poisson(3)))}
                        for d in pd.date_range("2025-01-01", periods=150) for s in ("M1",) for p in ("A", "B")])
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    ingest(get_workspace(sid), raw, m, missing_days="unknown")
    return {"org": org, "other": other, "long_org": long_org, "admin": admin, "analyst": analyst, "viewer": viewer,
            "foreign": foreign, "sid": sid, "empty": empty, "foreign_sid": foreign_sid, "root": root,
            "app": app}


# ------------------------------------------------------------------------------------------------ matrice / routes
_DEP_ACTION = {"_require_workspace_read": "read", "_require_workspace_write": "write", "_require_training_idle": "write",
               "_require_workspace_train": "train", "_require_workspace_simulate": "simulate",
               "_require_workspace_export": "export", "_require_workspace_delete": "delete"}


def _deps(dependant):
    out = []
    for d in dependant.dependencies:
        out.append(getattr(d.call, "__name__", ""))
        out.extend(_deps(d))
    return out


def test_matrix_routes_exist_and_match_server_dependencies():
    from fastapi.routing import APIRoute
    from src.security import auth
    from src.serve import permissions as P
    from src.security import api as SA
    from src.serve import admin_view, analytics_api, catalog_api, inventory_api, web
    table = {}
    routers = (web.router, inventory_api.router, analytics_api.router, catalog_api.router, SA.router, SA.admin_router,
               admin_view.router)
    for r in (route for router in routers for route in router.routes):
        if isinstance(r, APIRoute):
            for m in r.methods:
                table[(m, r.path)] = r
    for f in P.FUNCTIONS:
        for method, path in f["routes"]:
            route = table.get((method, path))
            assert route is not None, f"{f['id']} : route absente {method} {path}"
            if f["action"] in auth.ACTION_ROLES:
                actions = {_DEP_ACTION[n] for n in _deps(route.dependant) if n in _DEP_ACTION}
                # l'action la plus exigeante déclarée doit être celle de la matrice
                rank = {a: len(auth.ACTION_ROLES[a]) for a in actions}
                strictest = min(actions, key=lambda a: rank[a]) if actions else None
                assert strictest and set(auth.ACTION_ROLES[strictest]) == set(auth.ACTION_ROLES[f["action"]]), \
                    f"{f['id']} : {method} {path} exige {actions}, la matrice annonce {f['action']}"


def test_matrix_roles_are_derived_from_action_roles():
    from src.security import auth
    from src.serve import permissions as P
    doc = P.matrix()
    assert [r["id"] for r in doc["roles"]] == list(auth.ROLES)
    for f, row in zip(P.FUNCTIONS, doc["functions"]):
        if f["action"] in auth.ACTION_ROLES:
            assert set(row["roles"]) == set(auth.ACTION_ROLES[f["action"]])
    assert not any(r["id"] not in auth.ROLES for r in doc["roles"])          # aucun rôle inventé


def _probe(world, who, fid):
    """Requête réelle : un rôle autorisé passe l'autorisation (réponse ≠ 403), les autres reçoivent 403. Les corps
    sont invalides quand c'est possible : l'autorisation est vérifiée avant la validation, rien n'est écrit."""
    c, sid, org = world[who]["client"], world["sid"], world["org"]
    calls = {
        "sales_read": lambda: c.get(f"/api/spaces/{sid}"),
        "analytics": lambda: c.get(f"/api/spaces/{sid}/analytics/sales"),
        "export": lambda: c.get(f"/api/spaces/{sid}/forecasts.csv"),
        "import": lambda: c.post(f"/api/spaces/{sid}/imports/xx/mapping", json={"mapping": "x"}),
        "publish": lambda: c.post(f"/api/spaces/{sid}/versions/inconnue/activate", json={}),
        "consent": lambda: c.post(f"/api/spaces/{sid}/training-consent", json={"confirm": "x"}),
        "train": lambda: c.post(f"/api/spaces/{sid}/job/cancel"),
        "promotions": lambda: c.delete(f"/api/spaces/{sid}/plan/inconnu"),
        "calendar": lambda: c.put(f"/api/spaces/{sid}/calendar", json={"calendar": {"version": 99}}),
        "inventory_settings": lambda: c.put(f"/api/spaces/{sid}/inventory/settings", json={"review": "x"}),
        "inventory_write": lambda: c.post(f"/api/spaces/{sid}/inventory/entries", json={}),
        "simulate": lambda: c.post(f"/api/spaces/{sid}/simulate", json={}),
        "decision": lambda: c.post(f"/api/spaces/{sid}/inventory/journal/feedback", json={}),
        "members": lambda: c.get(f"/api/security/organizations/{org}/members"),
        "activity": lambda: c.get(f"/api/security/organizations/{org}/audit"),
        "space_delete": lambda: c.request("DELETE", f"/api/spaces/{world['empty']}", json={"confirm": "pas le nom"}),
    }
    return calls[fid]()


@pytest.mark.parametrize("who,role", [("viewer", "viewer"), ("analyst", "analyst"), ("admin", "org_admin")])
def test_displayed_permission_equals_server_answer(world, who, role):
    from src.serve import permissions as P
    for fid in ("sales_read", "analytics", "export", "import", "publish", "consent", "train", "promotions", "calendar",
                "inventory_settings", "inventory_write", "simulate", "decision", "members", "activity", "space_delete"):
        r = _probe(world, who, fid)
        if P.allowed(role, fid):
            assert r.status_code != 403, f"{who} {fid} : autorisé par la matrice, refusé par le serveur ({r.text[:120]})"
        else:
            assert r.status_code == 403, f"{who} {fid} : interdit par la matrice, serveur {r.status_code}"
    # l'espace vide n'a pas été supprimé (nom de confirmation faux)
    assert any(s["id"] == world["empty"] for s in world["admin"]["client"].get("/api/spaces").json())


def test_space_creation_is_reserved_to_admins(world):
    for who in ("viewer", "analyst"):
        r = world[who]["client"].post("/api/spaces", json={"name": "Refusé", "organization_id": world["org"]})
        assert r.status_code == 403


# ------------------------------------------------------------------------------------------------ compte
def test_account_describes_only_the_caller(world):
    r = world["viewer"]["client"].get("/api/account")
    assert r.status_code == 200
    doc = r.json()
    assert doc["user"]["email"] == world["viewer"]["email"]
    orgs = {m["organization_id"]: m for m in doc["memberships"]}
    assert set(orgs) == {world["org"], world["long_org"]}                  # ni l'organisation étrangère ni les autres
    assert orgs[world["org"]]["role"] == "viewer" and orgs[world["long_org"]]["role"] == "org_admin"
    assert orgs[world["org"]]["spaces"] == 2 and orgs[world["long_org"]]["spaces"] == 0   # décompte SQL des rattachements
    assert doc["session"]["started_at"] and doc["session"]["idle_minutes"] == 30
    assert doc["capabilities"]["forgotten_password"] is False                 # PASSWORD-RESET non livré
    assert not FORBIDDEN_KEYS.search(r.text)
    assert "Cache-Control" in r.headers and "no-store" in r.headers["Cache-Control"]
    from src.serve.api import app
    assert TestClient(app).get("/api/account").status_code == 401


def test_permissions_mine_lists_own_roles_only(world):
    doc = world["viewer"]["client"].get("/api/account/permissions").json()
    assert {m["organization_id"] for m in doc["mine"]} == {world["org"], world["long_org"]}
    assert doc["platform_admin"] is False
    assert "members" not in json.dumps(doc["mine"])                          # aucun renseignement sur un tiers


# ------------------------------------------------------------------------------------------------ organisation
ADMIN_ROUTES = ("overview", "spaces", "invitations", "activity")


def test_admin_reads_refuse_non_admins_and_foreign_orgs(world):
    from src.serve.api import app
    org = world["org"]
    for route in ADMIN_ROUTES:
        url = f"/api/admin/organizations/{org}/{route}"
        assert TestClient(app).get(url).status_code == 401
        assert world["viewer"]["client"].get(url).status_code == 403
        assert world["analyst"]["client"].get(url).status_code == 403
        assert world["foreign"]["client"].get(url).status_code == 404          # rien n'est révélé
        assert world["admin"]["client"].get(f"/api/admin/organizations/inconnue/{route}").status_code == 404
        assert world["admin"]["client"].get(f"/api/admin/organizations/..%2F..%2Fetc/{route}").status_code == 404
        assert world["admin"]["client"].get(url).status_code == 200
    # même personne : administrateur d'une organisation, lecteur d'une autre
    assert world["viewer"]["client"].get(f"/api/admin/organizations/{world['long_org']}/overview").status_code == 200


def test_overview_counts_and_rules(world):
    doc = world["admin"]["client"].get(f"/api/admin/organizations/{world['org']}/overview").json()
    assert doc["organization"]["name"] == "M06 L09 Société Ñandú — 東京"
    assert doc["members"]["by_role"] == {"viewer": 1, "analyst": 1, "org_admin": 1}
    assert doc["members"]["active_admins"] == 1 and doc["spaces"]["total"] == 2
    assert doc["my_role"] == "org_admin"
    assert any("dernier" in rule for rule in doc["rules"])


def test_spaces_light_states_and_pagination(world):
    c = world["admin"]["client"]
    doc = c.get(f"/api/admin/organizations/{world['org']}/spaces").json()
    states = {r["id"]: r for r in doc["rows"]}
    assert states[world["empty"]]["state"] == "empty"
    assert states[world["sid"]]["state"] == "data" and states[world["sid"]]["last_published_at"]
    assert states[world["sid"]]["model"] == "no_model"
    assert world["foreign_sid"] not in states
    assert c.get(f"/api/admin/organizations/{world['org']}/spaces", params={"size": 51}).status_code == 422
    one = c.get(f"/api/admin/organizations/{world['org']}/spaces", params={"size": 1, "page": 2}).json()
    assert one["total"] == 2 and len(one["rows"]) == 1
    assert not FORBIDDEN_KEYS.search(json.dumps(doc))


def test_invitations_statuses_without_token(world):
    from src.security import auth
    c, org = world["admin"]["client"], world["org"]
    email = f"l09-pending-{secrets.token_hex(4)}@example.invalid"
    r = c.post(f"/api/security/organizations/{org}/invitations", json={"email": email, "role": "viewer"})
    assert r.status_code == 201 and r.json()["delivery"] == "manual"
    token = r.json()["invitation_token"]
    # invitation répétée pour la même adresse : le serveur en crée une seconde (comportement M02 consigné)
    assert c.post(f"/api/security/organizations/{org}/invitations", json={"email": email, "role": "viewer"}).status_code == 201
    # adresse déjà membre : refus
    r = c.post(f"/api/security/organizations/{org}/invitations", json={"email": world["viewer"]["email"], "role": "viewer"})
    assert r.status_code == 409
    # rôle invalide : refus de validation
    assert c.post(f"/api/security/organizations/{org}/invitations",
                  json={"email": "x-" + email, "role": "platform_admin"}).status_code == 422
    expired = f"l09-expired-{secrets.token_hex(4)}@example.invalid"
    c.post(f"/api/security/organizations/{org}/invitations", json={"email": expired, "role": "analyst"})
    with auth.connection(write=True) as db:
        db.execute("UPDATE invitations SET expires_at=1 WHERE email=?", (expired,))
    doc = c.get(f"/api/admin/organizations/{org}/invitations").json()
    by_email = {}
    for i in doc["invitations"]:
        by_email.setdefault(i["email"], []).append(i["status"])
    assert by_email[email] == ["pending", "pending"]
    assert by_email[expired] == ["expired"]
    assert "accepted" in by_email[world["viewer"]["email"]]
    assert token not in json.dumps(doc) and not FORBIDDEN_KEYS.search(json.dumps(doc))
    # M06-L09-SEC : « révoquée » est un état réel du serveur (table invitation_revocations), plus une invention
    assert doc["known_statuses"] == ["pending", "accepted", "expired", "revoked"]
    assert doc["counts"]["revoked"] == 0 and all(i["revocable"] == (i["status"] == "pending") for i in doc["invitations"])


def test_role_change_is_audited_translated_and_closes_target_sessions(world):
    from src.security import auth
    c, org = world["admin"]["client"], world["org"]
    target = _invite(world["root"], org, "analyst", "Marie Synthétique")
    assert target["client"].get("/api/account").status_code == 200
    r = c.patch(f"/api/security/organizations/{org}/members/{target['id']}", json={"role": "viewer"})
    assert r.status_code == 200
    assert target["client"].get("/api/account").status_code == 401             # sessions fermées par M02
    # ancien formulaire, rôle invalide, sans jeton CSRF
    assert c.patch(f"/api/security/organizations/{org}/members/{target['id']}", json={"role": "owner"}).status_code == 422
    from src.serve.api import app
    nocsrf = TestClient(app)
    nocsrf.cookies.update(c.cookies)
    assert nocsrf.patch(f"/api/security/organizations/{org}/members/{target['id']}",
                        json={"role": "analyst"}).status_code == 403
    doc = c.get(f"/api/admin/organizations/{org}/activity").json()
    ev = next(e for e in doc["events"] if e["action"] == "Rôle modifié")
    assert ev["actor"] == "Admin L09" and ev["target"] == "Marie Synthétique" and ev["role"] == "Lecteur"
    assert ev["result"] == "réussi"
    assert any(e["action"] == "Espace créé" and e["target"] == "L09 données" for e in doc["events"])
    assert not FORBIDDEN_KEYS.search(json.dumps(doc))
    assert target["id"] not in json.dumps(doc)                               # aucun identifiant technique
    assert "non signé" in doc["note"]
    c.delete(f"/api/security/organizations/{org}/members/{target['id']}")
    doc = c.get(f"/api/admin/organizations/{org}/activity").json()
    assert any(e["action"] == "Accès retiré" and e["target"] == "ancien membre" for e in doc["events"])
    assert auth.memberships_for(target["id"]) == []


def test_last_admin_protection_is_server_side(world):
    c, org = world["admin"]["client"], world["org"]
    me = world["admin"]["id"]
    r = c.patch(f"/api/security/organizations/{org}/members/{me}", json={"role": "viewer"})
    assert r.status_code == 409 and "administrator" in r.text
    assert c.delete(f"/api/security/organizations/{org}/members/{me}").status_code == 409
    assert c.get(f"/api/admin/organizations/{org}/overview").status_code == 200   # rôle intact


def test_removed_member_loses_admin_reads_immediately(world):
    c, org = world["admin"]["client"], world["org"]
    second = _invite(world["root"], org, "org_admin", "Admin retiré")
    assert second["client"].get(f"/api/admin/organizations/{org}/overview").status_code == 200
    c.delete(f"/api/security/organizations/{org}/members/{second['id']}")
    assert second["client"].get(f"/api/admin/organizations/{org}/overview").status_code == 401
    again = _login(second["email"])
    assert again.get(f"/api/admin/organizations/{org}/overview").status_code == 404
    assert again.get("/api/spaces").json() == []


def test_admin_reads_write_nothing(world):
    from src.security import auth
    with auth.connection() as db:
        before = [db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                  for t in ("users", "memberships", "invitations", "workspace_bindings", "organizations")]
    c = world["admin"]["client"]
    for route in ADMIN_ROUTES:
        c.get(f"/api/admin/organizations/{world['org']}/{route}")
    c.get("/api/account")
    c.get("/api/account/permissions")
    with auth.connection() as db:
        after = [db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                 for t in ("users", "memberships", "invitations", "workspace_bindings", "organizations")]
    assert before == after
