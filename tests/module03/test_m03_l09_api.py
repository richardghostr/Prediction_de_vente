"""M03-L09 — parcours d'import guidé par HTTP (`/api/spaces/{space}/imports…`), machine à états, autorisation
d'entraînement, matrice rôle × route × organisation, CSRF.

Valeurs attendues calculées ici (fonction `qty`), jamais par le moteur. Données synthétiques uniquement.
"""
from __future__ import annotations

import datetime
import json
import re
import uuid

import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def qty(day: pd.Timestamp, store: str, product: str, bump: int = 0) -> int:
    return (day.dayofyear * 5 + sum(map(ord, store)) + 2 * sum(map(ord, product))) % 7 + 1 + bump


def sales(start, end, bump=0) -> bytes:
    df = pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": qty(d, s, p, bump)}
                       for d in pd.date_range(start, end) for s in ("M1", "M2") for p in ("A1", "A2")])
    return df.to_csv(index=False).encode("utf-8")


def total(start, end, bump=0) -> int:
    return sum(qty(d, s, p, bump) for d in pd.date_range(start, end) for s in ("M1", "M2") for p in ("A1", "A2"))


def _space(client, org, name):
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _member(security_account, org, email, role):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    token, _ = auth.create_invitation(admin, org, email, role)
    auth.accept_invitation(token, f"Membre {role}", "member passphrase for L09 tests")
    browser = TestClient(app)
    r = browser.post("/api/auth/login", json={"email": email, "password": "member passphrase for L09 tests"})
    assert r.status_code == 200, r.text
    browser.headers.update({"X-CSRF-Token": browser.cookies.get("horizon_csrf")})
    return browser


def deposit(client, sid, name, data):
    r = client.post(f"/api/spaces/{sid}/imports", files={"file": (name, data, "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()


def step(client, sid, iid, name, **body):
    return client.post(f"/api/spaces/{sid}/imports/{iid}/{name}", json=body)


def through_check(client, sid, name, data, **options):
    """Dépôt → correspondance confirmée → contrôles. Rend (import, contrôles)."""
    d = deposit(client, sid, name, data)
    imp, up = d["import"], d["upload"]
    assert imp["state"] == "profiled" and "mapping" in imp["actions"], imp
    m = step(client, sid, imp["id"], "mapping", mapping=up["mapping"], revision=imp["revision"])
    assert m.status_code == 200, m.text
    assert m.json()["import"]["state"] == "mapped"
    c = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none",
             revision=m.json()["import"]["revision"], **options)
    assert c.status_code == 200, c.text
    return c.json()["import"], c.json()["check"]


def publish(client, sid, imp):
    detail = client.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()
    plan = _plan_of(sid, imp["id"])
    return step(client, sid, imp["id"], "publish", plan=plan, confirm=True, revision=detail["import"]["revision"])


def _plan_of(sid, iid):
    """Jeton de l'aperçu, tel que l'interface le reçoit (vue de reprise `check`) ; identique à celui de la session."""
    from src.ingestion import imports
    from src.workspace.store import get_workspace
    path = get_workspace(sid).path
    doc = json.loads((path / "imports" / f"{iid}.json").read_text(encoding="utf-8"))
    view = imports.read_view(path, iid, "check")
    assert view["plan"] == doc["plan"]
    return view["plan"]


def _quantity(sid) -> float:
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    return float(sum(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")["quantity"].sum()
                     for s in ("train", "validation", "test")))


def test_guided_import_full_journey_and_server_side_state_guards(client, security_account):
    sid = _space(client, security_account["organization_id"], "L09 parcours")
    d = deposit(client, sid, "janvier-juillet.csv", sales("2024-01-01", "2024-07-31"))
    imp = d["import"]
    assert (imp["state"], imp["kind"], imp["rows"]) == ("profiled", "file", 213 * 4)
    assert d["upload"]["mapping"]["quantity"] == "Quantité"
    # contourner une étape par un appel direct est refusé côté serveur
    early = step(client, sid, imp["id"], "publish", plan="0" * 40, confirm=True)
    assert early.status_code == 409 and early.json()["detail"]["code"] == "invalid_state"
    early = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none")
    assert early.status_code == 409 and early.json()["detail"]["code"] == "invalid_state"
    # correspondance incompatible : refusée, l'import attend une précision
    bad = step(client, sid, imp["id"], "mapping", mapping={**d["upload"]["mapping"], "price": "Quantité"})
    assert bad.status_code == 422 and bad.json()["detail"]["code"] == "invalid_mapping"
    resumed = client.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()        # reprise après actualisation
    assert resumed["import"]["state"] == "mapping_pending" and resumed["upload"]["upload_id"] == imp["id"]
    m = step(client, sid, imp["id"], "mapping", mapping=d["upload"]["mapping"], revision=resumed["import"]["revision"])
    assert m.json()["import"]["state"] == "mapped"
    # double soumission / onglet périmé : la révision attendue ne correspond plus
    stale = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none",
                 revision=resumed["import"]["revision"])
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "import_changed"
    c = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none",
             revision=m.json()["import"]["revision"])
    assert c.status_code == 200, c.text
    imp, view = c.json()["import"], c.json()["check"]
    assert imp["state"] == "ready" and imp["actions"] == ["abandon", "assembly", "check", "mapping", "publish"]
    assert (view["would"], view["rows"], view["period"]) == ("initial", 213 * 4, ["2024-01-01", "2024-07-31"])
    assert view["data_quality"]["counts"]["received"] == 213 * 4
    assert [t["to"] for t in imp["transitions"]][-2:] == ["proposals_ready", "ready"]
    from src.workspace import versions
    from src.workspace.store import get_workspace
    assert versions.read_current(get_workspace(sid).path) is None              # rien de publié avant confirmation
    plan = _plan_of(sid, imp["id"])
    nope = step(client, sid, imp["id"], "publish", plan=plan, confirm=False)
    assert nope.status_code == 422 and nope.json()["detail"]["code"] == "confirmation_required"
    forged = step(client, sid, imp["id"], "publish", plan="f" * 40, confirm=True)
    assert forged.status_code == 409 and forged.json()["detail"]["code"] == "plan_mismatch"
    done = step(client, sid, imp["id"], "publish", plan=plan, confirm=True, revision=imp["revision"])
    assert done.status_code == 200, done.text
    out = done.json()
    assert out["import"]["state"] == "published" and out["result"]["outcome"] == "initial"
    assert _quantity(sid) == total("2024-01-01", "2024-07-31")
    assert out["training_consent"] == {**out["training_consent"], "policy": "required", "granted": False}
    again = step(client, sid, imp["id"], "publish", plan=plan, confirm=True)            # deuxième clic
    assert again.status_code == 409 and again.json()["detail"]["code"] == "invalid_state"
    hist = client.get(f"/api/spaces/{sid}/imports").json()
    assert hist["imports"][0]["id"] == imp["id"] and hist["open"] is None
    text = json.dumps(hist)
    assert "\\\\" not in text and "workspaces" not in text and not re.search(r"(?<![a-z])_pending", text)  # aucun chemin interne


def test_training_needs_explicit_consent_bound_to_the_active_version(client, security_account, monkeypatch):
    from src.serve import web
    launched = []
    monkeypatch.setattr(web, "_persistent_queue", lambda: None)
    monkeypatch.setattr(web, "start_job", lambda *a, **k: launched.append(k.get("job_id")) or "job-l09")
    sid = _space(client, security_account["organization_id"], "L09 autorisation")
    imp, _ = through_check(client, sid, "s1.csv", sales("2024-01-01", "2024-07-31"))
    assert publish(client, sid, imp).status_code == 200
    v1 = client.get(f"/api/spaces/{sid}/training-consent").json()
    assert v1["policy"] == "required" and v1["granted"] is False
    refused = client.post(f"/api/spaces/{sid}/train")
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "training_consent_required"
    assert launched == []
    unchecked = client.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": v1["dataset_version_id"]})
    assert unchecked.status_code == 422
    wrong = client.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": "dsv-autre", "confirm": True})
    assert wrong.status_code == 409 and wrong.json()["detail"]["code"] == "dataset_version_changed"
    ok = client.post(f"/api/spaces/{sid}/training-consent",
                     json={"dataset_version_id": v1["dataset_version_id"], "confirm": True})
    assert ok.status_code == 200 and ok.json()["granted"] is True
    assert client.post(f"/api/spaces/{sid}/train").status_code in (200, 202) and len(launched) == 1
    # une nouvelle version n'hérite JAMAIS de l'autorisation
    imp2, _ = through_check(client, sid, "s2.csv", sales("2024-08-01", "2024-08-31"))
    assert publish(client, sid, imp2).status_code == 200
    v2 = client.get(f"/api/spaces/{sid}/training-consent").json()
    assert v2["dataset_version_id"] != v1["dataset_version_id"] and v2["granted"] is False
    refused = client.post(f"/api/spaces/{sid}/train")
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "training_consent_required"
    assert len(launched) == 1


def test_legacy_space_keeps_training_without_invented_consent(client, security_account, monkeypatch):
    """Espace alimenté par l'ancienne route : aucune autorisation inventée, aucun réglage réinitialisé, entraînement
    possible comme avant (politique « legacy », affichée comme telle)."""
    from src.serve import web
    monkeypatch.setattr(web, "_persistent_queue", lambda: None)
    monkeypatch.setattr(web, "start_job", lambda *a, **k: "job-legacy")
    sid = _space(client, security_account["organization_id"], "L09 ancien espace")
    up = client.post(f"/api/spaces/{sid}/upload", files={"file": ("v.csv", sales("2024-01-01", "2024-07-31"),
                                                                  "text/csv")}).json()
    r = client.post(f"/api/spaces/{sid}/import", json={"upload_id": up["upload_id"], "mapping": up["mapping"],
                                                      "missing_days": "zero", "holidays": "none"})
    assert r.status_code == 200, r.text
    status = client.get(f"/api/spaces/{sid}/training-consent").json()
    assert status["policy"] == "legacy" and status["granted"] is None
    assert client.post(f"/api/spaces/{sid}/train").status_code in (200, 202)
    from src.workspace.store import get_workspace
    assert not (get_workspace(sid).path / "training_consent.json").exists()


def test_scenario_h_incremental_correction_identical_and_rollback(client, security_account):
    sid = _space(client, security_account["organization_id"], "L09 scenario H")
    imp1, v1 = through_check(client, sid, "janvier-juin.csv", sales("2024-01-01", "2024-06-30"))
    assert v1["would"] == "initial" and publish(client, sid, imp1).status_code == 200
    imp2, v2 = through_check(client, sid, "juillet-decembre.csv", sales("2024-07-01", "2024-12-31"))
    assert (v2["would"], v2["mode"]) == ("published", "append")
    assert {m["status"] for m in v2["delta"]["months"]} == {"new"}
    r2 = publish(client, sid, imp2)
    assert r2.status_code == 200 and r2.json()["result"]["mode"] == "append"
    states = {i["id"]: i["state"] for i in client.get(f"/api/spaces/{sid}/imports").json()["imports"]}
    assert states[imp1["id"]] == "superseded" and states[imp2["id"]] == "published"
    # correction : décision demandée (aucun choix d'office), puis aperçu de la correction, puis publication
    imp3, v3 = through_check(client, sid, "correction.csv", sales("2024-10-01", "2024-12-31", bump=2))
    assert imp3["state"] == "decisions_pending" and v3["status"] == "decisions_required"
    assert v3["decision"]["code"] == "import_mode_required"
    assert v3["decision"]["allowed_modes"] == ["correction", "replace"]
    c = step(client, sid, imp3["id"], "check", missing_days="zero", holidays="none", mode="correction",
             revision=imp3["revision"])
    assert c.status_code == 200, c.text
    assert (c.json()["import"]["state"], c.json()["check"]["mode"]) == ("ready", "correction")
    assert c.json()["check"]["applied"]["replaced"] > 0
    before = _quantity(sid)
    r3 = publish(client, sid, c.json()["import"])
    assert r3.status_code == 200 and r3.json()["result"]["mode"] == "correction"
    assert _quantity(sid) - before == 2 * 92 * 4
    # réimport identique : annoncé comme tel, aucune nouvelle version
    n_versions = len(client.get(f"/api/spaces/{sid}/versions").json()["versions"])
    imp4, v4 = through_check(client, sid, "correction-bis.csv", sales("2024-10-01", "2024-12-31", bump=2))
    assert v4["would"] == "unchanged" and v4["applied"] is None
    r4 = publish(client, sid, imp4)
    assert r4.status_code == 200 and r4.json()["import"]["state"] == "unchanged"
    assert len(client.get(f"/api/spaces/{sid}/versions").json()["versions"]) == n_versions
    # retour arrière de la correction : la version d'avant redevient active, l'import est « remplacé »
    no = step(client, sid, imp3["id"], "rollback", confirm=False)
    assert no.status_code == 422
    rb = step(client, sid, imp3["id"], "rollback", confirm=True)
    assert rb.status_code == 200, rb.text
    assert rb.json()["import"]["state"] == "superseded" and _quantity(sid) == before
    assert client.get(f"/api/spaces/{sid}/versions").json()["current"] == r2.json()["result"]["dataset_version_id"]


def test_quality_decision_flow_and_rejection(client, security_account):
    sid = _space(client, security_account["organization_id"], "L09 qualite")
    rows = [f"{d:%Y-%m-%d},M1,A1,{qty(d, 'M1', 'A1')}" for d in pd.date_range("2024-01-01", "2024-07-31")]
    rows[50] = "pas une date,M1,A1,4"
    data = ("Date,Magasin,Article,Quantité\n" + "\n".join(rows) + "\n").encode("utf-8")
    imp, view = through_check(client, sid, "f.csv", data)
    assert imp["state"] == "decisions_pending" and view["decision"]["kind"] == "quality"
    report = view["decision"]["report"]
    (pending,) = report["pending"]
    assert report["counts"]["quarantined"] == 1 and "score" not in json.dumps(report).lower()
    forged = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none",
                  quality_decisions={"quarantine.rows:0123456789": "exclude"})
    assert forged.status_code == 422
    c = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none",
             quality_decisions={pending: "exclude"})
    assert c.status_code == 200, c.text
    assert c.json()["check"]["quarantine"]["rows"] == 1 or c.json()["check"]["data_quality"]["counts"]["quarantined"] == 1
    assert publish(client, sid, c.json()["import"]).status_code == 200
    # historique trop court : refus explicite, état « rejected », rien de publié dans le nouvel espace
    sid2 = _space(client, security_account["organization_id"], "L09 refus")
    d = deposit(client, sid2, "court.csv", sales("2024-01-01", "2024-01-20"))
    m = step(client, sid2, d["import"]["id"], "mapping", mapping=d["upload"]["mapping"])
    r = step(client, sid2, d["import"]["id"], "check", missing_days="zero", holidays="none")
    assert r.status_code == 422
    got = client.get(f"/api/spaces/{sid2}/imports/{d['import']['id']}").json()["import"]
    assert m.status_code == 200 and got["state"] == "rejected" and got["error"]["message"]


def test_abandon_and_expiry_keep_the_published_state(client, security_account):
    sid = _space(client, security_account["organization_id"], "L09 abandon")
    imp, _ = through_check(client, sid, "a.csv", sales("2024-01-01", "2024-07-31"))
    assert publish(client, sid, imp).status_code == 200
    from src.workspace import versions
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    active = versions.read_current(ws.path)["dataset_version_id"]
    d = deposit(client, sid, "b.csv", sales("2024-08-01", "2024-08-31"))
    gone = client.delete(f"/api/spaces/{sid}/imports/{d['import']['id']}")
    assert gone.status_code == 200 and gone.json()["import"]["state"] == "abandoned"
    assert not list((ws.path / "upload" / "_pending").glob(f"{d['import']['id']}*"))
    late = step(client, sid, d["import"]["id"], "mapping", mapping=d["upload"]["mapping"])
    assert late.status_code == 409 and late.json()["detail"]["code"] == "invalid_state"
    # expiration (24 h sans activité) : abandon tracé, version publiée intacte
    e = deposit(client, sid, "c.csv", sales("2024-08-01", "2024-08-31"))
    path = ws.path / "imports" / f"{e['import']['id']}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["updated_at"] = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=25)).isoformat()
    path.write_text(json.dumps(doc), encoding="utf-8")
    got = client.get(f"/api/spaces/{sid}/imports/{e['import']['id']}").json()["import"]
    assert got["state"] == "abandoned" and got["transitions"][-1]["code"] == "expired"
    assert versions.read_current(ws.path)["dataset_version_id"] == active


def test_role_matrix_isolation_and_csrf_for_every_import_route(client, security_account):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    org = security_account["organization_id"]
    sid = _space(client, org, "L09 RBAC")
    d = deposit(client, sid, "r.csv", sales("2024-01-01", "2024-07-31"))
    iid = d["import"]["id"]
    viewer = _member(security_account, org, f"l09-viewer-{uuid.uuid4().hex[:6]}@example.invalid", "viewer")
    analyst = _member(security_account, org, f"l09-analyst-{uuid.uuid4().hex[:6]}@example.invalid", "analyst")
    other = auth.create_organization(f"Synthetic L09 Tenant {uuid.uuid4().hex[:6]}")
    stranger = _member(security_account, other, f"l09-stranger-{uuid.uuid4().hex[:6]}@example.invalid", "org_admin")
    anonymous = TestClient(app)
    reads = [("GET", f"/api/spaces/{sid}/imports", None), ("GET", f"/api/spaces/{sid}/imports/{iid}", None),
             ("GET", f"/api/spaces/{sid}/training-consent", None)]
    writes = [("POST", f"/api/spaces/{sid}/imports/{iid}/mapping", {"mapping": d["upload"]["mapping"]}),
              ("POST", f"/api/spaces/{sid}/imports/{iid}/assembly", {"overrides": {}}),
              ("POST", f"/api/spaces/{sid}/imports/{iid}/check", {"missing_days": "zero"}),
              ("POST", f"/api/spaces/{sid}/imports/{iid}/publish", {"plan": "0" * 40, "confirm": True}),
              ("POST", f"/api/spaces/{sid}/imports/{iid}/rollback", {"confirm": True}),
              ("DELETE", f"/api/spaces/{sid}/imports/{iid}", None),
              ("POST", f"/api/spaces/{sid}/training-consent", {"dataset_version_id": "x", "confirm": True})]

    def call(c, method, url, body):
        return c.request(method, url, json=body) if body is not None else c.request(method, url)
    for method, url, body in reads:
        assert call(viewer, method, url, body).status_code == 200, url
        assert call(stranger, method, url, body).status_code == 404, url
        assert call(anonymous, method, url, body).status_code == 401, url
    for method, url, body in writes:
        assert call(viewer, method, url, body).status_code == 403, url           # bouton masqué ≠ protection
        assert call(stranger, method, url, body).status_code == 404, url
        assert call(anonymous, method, url, body).status_code in (401, 403), url
    up = viewer.post(f"/api/spaces/{sid}/imports", files={"file": ("v.csv", b"Date\n", "text/csv")})
    assert up.status_code == 403
    assert stranger.post(f"/api/spaces/{sid}/imports", files={"file": ("v.csv", b"Date\n", "text/csv")}).status_code == 404
    # le lecteur voit l'import sans aucune action possible ; l'analyste peut agir
    assert client.get(f"/api/spaces/{sid}/imports/{iid}").json()["import"]["actions"]
    assert viewer.get(f"/api/spaces/{sid}/imports/{iid}").json()["import"]["actions"] == []
    ok = analyst.post(f"/api/spaces/{sid}/imports/{iid}/mapping", json={"mapping": d["upload"]["mapping"]})
    assert ok.status_code == 200
    # identifiant forgé ou d'un autre espace : 404, sans fuite d'existence
    sid_b = _space(client, org, "L09 RBAC B")
    for forged in ("0" * 32, uuid.uuid4().hex, "..%2F..%2Fsecret", "ABC"):
        assert client.get(f"/api/spaces/{sid}/imports/{forged}").status_code == 404, forged
    assert client.get(f"/api/spaces/{sid_b}/imports/{iid}").status_code == 404
    assert client.post(f"/api/spaces/{sid_b}/imports/{iid}/mapping", json={"mapping": {}}).status_code == 404
    # CSRF : une écriture sans jeton est refusée, même authentifiée
    token = client.headers.pop("X-CSRF-Token")
    try:
        assert client.post(f"/api/spaces/{sid}/imports/{iid}/mapping", json={"mapping": {}}).status_code == 403
        assert client.delete(f"/api/spaces/{sid}/imports/{iid}").status_code == 403
        assert client.post(f"/api/spaces/{sid}/imports", files={"file": ("x.csv", b"a\n", "text/csv")}).status_code == 403
    finally:
        client.headers["X-CSRF-Token"] = token


def test_platform_admin_without_membership_sees_no_import(client, security_account):
    """L'administrateur de plateforme n'accède aux imports d'une organisation que s'il en est membre."""
    from src.security import auth
    other = auth.create_organization(f"Synthetic L09 Tenant admin {uuid.uuid4().hex[:6]}")
    owner = _member(security_account, other, f"l09-owner-{uuid.uuid4().hex[:6]}@example.invalid", "org_admin")
    r = owner.post("/api/spaces", json={"name": "L09 hors plateforme", "organization_id": other})
    assert r.status_code == 201
    sid = r.json()["id"]
    d = deposit(owner, sid, "o.csv", sales("2024-01-01", "2024-07-31"))
    assert client.get(f"/api/spaces/{sid}/imports").status_code == 404
    assert client.get(f"/api/spaces/{sid}/imports/{d['import']['id']}").status_code == 404
    assert client.delete(f"/api/spaces/{sid}/imports/{d['import']['id']}").status_code == 404


def test_guided_deposit_has_the_upload_size_limit_but_json_steps_keep_theirs(client, security_account):
    """Constat L09 (benchmark) : le dépôt guidé était plafonné à la limite JSON (2 Mio). Il a désormais la même
    limite que `/upload` (inchangée) ; les étapes JSON de l'import restent plafonnées à 2 Mio."""
    from src.security.middleware import MAX_JSON_BODY
    sid = _space(client, security_account["organization_id"], "L09 gros depot")
    rows = ["Date,Magasin,Article,Quantité"] + [
        f"{d:%Y-%m-%d},M{s:03d},A{p:03d},{(d.dayofyear + s + p) % 9 + 1}"
        for d in pd.date_range("2024-01-01", "2024-07-31") for s in range(25) for p in range(20)]
    data = ("\n".join(rows) + "\n").encode("utf-8")
    assert len(data) > MAX_JSON_BODY
    d = deposit(client, sid, "gros.csv", data)
    assert d["import"]["state"] == "profiled" and d["upload"]["rows"] == len(rows) - 1
    big = {"mapping": d["upload"]["mapping"], "conventions": {"x": "y" * (MAX_JSON_BODY + 10)}}
    r = step(client, sid, d["import"]["id"], "mapping", **big)
    assert r.status_code == 413


def test_consent_cannot_be_bypassed_by_old_routes_and_never_rewrites_past_trainings(client, security_account,
                                                                                    monkeypatch):
    """Ancien espace avec un entraînement passé (sans version : « historique ») : un import guidé active la
    politique ; l'ancienne route d'import ne la contourne pas (nouvelle version → nouvelle autorisation exigée) ;
    l'entraînement passé n'est ni modifié ni rattaché à une version, et aucune autorisation n'est inventée."""
    import hashlib
    from src.serve import web
    from src.workspace import dataset_ops, training_consent
    from src.workspace.store import get_workspace
    launched = []
    monkeypatch.setattr(web, "_persistent_queue", lambda: None)
    monkeypatch.setattr(web, "start_job", lambda *a, **k: launched.append(1) or "job-l09")
    sid = _space(client, security_account["organization_id"], "L09 ancien entrainement")
    up = client.post(f"/api/spaces/{sid}/upload", files={"file": ("v.csv", sales("2024-01-01", "2024-07-31"),
                                                                  "text/csv")}).json()
    old_body = {"upload_id": up["upload_id"], "mapping": up["mapping"], "missing_days": "zero", "holidays": "none"}
    assert client.post(f"/api/spaces/{sid}/import", json=old_body).status_code == 200
    ws = get_workspace(sid)
    run = ws.path / "runs" / "20240101-ancien"                     # entraînement antérieur, sans version
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"stage": "done", "created_at": "2024-01-01T00:00:00"}), encoding="utf-8")
    (run / "model_production.pkl").write_bytes(b"modele synthetique")

    def snapshot():
        return {p.relative_to(run).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob("*")
                if p.is_file()}
    before = snapshot()
    assert dataset_ops.model_status(ws.path)["state"] == "unknown"
    # import guidé : la politique devient « required » pour la NOUVELLE version, rien n'est accordé d'office
    imp, _ = through_check(client, sid, "s2.csv", sales("2024-08-01", "2024-08-31"))
    assert publish(client, sid, imp).status_code == 200
    v2 = client.get(f"/api/spaces/{sid}/training-consent").json()
    assert v2["policy"] == "required" and v2["granted"] is False
    assert training_consent._read(ws.path)["grants"] == []                  # aucune autorisation rétroactive
    # l'ancienne route d'import publie une version de plus : toujours aucune autorisation, entraînement refusé
    up3 = client.post(f"/api/spaces/{sid}/upload", files={"file": ("v3.csv", sales("2024-09-01", "2024-09-30"),
                                                                   "text/csv")}).json()
    r3 = client.post(f"/api/spaces/{sid}/import", json={**old_body, "upload_id": up3["upload_id"],
                                                        "mapping": up3["mapping"]})
    assert r3.status_code == 200, r3.text
    v3 = client.get(f"/api/spaces/{sid}/training-consent").json()
    assert v3["dataset_version_id"] != v2["dataset_version_id"] and v3["granted"] is False
    refused = client.post(f"/api/spaces/{sid}/train")
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "training_consent_required"
    assert launched == []
    # une autorisation donnée pour l'ancienne version (v2) est refusée : seule la version active s'autorise
    stale = client.post(f"/api/spaces/{sid}/training-consent",
                        json={"dataset_version_id": v2["dataset_version_id"], "confirm": True})
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "dataset_version_changed"
    # l'entraînement passé est intact et n'a pas reçu de version inventée
    assert snapshot() == before
    status = dataset_ops.model_status(ws.path)
    assert status["state"] == "unknown" and status["model_dataset_version_id"] is None
