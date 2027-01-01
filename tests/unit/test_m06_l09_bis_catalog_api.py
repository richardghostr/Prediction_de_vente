"""M06-L09-BIS : routes du référentiel produits sur un VRAI espace importé par M03 — parcours en cinq étapes, rôles,
isolation entre organisations, CSRF, audit transactionnel (503 sans publication), export protégé, analyses par
classification et PARITÉ : la publication ne modifie ni la version des ventes, ni les fichiers M03/M04/M05 de l'espace,
ni les nombres des analyses (seuls les libellés et regroupements changent)."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
PASS = "member passphrase for M06 L09 BIS tests"
SEED = 6409                                   # graine d'interface M06 (hors graines réservées)
START, DAYS = pd.Timestamp("2025-01-01"), 150
PRODUCTS = {"007": 1.25, "7": 2.0, "A2": 3.0, "Crème brûlée": 4.5, "X-99": 1.0}


def _raw() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for s in ("M1", "M2"):
        for p, price in PRODUCTS.items():
            for d in pd.date_range(START, periods=DAYS):
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p,
                             "Quantite": str(int(rng.poisson(3))), "Prix": f"{price:.2f}"})
    return pd.DataFrame(rows)


CATALOG = ("Code produit;Libellé;Rayon;Famille;Marque\n"
           "007;Bonbon rouge;Confiserie;Bonbons;=cmd()\n"
           "A2;Lait 1 L;Crèmerie;Laits;Val\n"
           "Crème brûlée;Crème brûlée x2;Crèmerie;Desserts;Val\n"
           "Z-NEW;Produit à venir;Épicerie;Pâtes;Kora\n")


def _member(security_account, org, email, role):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    token, _ = auth.create_invitation(admin, org, email, role)
    auth.accept_invitation(token, f"Membre {role}", PASS)
    browser = TestClient(app)
    r = browser.post("/api/auth/login", json={"email": email, "password": PASS})
    assert r.status_code == 200, r.text
    browser.headers.update({"X-CSRF-Token": browser.cookies.get("horizon_csrf")})
    return browser


def _digest(path: Path, exclude=("catalog",)) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        rel = f.relative_to(path)
        if rel.parts[0] in exclude or rel.parts[0].startswith("."):
            continue
        h.update(str(rel).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def space(authenticated_client_factory, security_account):
    from src.security import auth
    from src.serve.api import app
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    client = authenticated_client_factory(app)
    org = security_account["organization_id"]
    r = client.post("/api/spaces", json={"name": "M06 L09 BIS referentiel", "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    raw = _raw()
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite", price="Prix")
    ingest(get_workspace(sid), raw, m, missing_days="unknown")
    return {"client": client, "sid": sid, "org": org, "security": security_account, "ws": get_workspace(sid),
            "other_org": auth.create_organization("M06 L09 BIS autre organisation")}


def _upload(c, sid, text, name="referentiel.csv"):
    r = c.post(f"/api/spaces/{sid}/catalog/imports", files={"file": (name, io.BytesIO(text.encode("utf-8")), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()


def _analysis(c, sid, **q):
    r = c.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", **q})
    assert r.status_code == 200, r.text
    return json.loads(r.text)


def _numbers(a):
    def no_label(o):
        if isinstance(o, dict):
            return {k: no_label(v) for k, v in o.items() if k != "label"}
        if isinstance(o, list):
            return [no_label(v) for v in o]
        return o
    return json.dumps(no_label({k: a[k] for k in ("kpis", "perimeter", "contributions", "timeseries", "table")}),
                      sort_keys=True)


def test_five_steps_publish_and_parity(space):
    c, sid, ws = space["client"], space["sid"], space["ws"]
    from src.security import auth
    before_files = _digest(ws.path)
    before = _analysis(c, sid, measure="revenue")
    assert before["data"]["classification"] is None
    dsv = before["dataset_version_id"]
    # 1. fichier : colonnes proposées (jamais appliquées d'office)
    up = _upload(c, sid, CATALOG)
    props = {p["field"]: p["column"] for p in up["proposals"]}
    assert props["product_id"] == "Code produit" and props["aisle"] == "Rayon" and props["brand"] == "Marque"
    # 2-4. association, vérification, aperçu (recalculés par le serveur)
    mapping = {"product_id": "Code produit", "label": "Libellé", "aisle": "Rayon", "family": "Famille",
               "brand": "Marque"}
    pv = c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview", json={"mapping": mapping})
    assert pv.status_code == 200, pv.text
    pv = pv.json()
    assert "_result" not in pv and pv["summary"]["matched_sales"] == 3 and pv["summary"]["not_in_sales"] == 1
    codes = {i["code"] for i in pv["issues"]}
    assert {"sans_vente", "vendus_non_classes"} <= codes and "zeros_perdus_probables" not in codes
    assert pv["summary"]["sold_unclassified_after"] == 2                                  # « 7 » et « X-99 »
    # 5. publication explicite, auditée
    r = c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/publish",
               json={"mapping": mapping, "intent": "update", "token": pv["token"]})
    assert r.status_code == 200, r.text
    vid = r.json()["version"]["id"]
    ev = auth.audit_events(auth.Principal(space["security"]["user_id"], "", "", True), space["org"], limit=500)
    pub = [e for e in ev if e["action"] == "catalog.publish" and e["resource_id"] == vid]
    assert len(pub) == 1 and pub[0]["workspace_slug"] == sid and pub[0]["result"] == "success"
    assert "Bonbon" not in json.dumps(ev, default=str)                      # aucune valeur du fichier journalisée
    # parité : fichiers M03/M04/M05 de l'espace et version des ventes inchangés, nombres identiques
    assert _digest(ws.path) == before_files
    after = _analysis(c, sid, measure="revenue")
    assert after["dataset_version_id"] == dsv and after["data"]["classification"]["id"] == vid
    assert _numbers(after) == _numbers(before)
    # analyses par classification : somme des rayons = total ; non classés comptés
    tot = next(k for k in after["kpis"] if k["id"] == "revenue")["current"]["value"]
    by = _analysis(c, sid, measure="revenue", dimension="aisle", size=200)
    rows = {x["key"]: x for x in by["table"]["rows"]}
    assert set(rows) == {"Confiserie", "Crèmerie", "__non_classe__"}
    assert sum(x["current"] for x in rows.values()) == pytest.approx(tot)
    fam = _analysis(c, sid, measure="revenue", dimension="family", cat_aisle="Crèmerie")
    assert {x["key"] for x in fam["table"]["rows"]} == {"Laits", "Desserts"}
    # liste : union référentiel ∪ vendus, identité exacte des codes
    li = c.get(f"/api/spaces/{sid}/catalog", params={"status": "unclassified"}).json()
    assert sorted(x["product_id"] for x in li["rows"]) == ["7", "X-99"]
    sheet = c.get(f"/api/spaces/{sid}/catalog/product", params={"code": "007"}).json()
    assert sheet["reference"]["label"] == "Bonbon rouge" and len(sheet["stores"]) == 2
    assert c.get(f"/api/spaces/{sid}/catalog/product", params={"code": "0007"}).status_code == 404
    # export protégé contre les formules, codes tels quels
    ex = c.get(f"/api/spaces/{sid}/catalog/export.csv")
    assert ex.status_code == 200 and "\n007;" in ex.text and "'=cmd()" in ex.text
    ax = c.get(f"/api/spaces/{sid}/analytics/sales/export.csv", params={"dimension": "family"})
    assert ax.status_code == 200 and vid in ax.text
    # aucun aperçu ne peut être republié (dépôt consommé)
    assert c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/publish",
                  json={"mapping": mapping, "token": pv["token"]}).status_code == 404


def test_roles_isolation_csrf_and_audit_failure(space, monkeypatch):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    sid = space["sid"]
    viewer = _member(space["security"], space["org"], "viewer-m06l09bis@example.invalid", "viewer")
    assert viewer.get(f"/api/spaces/{sid}/catalog").status_code == 200
    assert viewer.get(f"/api/spaces/{sid}/catalog/export.csv").status_code == 403
    assert viewer.post(f"/api/spaces/{sid}/catalog/imports",
                       files={"file": ("r.csv", io.BytesIO(b"Code\nA\n"), "text/csv")}).status_code == 403
    outsider = _member(space["security"], space["other_org"], "analyst-other-m06l09bis@example.invalid", "analyst")
    for path in ("catalog", "catalog/history", "catalog/product?code=007", "catalog/export.csv"):
        assert outsider.get(f"/api/spaces/{sid}/{path}").status_code == 404, path
    # dépôt d'un analyste de l'organisation : invisible pour un autre compte hors organisation
    analyst = _member(space["security"], space["org"], "analyst-m06l09bis@example.invalid", "analyst")
    up = _upload(analyst, sid, "Code produit;Libellé\nA2;Lait\n")
    assert outsider.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview",
                         json={"mapping": {"product_id": "Code produit"}}).status_code == 404
    # CSRF exigé sur toute écriture
    raw = TestClient(app)
    assert raw.post("/api/auth/login", json={"email": "analyst-m06l09bis@example.invalid", "password": PASS}).status_code == 200
    assert raw.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview",
                    json={"mapping": {"product_id": "Code produit"}}).status_code == 403
    # audit impossible : 503 no-store, rien n'est publié
    pv = analyst.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview",
                      json={"mapping": {"product_id": "Code produit", "label": "Libellé"}}).json()
    hist0 = analyst.get(f"/api/spaces/{sid}/catalog/history").json()

    def broken(**_kw):
        raise RuntimeError("journal indisponible")
    monkeypatch.setattr(auth, "audit_event", broken)
    r = analyst.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/publish",
                     json={"mapping": {"product_id": "Code produit", "label": "Libellé"}, "token": pv["token"]})
    assert r.status_code == 503 and r.headers.get("cache-control") == "no-store"
    assert analyst.get(f"/api/spaces/{sid}/catalog/history").json() == hist0
    monkeypatch.undo()


def test_stale_preview_replace_confirmation_and_reactivation(space):
    c, sid = space["client"], space["sid"]
    hist = c.get(f"/api/spaces/{sid}/catalog/history").json()
    first = hist["current"]
    u1 = _upload(c, sid, "Code produit;Famille\n007;Sucreries\n")
    u2 = _upload(c, sid, "Code produit;Famille\n007;Confiseries\n")
    m = {"product_id": "Code produit", "family": "Famille"}
    p1 = c.post(f"/api/spaces/{sid}/catalog/imports/{u1['upload_id']}/preview", json={"mapping": m}).json()
    p2 = c.post(f"/api/spaces/{sid}/catalog/imports/{u2['upload_id']}/preview", json={"mapping": m}).json()
    assert c.post(f"/api/spaces/{sid}/catalog/imports/{u1['upload_id']}/publish",
                  json={"mapping": m, "token": p1["token"]}).status_code == 200
    r = c.post(f"/api/spaces/{sid}/catalog/imports/{u2['upload_id']}/publish", json={"mapping": m, "token": p2["token"]})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "apercu_perime"
    # remplacement : confirmation explicite exigée
    u3 = _upload(c, sid, "Code produit;Libellé\nA2;Lait\n")
    p3 = c.post(f"/api/spaces/{sid}/catalog/imports/{u3['upload_id']}/preview",
                json={"mapping": {"product_id": "Code produit", "label": "Libellé"}, "intent": "replace"}).json()
    assert p3["needs_confirm_replace"] and p3["summary"]["removed"] == 3
    r = c.post(f"/api/spaces/{sid}/catalog/imports/{u3['upload_id']}/publish",
               json={"mapping": {"product_id": "Code produit", "label": "Libellé"}, "intent": "replace",
                     "token": p3["token"]})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "confirmation_remplacement"
    # réactivation de la première version : nouvelle version, contenu identique, auditée
    cur = c.get(f"/api/spaces/{sid}/catalog/history").json()["current"]
    r = c.post(f"/api/spaces/{sid}/catalog/versions/{first}/reactivate", json={"expected_current": cur})
    assert r.status_code == 200, r.text
    assert r.json()["version"]["reactivated_from"] == first
    r = c.post(f"/api/spaces/{sid}/catalog/versions/{first}/reactivate", json={"expected_current": cur})
    assert r.status_code == 409
    # analyse figée sur une version précise : la version est nommée et appliquée aux deux périodes
    a = _analysis(c, sid, dimension="family", catalog_version=first)
    assert a["data"]["classification"]["id"] == first
    assert c.get(f"/api/spaces/{sid}/analytics/sales", params={"catalog_version": "cv-inconnue"}).status_code == 404


def test_upload_limits_and_bad_files(space):
    c, sid = space["client"], space["sid"]
    r = c.post(f"/api/spaces/{sid}/catalog/imports", files={"file": ("r.exe", io.BytesIO(b"x"), "application/x")})
    assert r.status_code == 422
    r = c.post(f"/api/spaces/{sid}/catalog/imports", files={"file": ("r.csv", io.BytesIO(b""), "text/csv")})
    assert r.status_code == 422
    up = _upload(c, sid, "Code produit;Famille;Rayon\nA;X;Y\n")
    r = c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview",
               json={"mapping": {"product_id": "Code produit", "family": "Famille", "aisle": "Famille"}})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "colonne_en_double"
    assert c.post(f"/api/spaces/{sid}/catalog/imports/..%2F..%2Fetc/preview",
                  json={"mapping": {"product_id": "x"}}).status_code in (404, 422)
    assert c.get(f"/api/spaces/{sid}/catalog", params={"f_prix": "1"}).status_code == 422
    # zéros initiaux probablement perdus : « 0007 » ressemble à « 7 » et « 007 » vendus ; signalé, jamais corrigé
    up = _upload(c, sid, "Code produit\n0007\n")
    pv = c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview",
                json={"mapping": {"product_id": "Code produit"}}).json()
    z = next(i for i in pv["issues"] if i["code"] == "zeros_perdus_probables")
    assert z["count"] == 2 and pv["summary"]["matched_sales"] == 0


def test_deposit_follows_upload_limit_other_steps_keep_json_limit(space):
    """Défaut trouvé au banc 50 000 (UX-86) : le dépôt était borné à 2 Mio par le middleware M02 alors que la route
    annonce 64 Mio. Seul le dépôt suit la limite des dépôts ; aperçu, publication et réactivation gardent 2 Mio."""
    from src.security.middleware import MAX_JSON_BODY, _request_limit
    upload = _request_limit("/api/spaces/s1/upload")
    assert _request_limit("/api/spaces/s1/catalog/imports") == upload > MAX_JSON_BODY
    for path in ("/api/spaces/s1/catalog/imports/u1/preview", "/api/spaces/s1/catalog/imports/u1/publish",
                 "/api/spaces/s1/catalog/versions/v1/reactivate", "/api/spaces/s1/catalog",
                 "/api/spaces/s1/catalog/imports/x/imports"):
        assert _request_limit(path) == MAX_JSON_BODY, path
    c, sid = space["client"], space["sid"]
    text = "Code produit;Libellé\n" + "".join(f"R{i:06d};{'Article synthétique ' * 4}{i}\n" for i in range(30_000))
    assert len(text.encode("utf-8")) > MAX_JSON_BODY
    up = _upload(c, sid, text, name="volumineux.csv")
    assert up["file"]["rows"] == 30_000 and up["file"]["bytes"] > MAX_JSON_BODY
