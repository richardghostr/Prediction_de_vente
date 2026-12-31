"""M06-L08 : lectures du centre de données (`/data/overview`, `/data/imports`, `/data/compare`).

Protections M02 : session obligatoire, isolation entre organisations, lecteur autorisé à lire, version inconnue
= 404, paramètres bornés. Contenu : aucun score global, aucune donnée brute, domaines facultatifs jamais
« manquants », comparaison descriptive égale au delta M03, aucune écriture (empreinte de l'espace inchangée)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
PASS = "member passphrase for M06 L08 tests"
SEED = 6408                                  # graine d'interface M06 (hors graines réservées)
ROUTES = ("overview", "imports")


def _member(security_account, org, email, role):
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


def _raw(days, start="2025-01-01", seed=SEED):
    rng = np.random.default_rng(seed)
    return pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p, "Quantite": str(int(rng.poisson(3)))}
                         for d in pd.date_range(start, periods=days) for s in ("M1", "M2") for p in ("A", "<b>B</b>")])


@pytest.fixture(scope="module")
def space(authenticated_client_factory, security_account):
    from src.security import auth
    from src.serve.api import app
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    client = authenticated_client_factory(app)
    org = security_account["organization_id"]
    ids = []
    for name in ("M06 L08 données", "M06 L08 vide"):
        r = client.post("/api/spaces", json={"name": name, "organization_id": org})
        assert r.status_code == 201, r.text
        ids.append(r.json()["id"])
    raw = _raw(150)
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    ws = get_workspace(ids[0])
    ingest(ws, raw, m, missing_days="unknown")
    raw2 = pd.concat([raw, _raw(10, start="2025-05-31", seed=SEED + 1)], ignore_index=True)
    raw2 = pd.concat([raw2, pd.DataFrame([{"Date": "2025-06-03", "Magasin": "M3", "Produit": "C", "Quantite": "4"}])],
                     ignore_index=True)
    ingest(ws, raw2, m, missing_days="unknown")
    return {"client": client, "sid": ids[0], "empty": ids[1], "org": org, "security": security_account,
            "other_org": auth.create_organization("M06 L08 autre organisation")}


def _tree_digest(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode()); h.update(p.read_bytes())
    return h.hexdigest()


def test_session_required():
    from src.serve.api import app
    anon = TestClient(app)
    for route in ROUTES:
        assert anon.get(f"/api/spaces/nimporte/data/{route}").status_code == 401
    assert anon.get("/api/spaces/nimporte/data/compare", params={"a": "x", "b": "y"}).status_code == 401


def test_other_organization_never_reads(space):
    other = _member(space["security"], space["other_org"], "m06-l08-autre@example.invalid", "org_admin")
    for route in ROUTES:
        r = other.get(f"/api/spaces/{space['sid']}/data/{route}")
        assert r.status_code in (403, 404), (route, r.status_code)
        assert "<b>B</b>" not in r.text and "M1" not in r.text
    r = other.get(f"/api/spaces/{space['sid']}/data/compare", params={"a": "x", "b": "y"})
    assert r.status_code in (403, 404)


def test_viewer_reads(space):
    viewer = _member(space["security"], space["org"], "m06-l08-lecteur@example.invalid", "viewer")
    for route in ROUTES:
        r = viewer.get(f"/api/spaces/{space['sid']}/data/{route}")
        assert r.status_code == 200, (route, r.status_code, r.text[:200])


def test_overview_is_descriptive_and_writes_nothing(space):
    from src.workspace.store import get_workspace
    c, sid = space["client"], space["sid"]
    root = get_workspace(sid).path
    before = _tree_digest(root)
    r = c.get(f"/api/spaces/{sid}/data/overview")
    assert r.status_code == 200, r.text
    o = r.json()
    json.dumps(o, allow_nan=False)
    assert o["schema"] == "donnees-interface/1"
    assert o["sales"]["status"] == "present" and o["sales"]["n_stores"] == 3
    assert o["version"]["count"] >= 2 and o["version"]["active"]
    text = json.dumps(o).lower()
    assert "score" not in text and "<b>b</b>" not in text                  # aucun score, aucune donnée brute
    for d in o["domains"]:
        if d.get("optional") and d["status"] != "present":
            assert d["status"] != "missing"                                # facultatif absent ≠ manquant
    assert o["consent"]["granted"] is False                                # jamais d'autorisation implicite
    assert _tree_digest(root) == before


def test_empty_space_proposes_import_only(space):
    o = space["client"].get(f"/api/spaces/{space['empty']}/data/overview").json()
    assert o["sales"]["status"] != "present"
    assert [a["id"] for a in o["next_actions"]][:1] == ["importer_ventes"]
    assert o["model"]["present"] is False


def test_import_catalog_reports_effective_limits(space):
    from src.serve import inventory_api, web
    cat = space["client"].get(f"/api/spaces/{space['sid']}/data/imports").json()
    assert cat["sales"]["max_mib"] == web.MAX_UPLOAD // (1024 * 1024)
    assert {t["id"] for t in cat["inventory"]} >= {"stock_snapshot", "purchase_order_line", "receipt", "lead_time"}
    assert all(t["max_mib"] == inventory_api.MAX_INVENTORY_UPLOAD // (1024 * 1024) for t in cat["inventory"])
    assert "ZIP" not in cat["inventory"][0]["formats"]
    manual = {t["id"] for t in cat["inventory"] if t["manual_entry"]}
    assert "calendar" not in manual and "cost" not in manual
    for e in cat["examples"]:
        assert (Path(web.WEB_DIR) / "assets" / "exemples" / e["file"]).is_file()


def test_compare_matches_m03_delta_and_unknown_version_is_404(space):
    from src.workspace import versions
    from src.workspace.store import get_workspace
    c, sid = space["client"], space["sid"]
    vs = c.get(f"/api/spaces/{sid}/versions").json()["versions"]
    new, old = vs[0]["dataset_version_id"], vs[1]["dataset_version_id"]
    r = c.get(f"/api/spaces/{sid}/data/compare", params={"a": old, "b": new})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["counts"]["added"] > 0 and d["counts"]["changed"] == 0
    assert "C" in d["products"]["added"] and "M3" in d["stores"]["added"]
    ref = versions.diff(get_workspace(sid).path, old, new)
    assert ref is not None
    assert c.get(f"/api/spaces/{sid}/data/compare", params={"a": old, "b": "dsv_inconnue"}).status_code == 404
    assert c.get(f"/api/spaces/{sid}/data/compare", params={"a": old, "b": "x" * 41}).status_code == 422
    assert c.get(f"/api/spaces/{sid}/data/compare", params={"a": "../" + old, "b": new}).status_code in (404, 422)
