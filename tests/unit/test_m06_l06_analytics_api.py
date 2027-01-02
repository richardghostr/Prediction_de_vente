"""M06-L06 : routes des analyses commerciales et des vues enregistrées, sur un VRAI espace importé par M03 (`ingest`,
version publiée) — totaux recalculés à la main depuis le fichier source, protections M02, isolation, export complet,
version des données jamais modifiée."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
PASS = "member passphrase for M06 L06 tests"
SEED = 6402                                  # graine d'interface M06 (hors graines réservées)
START, DAYS = pd.Timestamp("2025-01-01"), 150
PRICES = {"007": 1.25, "A2": 3.0, "Crème brûlée": 4.5}


def _raw() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for s in ("M1", "M2"):
        for p, price in PRICES.items():
            first = 60 if (s, p) == ("M2", "Crème brûlée") else 0          # référence nouvelle sur M2
            for i, d in enumerate(pd.date_range(START, periods=DAYS)):
                if i < first:
                    continue
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p,
                             "Quantite": str(int(rng.poisson(4 if p == "007" else 2))), "Unite": "piece",
                             "Prix": f"{price:.2f}", "Devise": "EUR"})
    return pd.DataFrame(rows)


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


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).encode())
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
    r = client.post("/api/spaces", json={"name": "M06 L06 analyses", "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    raw = _raw()
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite", price="Prix")
    ingest(get_workspace(sid), raw, m, missing_days="unknown")
    return {"client": client, "sid": sid, "org": org, "raw": raw, "security": security_account,
            "other_org": auth.create_organization("M06 L06 autre organisation")}


def _get(c, sid, **q):
    r = c.get(f"/api/spaces/{sid}/analytics/sales", params=q)
    assert r.status_code == 200, r.text
    return json.loads(r.text)                     # JSON strict : un NaN ferait échouer `json.loads` côté navigateur


def _kpi(d, kid):
    return next(k for k in d["kpis"] if k["id"] == kid)


def test_totals_match_the_source_file_computed_by_hand(space):
    c, sid, raw = space["client"], space["sid"], space["raw"]
    d = _get(c, sid, period="last28", compare="previous")
    assert d["data"]["end"] == "2025-05-30" and d["period"]["start"] == "2025-05-03"
    q = raw.assign(Quantite=raw["Quantite"].astype(int), Date=pd.to_datetime(raw["Date"]))
    cur = q[(q["Date"] >= "2025-05-03") & (q["Date"] <= "2025-05-30")]
    ref = q[(q["Date"] >= "2025-04-05") & (q["Date"] <= "2025-05-02")]
    assert _kpi(d, "quantity")["current"]["value"] == cur["Quantite"].sum()
    assert _kpi(d, "quantity")["reference"]["value"] == ref["Quantite"].sum()
    ca = float((cur["Quantite"] * cur["Prix"].astype(float)).sum())
    assert _kpi(d, "revenue")["current"]["value"] == pytest.approx(ca)
    assert _kpi(d, "revenue")["currency"] == "EUR" and _kpi(d, "quantity")["unit"] == "piece"
    assert d["contributions"]["reconciled"] and d["price_volume"]["reconciled"]
    # référence nouvelle (M2 / Crème brûlée, première vente le 2 mars) : « nouvelle » contre janvier
    j = _get(c, sid, period="custom", start="2025-03-01", end="2025-03-31", compare="custom",
             cstart="2025-01-01", cend="2025-01-31", dimension="series", size=200)
    row = next(x for x in j["table"]["rows"] if x["key"] == "M2 / Crème brûlée")
    assert row["status"] == "nouvelle" and row["reference"] == 0
    assert j["perimeter"]["nouvelle"] == 1 and j["perimeter"]["comparable"] == 5


def test_identifiers_are_kept_and_search_is_unicode(space):
    c, sid = space["client"], space["sid"]
    d = _get(c, sid, period="last7", q="BRÛLÉE", dimension="product")
    assert [x["key"] for x in d["table"]["rows"]] == ["Crème brûlée"]
    d = _get(c, sid, period="last7", product=["007"], dimension="series")
    assert sorted(x["key"] for x in d["table"]["rows"]) == ["M1 / 007", "M2 / 007"]


def test_analysis_never_writes_the_dataset(space):
    from src.workspace.store import get_workspace
    c, sid = space["client"], space["sid"]
    root = Path(get_workspace(sid).path) / "datasets"
    before = _digest(root)
    for per in ("last7", "mtd", "prev_month", "ytd"):
        _get(c, sid, period=per, compare="yoy", measure="revenue", grain="week")
    assert _digest(root) == before


def test_export_is_complete_and_equals_the_table(space):
    c, sid = space["client"], space["sid"]
    d = _get(c, sid, period="last28", dimension="series", sort="code", size=2)
    assert d["table"]["pages"] == 3                                          # 6 références, 2 par page
    r = c.get(f"/api/spaces/{sid}/analytics/sales/export.csv",
              params={"period": "last28", "dimension": "series", "sort": "code"})
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    text = r.content.decode("utf-8")
    assert text.startswith("\ufeff")
    rows = list(pd.read_csv(io.StringIO(text.lstrip("\ufeff")), sep=";", dtype=str, keep_default_na=False)
                .itertuples(index=False))
    data = [x for x in rows if x[0] and not x[0].startswith("Mesure")]
    assert len(data) == 6 and data[0][0] == "M1 / 007"                        # zéro initial conservé
    full = _get(c, sid, period="last28", dimension="series", sort="code", size=200)["table"]["rows"]
    assert [float(x[4]) for x in data] == [x["current"] for x in full]


def test_roles_organizations_and_csrf(space):
    sid = space["sid"]
    viewer = _member(space["security"], space["org"], "viewer-m06l06@example.invalid", "viewer")
    assert viewer.get(f"/api/spaces/{sid}/analytics/sales").status_code == 200
    assert viewer.get(f"/api/spaces/{sid}/analytics/sales/export.csv").status_code == 403
    v = viewer.post(f"/api/spaces/{sid}/analytics/views", json={"name": "Ma vue", "params": {"period": "last7"}})
    assert v.status_code == 201, v.text                                       # vue personnelle : lecture suffit
    outsider = _member(space["security"], space["other_org"], "analyst-other-m06l06@example.invalid", "analyst")
    for path in ("analytics/sales", "analytics/sales/export.csv", "analytics/views"):
        assert outsider.get(f"/api/spaces/{sid}/{path}").status_code == 404, path
    assert outsider.post(f"/api/spaces/{sid}/analytics/views",
                         json={"name": "x", "params": {}}).status_code == 404
    assert outsider.delete(f"/api/spaces/{sid}/analytics/views/{v.json()['id']}").status_code == 404
    from fastapi.testclient import TestClient
    from src.serve.api import app
    raw = TestClient(app)
    assert raw.get(f"/api/spaces/{sid}/analytics/sales").status_code == 401
    r = raw.post("/api/auth/login", json={"email": "viewer-m06l06@example.invalid", "password": PASS})
    assert r.status_code == 200
    assert raw.post(f"/api/spaces/{sid}/analytics/views", json={"name": "sans jeton", "params": {}}).status_code \
        == 403                                                                # CSRF exigé
    # la vue du lecteur n'existe pas pour l'administrateur (aucun partage)
    names = [x["name"] for x in space["client"].get(f"/api/spaces/{sid}/analytics/views").json()["views"]]
    assert "Ma vue" not in names


def test_saved_views_lifecycle_limits_and_validation(space):
    c, sid = space["client"], space["sid"]
    base = f"/api/spaces/{sid}/analytics/views"
    r = c.post(base, json={"name": "Mars contre janvier", "params": {
        "period": "custom", "start": "2025-03-01", "end": "2025-03-31", "compare": "custom",
        "cstart": "2025-01-01", "cend": "2025-01-31", "stores": ["M1"], "dimension": "product"}})
    assert r.status_code == 201, r.text
    vid = r.json()["id"]
    assert r.json()["relative"] is False
    assert c.post(base, json={"name": "mars CONTRE janvier", "params": {}}).status_code == 409      # nom pris
    for bad in ({"periode": "last7"}, {"period": "demain"}, {"start": "2025-13-01"}, {"stores": "M1"},
                {"period": "custom"}, {"q": "x" * 121}, {"q": "a\x00b"}):
        assert c.post(base, json={"name": "mauvaise", "params": bad}).status_code == 422, bad
    assert c.post(base, json={"name": "", "params": {}}).status_code == 422
    assert c.post(base, json={"name": "<img src=x onerror=alert(1)>", "params": {}}).status_code == 201
    r = c.put(f"{base}/{vid}", json={"name": "Mars (renommée)", "params": {"period": "last28"}})
    assert r.status_code == 200 and r.json()["relative"] is True
    assert c.put(f"{base}/{'0' * 32}", json={"name": "x"}).status_code == 404
    assert c.put(f"{base}/../../etc", json={"name": "x"}).status_code == 404
    assert c.delete(f"{base}/{vid}").status_code == 204
    assert c.delete(f"{base}/{vid}").status_code == 404
    left = c.get(base).json()
    for i in range(left["limit"] - len(left["views"])):
        assert c.post(base, json={"name": f"vue {i}", "params": {"period": "last7"}}).status_code == 201
    assert c.post(base, json={"name": "de trop", "params": {}}).status_code == 409


def test_unknown_parameters_are_refused(space):
    c, sid = space["client"], space["sid"]
    for q in ({"period": "hier"}, {"compare": "x"}, {"start": "2025-1-1"}, {"measure": "marge"},
              {"grain": "heure"}, {"sort": "profit"}, {"size": 999}, {"unit": "litre"}):
        assert c.get(f"/api/spaces/{sid}/analytics/sales", params=q).status_code == 422, q
    r = c.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "custom", "start": "2025-02-01"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "date_invalide"


def test_new_version_changes_the_analysis(space):
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    c, sid = space["client"], space["sid"]
    before = _get(c, sid, period="last7")
    raw = space["raw"].copy()
    extra = raw[raw["Date"] == "2025-05-30"].copy()
    extra["Date"] = "2025-05-31"
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite", price="Prix")
    ingest(get_workspace(sid), pd.concat([raw, extra]), m, missing_days="unknown")
    after = _get(c, sid, period="last7")
    assert after["dataset_version_id"] != before["dataset_version_id"]
    assert after["data"]["end"] == "2025-05-31" and after["period"]["end"] == "2025-05-31"
