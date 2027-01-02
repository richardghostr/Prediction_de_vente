"""M06-L07 : protections M02 des lectures de présentation de l'univers Prévoir (`/forecasts/overview`, `/card`,
`/issued`) — session obligatoire, isolation entre organisations, lecteur autorisé à lire, bornes des paramètres
(horizon 90 jours refusé, valeurs trop longues refusées), aucune erreur 500 sur des codes spéciaux. Le contenu des
réponses est vérifié sur un espace entraîné par `tests/integration/test_m06_l07_forecast_view.py`."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
PASS = "member passphrase for M06 L07 tests"
SEED = 6402                                  # graine d'interface M06 (hors graines réservées)
ROUTES = ("overview", "card", "issued")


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


@pytest.fixture(scope="module")
def space(authenticated_client_factory, security_account):
    from src.security import auth
    from src.serve.api import app
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    client = authenticated_client_factory(app)
    org = security_account["organization_id"]
    r = client.post("/api/spaces", json={"name": "M06 L07 prévoir", "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    rng = np.random.default_rng(SEED)
    raw = pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p, "Quantite": str(int(rng.poisson(3)))}
                        for d in pd.date_range("2025-01-01", periods=150) for s in ("M1", "M2") for p in ("A", "<b>B</b>")])
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    ingest(get_workspace(sid), raw, m, missing_days="unknown")
    return {"client": client, "sid": sid, "org": org, "security": security_account,
            "other_org": auth.create_organization("M06 L07 autre organisation")}


def _url(sid, route, **q):
    base = {"overview": {"horizon": 7}, "card": {"store": "M1", "product": "A", "horizon": 7}, "issued": {"limit": 5}}[route]
    return f"/api/spaces/{sid}/forecasts/{route}", {**base, **q}


def test_session_required():
    from src.serve.api import app
    anon = TestClient(app)
    for route in ROUTES:
        url, q = _url("nimporte", route)
        assert anon.get(url, params=q).status_code == 401


def test_other_organization_never_reads(space):
    other = _member(space["security"], space["other_org"], "m06-l07-autre@example.invalid", "org_admin")
    for route in ROUTES:
        url, q = _url(space["sid"], route)
        r = other.get(url, params=q)
        assert r.status_code in (403, 404), (route, r.status_code)
        assert "M1" not in r.text and "<b>B</b>" not in r.text          # aucune donnée de l'autre organisation


def test_viewer_is_not_refused_for_reading(space):
    viewer = _member(space["security"], space["org"], "m06-l07-lecteur@example.invalid", "viewer")
    for route in ROUTES:
        url, q = _url(space["sid"], route)
        r = viewer.get(url, params=q)
        assert r.status_code != 403 and r.status_code < 500, (route, r.status_code, r.text[:200])


def test_parameters_are_bounded_and_special_codes_never_crash(space):
    c, sid = space["client"], space["sid"]
    url, q = _url(sid, "overview", horizon=90)
    assert c.get(url, params=q).status_code == 422                       # 90 jours : non servi
    url, q = _url(sid, "issued", limit=101)
    assert c.get(url, params=q).status_code == 422
    url, q = _url(sid, "card", store="M" * 201)
    assert c.get(url, params=q).status_code == 422
    for store, product in (("M1", "<b>B</b>"), ("M1|x", "A"), ("../M1", "A"), ("M1", "é\u202e")):
        url, q = _url(sid, "card", store=store, product=product)
        assert c.get(url, params=q).status_code < 500, (store, product)
