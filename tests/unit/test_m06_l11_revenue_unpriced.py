"""M06-L11 §3 (UX-133) : une population dont TOUTES les ventes sont sans prix n'a pas de chiffre d'affaires connu.

Défaut observé sur le scénario chiffré (`controle_ca_m06_l11.py`) : la famille « Tomates » (aucun prix fourni) était
publiée à 0,00 € (« partiel ») avec une variation « calculée » de 0 %, comme si le CA était nul. Un CA connu de 0 ne
doit résulter que de ventes valorisées ; sans aucune vente valorisée, le CA est inconnu (jamais 0).
"""
import json

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
START, DAYS = pd.Timestamp("2025-01-01"), 150
PERIOD = {"period": "custom", "start": "2025-04-01", "end": "2025-04-30", "measure": "revenue"}


def _raw() -> pd.DataFrame:
    rng = np.random.default_rng(6411)                # graine de test (hors graines réservées)
    rows = []
    for d in pd.date_range(START, periods=DAYS):
        for p, price in (("PRIX", "2.50"), ("SANSPRIX", "")):
            rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": "M1", "Produit": p,
                         "Quantite": str(int(rng.poisson(5)) + 1), "Unite": "piece", "Prix": price, "Devise": "EUR"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def space(authenticated_client_factory, security_account):
    from src.serve.api import app
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    c = authenticated_client_factory(app)
    r = c.post("/api/spaces", json={"name": "M06 L11 CA sans prix", "organization_id": security_account["organization_id"]})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    raw = _raw()
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite", price="Prix")
    ingest(get_workspace(sid), raw, m, missing_days="unknown")
    return c, sid, raw


def _get(c, sid, **q):
    r = c.get(f"/api/spaces/{sid}/analytics/sales", params={**PERIOD, **q})
    assert r.status_code == 200, r.text
    return json.loads(r.text)


def test_unpriced_row_has_unknown_revenue_not_zero(space):
    c, sid, raw = space
    d = _get(c, sid, dimension="product")
    rows = {r["key"]: r for r in d["table"]["rows"]}
    assert rows["SANSPRIX"]["current"] is None and rows["SANSPRIX"]["reference"] is None
    assert rows["SANSPRIX"]["variation"]["abs"] is None and rows["SANSPRIX"]["variation"]["pct"] is None
    assert rows["SANSPRIX"]["partial"] is True
    mar = raw[(raw.Date >= "2025-04-01") & (raw.Date <= "2025-04-30") & (raw.Produit == "PRIX")]
    assert rows["PRIX"]["current"] == pytest.approx(float(mar.Quantite.astype(int).sum()) * 2.5)


def test_total_of_an_unpriced_population_is_unknown(space):
    c, sid, _ = space
    k = next(x for x in _get(c, sid, product="SANSPRIX")["kpis"] if x["id"] == "revenue")["current"]
    assert k["value"] is None and k["status"] == "inconnu" and k["priced_share"] == 0
    k = next(x for x in _get(c, sid)["kpis"] if x["id"] == "revenue")["current"]
    assert k["value"] is not None and k["status"] == "partiel"          # le reste du périmètre est connu
