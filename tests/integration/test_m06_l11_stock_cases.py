"""M06-L11 §6.2 — Quatre situations de relevé, concordance de la liste et de la fiche (données synthétiques).

Complète les recettes M05 archivées (HTTP 52/53, navigateur 42/43 : le cas « stock inconnu » n'était pas exerçable
sur leur jeu). Un espace, quatre références : relevé positif récent, relevé nul récent, aucun relevé, relevé trop
ancien (seuil publié par le calcul, `freshness_days`, aucun seuil ici). Zéro reste zéro, inconnu reste inconnu
(jamais 0), un relevé ancien reste identifiable ; la liste et la fiche disent la même chose.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests.module05.test_m05_l09_api import LAST, PRODUCTS, SETTINGS, _import, _trained_space

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

FRESH = LAST.strftime("%Y-%m-%d")
OLD = (LAST - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
CASES = {("M1", "007"): ("40", FRESH), ("M1", "A2"): ("0", FRESH), ("M2", "007"): ("12", OLD), ("M2", "A2"): None}


@pytest.fixture(scope="module")
def space(authenticated_client_factory, security_account):
    from src.serve.api import app
    c = authenticated_client_factory(app)
    sid = _trained_space(c, security_account["organization_id"], "M06 L11 relevés")
    known = LAST.strftime("%Y-%m-%dT21:00:00")
    assert c.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS).status_code == 200
    snaps = [{"effective_date": eff, "store_id": s, "product_id": p, "measure": "disponible", "quantity": q,
              "unit": "piece", "source": "caisse"} for (s, p), v in CASES.items() if v for q, eff in [v]]
    r = _import(c, sid, "stock_snapshot", snaps, known_at=known)
    assert r.status_code == 200 and r.json()["status"] == "importe", r.text
    leads = [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "nominal_days": "3"} for p in PRODUCTS]
    assert _import(c, sid, "lead_time", leads, known_at=known).status_code == 200
    r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    assert r.status_code == 200, r.text
    return c, sid


def test_four_snapshot_cases_list_and_item_agree(space):
    c, sid = space
    rows = {(r["store_id"], r["product_id"]): r
            for r in c.get(f"/api/spaces/{sid}/inventory/items", params={"size": 200}).json()["rows"]}
    assert set(CASES) <= set(rows)
    expect = {("M1", "007"): (40.0, "utilisable"), ("M1", "A2"): (0.0, "utilisable"),
              ("M2", "007"): (12.0, "ancien"), ("M2", "A2"): (None, "inconnu")}
    for key, (avail, fresh) in expect.items():
        row = rows[key]
        one = c.get(f"/api/spaces/{sid}/inventory/items/{key[0]}/{key[1]}").json()["item"]
        assert row["available"] == avail and one["available"] == avail, key          # 0 reste 0, inconnu reste None
        assert row["stock_freshness"] == fresh and one["stock_freshness"] == fresh, key
        assert ("rupture" in row["flags"]) == (avail == 0.0), key                    # seul le zéro déclaré est une rupture
        assert row["flags"] == one["flags"], key
    # filtres de la file : chaque état de relevé est retrouvable, l'inconnu n'est jamais compté comme zéro
    for fresh, keys in (("inconnu", {("M2", "A2")}), ("ancien", {("M2", "007")})):
        got = c.get(f"/api/spaces/{sid}/inventory/items", params={"fresh": fresh, "size": 200}).json()["rows"]
        assert {(r["store_id"], r["product_id"]) for r in got} == keys
    rupt = c.get(f"/api/spaces/{sid}/inventory/items", params={"flag": "rupture", "size": 200}).json()["rows"]
    assert {(r["store_id"], r["product_id"]) for r in rupt} == {("M1", "A2")}
