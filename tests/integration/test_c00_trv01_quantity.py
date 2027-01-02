"""C00 / TRV-01 — une fermeture déclarée change une quantité PROPOSÉE (niveau B, simulation conditionnelle).

80 séries synthétiques sur 560 jours : assez d'historique pour que le quantile soit étalonné par les règles M05
existantes. Aucun seuil modifié, aucun niveau forcé. Sans la correction, l'ancien jeu était resservi « à jour » avec
ses anciennes quantités.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import tests.module05.test_m05_l09_api as base
from src.inventory import recommend as R
from src.workspace.store import get_workspace

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
START, DAYS = pd.Timestamp("2023-01-02"), 560
PRODUCTS = ("007",) + tuple(f"P{i:02d}" for i in range(39))


def _sales() -> pd.DataFrame:
    rng = np.random.default_rng(base.SEED)
    return pd.DataFrame([
        {"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p, "Unite": "piece",
         "Quantite": str(int(rng.poisson((30 if p == "007" else 18) * (1.3 if d.dayofweek >= 4 else 1.0))))}
        for s in base.STORES for p in PRODUCTS for d in pd.date_range(START, periods=DAYS)])


@pytest.fixture(scope="module")
def population():
    last = START + pd.Timedelta(days=DAYS - 1)
    with pytest.MonkeyPatch.context() as mp:
        for name, value in {"START": START, "DAYS": DAYS, "PRODUCTS": PRODUCTS, "LAST": last,
                            "EFF": last.strftime("%Y-%m-%d"), "_sales": _sales}.items():
            mp.setattr(base, name, value)
        yield


@pytest.fixture(scope="module")
def env(population, authenticated_client_factory, security_account):
    return base.env.__wrapped__(authenticated_client_factory, security_account)


@pytest.fixture(scope="module")
def stocked(env):
    return base.stocked.__wrapped__(env)


def test_declared_closure_changes_a_proposed_quantity(stocked):
    ws = get_workspace(stocked["sid"])

    def compute():
        head = R.compute(ws, organization_id=stocked["org"], actor="test")
        doc = R.load(ws.path, head["set_id"])
        return doc, {(r["store_id"], r["product_id"]): (r["level"], r["quantities"]["proposal"])
                     for r in doc["recommendations"]}
    doc, before = compute()
    entry = {"kind": "weekly_closed", "weekdays": [6], "known_since": "2022-01-01", "source": "test"}
    r = stocked["client"].put(f"/api/spaces/{stocked['sid']}/calendar",
                              json={"calendar": {"version": 1, "entries": [entry]}})
    assert r.status_code == 200, r.text
    assert R.staleness(ws, doc)["stale"]
    _, after = compute()
    assert {lv for lv, _ in (*before.values(), *after.values())} == {"B"}      # jamais présenté comme niveau A
    changed = {k: (before[k][1], after[k][1]) for k in before if before[k][1] != after[k][1]}
    assert changed and all(a is not None and b is not None for a, b in changed.values()), changed
    print("quantités modifiées :", len(changed), "sur", len(before), dict(list(changed.items())[:3]))
