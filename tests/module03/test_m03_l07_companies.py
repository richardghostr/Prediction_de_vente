"""M03-L07 — entreprises synthétiques BZ et suivantes (imports sur plusieurs années).

Valeurs attendues construites ici, indépendamment du moteur : quantités par formule (`q`), sommes pandas
sur les lignes brutes, ensembles de mois attendus écrits à la main. Les autres entreprises L07 (mensuel sur
deux ans, Unicode, réapparition, concurrence, pannes…) sont couvertes par `test_m03_l07_incremental.py`
(correspondance dans RAPPORT_L07.md §14).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)

from src.workspace import versions
from src.workspace.ingest import ImportDecisionRequired, ingest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
M = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
     "price": None, "on_promo": None, "stock": None}


def q(d: pd.Timestamp, s: str, p: str) -> int:
    return (d.toordinal() * 3 + len(s) * 5 + sum(map(ord, p))) % 11 + 1


def rows(start, end, stores, products, bump=0, price=None):
    out = []
    for d in pd.date_range(start, end):
        for s in stores:
            for p in products:
                r = {"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Qte": str(q(d, s, p) + bump)}
                if price is not None:
                    r["Prix"] = price[s]
                    r["Devise"] = "XOF" if s.startswith("DK") else "EUR"
                out.append(r)
    return pd.DataFrame(out)


def imp(ws, df, mapping=M, **kw):
    kw.setdefault("missing_days", "zero")
    kw.setdefault("holidays", "none")
    return ingest(ws, df, mapping, upload_name="ventes.csv", upload_bytes=df.to_csv(index=False).encode(), **kw)


def total(ws) -> int:
    return int(sum(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")["quantity"].sum()
                   for s in ("train", "validation", "test")))


def months_changed(ws, a, b):
    fa = json.loads(versions.read_version_file(ws.path, a, "metadata/series_month_fingerprints.json.gz"))
    fb = json.loads(versions.read_version_file(ws.path, b, "metadata/series_month_fingerprints.json.gz"))
    return sorted({m for s in fa for m in fa[s] if fa[s][m] != fb.get(s, {}).get(m)})


def test_ca_correction_in_the_middle_of_a_three_year_history(new_ws):
    """CA : 3 ans, 3 magasins ; correction de mars 2023 seulement."""
    ws = new_ws("CA")
    st, pr = ("N1", "N2", "N3"), ("P1", "P2")
    full = rows("2022-01-01", "2024-12-31", st, pr)
    v1 = imp(ws, full)["dataset_version_id"]
    fix = rows("2023-03-01", "2023-03-31", st, pr, bump=4)
    with pytest.raises(ImportDecisionRequired) as err:
        imp(ws, fix)
    r = imp(ws, fix, mode="correction", correction=err.value.payload["proposed_scope"], confirm=True)
    assert total(ws) == full["Qte"].astype(int).sum() + 4 * len(fix)
    assert months_changed(ws, v1, r["dataset_version_id"]) == ["2023-03"]
    assert r["applied"]["replaced"] == len(fix) and r["applied"]["removed"] == 0


def test_cc_several_stores_with_prices_in_two_currencies_append_keeps_each_store(new_ws):
    """CC : magasins en EUR et en XOF (prix observés, devise en colonne non utilisée) ; ajout mensuel."""
    ws = new_ws("CC")
    price = {"FR1": "2.50", "DK1": "1500"}
    mp = {**M, "price": "Prix"}
    h1 = rows("2024-01-01", "2024-06-30", tuple(price), ("P1",), price=price)
    h2 = rows("2024-07-01", "2024-07-31", tuple(price), ("P1",), price=price)
    imp(ws, h1, mp)
    r = imp(ws, h2, mp)
    assert r["mode"] == "append" and total(ws) == h1["Qte"].astype(int).sum() + h2["Qte"].astype(int).sum()
    # un prix changé sur DK1 seulement est une différence de données : jamais appliqué en silence
    h2b = h2.copy()
    h2b.loc[h2b["Magasin"] == "DK1", "Prix"] = "1600"
    with pytest.raises(ImportDecisionRequired) as err:
        imp(ws, h2b, mp)
    assert err.value.payload["delta"]["attributes_changed"] == {"price_observed": 31}
    assert {x["store_id"] for x in err.value.payload["delta"]["changes_by_store_month"]} == {"DK1"}


def test_ce_technical_duplicate_file_versus_identical_legitimate_tickets(new_ws):
    """CE : le même fichier déposé deux fois (doublon technique) ne double rien ; deux tickets identiques
    du même jour dans le fichier (transactions légitimes) sont additionnés."""
    ws = new_ws("CE")
    base = rows("2024-01-01", "2024-06-30", ("E1",), ("P1", "P2"))
    tickets = pd.concat([base, base[base["Date"] == "2024-03-15"]], ignore_index=True)   # 2 tickets ce jour
    v1 = imp(ws, tickets)["dataset_version_id"]
    expected = base["Qte"].astype(int).sum() + base[base["Date"] == "2024-03-15"]["Qte"].astype(int).sum()
    assert total(ws) == expected
    again = imp(ws, tickets)
    assert again["outcome"] == "unchanged" and again["dataset_version_id"] == v1 and total(ws) == expected
    assert versions.version_ids(ws.path) == [v1]
