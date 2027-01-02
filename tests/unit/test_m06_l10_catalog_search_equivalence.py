"""M06-L10-H (UX-92) : l'optimisation de `listing` (masques calculés une fois) rend EXACTEMENT les mêmes résultats
que le calcul de référence (filtre refait pour la liste et pour chaque facette), sur un référentiel généré (graine
fixe 20270101) : mêmes lignes, même ordre, mêmes totaux, mêmes facettes."""
import types

import numpy as np
import pandas as pd
import pytest

from src.catalog import contract as C
from src.catalog import query as Q

SEED = 20270101


def _table(n=3000):
    rng = np.random.default_rng(SEED)
    def pick(vals, p_none):
        return [None if rng.random() < p_none else vals[rng.integers(len(vals))] for _ in range(n)]
    t = pd.DataFrame({"product_id": [f"R{i:05d}" for i in range(n)],
                      "label": pick([f"Article {k}" for k in range(50)], 0.1),
                      "department": pick(["Frais", "Sec", "Liquides"], 0.2), "aisle": pick([f"gamme {k}" for k in range(12)], 0.15),
                      "family": pick(["A", "B", "C", "D"], 0.3), "subfamily": [None] * n, "category": pick(["x", "y"], 0.5),
                      "brand": pick(["Marque 1", "Marque 2", "Kora"], 0.25)})
    t["in_catalog"] = rng.random(n) < 0.9
    t["sold"] = rng.random(n) < 0.7
    t["stores"] = np.where(t["sold"], rng.integers(1, 9, n), 0).astype(np.int64)
    t["sales_label"] = [None] * n
    for c in C.FIELDS[1:]:
        t[c] = t[c].astype(object).where(t[c].notna(), None)
    t["_hay"] = (t["product_id"] + "\x1f" + t["label"].fillna("") + "\x1f\x1f" + t["brand"].fillna("")).str.casefold()
    return t


def _reference(t, q, filters, status):
    """Calcul de référence = code L09-BIS (un filtre complet par appel)."""
    def filt(flt):
        m = np.ones(len(t), dtype=bool)
        if q:
            m &= t["_hay"].str.contains(str(q).strip().casefold(), regex=False).to_numpy()
        for dim, values in flt.items():
            want = set(values)
            hit = t[dim].isin(want - {C.UNCLASSIFIED}).to_numpy()
            if C.UNCLASSIFIED in want:
                hit |= t[dim].isna().to_numpy()
            m &= hit
        if status == "not_sold":
            m &= (t["in_catalog"] & ~t["sold"]).to_numpy()
        elif status == "unclassified":
            m &= (t["sold"] & ~t["in_catalog"]).to_numpy()
        return t[m]
    f = filt(filters)
    dims = Q.available_dimensions(t[t["in_catalog"]])
    facets = {}
    for d in dims:
        vc = filt({k: v for k, v in filters.items() if k != d})[d].fillna(C.UNCLASSIFIED).value_counts()
        facets[d] = sorted((str(k), int(n)) for k, n in vc.items())
    return list(f["product_id"]), facets


CASES = [("", {}, "all"), ("article 1", {}, "all"), ("r000", {"family": ["A"]}, "all"),
         ("marque", {"aisle": ["gamme 3", C.UNCLASSIFIED], "brand": ["Kora"]}, "all"),
         ("kora", {"family": [C.UNCLASSIFIED]}, "not_sold"), ("zzz", {"department": ["Sec"]}, "all"),
         ("", {"department": ["Frais"], "family": ["B", "C"]}, "unclassified")]


@pytest.mark.parametrize("q,filters,status", CASES)
def test_listing_is_exactly_the_reference(monkeypatch, q, filters, status):
    t = _table()
    monkeypatch.setattr(Q, "joined", lambda ws, version=None: (t, None, {}, None))
    ws = types.SimpleNamespace(path=".")
    codes, facets = _reference(t, q, filters, status)
    got, page = [], 1
    while True:
        r = Q.listing(ws, q=q or None, filters=filters, status=status, page=page, size=200)
        got += [x["product_id"] for x in r["rows"]]
        if page >= r["pages"]:
            break
        page += 1
    assert got == codes and r["total"] == len(codes)
    assert {d: sorted((v["value"], v["count"]) for v in f["values"]) for d, f in r["facets"].items()} == facets
