"""M03-L08-D — delta par partitions série × mois : EXACTEMENT le même résultat que la comparaison complète.

`compare` ne joint plus que les partitions dont l'empreinte diffère ; `compare_full` (algorithme L07 conservé)
sert de référence. Les cas piègent le découpage : partitions déséquilibrées, une seule série très longue,
séries nouvelles ou disparues, mois partiellement corrigés, zéros observés / jours inconnus, identifiants à
zéros initiaux. Données exclusivement synthétiques.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion import delta as dmod
from src.workspace import ingest as ingest_module

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}


def sales(start, end, stores=("M1", "M2"), products=("A1", "A2"), bump=0, bump_stores=None, seed=0):
    days = pd.date_range(start, end)
    rows = []
    for d in days:
        for s in stores:
            for p in products:
                b = bump if bump_stores is None or s in bump_stores else 0
                q = (d.dayofyear * 7 + sum(map(ord, s)) * 3 + sum(map(ord, p)) + seed) % 9 + b
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Qte": str(q)})
    return pd.DataFrame(rows)


def normalized(df: pd.DataFrame) -> pd.DataFrame:
    return ingest_module.normalize(df, MAPPING, "zero")[0]


def unbalanced() -> tuple:
    """Une série de 4 ans (partitions pleines) + 40 séries de quelques jours ; corrections dispersées."""
    long = sales("2021-01-01", "2024-12-31", stores=("L0",), products=("001",))
    short = pd.concat([sales("2024-11-25", "2024-12-03", stores=(f"S{i:02d}",), products=("0042",), seed=i)
                       for i in range(40)], ignore_index=True)
    parent = pd.concat([long, short], ignore_index=True)
    new = parent.copy()
    new.loc[new.sample(25, random_state=1).index, "Qte"] = "17"              # corrections éparses
    new = new[~new["Magasin"].eq("S07")]                                   # série absente du dépôt
    extra = sales("2025-01-01", "2025-01-10", stores=("L0", "N1"), products=("001",))
    return parent, pd.concat([new, extra], ignore_index=True)


CASES = {
    "identique": lambda: (sales("2024-01-01", "2024-06-30"), sales("2024-01-01", "2024-06-30")),
    "ajout": lambda: (sales("2024-01-01", "2024-06-30"), sales("2024-06-01", "2024-08-31")),
    "correction_partielle": lambda: (sales("2024-01-01", "2024-06-30"),
                                     sales("2024-06-01", "2024-06-30", bump=2, bump_stores={"M2"})),
    "nouvelles_series": lambda: (sales("2024-01-01", "2024-03-31"),
                                 sales("2024-01-01", "2024-03-31", stores=("M3", "M4"))),
    "desequilibre": unbalanced,
    "une_longue_serie": lambda: (sales("2015-01-01", "2024-12-31", stores=("X",), products=("Y",)),
                                 sales("2024-12-01", "2025-01-31", stores=("X",), products=("Y",), seed=1)),
}


def doc(dl) -> str:
    return json.dumps(dmod.summary(dl), sort_keys=True, allow_nan=False)


@pytest.mark.parametrize("case", sorted(CASES))
def test_partitioned_compare_equals_full_comparison(case):
    raw_parent, raw_new = CASES[case]()
    parent, new = normalized(raw_parent), normalized(raw_new)
    fast, full = dmod.compare(parent, new), dmod.compare_full(parent, new)
    assert fast.counts == full.counts
    assert fast.proposal == full.proposal and fast.unrelated == full.unrelated
    assert fast.completed == full.completed
    assert doc(fast) == doc(full)
    assert len(fast.merged) <= len(full.merged)          # seules les partitions qui diffèrent sont jointes


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("mode", ["append", "correction"])
def test_apply_with_partitioned_delta_equals_full_delta(case, mode):
    raw_parent, raw_new = CASES[case]()
    parent, new = normalized(raw_parent), normalized(raw_new)
    results = []
    for dl in (dmod.compare(parent, new), dmod.compare_full(parent, new)):
        try:
            out, stats = dmod.apply(parent, new, mode, missing_days="zero", delta=dl)
        except dmod.DeltaError as exc:
            results.append(("refus", exc.code))
            continue
        results.append((dmod.series_month_fingerprints(out), stats))
    assert results[0] == results[1]


def test_no_parent_counts_every_row_as_added():
    new = normalized(sales("2024-01-01", "2024-02-29"))
    dl = dmod.compare(None, new)
    assert dl.counts["added"] == len(new) and dl.proposal == "append"


def test_expansion_during_normalization_is_compared_after_expansion():
    """Jours manquants complétés (zéros imputés) : la comparaison porte sur la table normalisée, pas brute."""
    raw = sales("2024-01-01", "2024-03-31")
    holes = raw[~raw["Date"].str.endswith(("-05", "-06", "-07"))]
    parent, new = normalized(raw), normalized(holes)
    assert len(new) == len(parent)                       # l'expansion recrée chaque jour
    fast, full = dmod.compare(parent, new), dmod.compare_full(parent, new)
    assert fast.counts == full.counts and fast.counts["changed"] > 0
    assert doc(fast) == doc(full)


def test_check_outside_detects_a_change_hidden_in_an_untouched_partition():
    parent = normalized(sales("2024-01-01", "2024-06-30"))
    result = parent.copy()
    i = result.index[result["date"].astype(str).str.startswith("2024-02")][3]
    result.loc[i, "quantity"] = result.loc[i, "quantity"] + 1
    scope = dmod.default_scope(normalized(sales("2024-06-01", "2024-06-30")))
    with pytest.raises(dmod.DeltaError) as exc:
        dmod.check_outside(parent, result, scope, {("M1", "A1")})
    assert exc.value.code == "outside_scope_modified"
    lost = parent.drop(parent.index[parent["date"].astype(str).str.startswith("2024-03")][:1])
    with pytest.raises(dmod.DeltaError):
        dmod.check_outside(parent, lost, scope, {("M1", "A1")})


def test_check_outside_shares_its_fingerprints_with_the_caller():
    parent = normalized(sales("2024-01-01", "2024-03-31"))
    new = normalized(sales("2024-04-01", "2024-04-30"))
    cache: dict = {}
    out, _ = dmod.apply(parent, new, "append", missing_days="zero", fingerprints=cache)
    assert cache["before"] == dmod.series_month_fingerprints(parent)
    assert cache["after"] == dmod.series_month_fingerprints(out)


def test_duplicate_keys_are_refused_before_any_partitioning():
    new = normalized(sales("2024-01-01", "2024-01-31"))
    dup = pd.concat([new, new.iloc[[0]]], ignore_index=True)
    with pytest.raises(dmod.DeltaError):
        dmod.compare(new, dup)


def test_integers_beyond_double_precision_are_compared_exactly():
    big = 2 ** 53
    a = pd.DataFrame({"store_id": ["001"], "product_id": ["Épi"], "date": pd.to_datetime(["2024-01-01"]),
                      "quantity": np.array([big], dtype=object), "day_status": ["observed"]})
    b = a.copy()
    b["quantity"] = np.array([big + 1], dtype=object)
    assert dmod.compare(a, b).counts["changed"] == dmod.compare_full(a, b).counts["changed"] == 1


def test_identifiers_containing_a_nul_are_refused_before_any_grouping():
    """`pandas.groupby` coupe un texte au premier NUL : « M1\\x00 » serait confondu avec « M1 » et une série
    disparaîtrait sans trace (constaté au SHA de départ). Refus explicite avant toute normalisation."""
    raw = sales("2024-01-01", "2024-01-31")
    raw.loc[raw["Magasin"].eq("M2"), "Magasin"] = "M1\x00"
    with pytest.raises(Exception) as exc:
        normalized(raw)
    assert "caractère nul" in str(exc.value)
