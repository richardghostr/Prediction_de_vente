"""M03-L05 — propriétés de l'assemblage sur des jeux aléatoires à graines fixes :
une dimension ne multiplie jamais les ventes ; une cardinalité interdite est refusée avant jointure ; l'ordre des
fichiers ne change pas la décision ; aucun identifiant n'est fusionné ; les sommes sont conservées ; aucun
rapprochement n'est appliqué en silence."""
from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.ingestion.assembly import cardinality as card
from src.ingestion.assembly import conservation
from src.workspace import assemble as asm

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
SEEDS = range(12)
CODES = ["00123", "123", "ABC-001", "ABC001", "abc001", "ÉTÉ", "ETE", "茶", "P 1", "P1", "x" * 120, "a;b|c"]


def _random_case(seed):
    rng = np.random.default_rng(seed)
    n_files = int(rng.integers(1, 4))
    products = list(rng.choice(CODES, size=int(rng.integers(2, 6)), replace=False))
    dates = pd.date_range("2024-01-01", periods=150).strftime("%Y-%m-%d")
    tables, total = [], Decimal(0)
    for k in range(n_files):
        start = 150 * k                                   # fichiers disjoints : aucune décision nécessaire
        rows = []
        for d in pd.date_range("2024-01-01", periods=150 * n_files)[start:start + 150].strftime("%Y-%m-%d"):
            for p in products:
                q = int(rng.integers(0, 50)) / int(rng.choice([1, 10, 100]))
                total += Decimal(str(q))
                rows.append([d, "M1", p, str(q)])
        tables.append(asm.Table(f"t{k}", f"ventes_{k}.csv", pd.DataFrame(rows, columns=["date", "magasin", "produit",
                                                                                         "qte"])))
    dup = products[0]                                     # catalogue avec une clé en double contradictoire
    cat = pd.DataFrame({"produit": products + [dup], "libelle": [f"L{i}" for i in range(len(products))] + ["Autre"]})
    tables.append(asm.Table(f"t{n_files}", "articles.csv", cat))
    del dates
    return tables, products, total


@pytest.mark.parametrize("seed", SEEDS)
def test_dimensions_never_multiply_sales_and_sums_are_conserved(seed):
    tables, products, total = _random_case(seed)
    out, rep = asm.assemble(tables)
    n_sales = sum(len(t.df) for t in tables if t.name.startswith("ventes"))
    assert len(out) == n_sales
    assert set(out["product_id"]) == set(products)                          # aucun identifiant fusionné
    s = rep["conservation"]["summary"]["quantity_out"]["non précisée"]
    assert s["status"] == "exact" and Decimal(s["sum"]) == total
    assert rep["conservation"]["complete"]
    assert not [c for c in rep["conflicts"] if c["kind"] == "id_link" and c["effective"] == "link"]


@pytest.mark.parametrize("seed", SEEDS)
def test_file_order_never_changes_the_result(seed):
    tables, _, _ = _random_case(seed)
    o1, r1 = asm.assemble(tables)
    rev = [asm.Table(f"t{i}", t.name, t.df) for i, t in enumerate(reversed(tables))]
    o2, r2 = asm.assemble(rev)
    pd.testing.assert_frame_equal(o1, o2)
    assert [q["id"] for q in r1["questions"]] == [q["id"] for q in r2["questions"]]


@pytest.mark.parametrize("seed", SEEDS)
def test_forbidden_cardinality_is_refused_before_the_join(seed):
    rng = np.random.default_rng(seed)
    left = pd.DataFrame({"k": rng.integers(0, 20, 200).astype(str)})
    right = pd.DataFrame({"k": rng.integers(0, 20, 40).astype(str), "v": rng.integers(0, 9, 40)})
    if right["k"].duplicated().any():
        with pytest.raises(card.CardinalityError):
            card.lookup(left, right, ["k"], ["v"])
    uniq = right.drop_duplicates("k")
    got = card.lookup(left, uniq, ["k"], ["v"])
    assert len(got) == len(left) and got.index.equals(left.index)
    expected = card.estimated_rows(left, right, ["k"])
    assert expected == int(left.merge(right, on="k").shape[0])               # estimation exacte, sans explosion


def test_exact_sums_do_not_drift():
    s = pd.Series([0.1] * 10 + [0.2] * 5)
    assert conservation.exact_sum(s) == {"sum": "2", "status": "exact", "values": 15}
    big = pd.Series([2.0 ** 60, 1.0])
    assert conservation.exact_sum(big)["status"] == "approximate"
