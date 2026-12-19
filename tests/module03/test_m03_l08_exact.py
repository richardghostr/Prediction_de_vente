"""M03-L08 — factorisation exacte : deux textes ne partagent un code que s'ils sont identiques (NUL compris).

`pandas.factorize` coupe une chaîne à son premier NUL (« a\\x00 » == « a ») ; `src.ingestion.exact.factorize`
rend le même résultat que pandas sans cette confusion. Données synthétiques."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingestion import exact, ids, reader

VALUES = ["a\x00", "a", None, "", "\x00NA", "a\x00b", "\x01", "\x01\x02", "\x00", "a", "é\x00", np.nan]


def decoded(codes, uniques):
    return [None if c < 0 else uniques[c] for c in codes]


@pytest.mark.parametrize("sentinel", [True, False])
@pytest.mark.parametrize("sort", [True, False])
def test_codes_follow_exact_python_equality(sentinel, sort):
    arr = np.array(VALUES, dtype=object)
    codes, uniques = exact.factorize(arr, sort=sort, use_na_sentinel=sentinel)
    out = decoded(codes, uniques)
    for v, w in zip(VALUES, out):
        if isinstance(v, str):
            assert w == v and type(w) is str
        else:
            assert (w is None) if sentinel else pd.isna(w)
    strings = [u for u in uniques if isinstance(u, str)]
    assert len(strings) == len(set(strings)) == len({v for v in VALUES if isinstance(v, str)})
    if sort:
        assert strings == sorted(strings)


def test_without_nul_the_result_is_exactly_pandas():
    s = pd.Series(["b", "a", None, "b", "007", "7"])
    for sort in (True, False):
        c1, u1 = exact.factorize(s, sort=sort)
        c2, u2 = pd.factorize(s, sort=sort)
        assert c1.tolist() == c2.tolist() and list(u1) == list(u2) and type(u1) is type(u2)


def test_series_input_keeps_an_index_of_uniques():
    codes, uniques = exact.factorize(pd.Series(["a\x00", "a"]))
    assert isinstance(uniques, pd.Index) and list(uniques) == ["a\x00", "a"] and codes.tolist() == [0, 1]


def test_column_builder_never_merges_texts_that_differ_after_a_nul():
    b = reader.ColumnBuilder(["store_id"])
    b.add(pd.DataFrame({"store_id": ["a", "a\x00", "a\x00b"]}, dtype=object))
    b.add(pd.DataFrame({"store_id": ["a\x00b", "a"]}, dtype=object))
    assert b.frame()["store_id"].tolist() == ["a", "a\x00", "a\x00b", "a\x00b", "a"]


def test_fingerprint_distinguishes_texts_that_differ_after_a_nul():
    base = {"store_id": ["a"], "product_id": ["p"], "date": ["2024-01-01"]}
    assert ids.canonical_fingerprint(pd.DataFrame(base)) != \
        ids.canonical_fingerprint(pd.DataFrame({**base, "store_id": ["a\x00"]}))


def test_csv_with_a_nul_character_is_refused_with_its_line(tmp_path):
    path = tmp_path / "ventes.csv"
    path.write_bytes(b"date;magasin;produit;qte\n" + b"2024-01-01;M1;A;1\n" * 2000 + b"2024-01-02;M1\x00;A;2\n")
    with pytest.raises(reader.ReadError) as exc:
        reader.scan_csv(path)
    assert exc.value.diagnostic.code == "csv.nul_character" and exc.value.diagnostic.line == 2002
