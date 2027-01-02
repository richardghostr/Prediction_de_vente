"""M06-L07-A : une absence d'observation n'est jamais une baisse commerciale (contrat d'analyse 1.1).

Cas calculés à la main : 42 → inconnu, 42 → zéro observé, inconnu → 42, zéro observé → 42, 42 → aucune ligne,
produit vendu dans plusieurs magasins dont une partie devient inconnue, observations partielles, unités et devises
différentes, période incomplète ; réconciliation des totaux connus et décomposition prix-volume avec résidu."""
import datetime as dt
import json

import pytest

from src.analytics import sales as A
from tests.unit.test_m06_l06_sales_analytics import D0, _data, _kpi, _rows, _u, use  # noqa: F401

W = dt.timedelta(days=7)


def _two(store, product, ref, cur, price=1):
    """`ref` / `cur` : quantité par jour (6 par semaine), « unk » = jours inconnus, « none » = aucune ligne."""
    out = []
    for start, v in ((D0, ref), (D0 + W, cur)):
        if v == "none":
            continue
        if v == "unk":
            out += _rows(store, product, start, 7, None, status="unknown")
        elif v == 0:
            out += _rows(store, product, start, 7, 0, status="explicit_zero", price=price)
        else:
            out += _rows(store, product, start, 7, v, price=price)
    return out


def _an(**kw):
    return A.analyze(None, period="last7", compare="previous", size=200, **kw)


def _row(r, key):
    return next(x for x in r["table"]["rows"] if x["key"] == key)


def test_fin01_42_to_unknown_is_not_a_decline(use):
    # A : 10/j → 12/j (comparable, +14) ; FIN-01 : 6/j (42) → jours inconnus
    rows = _two("M1", "A", 10, 12) + _two("M1", "FIN-01", 6, "unk")
    use(_data(rows, [_u("M1", "A"), _u("M1", "FIN-01")]))
    r = _an()
    c = r["contributions"]
    assert [x["key"] for x in c["negative"]] == []                  # aucune « plus forte baisse » inventée
    assert [x["key"] for x in c["positive"]] == ["A"]
    assert c["by_class"] == {"comparable": 14.0, "nouvelle": 0.0, "absente": 0.0, "non_comparable": -42.0}
    assert c["total_delta"] == 84 - 112 and c["reconciled"]         # totaux connus : 84 contre 70 + 42
    fin = _row(r, "FIN-01")
    assert fin["status"] == "actuelle_inconnue" and fin["current"] is None and fin["reference"] == 42
    assert fin["variation"]["abs"] is None and fin["variation"]["pct_reason"] == "non_comparable"
    assert r["perimeter"]["actuelle_inconnue"] == 1 and r["perimeter"]["non_comparable"] == 1
    # classement « baisse » : FIN-01 n'est pas classé comme une baisse (bloc inconnu, en fin de liste)
    r2 = _an(sort="baisse")
    assert [x["key"] for x in r2["table"]["rows"]] == ["A", "FIN-01"]


def test_42_to_observed_zero_is_a_real_decline(use):
    rows = _two("M1", "A", 10, 12) + _two("M1", "FIN-01", 6, 0)
    use(_data(rows, [_u("M1", "A"), _u("M1", "FIN-01")]))
    r = _an()
    c = r["contributions"]
    assert [x["key"] for x in c["negative"]] == ["FIN-01"] and c["negative"][0]["delta"] == -42
    fin = _row(r, "FIN-01")
    assert fin["status"] == "comparable" and fin["variation"]["abs"] == -42 and fin["variation"]["pct"] == -100
    assert c["by_class"]["comparable"] == 14 - 42 and c["by_class"]["non_comparable"] == 0


def test_unknown_to_42_and_zero_to_42(use):
    rows = _two("M1", "U", "unk", 6) + _two("M1", "Z", 0, 6) + _two("M1", "N", "none", 6)
    use(_data(rows, [_u("M1", p) for p in ("U", "Z", "N")]))
    r = _an()
    c = r["contributions"]
    assert [x["key"] for x in c["positive"]] == ["Z"]               # seul Z (zéro observé → 42) est une hausse
    assert _row(r, "Z")["variation"]["abs"] == 42 and _row(r, "Z")["variation"]["pct"] is None   # référence nulle
    assert _row(r, "U")["status"] == "reference_inconnue" and _row(r, "U")["variation"]["abs"] is None
    assert _row(r, "N")["status"] == "nouvelle" and _row(r, "N")["variation"]["abs"] is None
    assert c["by_class"] == {"comparable": 42.0, "nouvelle": 42.0, "absente": 0.0, "non_comparable": 42.0}
    assert c["reconciled"] and c["total_delta"] == 126


def test_absent_reference_has_no_line_in_period(use):
    rows = _two("M1", "A", 10, 10) + _two("M1", "GONE", 6, "none")
    use(_data(rows, [_u("M1", "A"), _u("M1", "GONE")]))
    r = _an()
    assert _row(r, "GONE")["status"] == "absente" and r["contributions"]["negative"] == []
    assert r["contributions"]["by_class"]["absente"] == -42 and r["contributions"]["reconciled"]


def test_product_in_several_stores_partially_unknown(use):
    # P : M1 10 → 8 (comparable, −14) ; M2 6 → inconnu (non comparable, −42 sur les totaux connus)
    rows = _two("M1", "P", 10, 8) + _two("M2", "P", 6, "unk")
    use(_data(rows, [_u("M1", "P"), _u("M2", "P")]))
    r = _an()
    c = r["contributions"]
    assert len(c["negative"]) == 1 and c["negative"][0]["delta"] == -14          # jamais −56
    assert c["negative"][0]["non_comparable_series"] == 1
    p = _row(r, "P")
    assert p["status"] == "partiellement_comparable" and p["comparable_series"] == 1
    assert p["variation"]["abs"] == -14 and p["variation_scope"] == "comparable"
    assert p["current"] == 56 and p["reference"] == 112                           # totaux connus, publiés tels quels
    assert c["by_class"]["non_comparable"] == -42 and c["reconciled"]
    # par série : M2 / P reste non comparable
    rs = A.analyze(None, period="last7", compare="previous", dimension="series", size=200)
    assert _row(rs, "M2 / P")["status"] == "actuelle_inconnue"


def test_partial_observations_in_both_periods_stay_comparable_and_partial(use):
    st = lambda i: "unknown" if i in (2, 9) else "observed"                      # noqa: E731
    rows = _rows("M1", "A", D0, 14, lambda i: None if i in (2, 9) else 10, status=st, price=1)
    use(_data(rows, [_u("M1", "A")]))
    r = _an()
    a = _row(r, "A")
    assert a["status"] == "comparable" and a["partial"] and a["variation"]["abs"] == 0
    assert _kpi(r, "quantity")["current"]["status"] == "partiel"


def test_units_and_currencies_never_mixed_in_rankings(use):
    rows = _two("M1", "KG", 10, 20) + _two("M1", "PC", 10, 5)
    use(_data(rows, [_u("M1", "KG", unit="kg", currency="EUR"), _u("M1", "PC", unit="piece", currency="USD")]))
    r = _an(unit="kg")
    assert [x["key"] for x in r["contributions"]["positive"]] == ["KG"] and r["contributions"]["negative"] == []
    rv = _an(measure="revenue", currency="USD")
    assert [x["key"] for x in rv["contributions"]["negative"]] == ["PC"] and rv["contributions"]["positive"] == []


def test_incomplete_period_keeps_identities(use):
    # données jusqu'au 12 : période courante de 7 jours qui déborde (hors historique) → statut partiel déclaré
    rows = _rows("M1", "A", D0, 12, 10, price=1)
    use(_data(rows, [_u("M1", "A")]))
    r = A.analyze(None, period="custom", start="2025-01-08", end="2025-01-14", compare="previous", size=200)
    q = _kpi(r, "quantity")
    assert q["current"]["status"] == "partiel" and q["current"]["out_of_history_days"] == 2
    assert r["contributions"]["reconciled"]


def test_price_volume_residual_when_price_unknown_in_one_period(use):
    # A : prix observé partout (décomposable) ; B : prix inconnu sur la période seulement
    rows = _two("M1", "A", 10, 12, price=2)
    rows += _rows("M1", "B", D0, 7, 5, price=3) + _rows("M1", "B", D0 + W, 7, 5, price=lambda i: None if i < 3 else 3)
    use(_data(rows, [_u("M1", "A"), _u("M1", "B")]))
    pv = _an(measure="revenue")["price_volume"]
    assert pv["volume"] == 28 and pv["price"] == 0 and pv["total_known"] == 28 and pv["reconciled"]
    # B : 105 sur la référence ; 4 jours à prix connu sur la période = 60 → résidu non attribuable −45
    assert pv["available"] == {"current": 168 + 60, "reference": 140 + 105, "delta": 228 - 245}
    assert pv["residual_unattributable"] == -45 and pv["reconciled_available"]
    assert pv["series"]["unknown_price"] == 1 and not pv["complete"]


def test_property_reconciliations_hold_with_random_perimeters(use):
    import numpy as np
    rng = np.random.default_rng(6402)
    rows = []
    for s in ("M1", "M2"):
        for p in range(15):
            ref, cur = (rng.choice(["unk", "none", 0, 3, 6], p=[.15, .15, .1, .3, .3]) for _ in range(2))
            ref = ref if ref in ("unk", "none") else int(ref)
            cur = cur if cur in ("unk", "none") else int(cur)
            rows += _two(s, f"P{p:02d}", ref, cur, price=float(rng.choice([1.0, 2.0])))
    if not rows:
        return
    use(_data(rows, [_u(s, f"P{p:02d}") for s in ("M1", "M2") for p in range(15)]))
    for measure in ("quantity", "revenue"):
        for dim in ("product", "store", "series"):
            r = A.analyze(None, period="last7", compare="previous", measure=measure, dimension=dim, size=200)
            json.dumps(r, allow_nan=False)
            c = r["contributions"]
            assert c["reconciled"]
            assert sum(c["by_class"].values()) == pytest.approx(c["total_delta"])
            ranked = sum(x["delta"] for x in c["positive"] + c["negative"]) + c["others"]
            assert ranked == pytest.approx(c["by_class"]["comparable"])
            for x in r["table"]["rows"]:
                if x["variation"]["abs"] is not None:
                    assert x["comparable_series"] > 0
            if measure == "revenue":
                pv = r["price_volume"]
                assert pv["reconciled"] and pv["reconciled_available"]


def test_typed_reader_matches_m03_reader_and_reads_floats_exactly():
    """UX-59 : `read_table` (un passage, typé) = `delta.read_sales_csv` (identifiants, manquants, statuts) ; ses
    nombres sont ceux de `float()` (le lecteur M03 peut différer d'un ulp sur 17 chiffres significatifs)."""
    import numpy as np
    import pandas as pd
    from src.ingestion import delta
    rows = [
        "date,store_id,product_id,quantity,quantity_returned,price,price_source,on_promo,stock,day_status",
        "2025-01-01,007,00123,3,,2.5,observed,0,,observed",
        "2025-01-01,NA,nan,,,,,1,,unknown",
        '2025-01-02,"M;1","P ""x""",0,1,73.11737495717954,carried_forward,0,12,explicit_zero',
        "2025-01-02,M2,N/A,4.5,0,60.475206996082235,observed,0,,stockout",
        "2025-01-03,M2,,0,,,,0,,closed",
    ]
    raw = ("\n".join(rows) + "\n").encode("utf-8")
    a, b = A.read_table(raw), delta.read_sales_csv(raw)
    assert list(a.columns) == list(b.columns) and a.dtypes.to_dict() == b.dtypes.to_dict()
    for c in ("date", "store_id", "product_id", "day_status", "price_source"):
        pd.testing.assert_series_equal(a[c], b[c], check_exact=True)
    assert a["store_id"].tolist()[:2] == ["007", "NA"] and a["product_id"].tolist()[:2] == ["00123", "nan"]
    truth = [float(x) if x else np.nan for x in ("2.5", "", "73.11737495717954", "60.475206996082235", "")]
    assert np.array_equal(a["price"].to_numpy(), np.array(truth), equal_nan=True)
    for c in ("quantity", "quantity_returned", "on_promo", "stock"):
        assert np.allclose(a[c].to_numpy(), b[c].to_numpy(), rtol=1e-15, atol=0, equal_nan=True)
    bad = raw.replace(b",3,,2.5,", b",trois,,2.5,")
    with pytest.raises(ValueError):
        A.read_table(bad)


def test_prepare_series_order_unchanged_by_combined_codes(use):
    rows = (_rows("M10", "B", D0, 3, 1) + _rows("M2", "A", D0, 3, 1) + _rows("M2", "A10", D0, 3, 1)
            + _rows("M10", "A", D0, 3, 1) + _rows("M2", "A2", D0, 3, 1))
    D = _data(rows)
    pairs = list(zip(D.series["store_id"], D.series["product_id"]))
    assert pairs == sorted(pairs)                         # ordre (magasin, produit), comme le tri du texte concaténé
    import numpy as np
    ordered = sorted(rows, key=lambda r: (r["store_id"], r["product_id"], r["date"]))
    keys = np.array([f"{r['store_id']}|{r['product_id']}" for r in ordered])
    assert [f"{pairs[k][0]}|{pairs[k][1]}" for k in D.sid] == keys.tolist()      # chaque ligne → sa série
