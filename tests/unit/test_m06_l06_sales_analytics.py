"""M06-L06 : moteur d'analyses commerciales (`src/analytics/sales.py`). Cas calculés À LA MAIN sur des tables
synthétiques au format publié (`sales_daily`), puis propriétés (réconciliation, indépendance à l'ordre, aucun NaN)."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from src.analytics import sales as A

D0 = dt.date(2025, 1, 1)


def _rows(store, product, start, days, qty, price=None, status="observed", source="observed", returned=None,
          promo=0):
    out = []
    for i in range(days):
        d = start + dt.timedelta(days=i)
        q = qty(i) if callable(qty) else qty
        st = status(i) if callable(status) else status
        pr = price(i) if callable(price) else price
        src = source(i) if callable(source) else source
        out.append({"date": pd.Timestamp(d), "store_id": store, "product_id": product,
                    "quantity": np.nan if q is None else float(q),
                    "price": np.nan if pr is None else float(pr),
                    "price_source": src if pr is not None else "unknown",
                    "on_promo": float(promo), "day_status": st,
                    **({"quantity_returned": float(returned(i) if callable(returned) else returned)}
                       if returned is not None else {})})
    return out


def _data(rows, units=None, products=None, target="quantity_sold"):
    df = pd.DataFrame(rows).sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    labels = {"products": products or {}, "stores": {}, "units": {"series": units or []}}
    return A._prepare(("k", "dsv-test", "m"), "dsv-test", df, labels, {"stats": {"target": target}})


@pytest.fixture
def use(monkeypatch):
    def _use(D):
        A.invalidate()
        monkeypatch.setattr(A, "load", lambda ws: D)
        return D
    return _use


def _u(store, product, unit="piece", currency="EUR"):
    return {"store_id": store, "product_id": product, "unit": unit, "currency": currency}


def _kpi(r, kid):
    return next(k for k in r["kpis"] if k["id"] == kid)


# --------------------------------------------------------------------------------------------- cas à la main
def test_hand_computed_growth_new_reference_contributions_and_price_volume(use):
    # A : 10/j à 2 € du 1 au 7 janvier, 12/j à 2 € du 8 au 14 ; B : nouvelle le 8, 5/j à 3 €
    rows = _rows("M1", "A", D0, 14, lambda i: 10 if i < 7 else 12, price=2)
    rows += _rows("M1", "B", D0 + dt.timedelta(days=7), 7, 5, price=3)
    use(_data(rows, [_u("M1", "A"), _u("M1", "B")]))
    r = A.analyze(None, period="last7", compare="previous", measure="quantity")
    assert r["period"]["start"] == "2025-01-08" and r["period"]["end"] == "2025-01-14"
    assert r["reference"]["start"] == "2025-01-01" and r["reference"]["end"] == "2025-01-07"
    q = _kpi(r, "quantity")
    assert q["current"]["value"] == 119 and q["reference"]["value"] == 70           # 84 + 35 ; 70
    assert q["variation"]["abs"] == 49 and q["variation"]["pct"] == pytest.approx(70.0)
    assert q["current"]["status"] == q["reference"]["status"] == "complet"
    rev = _kpi(r, "revenue")
    assert rev["current"]["value"] == 273 and rev["reference"]["value"] == 140      # 168 + 105 ; 140
    c = r["contributions"]
    assert c["by_class"] == {"comparable": 14.0, "nouvelle": 35.0, "absente": 0.0, "non_comparable": 0.0}
    assert c["reconciled"]
    assert c["total_delta"] == 49
    # contributions en points de la référence (70) : A +14/70 = +20 pts, B +35/70 = +50 pts ; somme = +70 % (variation)
    # M06-L07 : B, nouvellement observée, n'est pas une « hausse » classée : son effet (+50 pts) est nommé à part
    pts = {x["key"]: x["points"] for x in c["positive"]}
    assert pts == {"A": pytest.approx(20.0)} and c["total_points"] == pytest.approx(70.0)
    assert c["by_class_points"]["nouvelle"] == pytest.approx(50.0)
    assert r["perimeter"]["comparable"] == 1 and r["perimeter"]["nouvelle"] == 1
    assert r["perimeter"]["common"]["current"] == 84 and r["perimeter"]["common"]["reference"] == 70
    pv = r["price_volume"]
    assert pv["volume"] == 28 and pv["price"] == 0 and pv["interaction"] == 0 and pv["new"] == 105
    assert pv["total_known"] == 133 and pv["reconciled"]
    assert _kpi(r, "references_sold")["current"]["value"] == 2 and _kpi(r, "references_sold")["reference"]["value"] == 1
    pd_ = _kpi(r, "per_day")
    assert pd_["current"]["value"] == 17 and pd_["reference"]["value"] == 10


def test_price_volume_exact_formula_with_price_change(use):
    # A : Q0 = 7 × 10 = 70 à 2 € ; Q1 = 7 × 8 = 56 à 2,5 € → R0 = 140, R1 = 140
    rows = _rows("M1", "A", D0, 14, lambda i: 10 if i < 7 else 8, price=lambda i: 2 if i < 7 else 2.5)
    use(_data(rows, [_u("M1", "A")]))
    pv = A.analyze(None, period="last7", compare="previous", measure="revenue")["price_volume"]
    assert pv["volume"] == pytest.approx(-28.0)            # (56 − 70) × 2
    assert pv["price"] == pytest.approx(35.0)              # (2,5 − 2) × 70
    assert pv["interaction"] == pytest.approx(-7.0)        # (56 − 70) × 0,5
    assert pv["total_known"] == pytest.approx(0.0) and pv["reconciled"]


def test_variation_rules_without_epsilon():
    assert A.variation(120, 100) == {"abs": 20.0, "pct": 20.0, "pct_reason": None, "status": "calculee"}
    assert A.variation(50, 0)["abs"] == 50 and A.variation(50, 0)["pct"] is None
    assert A.variation(50, 0)["pct_reason"] == "reference_nulle"
    z = A.variation(0, 0)
    assert z["abs"] == 0 and z["pct"] is None
    assert A.variation(50, None)["status"] == "non_calculable" and A.variation(None, 50)["abs"] is None
    assert A.variation(5, -10)["pct"] is None and A.variation(5, -10)["pct_reason"] == "reference_negative"


def test_unknown_imputed_closed_and_stockout_days(use):
    # cur (8-14) : 2 jours inconnus, 1 imputé (quantité 99 jamais comptée), 1 fermé, 1 rupture avec 4 ventes
    st = {7: "unknown", 8: "unknown", 9: "imputed", 10: "closed", 11: "stockout"}
    qty = {7: None, 8: None, 9: 99, 10: 0, 11: 4}
    rows = _rows("M1", "A", D0, 14, lambda i: qty.get(i, 10), status=lambda i: st.get(i, "observed"), price=1)
    use(_data(rows, [_u("M1", "A")]))
    r = A.analyze(None, period="last7", compare="previous")
    q = _kpi(r, "quantity")
    assert q["current"]["value"] == 10 + 10 + 4           # jours 12, 13 (indices) + rupture ; imputé exclu
    assert q["current"]["status"] == "partiel" and q["current"]["unknown_days"] == 3   # 2 inconnus + 1 imputé
    assert _kpi(r, "per_day")["current"]["value"] is None                            # dénominateur non défini
    row = r["table"]["rows"][0]
    assert row["stockout_days"] == 1 and row["partial"]


def test_all_unknown_is_never_zero_and_out_of_history_is_null(use):
    rows = _rows("M1", "A", D0, 7, 10, price=1) + _rows("M1", "A", D0 + dt.timedelta(days=7), 7, None,
                                                        status="unknown")
    use(_data(rows, [_u("M1", "A")]))
    r = A.analyze(None, period="last7", compare="previous")
    q = _kpi(r, "quantity")
    assert q["current"]["value"] is None and q["current"]["status"] == "inconnu"
    assert q["variation"]["status"] == "non_calculable"
    # référence entièrement avant l'historique : hors historique, jamais 0
    r2 = A.analyze(None, period="custom", start="2025-01-01", end="2025-01-07", compare="previous")
    assert _kpi(r2, "quantity")["reference"]["value"] is None
    assert _kpi(r2, "quantity")["reference"]["status"] == "hors_historique"
    # référence en partie avant l'historique : partiel
    r3 = A.analyze(None, period="custom", start="2025-01-03", end="2025-01-07", compare="custom",
                   cstart="2024-12-30", cend="2025-01-03")
    ref = _kpi(r3, "quantity")["reference"]
    assert ref["status"] == "partiel" and ref["out_of_history_days"] == 2 and ref["value"] == 30


def test_mixed_units_and_currencies_are_never_added(use):
    rows = (_rows("M1", "A", D0, 14, 10, price=1) + _rows("M1", "B", D0, 14, 10, price=1)
            + _rows("M1", "K", D0, 14, 2.5, price=4))
    units = [_u("M1", "A"), _u("M1", "B", currency="USD"), _u("M1", "K", unit="kg")]
    use(_data(rows, units))
    r = A.analyze(None, period="last7", compare="previous")
    assert r["filters"]["unit"] == "piece" and r["filters"]["units_present"] == ["kg", "piece"]
    assert _kpi(r, "quantity")["current"]["value"] == 140                   # A + B en pièces, jamais K
    assert _kpi(r, "revenue")["currency"] == "EUR"
    assert _kpi(r, "revenue")["current"]["value"] == 70 + 70                # A (EUR) + K (EUR), jamais B (USD)
    rk = A.analyze(None, period="last7", compare="previous", unit="kg")
    assert _kpi(rk, "quantity")["current"]["value"] == 17.5
    with pytest.raises(A.AnalyticsError):
        A.analyze(None, unit="litre")


def test_unknown_and_carried_forward_prices(use):
    rows = _rows("M1", "A", D0, 14, 10, price=lambda i: None if i == 13 else 2,
                 source=lambda i: "carried_forward" if i == 12 else "observed")
    use(_data(rows, [_u("M1", "A")]))
    r = A.analyze(None, period="last7", compare="previous", measure="revenue")
    rev = _kpi(r, "revenue")["current"]
    assert rev["value"] == 120 and rev["status"] == "partiel"            # 6 jours valorisés, 1 prix inconnu
    assert rev["unpriced_sale_days"] == 1 and rev["estimated_days"] == 1
    assert rev["priced_share"] == pytest.approx(6 / 7)
    pv = r["price_volume"]
    assert pv["series"]["unknown_price"] == 1 and not pv["complete"]


def test_leap_year_and_364_days():
    cur = A.resolve_period(dt.date(2024, 3, 31), "custom", "2024-02-29", "2024-03-06")
    y = A.resolve_compare(cur, "yoy")
    assert (y["start"], y["end"]) == (dt.date(2023, 2, 28), dt.date(2023, 3, 6))
    assert "29_fevrier_ramene_au_28" in y["notes"] and y["days"] == 7 and "durees_differentes" not in y["notes"]
    feb = A.resolve_compare(A.resolve_period(dt.date(2024, 3, 31), "custom", "2024-02-01", "2024-02-29"), "yoy")
    assert (feb["end"], feb["days"]) == (dt.date(2023, 2, 28), 28) and "durees_differentes" in feb["notes"]
    s = A.resolve_compare(cur, "shift364")
    assert (s["start"], s["end"]) == (dt.date(2023, 3, 2), dt.date(2023, 3, 8))
    assert s["start"].weekday() == cur["start"].weekday() and "decalage_364_jours" in s["notes"]
    p = A.resolve_compare(cur, "previous")
    assert (p["start"], p["end"]) == (dt.date(2024, 2, 22), dt.date(2024, 2, 28))


def test_period_resolution_on_last_data_date():
    a = dt.date(2025, 8, 22)
    assert A.resolve_period(a, "mtd")["start"] == dt.date(2025, 8, 1) and "mois_incomplet" in \
        A.resolve_period(a, "mtd")["notes"]
    pm = A.resolve_period(a, "prev_month")
    assert (pm["start"], pm["end"], pm["days"]) == (dt.date(2025, 7, 1), dt.date(2025, 7, 31), 31)
    assert A.resolve_period(dt.date(2025, 3, 15), "prev_month")["days"] == 28                 # février 2025
    assert A.resolve_period(dt.date(2024, 3, 15), "prev_month")["days"] == 29                 # février 2024
    assert A.resolve_period(a, "qtd")["start"] == dt.date(2025, 7, 1)
    assert A.resolve_period(a, "ytd")["start"] == dt.date(2025, 1, 1)
    assert A.resolve_period(a, "last30")["start"] == dt.date(2025, 7, 24)
    for bad in (("custom", "2025-02-30", "2025-03-01"), ("custom", "2025-03-02", "2025-03-01"),
                ("custom", "2020-01-01", "2025-01-01")):
        with pytest.raises(A.AnalyticsError):
            A.resolve_period(a, *bad)


def test_absent_reference_and_observed_zero_sales_sort(use):
    rows = (_rows("M1", "A", D0, 14, 10, price=1)
            + _rows("M1", "GONE", D0, 7, 3, price=1) + _rows("M1", "GONE", D0 + dt.timedelta(days=7), 7, 0,
                                                             status="explicit_zero", price=1)
            + _rows("M1", "UNK", D0, 7, 1, price=1) + _rows("M1", "UNK", D0 + dt.timedelta(days=7), 7, None,
                                                            status="unknown"))
    use(_data(rows, [_u("M1", p) for p in ("A", "GONE", "UNK")]))
    r = A.analyze(None, period="last7", compare="previous", sort="ventes_nulles")
    keys = [x["key"] for x in r["table"]["rows"]]
    assert keys[0] == "GONE" and keys[-1] == "UNK"                   # inconnue : en fin, jamais une petite valeur
    assert r["table"]["unknown_rows"] == 1
    gone = r["table"]["rows"][0]
    assert gone["current"] == 0 and gone["zero_days"] == 7 and gone["status"] == "comparable"
    r2 = A.analyze(None, period="last7", compare="previous", sort="baisse")
    assert [x["key"] for x in r2["table"]["rows"]][:2] == ["GONE", "A"]


def test_timeseries_weeks_cut_unknown_null_and_out_of_history(use):
    rows = _rows("M1", "A", D0, 21, 1, price=1, status=lambda i: "unknown" if 14 <= i else "observed")
    use(_data(rows, [_u("M1", "A")]))
    # 2025-01-01 = mercredi : semaines ISO coupées en début de période
    r = A.analyze(None, period="custom", start="2025-01-01", end="2025-01-21", compare="previous", grain="week")
    cur = r["timeseries"]["current"]
    assert cur[0]["start"] == "2025-01-01" and cur[0]["cut"] and cur[0]["days"] == 5 and cur[0]["value"] == 5
    assert cur[-1]["value"] is None and cur[-1]["status"] == "inconnu"
    assert all(x["value"] is None and x["status"] == "hors_historique" for x in r["timeseries"]["reference"])
    m = A.analyze(None, period="custom", start="2025-01-01", end="2025-01-21", compare="none", grain="month")
    assert len(m["timeseries"]["current"]) == 1 and m["timeseries"]["current"][0]["cut"]
    assert m["timeseries"]["reference"] is None and m["reference"] is None


def test_yoy_daily_alignment_has_no_counterpart_for_feb_29(use):
    rows = _rows("M1", "A", dt.date(2023, 2, 20), 400, 1, price=1)
    use(_data(rows, [_u("M1", "A")]))
    r = A.analyze(None, period="custom", start="2024-02-27", end="2024-03-02", compare="yoy", grain="day")
    ts = r["timeseries"]
    assert ts["align"] == "date_n_1"
    by = {c["start"]: rf for c, rf in zip(ts["current"], ts["reference"])}
    assert by["2024-02-29"] is None and by["2024-02-28"]["start"] == "2023-02-28"
    assert by["2024-03-01"]["start"] == "2023-03-01"


def test_returns_only_in_gross_mode(use):
    rows = _rows("M1", "A", D0, 14, 10, price=1, returned=lambda i: 1 if i >= 7 else 0)
    use(_data(rows, [_u("M1", "A")]))
    r = A.analyze(None, period="last7", compare="previous")
    ret = _kpi(r, "returns")
    assert ret["available"] and ret["current"]["value"] == 7 and ret["reference"]["value"] == 0
    use(_data(_rows("M1", "A", D0, 14, 10, price=1), [_u("M1", "A")], target="quantity_net"))
    assert not _kpi(A.analyze(None, period="last7"), "returns")["available"]


def test_filters_search_and_unknown_store(use):
    rows = (_rows("M1", "007", D0, 14, 1, price=1) + _rows("M2", "007", D0, 14, 2, price=1)
            + _rows("M2", "Crème brûlée", D0, 14, 3, price=1))
    use(_data(rows, [_u("M1", "007"), _u("M2", "007"), _u("M2", "Crème brûlée")], products={"007": "Lait demi"}))
    assert _kpi(A.analyze(None, period="last7", stores=["M2"]), "quantity")["current"]["value"] == 35
    assert _kpi(A.analyze(None, period="last7", q="lait"), "quantity")["current"]["value"] == 21     # libellé
    assert _kpi(A.analyze(None, period="last7", q="BRÛLÉE"), "quantity")["current"]["value"] == 21
    r = A.analyze(None, period="last7", stores=["M9"])
    assert r["filters"]["unknown_stores"] == ["M9"] and _kpi(r, "quantity")["current"]["value"] == 0
    r = A.analyze(None, period="last7", dimension="store")
    assert {x["key"]: x["current"] for x in r["table"]["rows"]} == {"M1": 7, "M2": 35}


def test_export_is_complete_safe_and_keeps_identifiers(use):
    rows = []
    for i in range(260):
        rows += _rows("M1", f"{i:05d}", D0, 14, i % 5, price=1)
    rows += _rows("M1", "=SUM(A1)", D0, 14, 1, price=1)
    use(_data(rows, None, products={"00001": 'Lait "entier"; 1 L\nbouteille'}))
    data, name = A.export_csv(None, period="last7", compare="previous", dimension="product", sort="code")
    lines = data.split("\n")
    body = [x for x in lines[1:] if x and not x.startswith('"Mesure') and not x.startswith("Mesure")]
    assert len([x for x in data.splitlines() if x.startswith("0")]) >= 259                  # toutes les pages
    assert "'=SUM(A1)" in data and "\n=SUM" not in data
    assert '"Lait ""entier""; 1 L\nbouteille"' in data
    assert "\n00000;" in data and "\n00259;" in data                                       # zéros conservés
    assert name.endswith(".csv") and body


def test_no_nan_and_order_independence_and_reconciliation_property(use):
    rng = np.random.default_rng(6402)
    rows = []
    for s in ("M1", "M2", "M3"):
        for p in range(12):
            start = D0 + dt.timedelta(days=int(rng.integers(0, 20)))
            n = int(rng.integers(5, 60 - (start - D0).days))
            stat = rng.choice(["observed", "explicit_zero", "unknown", "closed", "stockout", "imputed"], size=n,
                              p=[.6, .1, .1, .1, .05, .05])
            qty = rng.integers(0, 20, size=n).astype(float)
            pr = rng.choice([1.5, 2.0, np.nan], size=n, p=[.45, .45, .1])
            src = rng.choice(["observed", "carried_forward"], size=n, p=[.8, .2])
            for i in range(n):
                q = None if stat[i] == "unknown" else (0.0 if stat[i] in ("explicit_zero", "closed") else qty[i])
                rows += _rows(s, f"P{p:02d}", start + dt.timedelta(days=i), 1, q,
                              price=None if np.isnan(pr[i]) else pr[i], status=str(stat[i]), source=str(src[i]))
    units = [_u(s, f"P{p:02d}") for s in ("M1", "M2", "M3") for p in range(12)]
    D = use(_data(rows, units))
    end = D.end
    r = A.analyze(None, period="last28", compare="previous", measure="revenue", dimension="series", size=200)
    json.dumps(r, allow_nan=False)                                      # aucun NaN ni Infinity
    assert r["contributions"]["reconciled"] and r["price_volume"]["reconciled"]
    c = r["contributions"]
    if c["points_available"]:                                           # somme des points = variation totale en %
        # M06-L07 : classements sur le périmètre comparable ; les effets de périmètre (nouvelles, absentes, non
        # comparables) sont des composantes nommées : classements + autres + périmètre = variation totale en %
        pts = sum(x["points"] for x in c["positive"] + c["negative"]) + c["others_points"]
        assert pts == pytest.approx(c["by_class_points"]["comparable"])
        pts += sum(v for k, v in c["by_class_points"].items() if k != "comparable")
        assert pts == pytest.approx(c["total_points"])
        assert all(x["points"] > 0 for x in c["positive"]) and all(x["points"] < 0 for x in c["negative"])
    q = A.analyze(None, period="last28", compare="previous", dimension="series", size=200)
    known = [x["current"] for x in q["table"]["rows"] if x["current"] is not None]
    assert sum(known) == pytest.approx(_kpi(q, "quantity")["current"]["value"])         # tableau = indicateur
    known_ts = [x["value"] for x in q["timeseries"]["current"] if x["value"] is not None]
    assert sum(known_ts) == pytest.approx(_kpi(q, "quantity")["current"]["value"])     # graphique = indicateur
    # indépendance à l'ordre des lignes
    shuffled = pd.DataFrame(rows).sample(frac=1.0, random_state=1).to_dict("records")
    use(_data(shuffled, list(reversed(units))))
    q2 = A.analyze(None, period="last28", compare="previous", dimension="series", size=200)
    assert json.dumps(q2["kpis"], sort_keys=True) == json.dumps(q["kpis"], sort_keys=True)
    assert [x["key"] for x in q2["table"]["rows"]] == [x["key"] for x in q["table"]["rows"]]
    assert end == A.load(None).end


def test_categories_are_declared_unavailable(use):
    use(_data(_rows("M1", "A", D0, 14, 1, price=1), [_u("M1", "A")]))
    r = A.analyze(None)
    assert r["data"]["categories"] is None and "catégorie" in r["data"]["categories_reason"]
