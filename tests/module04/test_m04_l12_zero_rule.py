"""M04-L12 : règle Z1 (séries nulles bien observées), adoptée par la règle pré-enregistrée de PROTOCOLE_L12 §2."""
import numpy as np
import pandas as pd

COLS = ["store_id", "product_id"]
ORIGIN = pd.Timestamp("2026-04-25")


def _hist(level=0.0, days=70, nan_at=None, sale_at=None):
    d = pd.date_range(ORIGIN - pd.Timedelta(days=days - 1), periods=days, freq="D")
    q = np.full(days, float(level))
    if nan_at is not None:
        q[nan_at] = np.nan
    if sale_at is not None:
        q[sale_at] = 3.0
    return pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": q})


def _future():
    return pd.DataFrame({"date": pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=7, freq="D"),
                         "store_id": "S1", "product_id": "P1"})


def _apply(hist):
    from src.forecasting import fallback as fb
    from src.forecasting import zero_rule as zr
    fut = _future()
    pred = pd.Series(0.4, index=fut.index)
    return zr.apply(zr.from_config(None), hist, fut, pred, fb.frame(fut.index), COLS, "date", "quantity")


def test_observed_zero_series_gets_zero_and_is_traced():
    from src.forecasting import zero_rule as zr
    p, t, n = _apply(_hist())
    assert n == 7 and (p == 0).all() and (t["fallback_method"] == zr.METHOD).all()


def test_one_unknown_day_in_the_window_blocks_the_rule():
    p, t, n = _apply(_hist(nan_at=-10))
    assert n == 0 and (p == 0.4).all()


def test_short_history_never_triggers_the_rule():
    p, _, n = _apply(_hist(days=40))
    assert n == 0 and (p == 0.4).all()


def test_a_recent_sale_lifts_the_rule_at_the_next_origin():
    p, _, n = _apply(_hist(sale_at=-3))                    # vente 3 jours avant l'origine
    assert n == 0 and (p == 0.4).all()


def test_future_rows_in_history_are_ignored():
    h = pd.concat([_hist(), _hist(level=5.0, days=7).assign(date=_future()["date"])])
    p, _, n = _apply(h)                                    # ventes postérieures à l'origine : jamais lues
    assert n == 7


def test_rule_can_be_disabled_and_old_models_do_not_carry_it():
    from src.forecasting import zero_rule as zr

    class Cfg:
        raw = {"forecasting": {"zero_rule": False}}
    assert zr.from_config(Cfg()) is None
    fut = _future()
    p, _, n = zr.apply(None, _hist(), fut, pd.Series(0.4, index=fut.index), None, COLS, "date", "quantity")
    assert n == 0 and (p == 0.4).all()


def test_engine_rule_matches_the_bench_definition():
    """La règle du moteur et celle du banc (qui a servi à l'adoption) désignent les mêmes séries."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "performance"))
    import experiment_m04_l12 as ex
    from src.forecasting import zero_rule as zr
    hists = {"nul": _hist(), "inconnu": _hist(nan_at=-5), "court": _hist(days=40), "vente": _hist(sale_at=-1)}
    for name, h in hists.items():
        h = h.assign(product_id=name)
        view = h.copy()
        pred = pd.DataFrame({"origin": str(ORIGIN.date()), "series_key": f"S1 / {name}", "h": range(1, 8),
                             "y_pred": 0.4})
        bench = bool(ex.z1(pred, view)["z1"].any())
        engine = bool(zr.zero_series(h, COLS, "date", "quantity", ORIGIN))
        assert bench == engine, name
