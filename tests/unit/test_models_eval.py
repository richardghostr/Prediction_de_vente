"""Baselines, métriques, backtest (masquage du futur), règle de sélection."""
import numpy as np
import pandas as pd
import pytest

from src.data.split import forecast_window, rolling_origins
from src.evaluation.backtest import allowed_future_columns, backtest
from src.evaluation.metrics import mase_scales, relative_wape_gain, summarize, wape
from src.models.base import Forecaster
from src.models.baselines import NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster
from src.models.train import select_model


# --- découpage ----------------------------------------------------------------
def test_origins_cover_each_day_exactly_once():
    start, end = pd.Timestamp("2023-09-01"), pd.Timestamp("2023-10-31")
    days = []
    for o in rolling_origins(start, end, 7):
        a, b = forecast_window(o, 7, end)
        days += list(pd.date_range(a, b))
    assert days == list(pd.date_range(start, end))


# --- baselines ----------------------------------------------------------------
def _toy(spec):
    dates = pd.date_range("2023-01-01", periods=21)
    hist = pd.DataFrame({"date": dates, "store_id": "S1", "product_id": "P1",
                         "quantity": np.arange(21, dtype=float), "price": 10.0, "on_promo": 0.0})
    fut = pd.DataFrame({"date": pd.date_range("2023-01-22", periods=7), "store_id": "S1", "product_id": "P1",
                        "quantity": np.nan, "price": 10.0, "on_promo": 0.0}, index=range(100, 107))
    return hist, fut


def test_naive_baselines_values(spec):
    hist, fut = _toy(spec)
    assert (NaiveForecaster(spec).predict(hist, fut) == 20).all()
    sn = SeasonalNaiveForecaster(spec).predict(hist, fut)
    assert sn.index.equals(fut.index) and sn.tolist() == list(range(14, 21))
    wm = WeekdayMeanForecaster(spec, {"weeks": 2}).predict(hist, fut)
    assert wm.tolist() == [(14 + 7 + 2 * i) / 2 for i in range(7)]


# --- métriques ----------------------------------------------------------------
def test_wape_and_bias():
    assert wape(np.array([10, 0, 10]), np.array([12, 1, 7])) == pytest.approx(6 / 20)
    pred = pd.DataFrame({"y_true": [10.0, 10.0], "y_pred": [12.0, 12.0], "series_key": "a",
                         "origin": pd.Timestamp("2023-01-01"), "h": [1, 2]})
    m = summarize(pred, {"a": 2.0})
    assert m["bias_pct"] == pytest.approx(0.2) and m["MASE"] == pytest.approx(1.0) and m["MAE"] == 2
    assert m["actual_volume"] == 20.0


@pytest.mark.parametrize(("model", "reference", "expected"), [
    (5, 10, 0.5), (10, 10, 0), (15, 10, -0.5), (0, 10, 1),
])
def test_relative_wape_gain_for_positive_reference(model, reference, expected):
    assert relative_wape_gain(model, reference) == pytest.approx(expected)


@pytest.mark.parametrize(("model", "reference"), [
    (0, 0), (5, 0), (None, 10), (float("nan"), 10), (float("inf"), 10),
    (-1, 10), ("5", 10), (True, 10), (5, None), (5, float("nan")),
    (5, float("inf")), (5, -1), (5, "10"), (5, False),
])
def test_relative_wape_gain_is_undefined_for_zero_or_invalid_metrics(model, reference):
    assert relative_wape_gain(model, reference) is None


def test_summary_distinguishes_zero_volume_from_perfect_reference():
    pred = pd.DataFrame({"y_true": [0.0, 0.0], "y_pred": [0.0, 1.0], "series_key": "a",
                         "origin": pd.Timestamp("2023-01-01"), "h": [1, 2]})
    empty_volume = summarize(pred)
    assert empty_volume["actual_volume"] == 0.0 and np.isnan(empty_volume["WAPE"])

    perfect = summarize(pred.assign(y_true=[10.0, 10.0], y_pred=[10.0, 10.0]))
    assert perfect["actual_volume"] == 20.0 and perfect["WAPE"] == 0.0


def test_evaluation_metrics_json_converts_nonfinite_values_to_null(tmp_path):
    import json
    from src.evaluation.report import _save_metrics_json

    path = tmp_path / "metrics_test.json"
    _save_metrics_json(path, {"results": {"WAPE": float("nan"), "RMSE": float("inf"), "MAE": None}})

    def reject_nonstandard_constant(value):
        raise ValueError(f"non-standard JSON constant: {value}")

    parsed = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonstandard_constant)
    assert parsed["results"] == {"WAPE": None, "RMSE": None, "MAE": None}


def test_markdown_distinguishes_zero_sales_from_perfect_reference(tmp_path, cfg):
    from src.data.load import load_sales
    from src.evaluation.report import _write_markdown

    metrics = {"actual_volume": 0.0, "WAPE": float("nan"), "weekly_WAPE": float("nan"),
               "MAE": float("nan"), "RMSE": float("nan"), "bias_pct": float("nan"), "MASE": float("nan")}
    run = {"run_id": "zero-sales", "periods": {"train": ["2023-01-01", "2023-08-31"],
                                                   "validation": ["2023-09-01", "2023-10-31"]},
           "excluded_series": []}
    candidate = {"overall": metrics}
    analysis = {"by_horizon": [], "by_series": [], "by_weekday": [], "by_promo": [], "by_month": []}
    path = tmp_path / "evaluation.md"
    _write_markdown(path, run, {"naive": candidate, "seasonal_naive": candidate},
                    {"naive": candidate, "seasonal_naive": candidate}, analysis,
                    "naive", load_sales(cfg), cfg)

    report = path.read_text(encoding="utf-8")
    assert "somme des ventes réelles du test est nulle" in report
    assert "référence naïve saisonnière est parfaite" not in report
    assert "n/a" in report and "nan" not in report.lower()


def test_mase_scale_is_seasonal_naive_in_sample():
    dates = pd.date_range("2023-01-01", periods=14)
    df = pd.DataFrame({"date": dates, "s": "a", "y": [1.0] * 7 + [3.0] * 7})
    assert mase_scales(df, ["s"], "date", "y")["a"] == pytest.approx(2.0)


# --- backtest : le modèle ne voit jamais le futur ------------------------------
class SpyModel(Forecaster):
    name = "spy"

    def __init__(self, spec):
        super().__init__(spec)
        self.calls = []

    def predict(self, history, future):
        self.calls.append((history[self.spec.date_col].max(), future.copy(), set(history.columns)))
        return pd.Series(1.0, index=future.index)


def test_backtest_masks_future_targets(panel, spec):
    spy = SpyModel(spec)
    origins = rolling_origins(pd.Timestamp("2023-09-01"), pd.Timestamp("2023-10-31"), 7)
    out = backtest(spy, panel, origins, 7, pd.Timestamp("2023-10-31"), spec)
    for o, (hmax, fut, hcols) in zip(origins, spy.calls):
        assert hmax <= o                                        # historique jusqu'à l'origine
        assert fut[spec.target].isna().all()                    # cible future effacée
        assert list(fut.columns) == allowed_future_columns(spec)
        assert fut[spec.date_col].min() > o and fut[spec.date_col].max() <= o + pd.Timedelta(days=7)
        assert "split" not in hcols
    assert out["h"].between(1, 7).all()
    assert out["y_true"].notna().sum() == panel[(panel.date >= "2023-09-01") & (panel.date <= "2023-10-31")
                                                ].quantity.notna().sum()


# --- sélection ----------------------------------------------------------------
def _res(scores):
    return {k: {"overall": {"WAPE": v}} for k, v in scores.items()}


def test_selection_prefers_simplest_within_tolerance(cfg):
    sel = select_model(_res({"ets": 0.105, "lightgbm": 0.100, "xgboost": 0.097}), cfg)
    assert sel["best_score_model"] == "xgboost" and sel["selected"] == "ets"


def test_selection_takes_best_when_gap_is_large(cfg):
    sel = select_model(_res({"naive": 0.30, "ets": 0.20, "xgboost": 0.10}), cfg)
    assert sel["selected"] == "xgboost"


def test_relative_tolerance_scales_with_the_score(cfg):
    """0,01 d'écart absolu, c'est 12 % d'un score de 0,08 : un modèle nettement moins bon serait
    retenu « parce que plus simple ». En relatif (1 %), seul un quasi ex æquo plus simple l'est."""
    from dataclasses import replace
    rel = replace(cfg, selection_relative=True, selection_tolerance=0.01)
    assert select_model(_res({"ets": 0.0939, "lightgbm": 0.0841}), cfg)["selected"] == "ets"
    assert select_model(_res({"ets": 0.0939, "lightgbm": 0.0841}), rel)["selected"] == "lightgbm"
    assert select_model(_res({"ets": 0.0845, "lightgbm": 0.0841}), rel)["selected"] == "ets"


def test_default_selection_is_weekly_and_relative():
    from src.config import DEFAULT_CONFIG, load_config
    c = load_config(DEFAULT_CONFIG)
    assert c.selection_metric == "weekly_WAPE" and c.selection_relative and c.selection_tolerance == 0.01


def test_reference_model_kept_unless_clearly_beaten(cfg):
    """Option retenue le 13/12/2026 : LightGBM n'est remplacé que s'il est battu d'au moins 25 %
    en validation (e-commerce : 10 % et 24 % mieux en validation, nettement moins bien au test)."""
    from dataclasses import replace
    c = replace(cfg, selection_relative=True, selection_tolerance=0.01,
                selection_reference="lightgbm", selection_reference_margin=0.25)
    sel = select_model(_res({"seasonal_naive": 0.0503, "ets": 0.0517, "lightgbm": 0.0662}), c)
    assert sel["selected"] == "lightgbm" and sel["best_score_model"] == "seasonal_naive"
    assert "référence" in sel["reason"]
    # historique court : LightGBM vraiment mauvais (mesuré 0,32 contre 0,17) → le modèle simple
    assert select_model(_res({"ets": 0.1676, "lightgbm": 0.3171}), c)["selected"] == "ets"
    # sans référence parmi les candidats : règle habituelle
    assert select_model(_res({"ets": 0.10, "weekday_mean": 0.12}), c)["selected"] == "ets"


def test_default_config_has_no_preferred_reference():
    """M04-L07 (D-M04-55) : l'ancienne référence LightGBM à 25 % (décidée sur le test) est supprimée après
    simulation de la décision sur la validation de développement ; la règle reste disponible par configuration."""
    from src.config import DEFAULT_CONFIG, load_config
    c = load_config(DEFAULT_CONFIG)
    assert c.selection_reference is None and c.selection_reference_margin == 0.0


def test_selection_keeps_perfect_zero_reference_without_dividing_by_zero(cfg):
    from dataclasses import replace
    c = replace(cfg, selection_reference="seasonal_naive", selection_reference_margin=0.25)
    result = select_model(_res({"naive": 0.0, "seasonal_naive": 0.0}), c)
    assert result["selected"] == "seasonal_naive"
    assert "gain relatif n'est pas défini" in result["reason"]
