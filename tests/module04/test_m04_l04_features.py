"""M04-L04 : caractéristiques du modèle global (`src/models/global_gbm.py`) et de l'ancien `src/features/build.py`.

Données synthétiques en mémoire, graine fixe. Les tests marqués `known_defect` expriment le comportement attendu
d'un défaut reproduit avant correction (xfail strict, commit des tests avant correction).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureSpec, build_features, fit_encoders
from src.models.global_gbm import GlobalGBMForecaster, _Panel
from m04_defects import known_defect

FIX = Path(__file__).parent / "fixtures"
HORIZONS = (7, 14, 28, 90)


def _spec(h: int, carried=("price",)) -> FeatureSpec:
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [7, 14], [7, 28],
                       False, "FR", list(carried))


def _gbm(h: int, **kw) -> GlobalGBMForecaster:
    return GlobalGBMForecaster(_spec(h, **kw), {"params": {"n_estimators": 40}, "n_jobs": 1}, inner_holdout_days=28)


def _panel(n_series: int = 6, days: int = 420, seed: int = 0, promo: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for i in range(n_series):
        on = (rng.random(days) < 0.1).astype(float) if promo else np.zeros(days)
        lam = (5 + 3 * np.sin(2 * np.pi * d.dayofweek / 7) + i) * (1 + on)
        rows.append(pd.DataFrame({"date": d, "store_id": f"S{i % 2}", "product_id": f"P{i // 2}",
                                  "quantity": rng.poisson(np.clip(lam, 0.1, None)).astype(float),
                                  "price": 10.0 + i, "on_promo": on}))
    return pd.concat(rows, ignore_index=True)


def features_at(model: GlobalGBMForecaster, df: pd.DataFrame, origin: pd.Timestamp, hs) -> pd.DataFrame:
    """Caractéristiques du chemin d'APPRENTISSAGE pour une origine (même construction que `fit`)."""
    s = model.spec
    keys, store_of, product_of = model._ids(df)
    model.stores = {v: i for i, v in enumerate(sorted(set(store_of.values())))}
    model.products = {v: i for i, v in enumerate(sorted(set(product_of.values())))}
    end = max(df[s.date_col].max(), pd.Timestamp(origin) + pd.Timedelta(days=max(hs)))   # calendrier des jours prévus
    P = _Panel(df, s, keys, end, store_of, product_of)
    o = P.idx(origin)
    try:
        agg = P.aggregates(o, max(hs)) if _new_aggregates() else P.aggregates(o)
        return model._features(P, o, hs, agg)
    except KeyError as e:                       # avant L04 : store_dow_h absent pour h > 7 (ML-04)
        raise AssertionError(f"caractéristique absente : {e}") from e


def _new_aggregates() -> bool:
    import inspect
    return len(inspect.signature(_Panel.aggregates).parameters) > 2


def _future_changed(df: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    after = out["date"] > origin
    out.loc[after, "quantity"] = out.loc[after, "quantity"] * 5 + 3
    return out


def _diff(a: pd.DataFrame, b: pd.DataFrame) -> list:
    """Colonnes dont au moins une valeur diffère (NaN = NaN)."""
    assert list(a.columns) == list(b.columns)
    return [c for c in a.columns if not np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True)]


# --- anti-fuite : ventes futures -----------------------------------------------------------------------------

def test_features_unchanged_by_future_sales_h7():
    h = 7
    df = _panel()
    o = df["date"].min() + pd.Timedelta(days=300)
    m = _gbm(h)
    a = features_at(m, df, o, range(1, h + 1))
    b = features_at(m, _future_changed(df, o), o, range(1, h + 1))
    assert _diff(a, b) == []


@known_defect("ML-20", "les lags « même jour de semaine » (wd1…wd8) ne lisent jamais une vente après l'origine")
def test_weekday_lags_never_after_origin():
    df = _panel()
    o = df["date"].min() + pd.Timedelta(days=300)
    m = _gbm(14)
    hs = range(8, 15)

    def wd(frame):
        s = m.spec
        keys, store_of, product_of = m._ids(frame)
        m.stores, m.products = {}, {}
        P = _Panel(frame, s, keys, frame["date"].max(), store_of, product_of)   # o + 14 < fin des données
        i = P.idx(o)
        agg = P.aggregates(i, 14) if _new_aggregates() else P.aggregates(i)
        for h in hs:                     # isole les lags hebdomadaires des agrégats manquants avant L04
            agg.setdefault(f"store_dow_{h}", np.zeros(len(keys)))
            agg.setdefault(f"tot_dow_{h}", np.zeros(len(keys)))
        X = m._features(P, i, hs, agg)
        return X[[c for c in X.columns if c.startswith("wd")]]

    assert _diff(wd(df), wd(_future_changed(df, o))) == []


@known_defect("ML-04", "le modèle global doit construire ses caractéristiques aux horizons 14, 28 et 90")
@pytest.mark.parametrize("h", (14, 28, 90))
def test_long_horizon_features_unchanged_by_future_sales(h):
    df = _panel()
    o = df["date"].min() + pd.Timedelta(days=300)
    m = _gbm(h)
    a = features_at(m, df, o, range(1, h + 1))
    b = features_at(m, _future_changed(df, o), o, range(1, h + 1))
    assert _diff(a, b) == []


def test_negative_control_detects_a_leak(monkeypatch):
    """Contrôle négatif : une caractéristique qui lit la vente du lendemain de l'origine est détectée."""
    df = _panel()
    o = df["date"].min() + pd.Timedelta(days=300)
    m = _gbm(7)
    real = GlobalGBMForecaster._features

    def leaky(self, P, i, hs, agg):
        X = real(self, P, i, hs, agg)
        X["fuite"] = np.tile(P.Y[:, i + 1], len(list(hs))).astype(np.float32)
        return X

    monkeypatch.setattr(GlobalGBMForecaster, "_features", leaky)
    a = features_at(m, df, o, range(1, 8))
    b = features_at(m, _future_changed(df, o), o, range(1, 8))
    assert _diff(a, b) == ["fuite"]


# --- absences, zéros, divisions --------------------------------------------------------------------------------

def _two_stores(last_s2) -> pd.DataFrame:
    """Un produit P1 dans deux magasins ; les 28 derniers jours de S2 : valeur `last_s2` (NaN = inconnu)."""
    d = pd.date_range("2024-01-01", periods=120, freq="D")
    a = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": 4.0, "price": 10.0,
                      "on_promo": 0.0})
    b = a.assign(store_id="S2", quantity=6.0)
    b.loc[b.index[-28:], "quantity"] = last_s2
    return pd.concat([a, b], ignore_index=True)


@known_defect("ML-21", "un jour inconnu n'est pas compté comme une vente nulle dans les agrégats produit / magasin")
def test_aggregates_unknown_days_not_zero():
    m = _gbm(7)
    o = pd.Timestamp("2024-01-01") + pd.Timedelta(days=119)
    unknown = features_at(m, _two_stores(np.nan), o, [1])
    zeros = features_at(m, _two_stores(0.0), o, [1])
    assert unknown["prod_m28"].iloc[0] != zeros["prod_m28"].iloc[0]
    assert not np.isnan(unknown["prod_m28"].iloc[0])
    # S2 entièrement inconnu sur 28 jours : son niveau de magasin est indéfini, pas nul
    s2 = unknown.index[1]
    assert np.isnan(unknown.loc[s2, "store_m28"])


@known_defect("ML-22", "aucune division par epsilon : un dénominateur nul donne une valeur indéfinie (NaN)")
def test_no_epsilon_division():
    d = pd.date_range("2024-01-01", periods=120, freq="D")
    q = np.where(np.arange(120) < 120 - 28, 5.0, 0.0)          # ventes puis 28 jours de zéros observés
    df = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": q, "price": 10.0,
                       "on_promo": 0.0})
    zero = df.assign(product_id="P2", quantity=0.0)            # série entièrement nulle (observée)
    X = features_at(_gbm(7), pd.concat([df, zero], ignore_index=True), d[-1], range(1, 8))
    assert np.isfinite(X.to_numpy(float)[~np.isnan(X.to_numpy(float))]).all()
    assert X["store_dow_ratio"].isna().all()                  # niveau du magasin nul sur 28 jours : indéfini
    z = X[X["product"] == X["product"].max()]
    assert z["nz_mean56"].isna().all()                        # aucune vente : moyenne des jours vendus indéfinie


def test_missing_days_distinct_from_true_zeros():
    d = pd.date_range("2024-01-01", periods=120, freq="D")
    base = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": 3.0, "price": 10.0,
                         "on_promo": 0.0})
    miss = base.copy()
    miss.loc[miss.index[-3:], "quantity"] = np.nan
    zero = base.copy()
    zero.loc[zero.index[-3:], "quantity"] = 0.0
    m = _gbm(7)
    xm, xz = features_at(m, miss, d[-1], [1]), features_at(m, zero, d[-1], [1])
    assert np.isnan(xm[["l0", "l1", "l2"]].to_numpy()).all() and (xz[["l0", "l1", "l2"]].to_numpy() == 0).all()
    assert xm["zero28"].iloc[0] == 0 and xz["zero28"].iloc[0] == pytest.approx(3 / 28)
    assert xm["m7"].iloc[0] == 3.0 and xz["m7"].iloc[0] == pytest.approx(12 / 7)
    assert xm["age"].iloc[0] == 117 and xz["age"].iloc[0] == 120


def test_short_unknown_intermittent_and_zero_series_features_are_finite_or_nan():
    df = _panel(n_series=4, days=200)
    d = df["date"].max()
    short = pd.DataFrame({"date": pd.date_range(end=d, periods=3), "store_id": "S0", "product_id": "PC",
                          "quantity": [1.0, 0.0, 2.0], "price": 5.0, "on_promo": 0.0})
    rng = np.random.default_rng(3)
    dd = pd.date_range(end=d, periods=200)
    inter = pd.DataFrame({"date": dd, "store_id": "S1", "product_id": "PI",
                          "quantity": np.where(rng.random(200) < 0.08, 2.0, 0.0), "price": 5.0, "on_promo": 0.0})
    zero = inter.assign(product_id="PZ", quantity=0.0)
    full = pd.concat([df, short, inter, zero], ignore_index=True)
    m = _gbm(7).fit(full)
    X = features_at(m, full, d, range(1, 8)).to_numpy(float)
    assert not np.isinf(X).any()
    unknown = full[full["product_id"] == "PC"].assign(store_id="S9", product_id="NOUVEAU")
    fut = pd.DataFrame({"date": pd.date_range(d + pd.Timedelta(days=1), periods=7), "store_id": "S9",
                        "product_id": "NOUVEAU", "price": 5.0, "on_promo": 0.0})
    p = m.predict(pd.concat([full, unknown], ignore_index=True), fut)
    assert len(p) == 7 and np.isfinite(p.to_numpy()).all()


# --- identifiants composites --------------------------------------------------------------------------------

@known_defect("ML-23", "un code magasin contenant le séparateur « / » garde son identifiant")
def test_store_code_with_separator():
    df = _panel(n_series=4, days=200)
    df["store_id"] = df["store_id"].map({"S0": "Nord / Est", "S1": "Sud"})
    m = _gbm(7).fit(df)
    X = features_at(m, df, df["date"].max(), [1])
    assert (X["store"] >= 0).all()
    assert sorted(X["store"].unique()) == sorted(m.stores.values())


@known_defect("ML-23", "deux séries dont la clé composite se confond sont refusées, jamais fusionnées")
def test_ambiguous_composite_keys_refused():
    d = pd.date_range("2024-01-01", periods=120, freq="D")
    a = pd.DataFrame({"date": d, "store_id": "A / B", "product_id": "C", "quantity": 1.0, "price": 1.0,
                      "on_promo": 0.0})
    b = a.assign(store_id="A", product_id="B / C", quantity=50.0)
    refused = False
    try:
        _gbm(7).fit(pd.concat([a, b], ignore_index=True))
    except ValueError as e:
        refused = "ambigu" in str(e)
    assert refused


def test_unicode_and_leading_zero_ids_preserved():
    df = _panel(n_series=4, days=200)
    df["store_id"] = df["store_id"].map({"S0": "007", "S1": "Épicerie-東京"})
    df["product_id"] = "0" + df["product_id"]
    m = _gbm(7).fit(df)
    assert set(m.stores) == {"007", "Épicerie-東京"} and all(p.startswith("0P") for p in m.products)


# --- scénario d'information ---------------------------------------------------------------------------------

@known_defect("ML-24", "l'arrêt anticipé est mesuré sans les promotions réelles futures (scénario sans plan)")
def test_early_stopping_holdout_has_no_realized_promotions(monkeypatch):
    seen = {}
    real = GlobalGBMForecaster._trial

    def spy(self, Xtr, ytr, Xho, yho, gho, scaled):
        seen["ho"] = Xho.copy()
        seen["tr"] = Xtr.copy()
        return real(self, Xtr, ytr, Xho, yho, gho, scaled)

    monkeypatch.setattr(GlobalGBMForecaster, "_trial", spy)
    _gbm(7).fit(_panel())
    assert seen["tr"]["on_promo_t"].max() == 1          # apprentissage : effet d'une promotion planifiée
    assert (seen["ho"]["on_promo_t"] == 0).all() and (seen["ho"]["on_promo_next"] == 0).all()


def test_future_promotions_without_plan_do_not_leak():
    from src.evaluation.backtest import backtest
    df = _panel()
    o = df["date"].min() + pd.Timedelta(days=380)
    m = _gbm(7).fit(df[df["date"] <= o])
    other = df.copy()
    after = other["date"] > o
    other.loc[after, "on_promo"] = 1.0 - other.loc[after, "on_promo"]
    a = backtest(m, df, [o], 7, df["date"].max(), m.spec)
    b = backtest(m, other, [o], 7, df["date"].max(), m.spec)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


def test_plan_available_at_origin_is_used():
    from src.evaluation.backtest import backtest
    df = _panel()
    o = df["date"].min() + pd.Timedelta(days=380)
    m = _gbm(7).fit(df[df["date"] <= o])
    days = pd.date_range(o + pd.Timedelta(days=1), periods=7)
    keys = df[["store_id", "product_id"]].drop_duplicates()
    plan = keys.merge(pd.DataFrame({"date": days}), how="cross").assign(on_promo=1.0)
    late = plan.assign(known_since=o + pd.Timedelta(days=1))
    early = plan.assign(known_since=o - pd.Timedelta(days=3))
    none = backtest(m, df, [o], 7, df["date"].max(), m.spec)
    ignored = backtest(m, df, [o], 7, df["date"].max(), m.spec, scenario="plan", plan=late)
    used = backtest(m, df, [o], 7, df["date"].max(), m.spec, scenario="plan", plan=early)
    assert np.array_equal(none["y_pred"].to_numpy(), ignored["y_pred"].to_numpy())
    assert used["y_pred"].sum() > none["y_pred"].sum()


@pytest.mark.parametrize("h", (7, pytest.param(14, marks=known_defect(
    "ML-04", "apprentissage et prévision du modèle global à l'horizon 14"))))
def test_train_and_inference_features_identical(h):
    """Même origine, même scénario (promotions réelles = plan parfait) : les vecteurs de caractéristiques du chemin
    d'apprentissage et du chemin de prévision sont identiques."""
    df = _panel()
    try:
        m = _gbm(h).fit(df)
    except KeyError as e:                     # avant L04 : store_dow_8 (ML-04)
        raise AssertionError(f"horizon {h} non entraînable : {e}") from e
    o = df["date"].min() + pd.Timedelta(days=330)
    stores, products = dict(m.stores), dict(m.products)
    train_x = features_at(m, df, o, range(1, h + 1))
    m.stores, m.products = stores, products
    fut = df[(df["date"] > o) & (df["date"] <= o + pd.Timedelta(days=h))].drop(columns="quantity")
    inf_x = m.inference_features(df[df["date"] <= o], fut) if hasattr(m, "inference_features") else None
    if inf_x is None:
        pytest.skip("chemin de prévision exposé à partir de L04")
    assert _diff(train_x[m.columns], inf_x[m.columns]) == []


# --- agrégats et espaces ------------------------------------------------------------------------------------

def test_aggregates_match_manual_computation():
    df = _panel(n_series=4, days=200, promo=False)
    o = df["date"].max()
    X = features_at(_gbm(7), df, o, [1])
    w = df[df["date"] > o - pd.Timedelta(days=28)]
    keys = df[["store_id", "product_id"]].drop_duplicates().sort_values(["store_id", "product_id"])
    for i, (st, pr) in enumerate(keys.itertuples(index=False)):
        prod = w[w["product_id"] == pr]["quantity"]
        store = w[w["store_id"] == st]["quantity"]
        assert X["prod_m28"].iloc[i] == pytest.approx(prod.sum() / (len(prod) if _new_aggregates() else 28))
        assert X["store_m28"].iloc[i] == pytest.approx(store.sum() / (len(store) if _new_aggregates() else 28))


def test_spaces_are_independent():
    a = _panel(n_series=4, days=200, seed=1)
    b = _panel(n_series=4, days=200, seed=2).assign(price=99.0)
    fut = a[a["date"] == a["date"].max()].drop(columns="quantity")
    fut = pd.concat([fut.assign(date=fut["date"] + pd.Timedelta(days=k)) for k in range(1, 8)], ignore_index=True)
    alone = _gbm(7).fit(a).predict(a, fut)
    _gbm(7).fit(b)                                    # un autre espace entraîné dans le même processus
    again = _gbm(7).fit(a).predict(a, fut)
    assert np.array_equal(alone.to_numpy(), again.to_numpy())


# --- ancien build.py (xgboost) ------------------------------------------------------------------------------

@pytest.mark.parametrize("h", (7, 14, 28))
def test_build_features_unchanged_by_future_sales(h):
    df = _panel(n_series=3, days=200)
    spec = FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [h, 2 * h],
                       [7, 28], False, "FR", ["price"])
    o = df["date"].min() + pd.Timedelta(days=150)
    rows = (df["date"] > o) & (df["date"] <= o + pd.Timedelta(days=h))
    enc = fit_encoders(df[df["date"] <= o], spec)
    a = build_features(df, spec, enc)[rows]
    b = build_features(_future_changed(df, o), spec, enc)[rows]
    assert _diff(a, b) == []


# --- compatibilité ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ("gbm_v1_h7", "gbm_v1_h7_yearly"))
def test_old_serialized_models_predict_identically(name):
    import joblib
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_m04_l00_defects import _panel as l00_panel
    exp = json.loads((FIX / "gbm_v1_expected.json").read_text(encoding="utf-8"))["models"][name]
    m = joblib.load(FIX / f"{name}.joblib")
    df = l00_panel(days=exp["days"])
    last = df["date"].max()
    fut = df[df["date"] == last].copy()
    fut = pd.concat([fut.assign(date=last + pd.Timedelta(days=k)) for k in range(1, 8)], ignore_index=True)
    fut["quantity"] = np.nan
    p = m.predict(df, fut).to_numpy()
    assert np.allclose(p, exp["predictions"], rtol=0, atol=1e-9)
