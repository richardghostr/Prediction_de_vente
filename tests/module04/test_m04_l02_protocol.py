"""M04-L02 : protocole temporel, disponibilité des covariables (ML-02), anti-fuite ; consolidation L01.

Principe des tests anti-fuite : on modifie une information POSTÉRIEURE à l'origine (ventes, promotions
réelles, prix observés) et l'on vérifie que les prévisions faites à cette origine sont identiques au bit près.
Données synthétiques (`conftest.make_panel`), dossier temporaire.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from m04_defects import known_defect

ORIGIN = pd.Timestamp("2023-09-10")


@pytest.fixture(scope="module")
def setup(cfg):
    from src.data.load import load_sales
    from src.features.build import FeatureSpec
    from src.models.global_gbm import GlobalGBMForecaster
    data = load_sales(cfg, splits=("train", "validation"))
    spec = FeatureSpec.from_config(cfg)
    model = GlobalGBMForecaster(spec, {"params": {"n_estimators": 40, "num_leaves": 7}}, inner_holdout_days=28)
    model.fit(data.period("train"))
    return data, spec, model


def _bt(model, panel, spec, data, **kw):
    from src.evaluation.backtest import backtest
    return backtest(model, panel, [ORIGIN], 7, data.boundaries["validation"][1], spec, **kw)


def _perturb(panel, col, fn):
    out = panel.copy()
    after = out["date"] > ORIGIN
    out.loc[after, col] = fn(out.loc[after, col])
    return out


# --- ML-02 : avant correction (xfail strict) ---------------------------------------------------------------

@known_defect("ML-02", "promotions réelles postérieures à l'origine lues sans plan")
def test_future_real_promotions_ignored_without_plan(setup):
    data, spec, model = setup
    a = _bt(model, data.df, spec, data)
    b = _bt(model, _perturb(data.df, "on_promo", lambda s: 1.0 - s), spec, data)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


class _Spy:
    """Modèle espion : enregistre le futur que le backtest lui transmet (indépendant de tout modèle)."""
    name = "spy"

    def __init__(self):
        self.futures, self.histories = [], []

    def predict(self, history, future):
        self.histories.append(history.copy())
        self.futures.append(future.copy())
        return pd.Series(0.0, index=future.index)


def _last_price_at_origin(panel):
    h = panel[panel["date"] <= ORIGIN].dropna(subset=["price"]).sort_values("date")
    return h.groupby(["store_id", "product_id"])["price"].last()


@known_defect("ML-02", "prix futurs observés transmis quand `price` n'est pas déclaré reporté (config par défaut)")
def test_future_observed_prices_not_transmitted(setup):
    data, spec, _ = setup
    spy = _Spy()
    _bt(spy, data.df, spec, data)
    fut = spy.futures[0]
    last = _last_price_at_origin(data.df)
    expected = last.reindex(pd.MultiIndex.from_frame(fut[["store_id", "product_id"]])).to_numpy()
    assert np.array_equal(fut["price"].to_numpy(), expected)


@known_defect("ML-02", "promotion réelle transmise comme si elle était planifiée")
def test_future_promotions_not_transmitted_without_plan(setup):
    data, spec, _ = setup
    spy = _Spy()
    _bt(spy, data.df, spec, data)
    assert (spy.futures[0]["on_promo"] == 0).all()
    assert (data.df.loc[data.df["date"] > ORIGIN, "on_promo"] > 0).any()       # des promotions ont bien eu lieu


# --- Invariants (vrais avant et après) ---------------------------------------------------------------------

def test_future_sales_never_seen(setup):
    data, spec, model = setup
    a = _bt(model, data.df, spec, data)
    b = _perturb(_perturb(data.df, "quantity", lambda s: s * 3 + 7), "_eval_target", lambda s: s * 3 + 7)
    b = _bt(model, b, spec, data)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())
    assert not np.array_equal(a["y_true"].to_numpy(), b["y_true"].to_numpy())   # la vérité, elle, change


def test_backtest_is_reproducible(setup):
    data, spec, model = setup
    pd.testing.assert_frame_equal(_bt(model, data.df, spec, data), _bt(model, data.df, spec, data))


def test_panel_seed_changes_data():
    assert not make_panel(0)["quantity"].equals(make_panel(1)["quantity"])


# --- Consolidation L01 : avant correction (xfail strict) ---------------------------------------------------

def _net_env(tmp_path, returned):
    from conftest import write_config, write_dataset
    from src.config import load_config
    from src.data.load import import_sources
    df = make_panel()
    df["day_status"] = np.where(df["quantity"] > 0, "observed", "explicit_zero")
    df["quantity_returned"] = 0.0
    m = (df["store_id"] == "S1") & (df["product_id"] == "P1") & (df["date"] == pd.Timestamp("2023-03-06"))
    df.loc[m, ["quantity", "quantity_returned"]] = [5.0, returned]
    write_dataset(tmp_path, df)
    cfg = load_config(write_config(tmp_path, target={"kind": "net"}))
    import_sources(cfg)
    return cfg


def _net_row(cfg):
    from src.data.load import load_sales
    df = load_sales(cfg).df
    m = (df["store_id"] == "S1") & (df["product_id"] == "P1") & (df["date"] == pd.Timestamp("2023-03-06"))
    return df.loc[m].iloc[0]


@known_defect("ML-13", "retour inconnu : jamais compté comme zéro retour en cible nette")
def test_net_unknown_returns_not_zero(tmp_path):
    row = _net_row(_net_env(tmp_path, np.nan))
    assert np.isnan(row["quantity"]) and np.isnan(row["_eval_target"])


@known_defect("ML-13", "retour négatif (invalide) : non admissible en cible nette")
def test_net_invalid_returns_not_admitted(tmp_path):
    row = _net_row(_net_env(tmp_path, -2.0))
    assert np.isnan(row["quantity"])


@known_defect("ML-14", "politique relue d'un run : empreinte vérifiée")
def test_tampered_policy_refused():
    from src.forecasting.target import TargetPolicy, policy_of_run
    good = TargetPolicy(kind="gross", imputed="train_only")
    pol = good.to_dict()
    pol["kind"] = "net"                                   # politique modifiée, empreinte d'origine conservée
    refused = False
    try:
        policy_of_run({"target": {"policy": pol, "policy_sha256": good.fingerprint()}})
    except Exception:  # noqa: BLE001
        refused = True
    assert refused


@known_defect("ML-14", "version de politique inconnue refusée")
def test_unknown_policy_version_refused():
    from src.forecasting.target import TargetPolicy, policy_of_run
    pol = TargetPolicy().to_dict()
    pol["version"] = 99
    refused = False
    try:
        policy_of_run({"target": {"policy": pol, "policy_sha256": "0" * 64}})
    except Exception:  # noqa: BLE001
        refused = True
    assert refused
