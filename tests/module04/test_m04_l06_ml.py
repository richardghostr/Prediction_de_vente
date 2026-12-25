"""M04-L06 : réglages d'apprentissage du modèle global (promotions, arrêt anticipé, traçabilité) et totaux partiels.

Données synthétiques en mémoire, graine fixe."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureSpec
from src.models.global_gbm import PROMO_STRATEGIES, GlobalGBMForecaster

START = pd.Timestamp("2024-01-01")


def _spec(**kw) -> FeatureSpec:
    base = dict(date_col="date", series_cols=["store_id", "product_id"], target="quantity",
                known_future=["price", "on_promo"], horizon=7, lags=[7], windows=[7, 28], calendar_events=False,
                holiday_country="FR", carried_forward=["price"])
    base.update(kw)
    return FeatureSpec(**base)


def _panel(n=200, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(6):
        promo = (rng.random(n) < 0.15).astype(float)
        q = rng.poisson(5 * (1 + promo))
        out.append(pd.DataFrame({"date": pd.date_range(START, periods=n), "store_id": f"S{i % 2}",
                                 "product_id": f"P{i}", "quantity": q.astype(float), "price": 10.0,
                                 "on_promo": promo}))
    return pd.concat(out, ignore_index=True)


def _design(strategy):
    from src.models.global_gbm import _Panel
    df = _panel()
    m = GlobalGBMForecaster(_spec(), {"promo_training": strategy, "n_jobs": 1})
    keys, so, po = m._ids(df)
    m.stores = {v: i for i, v in enumerate(sorted(set(so.values())))}
    m.products = {v: i for i, v in enumerate(sorted(set(po.values())))}
    P = _Panel(df, m.spec, keys, df["date"].max(), so, po, version=m._fv())
    m.yearly = False
    origins = list(range(40, 180, 7))
    return m._design(P, origins, 190, training=True), m._design(P, origins, 190, training=False)


def test_promo_training_realise_keeps_realized_promotions():
    (Xt, _), (Xr, _) = _design("realise")
    assert np.array_equal(Xt["on_promo_t"].to_numpy(), Xr["on_promo_t"].to_numpy())
    assert Xt["on_promo_t"].sum() > 0


def test_promo_training_sans_plan_zeroes_planned_columns_only_in_training():
    (Xt, yt), (Xr, yr) = _design("sans_plan")
    assert (Xt["on_promo_t"] == 0).all() and (Xt["on_promo_next"] == 0).all()
    assert Xr["on_promo_t"].sum() > 0                                     # hors apprentissage : inchangé
    assert np.array_equal(yt, yr)                                         # cibles inchangées
    others = [c for c in Xt.columns if not c.startswith("on_promo")]
    assert Xt[others].equals(Xr[others])                                  # rien d'autre ne change


def test_promo_training_mixte_zeroes_one_origin_out_of_two():
    (Xt, _), (Xr, _) = _design("mixte")
    zeroed = (Xt["on_promo_t"] == 0) & (Xr["on_promo_t"] > 0)
    assert zeroed.any() and (Xt["on_promo_t"] > 0).any()


def test_unknown_promo_strategy_is_refused():
    with pytest.raises(ValueError):
        GlobalGBMForecaster(_spec(), {"promo_training": "devine"})
    assert PROMO_STRATEGIES == ("realise", "sans_plan", "mixte")


def test_training_settings_are_published_and_old_models_get_defaults():
    params = {"params": {"n_estimators": 40}, "n_jobs": 1, "promo_training": "mixte", "early_stopping_rounds": 20}
    m = GlobalGBMForecaster(_spec(calendar_events=True), params, seed=7, inner_holdout_days=28).fit(_panel())
    t = m.describe()["training"]
    assert t["seed"] == 7 and t["promo_training"] == "mixte" and t["early_stopping_rounds"] == 20
    assert t["calendar_events"] is True and t["holiday_country"] == "FR"
    del m.promo_training, m.early_stopping_rounds                         # modèle sérialisé avant L06
    t = m.describe()["training"]
    assert t["promo_training"] == "realise" and t["early_stopping_rounds"] == 100


def test_early_stopping_rounds_is_used():
    a = GlobalGBMForecaster(_spec(), {"params": {"n_estimators": 2000, "learning_rate": 0.3}, "n_jobs": 1,
                                      "early_stopping_rounds": 5}, inner_holdout_days=28).fit(_panel())
    b = GlobalGBMForecaster(_spec(), {"params": {"n_estimators": 2000, "learning_rate": 0.3}, "n_jobs": 1,
                                      "early_stopping_rounds": 200}, inner_holdout_days=28).fit(_panel())
    assert a.best_iteration <= b.best_iteration


def test_same_seed_same_model_and_seed_changes_only_through_sampling():
    kw = dict(inner_holdout_days=28)
    nobag = {"params": {"n_estimators": 60, "subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0},
             "n_jobs": 1}
    fut_hist = _panel()
    o = fut_hist["date"].max()
    fut = pd.DataFrame([{"date": o + pd.Timedelta(days=k), "store_id": f"S{i % 2}", "product_id": f"P{i}",
                         "price": 10.0, "on_promo": 0.0} for i in range(6) for k in range(1, 8)])
    p42 = GlobalGBMForecaster(_spec(), nobag, seed=42, **kw).fit(fut_hist).predict(fut_hist, fut)
    p7 = GlobalGBMForecaster(_spec(), nobag, seed=7, **kw).fit(fut_hist).predict(fut_hist, fut)
    assert np.allclose(p42, p7, rtol=0, atol=1e-9)                        # sans échantillonnage : graine sans effet


# --- totaux partiels (décision L05) ----------------------------------------------------------------------------

def test_totals_declared_partial_when_series_abstain(tmp_path):
    from conftest import write_config
    from src.config import load_config
    from src.inference.predict import forecast
    from src.models.baselines import NaiveForecaster
    cfg = load_config(write_config(tmp_path))
    a = pd.DataFrame({"date": pd.date_range(START, periods=60), "store_id": "S1", "product_id": "P1",
                      "quantity": 6.0, "price": 10.0, "on_promo": 0.0})
    new = a.tail(5).assign(product_id="PNEW", quantity=np.nan)
    hist = pd.concat([a, new], ignore_index=True)
    run = {"run_id": "l06", "selected": "naive", "spec": {"horizon": 7, "lags": [7], "windows": [7]},
           "periods": {"validation": ["2024-01-01", "2024-02-29"]}}
    spec = _spec(lags=[7], windows=[7])
    res = forecast(hist, 7, cfg=cfg, model=NaiveForecaster(spec), run=run)
    assert res.model_info["totals"] == {"partial": True, "series_excluded": 1,
                                        "detail": "1 série(s) sans prévision exclue(s) des totaux"}
    assert any("PARTIELS" in w for w in res.warnings)
    full = forecast(a, 7, cfg=cfg, model=NaiveForecaster(spec), run=run)
    assert full.model_info["totals"]["partial"] is False


def test_dashboard_partial_alert():
    from src.serve.service import _with_partial_alert
    info = {"totals": {"partial": True, "series_excluded": 2}, "abstained_series": ["S1 / A", "S1 / B"]}
    out = _with_partial_alert([{"level": "info", "title": "x", "detail": "y"}], info)
    assert out[0]["title"] == "Totaux partiels" and out[0]["level"] == "warning"
    assert _with_partial_alert([], {"totals": {"partial": False}}) == []


def test_l06_settings_requalified_on_development_only():
    """ML-01 (volet L06) : SCALING, calendrier et paramètres LightGBM re-décidés sur la validation de
    développement ; la marge de sélection reste à re-décider en L07 (ML-01 reste partiel)."""
    from src.evaluation.protocol import SETTINGS_PROVENANCE
    for key in ("global_gbm.SCALING", "calendar_events", "lightgbm.params"):
        prov = SETTINGS_PROVENANCE[key]["provenance"]
        assert "validation de développement" in prov and "M04-L06" in prov, key
        assert "test" not in prov and "externe" not in prov, key
        assert SETTINGS_PROVENANCE[key]["history"], key      # l'origine historique reste publiée
    margin = SETTINGS_PROVENANCE["selection.reference_margin"]
    assert "test" in margin["provenance"] and margin["lot"].startswith("L07")


def test_l06_lightgbm_defaults_match_pipeline_config():
    """Le paramètre re-qualifié (min_child_samples 300) est le même dans le code et dans la configuration livrée,
    et les autres paramètres hérités ne divergent pas."""
    from pathlib import Path
    import yaml
    from src.models import global_gbm
    # fichier livré (tests/conftest.py redirige la configuration active vers une copie de test allégée)
    shipped = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"
    cfg = yaml.safe_load(shipped.read_text(encoding="utf-8"))
    assert cfg["models"]["lightgbm"]["params"] == global_gbm.DEFAULT_PARAMS
    assert global_gbm.DEFAULT_PARAMS["min_child_samples"] == 300
    assert global_gbm.SCALING is True and global_gbm.PROMO_TRAINING == "realise"
    assert cfg["features"]["calendar_events"] is True


def test_l06_old_default_follows_new_default_but_user_choice_is_kept():
    """Un espace resté sur l'ancienne valeur par défaut (100) n'a rien choisi : il suit la nouvelle valeur ; une
    valeur choisie par l'utilisateur (50) est capturée et réappliquée (ING-06, jamais écrasée)."""
    import copy
    from src.workspace import config_migrations as cm
    cur = cm.current_defaults()
    old = copy.deepcopy(cur)
    old["models"]["lightgbm"]["params"]["min_child_samples"] = 100
    assert cm.capture_overrides(old) == {}
    mine = copy.deepcopy(cur)
    mine["models"]["lightgbm"]["params"]["min_child_samples"] = 50
    assert cm.capture_overrides(mine) == {"models": {"lightgbm": {"params": {"min_child_samples": 50}}}}
