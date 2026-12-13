"""Cible relative au niveau récent de chaque série (src/models/global_gbm.py, `scaled`).

Les arbres ne savent pas prolonger un niveau jamais vu à l'apprentissage : une série dont les
ventes triplent est sous-estimée par un modèle en unités absolues. Exprimée relativement au
niveau récent, la prévision suit. On vérifie aussi : pas de fuite, compatibilité des modèles
enregistrés avant (sans l'attribut), et le choix « auto » sur la réserve du train."""
import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureSpec
from src.models.global_gbm import GlobalGBMForecaster

PARAMS = {"params": {"n_estimators": 300, "num_leaves": 15, "min_child_samples": 20}}


def _panel(seed=0, growth_from=None, factor=3.0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    rows = []
    for i, base in enumerate([2.0, 4.0, 6.0, 8.0, 3.0, 5.0]):
        lam = base * (1 + 0.3 * (dates.dayofweek >= 5))
        if growth_from is not None and i == 0:
            lam = np.where(dates >= pd.Timestamp(growth_from), lam * factor, lam)   # niveau jamais vu
        rows.append(pd.DataFrame({"date": dates, "store_id": f"S{i % 2}", "product_id": f"P{i}",
                                  "quantity": rng.poisson(lam).astype(float)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def spec():
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", [], 7, [7, 14], [7])


def _fit(spec, train, scaling):
    return GlobalGBMForecaster(spec, {**PARAMS, "scaling": scaling}, seed=42, inner_holdout_days=28).fit(train)


def _week_after(panel, o):
    o = pd.Timestamp(o)
    hist = panel[panel["date"] <= o]
    fut = panel[(panel["date"] > o) & (panel["date"] <= o + pd.Timedelta(days=7))]
    return hist, fut


def test_relative_follows_a_level_never_seen_in_training(spec):
    # ventes ×12 à partir du 15/11 : niveau au-delà de toutes les séries vues (mesuré : vrai 191,
    # relatif 95, absolu 41 — l'absolu plafonne ; le relatif suit, avec le retard de la moyenne 56 j)
    panel = _panel(growth_from="2024-11-15", factor=12)
    train = panel[panel["date"] <= "2024-10-31"]              # la hausse n'est pas dans l'apprentissage
    hist, fut = _week_after(panel, "2024-12-15")
    p1 = fut["product_id"] == "P0"
    truth = fut.loc[p1, "quantity"].sum()
    rel = _fit(spec, train, True).predict(hist, fut.assign(quantity=np.nan))[p1].sum()
    absolute = _fit(spec, train, False).predict(hist, fut.assign(quantity=np.nan))[p1].sum()
    assert absolute / truth < 0.35
    assert rel > 1.8 * absolute


def test_default_is_relative_and_no_leak(spec):
    panel = _panel()
    m = GlobalGBMForecaster(spec, PARAMS, seed=42, inner_holdout_days=28).fit(panel[panel["date"] <= "2024-10-31"])
    assert m.scaled and "level" in m.columns and m.info["scaled"]
    hist, fut = _week_after(panel, "2024-11-20")
    fut = fut.assign(quantity=np.nan)
    a = m.predict(hist, fut)
    poisoned = pd.concat([hist, panel[panel["date"] > "2024-11-20"].assign(quantity=1e6)])
    assert np.allclose(a, m.predict(poisoned, fut))


def test_models_saved_before_still_predict_and_refit(spec):
    panel = _panel()
    m = _fit(spec, panel[panel["date"] <= "2024-10-31"], False)
    del m.scaled                                               # modèle enregistré avant cette version
    hist, fut = _week_after(panel, "2024-11-20")
    assert m.predict(hist, fut.assign(quantity=np.nan)).notna().all()
    m.refit(panel[panel["date"] <= "2024-11-20"])
    assert not getattr(m, "scaled", False)


def test_auto_compares_both_on_train_holdout_only(spec):
    panel = _panel()
    m = _fit(spec, panel[panel["date"] <= "2024-10-31"], "auto")
    assert set(m.info["holdout_weekly_WAPE_by_scaling"]) == {"absolue", "relative"}
    assert m.info["holdout_weekly_WAPE"] == min(m.info["holdout_weekly_WAPE_by_scaling"].values())
