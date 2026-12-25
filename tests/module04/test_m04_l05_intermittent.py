"""M04-L05 : Croston, SBA, TSB vérifiés sur des exemples calculables à la main (α = β = 0,1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureSpec
from src.models.intermittent import (CrostonForecaster, SBAForecaster, TSBForecaster, croston_state,
                                     tsb_state)

A = 0.1
START = pd.Timestamp("2024-01-01")


def _spec():
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], 7, [7], [7], False,
                       "FR", ["price"])


def _hist(values, store="S1", product="P1", start=START):
    v = np.asarray(values, float)
    return pd.DataFrame({"date": pd.date_range(start, periods=len(v)), "store_id": store, "product_id": product,
                         "quantity": v, "price": 1.0, "on_promo": 0.0})


def _fut(hist, h=7):
    o = hist["date"].max()
    keys = hist[["store_id", "product_id"]].drop_duplicates().values.tolist()
    return pd.DataFrame([{"date": o + pd.Timedelta(days=k), "store_id": s, "product_id": p, "price": 1.0,
                          "on_promo": 0.0} for s, p in keys for k in range(1, h + 1)])


def _predict(cls, values, **params):
    h = _hist(values)
    m = cls(_spec(), {"min_observed": 1, **params})
    return m.predict(h, _fut(h)), m


# Exemple 1 : y = 0 0 3 0 5. Première vente au 3e jour observé : z = 3, p = 3, π = 1/3.
# Croston, vente suivante (q = 2) : z = 3 + 0,1 (5 − 3) = 3,2 ; p = 3 + 0,1 (2 − 3) = 2,9 → 3,2 / 2,9.
# SBA : 0,95 × 3,2 / 2,9. TSB : jour 4 (0) π = 1/3 − 0,1/3 = 0,3 ; jour 5 (5) π = 0,3 + 0,1 × 0,7 = 0,37,
# z = 3,2 → 0,37 × 3,2 = 1,184.
EX1 = [0, 0, 3, 0, 5]


def test_croston_hand_example():
    assert croston_state(np.array(EX1, float), A) == pytest.approx((3.2, 2.9))
    p, _ = _predict(CrostonForecaster, EX1)
    assert np.allclose(p, 3.2 / 2.9)


def test_sba_hand_example():
    p, _ = _predict(SBAForecaster, EX1)
    assert np.allclose(p, 0.95 * 3.2 / 2.9)


def test_tsb_hand_example():
    assert tsb_state(np.array(EX1, float), A, A) == pytest.approx((0.37, 3.2))
    p, _ = _predict(TSBForecaster, EX1)
    assert np.allclose(p, 0.37 * 3.2)


@pytest.mark.parametrize("cls", (CrostonForecaster, SBAForecaster, TSBForecaster))
def test_unknown_days_are_skipped_not_zero(cls):
    """Jours inconnus intercalés : même résultat que sans eux (ni vente nulle, ni intervalle allongé)."""
    with_gaps = [0, 0, 3, np.nan, np.nan, 0, np.nan, 5]
    a, _ = _predict(cls, EX1)
    b, _ = _predict(cls, with_gaps)
    assert np.allclose(a, b)
    as_zero = [0, 0, 3, 0, 0, 0, 0, 5]
    c, _ = _predict(cls, as_zero)
    assert not np.allclose(a, c)


def test_constant_demand():
    v = [4.0] * 30
    assert np.allclose(_predict(CrostonForecaster, v)[0], 4.0)          # z = 4, p = 1
    assert np.allclose(_predict(SBAForecaster, v)[0], 0.95 * 4.0)
    assert np.allclose(_predict(TSBForecaster, v)[0], 4.0)              # π₀ = 1 reste 1


def test_long_gap():
    """y = 5, 20 zéros, 5 : q = 21 → p = 1 + 0,1 × 20 = 3 ; z = 5 → Croston 5 / 3."""
    v = [5.0] + [0.0] * 20 + [5.0]
    assert croston_state(np.array(v), A) == pytest.approx((5.0, 3.0))
    assert np.allclose(_predict(CrostonForecaster, v)[0], 5.0 / 3.0)


def test_changing_rate_tsb_decays_croston_does_not():
    """Après 30 jours sans vente : Croston reste à 5 (pas de mise à jour sans vente) ; TSB décroît : π = 0,9³⁰."""
    v = [5.0] * 4 + [0.0] * 30
    assert np.allclose(_predict(CrostonForecaster, v)[0], 5.0)
    assert np.allclose(_predict(TSBForecaster, v)[0], 5.0 * 0.9 ** 30)


@pytest.mark.parametrize("cls", (CrostonForecaster, SBAForecaster, TSBForecaster))
def test_all_zero_is_justified_zero(cls):
    h = _hist([0.0] * 40)
    m = cls(_spec())                                                    # min_observed par défaut : 28
    p = m.predict(h, _fut(h))
    assert (p == 0).all() and (m.last_fallback["fallback_method"] == "modele").all()


@pytest.mark.parametrize("cls", (CrostonForecaster, SBAForecaster, TSBForecaster))
def test_too_few_observed_days_falls_back_with_trace(cls):
    v = np.full(60, np.nan)
    v[-10:] = 2.0                                                       # 10 jours observés < 28
    h = _hist(v)
    m = cls(_spec())
    p = m.predict(h, _fut(h))
    assert np.allclose(p, 2.0)
    fb = m.last_fallback
    assert (fb["fallback_method"] == "historique_serie").all() and fb["fallback_motif"].str.contains("observ").all()


@pytest.mark.parametrize("cls", (CrostonForecaster, SBAForecaster, TSBForecaster))
def test_single_sale_falls_back(cls):
    v = [0.0] * 39 + [6.0]
    h = _hist(v)
    m = cls(_spec())
    m.predict(h, _fut(h))
    assert (m.last_fallback["fallback_method"] != "modele").all()


@pytest.mark.parametrize("cls", (CrostonForecaster, SBAForecaster, TSBForecaster))
def test_no_read_after_origin(cls):
    rng = np.random.default_rng(3)
    full = _hist(rng.poisson(0.4, 200))
    o = START + pd.Timedelta(days=150)
    fut = _fut(full[full["date"] <= o])
    a = cls(_spec()).predict(full[full["date"] <= o], fut)
    b = cls(_spec()).predict(full.assign(quantity=full["quantity"].where(full["date"] <= o, 50.0)), fut)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    assert np.isfinite(a).all() and (a >= 0).all()
