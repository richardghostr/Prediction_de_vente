"""Consolidation complémentaire K3 : critère C5-D des quantiles discrets (`uncertainty.discrete_check`).

q est un quantile τ d'une variable discrète si P(Y < q) ≤ τ ≤ P(Y ≤ q). Données synthétiques, graine fixe.
"""
import numpy as np
import pytest
from scipy import stats


@pytest.mark.parametrize("tau", [0.025, 0.1, 0.9, 0.975])
def test_exact_poisson_quantiles_pass(tau):
    from src.models import uncertainty
    y = np.random.default_rng(0).poisson(3.0, 20000)
    q = np.full(len(y), stats.poisson.ppf(tau, 3.0))
    r = uncertainty.discrete_check(y, q, tau)
    assert r["ok"] is True and r["below"] <= tau <= r["at_or_below"] + r["margin"]


def test_quantile_too_high_or_too_low_fails():
    from src.models import uncertainty
    y = np.random.default_rng(1).poisson(8.0, 5000)
    exact = stats.poisson.ppf(0.9, 8.0)
    assert uncertainty.discrete_check(y, np.full(len(y), exact + 3), 0.9)["ok"] is False    # trop large
    assert uncertainty.discrete_check(y, np.full(len(y), exact - 3), 0.9)["ok"] is False    # trop étroit


def test_mass_at_zero_lower_bound_zero_is_a_correct_quantile():
    from src.models import uncertainty
    rng = np.random.default_rng(2)
    y = np.where(rng.random(5000) < 0.64, 0, rng.poisson(3, 5000) + 1)
    r = uncertainty.discrete_check(y, np.zeros(len(y)), 0.1)
    assert r["ok"] is True and r["below"] == 0.0 and r["at_or_below"] > 0.6      # couverture inclusive > 80 %
    assert uncertainty.discrete_check(y, np.ones(len(y)), 0.1)["ok"] is False    # 1 n'est pas un quantile 10 %


def test_insufficient_rows_abstain_with_a_motif_and_nan_are_ignored():
    from src.models import uncertainty
    r = uncertainty.discrete_check(np.ones(30), np.ones(30), 0.9)         # n_min(0,9) = 50
    assert r["ok"] is None and "effectif insuffisant" in r["motif"]
    y = np.r_[np.random.default_rng(3).poisson(3.0, 400), [np.nan] * 10]
    q = np.r_[np.full(400, stats.poisson.ppf(0.5, 3.0)), np.zeros(10)]
    assert uncertainty.discrete_check(y, q, 0.5)["n"] == 400
