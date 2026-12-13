"""Plancher d'erreur dû au hasard des achats (src/evaluation/metrics.py)."""
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.evaluation.metrics import noise_floor, poisson_mad, wape


def test_poisson_mad_is_exact():
    for lam in (0.0, 0.3, 1.0, 2.6, 18.0, 250.0):
        k = np.arange(0, 2000)
        direct = (np.abs(k - lam) * poisson.pmf(k, lam)).sum()
        assert np.isclose(poisson_mad([lam])[0], direct, rtol=1e-9, atol=1e-12)


def test_perfect_forecast_of_the_mean_hits_the_floor():
    """Ventes Poisson prévues par leur vraie moyenne : l'erreur observée retombe sur le plancher."""
    rng = np.random.default_rng(0)
    lam = rng.uniform(0.5, 6, 4000)
    p = pd.DataFrame({"series_key": np.repeat(np.arange(400), 10), "origin": np.tile(np.repeat([0, 1], 5), 400),
                      "y_pred": lam, "y_true": rng.poisson(lam).astype(float)})
    f = noise_floor(p)
    assert abs(wape(p["y_true"], p["y_pred"]) - f["WAPE"]) < 0.02
    assert f["weekly_WAPE"] < f["WAPE"]          # les hasards se compensent sur plusieurs jours
