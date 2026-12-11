"""Test config.

- Puts the repository root on sys.path so `import src` works without install.
- Disables API prediction logs (they would be written into the repo).
- Points the inference module to an empty artifacts directory by default, so
  tests never depend on (or touch) the models in `models/artifacts`.
- Provides synthetic sales data and a small model trained once per session.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

os.environ.setdefault("PREDICTION_LOG_ENABLED", "false")

TEST_HORIZON = 7


def make_sales_df(n_days: int = 240, seed: int = 0) -> pd.DataFrame:
    """2 stores x 2 products, weekly seasonality + trend + promos.
    S2/P2 is discontinued: zero sales over the last 100 days."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for s_i, store in enumerate(["S1", "S2"]):
        for p_i, product in enumerate(["P1", "P2"]):
            level = 100 * (1 + s_i) + 40 * p_i
            weekly = np.array([0.8, 0.9, 1.0, 1.0, 1.2, 1.5, 0.6])
            promo = (rng.random(n_days) < 0.1).astype(int)
            price = 10.0 + 2 * p_i
            qty = level * weekly[dates.dayofweek] * (1 + 0.001 * np.arange(n_days)) * (1 + 0.3 * promo)
            qty = np.maximum(0, qty * rng.normal(1, 0.05, n_days)).round()
            if store == "S2" and product == "P2":
                qty[-100:] = 0
            for d, q, pr in zip(dates, qty, promo):
                rows.append({"date": d.strftime("%Y-%m-%d"), "store_id": store, "product_id": product,
                             "value": float(q * price), "quantity": int(q), "price": price, "on_promo": int(pr)})
    return pd.DataFrame(rows)


@pytest.fixture
def sales_df() -> pd.DataFrame:
    return make_sales_df()


@pytest.fixture(autouse=True)
def isolated_artifacts(tmp_path, monkeypatch):
    """Default: no trained model available (empty artifacts dir)."""
    from src.models import predict

    empty = tmp_path / "no_artifacts"
    empty.mkdir()
    monkeypatch.setattr(predict, "ARTIFACTS_PATH", empty)
    monkeypatch.setattr(predict, "_MODEL_CACHE", {})
    return empty


@pytest.fixture(scope="session")
def trained_dirs(tmp_path_factory):
    """Train small LightGBM + XGBoost models once on synthetic data."""
    from src.models import train

    base = tmp_path_factory.mktemp("training")
    data_path = base / "train.csv"
    make_sales_df().to_csv(data_path, index=False)
    artifacts, metrics = base / "artifacts", base / "metrics"
    artifacts.mkdir()
    (artifacts / "keep_me.txt").write_text("must survive training")
    code = train.main([
        "--data", str(data_path), "--out", str(artifacts), "--metrics-dir", str(metrics),
        "--horizon", str(TEST_HORIZON), "--valid-days", "21", "--test-days", "21",
        "--n-estimators", "80", "--tag", "test",
    ])
    assert code == 0
    return {"artifacts": artifacts, "metrics": metrics, "data": data_path}


@pytest.fixture
def trained_model(trained_dirs, monkeypatch):
    """Make the inference module use the session-trained models."""
    from src.models import predict

    monkeypatch.setattr(predict, "ARTIFACTS_PATH", trained_dirs["artifacts"])
    monkeypatch.setattr(predict, "_MODEL_CACHE", {})
    return trained_dirs
