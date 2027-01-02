"""Fixtures communes. Tous les tests utilisent des données SYNTHÉTIQUES et une
configuration temporaire (`PIPELINE_CONFIG`) : ni les données réelles ni les
runs réels (models/runs) ne sont lus ou modifiés.

Panel synthétique : 4 séries quotidiennes sur 2023, saisonnalité hebdomadaire,
effet promo connu, plus une série « corrompue » (niveau ×100) mise en
quarantaine et une série qui cesse de vendre (inactive).
train 2023-01-01 → 08-31 · validation 09-01 → 10-31 · test 11-01 → 12-31.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

# Un seul dossier temporaire par session. Les processus enfants (multiprocessing en mode spawn sous
# Windows) réimportent ce fichier : ils réutilisent le dossier du parent, transmis par l'environnement,
# au lieu d'en créer un qui ne serait jamais effacé. Seul le processus créateur le supprime.
_INHERITED_TMP = os.environ.get("PDV_TESTS_TMP")
if _INHERITED_TMP and Path(_INHERITED_TMP).is_dir():
    _TMP, _TMP_OWNER = Path(_INHERITED_TMP), None
else:
    _TMP, _TMP_OWNER = Path(tempfile.mkdtemp(prefix="pdv_tests_")), os.getpid()
    os.environ["PDV_TESTS_TMP"] = str(_TMP)
    # Preuve d'appartenance lue par scripts/maintenance/clean-horizon.ps1 : sans ce marqueur, un dossier
    # resté après une session interrompue n'est jamais supprimé par l'outil de nettoyage.
    (_TMP / ".horizon-owner.json").write_text(
        '{"owner": "horizon", "project": "prediction-de-vente", "kind": "pytest-session"}', encoding="utf-8")
CONFIG_PATH = _TMP / "pipeline.yaml"
os.environ["PIPELINE_CONFIG"] = str(CONFIG_PATH)
os.environ["WORKSPACES_DIR"] = str(_TMP / "workspaces")
os.environ["HORIZON_SECURITY_DB"] = str(_TMP / "workspaces" / ".horizon-security.sqlite")
os.environ["HORIZON_ENV"] = "test"
os.environ["HORIZON_COOKIE_SECURE"] = "0"
os.environ["HORIZON_ENFORCE_TRAINING_CONTEXT"] = "0"
os.environ["HORIZON_WARMUP"] = "0"           # pas de préparation en arrière-plan pendant les tests
os.environ["HORIZON_INVENTORY_PREFETCH"] = "0"   # idem pour les ventes récentes de la file (M06-L05)

PERIODS = {"train": ("2023-01-01", "2023-08-31"),
           "validation": ("2023-09-01", "2023-10-31"),
           "test": ("2023-11-01", "2023-12-31")}
WEEKLY = np.array([0.8, 0.9, 1.0, 1.0, 1.2, 1.5, 0.6])


def make_panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    rows = []
    series = [("S1", "P1", 20.0), ("S1", "P2", 8.0), ("S2", "P1", 12.0), ("S2", "P2", 1500.0), ("S3", "P1", 5.0)]
    for store, prod, base in series:
        promo = (rng.random(len(dates)) < 0.1).astype(float)
        lam = base * WEEKLY[dates.dayofweek] * (1 + 0.5 * promo)
        qty = rng.poisson(lam).astype(float)
        if (store, prod) == ("S3", "P1"):
            qty[dates >= "2023-04-01"] = 0.0            # série devenue inactive
        rows.append(pd.DataFrame({"date": dates, "store_id": store, "product_id": prod,
                                  "quantity": qty, "price": 10.0 + rng.normal(0, 0.1, len(dates)).round(2),
                                  "on_promo": promo}))
    return pd.concat(rows, ignore_index=True)


def write_config(root: Path, **overrides) -> Path:
    cfg = {
        "seed": 42,
        "data": {
            "original_dir": str(root / "original"), "sources_dir": str(root / "sources"),
            "files": {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"},
            "date_col": "date", "series_cols": ["store_id", "product_id"], "target": "quantity",
            "known_future": ["price", "on_promo"],
            "excluded_series": [{"store_id": "S2", "product_id": "P2", "reason": "niveau x100 (test)"}],
        },
        "quality": {"level_ratio_vs_peers": 20, "inactive_days": 90},
        "forecast": {"horizon": 7},
        "features": {"lags": [7, 14], "windows": [7], "calendar_events": True},
        "validation": {"step_days": 7, "inner_holdout_days": 28},
        "selection": {"metric": "WAPE", "tolerance": 0.01,
                      "complexity_order": ["naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "xgboost"]},
        "models": {
            "naive": {}, "seasonal_naive": {}, "weekday_mean": {"weeks": 2}, "ets": {"fit_window_days": 120},
            "lightgbm": {"params": {"objective": "poisson", "n_estimators": 200, "learning_rate": 0.1,
                                    "num_leaves": 7, "min_child_samples": 10},
                         "grid": {"num_leaves": [7, 15]}},
            "xgboost": {"params": {"objective": "count:poisson", "n_estimators": 200, "learning_rate": 0.1,
                                   "max_depth": 3, "tree_method": "hist"},
                        "grid": {"max_depth": [3]}},
        },
        "paths": {"runs_dir": str(root / "runs"), "reports_dir": str(root / "reports")},
    }
    for k, v in overrides.items():
        cfg[k] = v
    path = root / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def write_dataset(root: Path, panel: pd.DataFrame) -> None:
    (root / "original").mkdir(parents=True, exist_ok=True)
    for split, (a, b) in PERIODS.items():
        part = panel[(panel["date"] >= a) & (panel["date"] <= b)]
        part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(root / "original" / f"{split}.csv", index=False)


def build_env(root: Path, panel: pd.DataFrame | None = None):
    from src.config import load_config
    from src.data.load import import_sources
    write_dataset(root, make_panel() if panel is None else panel)
    path = write_config(root)
    cfg = load_config(path)
    import_sources(cfg)
    return cfg


_SESSION_CFG = build_env(_TMP)


@pytest.fixture(scope="session")
def cfg():
    return _SESSION_CFG


@pytest.fixture
def fresh_env(tmp_path):
    """Environnement isolé (pour les tests qui modifient fichiers ou config)."""
    return build_env(tmp_path)


@pytest.fixture(scope="session")
def panel(cfg):
    from src.data.load import load_sales
    return load_sales(cfg).df


@pytest.fixture(scope="session")
def spec(cfg):
    from src.features.build import FeatureSpec
    return FeatureSpec.from_config(cfg)


@pytest.fixture(scope="session")
def trained_run(cfg):
    """Pipeline complet exécuté une fois : validation → test → production."""
    from src.evaluation.report import evaluate_test
    from src.models.train import fit_production, run_training
    run_dir = run_training(cfg)
    evaluate_test(cfg, run_dir.name)
    fit_production(cfg, run_dir.name)
    return run_dir


@pytest.fixture(scope="session")
def panel_factory():
    """Générateur du panel synthétique (pour construire d'autres scénarios)."""
    return make_panel


@pytest.fixture(scope="session")
def security_account():
    """Real ephemeral identity for API tests; no test-only auth bypass is enabled."""
    import secrets
    from src.security import auth

    auth.initialize_database()
    email = "qa-admin@example.invalid"
    password = secrets.token_urlsafe(32)
    user_id = auth.create_initial_platform_admin(email, "Synthetic QA Administrator", password)
    organization_id = auth.create_organization("Synthetic QA Organization")
    auth.add_membership(user_id, organization_id, "org_admin")
    return {"email": email, "password": password, "user_id": user_id,
            "organization_id": organization_id}


@pytest.fixture(scope="session")
def authenticated_client_factory(security_account):
    def create(app):
        from fastapi.testclient import TestClient

        client = TestClient(app)
        response = client.post("/api/auth/login", json={
            "email": security_account["email"], "password": security_account["password"],
        })
        assert response.status_code == 200, response.text
        csrf = client.cookies.get("horizon_csrf")
        assert csrf
        client.headers.update({"X-CSRF-Token": csrf})
        return client
    return create


def pytest_sessionfinish(session, exitstatus):
    if _TMP_OWNER != os.getpid():
        return                                  # une session imbriquée n'efface pas le dossier du parent
    import gc
    gc.collect()                                # referme les connexions SQLite encore référencées
    shutil.rmtree(_TMP, ignore_errors=True)
    os.environ.pop("PDV_TESTS_TMP", None)
