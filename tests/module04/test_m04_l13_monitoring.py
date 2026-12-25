"""M04-L13 : surveillance des prévisions émises (ML-50) et garde-fous de la règle d'alerte (ML-51).

Reproductions écrites et exécutées sur le code AVANT correction (xfail stricts au commit de reproduction),
puis non-régressions.
Données synthétiques de la session (`tests/conftest.py`) ; le run d'origine n'est jamais modifié.
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, write_config, write_dataset
from m04_defects import known_defect

ORIGIN = "2023-12-31"            # fin d'entraînement du run de la session = origine de la prévision émise


def _extended(correct: bool) -> pd.DataFrame:
    base = make_panel()
    new = make_panel(2)
    new = new[(new["date"] >= "2023-01-02") & (new["date"] < "2023-02-06")].copy()
    new["date"] = new["date"] + pd.Timedelta(weeks=52)                 # 2024-01-01 … 2024-02-04
    out = pd.concat([base, new], ignore_index=True)
    if correct:                 # correction APRÈS émission d'une vente ANTÉRIEURE à l'origine
        m = (out["date"] >= "2023-12-25") & (out["date"] <= ORIGIN)
        out.loc[m, "quantity"] = out.loc[m, "quantity"] * 4 + 5
    return out


def _write(root, panel, force=False):
    from src.config import load_config
    from src.data.load import import_sources
    write_dataset(root, panel)
    part = panel[panel["date"] >= "2023-11-01"]
    part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(root / "original" / "test.csv", index=False)
    cfg = load_config(write_config(root))
    import_sources(cfg, force=force)            # nouvel import : nouvelles ventes et correction
    return cfg


@pytest.fixture(scope="module")
def issued_then_corrected(cfg, trained_run, tmp_path_factory):
    from src.serve import service
    from src.serve.service import Ctx
    root = tmp_path_factory.mktemp("ml50")
    c = _write(root, make_panel())                                      # données jusqu'à l'origine
    shutil.copytree(trained_run, c.runs_dir / trained_run.name)
    shutil.copytree(cfg.reports_dir / trained_run.name, c.reports_dir / trained_run.name)
    ctx = Ctx("ml50-suivi", "suivi", "demo", c, None)
    per, info, _ = service.base_forecast(ctx, 7)                        # prévision ÉMISE à l'origine
    assert info["origin"] == ORIGIN
    issued = per[per["h"] <= 7].copy()
    c2 = _write(root, _extended(correct=True), force=True)                          # nouvelles ventes + correction
    ctx2 = Ctx("ml50-suivi", "suivi", "demo", c2, None)
    service.invalidate(ctx2.id)
    tr = service.tracking(ctx2, wait=True)
    return issued, tr, ctx2


@known_defect("ML-50", "semaine de l'origine rejouée sur l'historique corrigé")
def test_ml50_tracking_keeps_the_issued_forecast_after_a_correction(issued_then_corrected):
    issued, tr, _ = issued_then_corrected
    week = [w for w in tr["weeks"] if w["origin"] == ORIGIN]
    assert week, tr.get("error")
    # la semaine de l'origine compare au réel CE QUI A ÉTÉ ÉMIS, pas un rejeu sur l'historique corrigé
    assert week[0]["forecast"] == pytest.approx(float(issued["pred"].sum()), rel=1e-9)
    assert week[0].get("source") == "journal"


# --- ML-51 : règle d'alerte sur des effectifs insuffisants ou des semaines indéfinies -------------------------
REF = {"weekly_WAPE_mean": 0.2, "weekly_WAPE_min": 0.1, "weekly_WAPE_max": 0.3, "bias_pct": 0.0, "n_weeks": 8}


def _week(w, cov=None, n=None, actual=100.0, forecast=100.0):
    d = {"origin": "x", "weekly_WAPE": w, "actual": actual, "forecast": forecast}
    if cov is not None:
        d["stock_coverage"] = cov
    if n is not None:
        d["stock_coverage_n"] = n
    return d


@known_defect("ML-51", "semaine sans vente lue comme une mesure (NaN)")
def test_ml51_undefined_week_is_excluded_and_counted_not_read_as_a_measure():
    from src.evaluation import tracking as trk
    weeks = [_week(0.9), _week(float("nan"), actual=0.0), _week(0.9), _week(0.9)]
    st = trk.status(weeks, REF)
    # trois semaines DÉFINIES toutes pires que la pire semaine du test : dégradée ; la semaine sans vente est
    # comptée à part, jamais lue comme une erreur nulle ni comme une erreur infinie
    assert st["status"] == "degraded"
    assert st.get("undefined_weeks") == 1


@known_defect("ML-51", "alerte de couverture sur 8 valeurs")
def test_ml51_no_coverage_alert_on_an_insufficient_count():
    from src.evaluation import tracking as trk
    weeks = [_week(0.2, cov=0.5, n=2) for _ in range(4)]               # 8 valeurs < n_min(0,9) = 50
    st = trk.status(weeks, REF)
    assert st["status"] == "stable", st
    assert any("effectif" in m for m in st.get("not_evaluated", []))
