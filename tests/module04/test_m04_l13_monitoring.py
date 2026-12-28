"""M04-L13 : surveillance des prévisions émises (ML-50) et garde-fous de la règle d'alerte (ML-51).

Reproductions écrites et exécutées sur le code AVANT correction (xfail stricts au commit `ec9adc7`),
puis non-régressions.
Données synthétiques de la session (`tests/conftest.py`) ; le run d'origine n'est jamais modifié.
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, write_config, write_dataset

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


def test_ml50_tracking_keeps_the_issued_forecast_after_a_correction(issued_then_corrected):
    issued, tr, _ = issued_then_corrected
    week = [w for w in tr["weeks"] if w["origin"] == ORIGIN]
    assert week, tr.get("error")
    # la semaine de l'origine compare au réel CE QUI A ÉTÉ ÉMIS, pas un rejeu sur l'historique corrigé
    assert week[0]["forecast"] == pytest.approx(float(issued["pred"].sum()), rel=1e-9)
    assert week[0].get("source") == "journal"


def test_ml50_issued_forecast_is_never_rewritten(issued_then_corrected):
    from src.evaluation import journal
    from src.serve import service
    issued, tr, ctx = issued_then_corrected
    run_dir, _ = service.get_run(ctx)
    metas = journal.issues(run_dir)
    first = [m for m in metas if m["origin"] == ORIGIN]
    assert first, "aucune émission journalisée à l'origine"
    rows = journal.load_rows(run_dir, first[0])
    assert float(rows[rows["h"] <= 7]["pred"].sum()) == pytest.approx(float(issued["pred"].sum()), rel=1e-9)
    # émissions publiées à part, rejeux marqués : aucune semaine sans source
    assert all(w.get("source") in ("journal", "rejeu") for w in tr["weeks"])
    assert tr["sources"]["journal"] >= 1 and tr["sources"]["rejeu"] >= 1


def test_ml50_initial_and_corrected_actuals_are_distinguished(tmp_path):
    """Un réel figé à sa première lecture ; une valeur différente lue ensuite est « corrigée », à côté."""
    from src.evaluation import journal
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    d = pd.date_range("2024-01-01", periods=7, freq="D")
    per = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "h": range(1, 8), "pred": 10.0})
    meta_r = journal.record(run_dir, per, run={"run_id": "r1", "selected": "naive"},
                            info={"origin": "2023-12-31"}, date_col="date", series_cols=["store_id", "product_id"],
                            horizon=7, dataset_version_id="dsv-1", dataset_status="ok")
    assert meta_r["written"] and not journal.record(
        run_dir, per.assign(pred=99.0), run={"run_id": "r1", "selected": "naive"}, info={"origin": "2023-12-31"},
        date_col="date", series_cols=["store_id", "product_id"], horizon=7, dataset_version_id="dsv-1",
        dataset_status="ok")["written"]                                 # jamais réécrite
    meta = journal.issues(run_dir)[0]
    hist = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": 8.0})
    hist.loc[6, "quantity"] = np.nan                                     # jour inconnu : jamais 0
    a1 = journal.actuals(run_dir, meta, hist, "quantity", "dsv-1")
    assert a1["y_initial"].isna().sum() == 1 and not a1["corrected"].any()
    hist2 = hist.copy()
    hist2.loc[0, "quantity"] = 30.0                                      # correction après coup
    hist2.loc[6, "quantity"] = 8.0                                       # jour enfin connu
    a2 = journal.actuals(run_dir, meta, hist2, "quantity", "dsv-2")
    assert a2.loc[0, "y_initial"] == 8.0 and a2.loc[0, "y_current"] == 30.0 and bool(a2.loc[0, "corrected"])
    assert a2.loc[6, "y_initial"] == 8.0 and a2.loc[6, "version_initial"] == "dsv-2"
    assert int(a2["corrected"].sum()) == 1
    assert (journal.load_rows(run_dir, meta)["pred"] == 10.0).all()


# --- ML-51 : règle d'alerte sur des effectifs insuffisants ou des semaines indéfinies -------------------------
REF = {"weekly_WAPE_mean": 0.2, "weekly_WAPE_min": 0.1, "weekly_WAPE_max": 0.3, "bias_pct": 0.0, "n_weeks": 8}


def _week(w, cov=None, n=None, actual=100.0, forecast=100.0):
    d = {"origin": "x", "weekly_WAPE": w, "actual": actual, "forecast": forecast}
    if cov is not None:
        d["stock_coverage"] = cov
    if n is not None:
        d["stock_coverage_n"] = n
    return d


def test_ml51_undefined_week_is_excluded_and_counted_not_read_as_a_measure():
    from src.evaluation import tracking as trk
    weeks = [_week(0.9), _week(float("nan"), actual=0.0), _week(0.9), _week(0.9)]
    st = trk.status(weeks, REF)
    # trois semaines DÉFINIES toutes pires que la pire semaine du test : dégradée ; la semaine sans vente est
    # comptée à part, jamais lue comme une erreur nulle ni comme une erreur infinie
    assert st["status"] == "degraded"
    assert st.get("undefined_weeks") == 1


def test_ml51_no_coverage_alert_on_an_insufficient_count():
    from src.evaluation import tracking as trk
    weeks = [_week(0.2, cov=0.5, n=2) for _ in range(4)]               # 8 valeurs < n_min(0,9) = 50
    st = trk.status(weeks, REF)
    assert st["status"] == "stable", st
    assert any("effectif" in m for m in st.get("not_evaluated", []))


def test_ml51_coverage_alert_still_raised_on_a_sufficient_count():
    from src.evaluation import tracking as trk
    weeks = [_week(0.2, cov=0.5, n=20) for _ in range(4)]              # 80 valeurs ≥ 50
    st = trk.status(weeks, REF)
    # M05-L10-BIS : contrat textuel migré (ancien libellé « stock conseillé » confiné en M05-L01) : l'alerte de
    # couverture reste levée, avec son motif métier, et le libellé trompeur n'est jamais affiché
    assert st["status"] == "watch" and any("quantile nominal 90 %" in r and "plus souvent qu'attendu" in r
                                           for r in st["reasons"])
    assert not any("stock conseillé" in r for r in st["reasons"])


def test_explain_sheet_reads_monitoring_as_is(tmp_path):
    """La fiche lit le suivi et le journal tels quels ; un suivi antérieur à L13 est dit « rejoué »."""
    import json
    from src.serve import explain as ex
    run = {"run_id": "r1", "zero_rule": {"method": "zero_observe", "days": 56, "version": 1}}
    m = ex.monitoring(tmp_path, run)
    assert m["status"] is None and m["issued_forecasts"] == 0 and "pas encore calculé" in m["motif"]
    assert m["zero_rule"]["days"] == 56
    (tmp_path / "tracking.json").write_text(json.dumps({"status": "stable", "weeks": [{}, {}]}), encoding="utf-8")
    m = ex.monitoring(tmp_path, run)
    assert m["weeks"] == 2 and m["sources"] is None and "avant M04-L13" in m["motif"]
    (tmp_path / "tracking.json").write_text(json.dumps({
        "status": "watch", "weeks": [{}, {}, {}], "sources": {"journal": 1, "rejeu": 2}, "undefined_weeks": 0,
        "not_evaluated": ["couverture du stock conseillé non évaluée : effectif insuffisant (8 valeur(s), au moins 50)"]}),
        encoding="utf-8")
    m = ex.monitoring(tmp_path, run)
    assert m["sources"] == {"journal": 1, "rejeu": 2} and m["motif"] is None
    cards = ex.business({"run": {"is_active": True, "newer_not_active": None}, "selection": {"selected": None},
                         "target": {}, "units": {}, "alignment": {"status": "aligne", "motif": None},
                         "intervals": {"status": "x", "motif": None}, "promotions": {"status": "x", "motif": None},
                         "fallbacks": {"validation": {}}, "methodology": {"status": "m04"}, "monitoring": m,
                         "performance": {"status": "x", "selected": None, "motif": None},
                         "horizons": {"items": [], "motif": None}})
    card = [c for c in cards if c["id"] == "monitoring"]
    assert card and card[0]["level"] == "warning" and "1 sur la prévision réellement émise" in card[0]["text"]
