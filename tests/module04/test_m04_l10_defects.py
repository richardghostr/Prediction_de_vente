"""M04-L10 : défauts constatés pendant l'intégration (ML-38 à ML-40), reproduits sur le code de 1849e8a.

N'utilise que des API existantes avant L10 : le fichier doit pouvoir échouer (xfail strict) sur le code de base.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from m04_defects import known_defect


# --- ML-38 : devise inconnue ou non euro affichée en euros -------------------------------------------------------
@known_defect("ML-38", "la devise unique n'est pas publiée avec le chiffre d'affaires")
def test_ml38_single_currency_is_published_with_revenue():
    from src.serve.service import _revenue_kpi
    per = pd.DataFrame({"revenue_pred": [10.0, 20.0], "currency": ["USD", "USD"]})
    k = _revenue_kpi(per)
    assert k["revenue"] == pytest.approx(30.0)
    assert k.get("revenue_currency") == "USD"


@known_defect("ML-38", "une devise inconnue n'est pas déclarée : l'interface l'affiche en euros")
def test_ml38_unknown_currency_is_declared_unknown():
    from src.serve.service import _revenue_kpi
    k = _revenue_kpi(pd.DataFrame({"revenue_pred": [10.0, 20.0]}))
    assert "revenue_currency" in k and k["revenue_currency"] is None
    assert "devise" in (k.get("revenue_currency_motif") or "")


@known_defect("ML-38", "le format monétaire de l'interface impose l'euro")
def test_ml38_ui_money_format_does_not_force_euro():
    src = (Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "js" / "ui.js").read_text(encoding="utf-8")
    line = next(x for x in src.splitlines() if "export const money" in x)
    body = src[src.index(line):src.index(line) + 600]
    assert 'currency: "EUR"' not in body


# --- ML-39 : méthode non déclarée annoncée comme repli ----------------------------------------------------------
@known_defect("ML-39", "fallback_report annonce un repli pour des lignes dont la méthode n'est pas déclarée")
def test_ml39_undeclared_method_is_not_announced_as_fallback():
    from src.inference.predict import fallback_report
    counts, warns = fallback_report(pd.Series(["non_declare"] * 14), 0, [])
    assert counts == {"non_declare": 14}
    assert not [w for w in warns if "repli" in w.lower()]


@known_defect("ML-39", "selection.coverage compte les lignes non déclarées comme replis")
def test_ml39_selection_coverage_does_not_count_undeclared_as_fallback():
    from src.forecasting.selection import coverage
    p = pd.DataFrame({"series_key": ["a"] * 7, "origin": ["o"] * 7, "y_true": [1.0] * 7, "y_pred": [1.0] * 7,
                      "fallback_method": ["non_declare"] * 7})
    c = coverage(p)
    assert c["fallback_rows"] == 0 and c["methods"] == {"non_declare": 7}


# --- ML-40 : changement de version des données à date égale non signalé -----------------------------------------
@known_defect("ML-40", "correction ou retour arrière à date égale : aucune alerte de désalignement")
def test_ml40_version_change_without_new_dates_is_flagged(cfg, trained_run, monkeypatch, tmp_path):
    from src.serve import service
    from src.workspace import versions
    service.invalidate()
    run = json.loads((trained_run / "run.json").read_text(encoding="utf-8"))
    run = {**run, "dataset_version_id": "dsv_ancienne"}
    monkeypatch.setattr(service, "get_run", lambda ctx, run_id=None: (trained_run, run))
    monkeypatch.setattr(versions, "read_current", lambda path: {"dataset_version_id": "dsv_corrigee"})
    ws = SimpleNamespace(path=tmp_path, meta={}, meta_path=tmp_path / "workspace.json", slug="l10-ml40")
    ctx = service.Ctx("l10-ml40", "Espace synthétique", "workspace", cfg, ws)
    titles = [a["title"] for a in service.alerts(ctx, [])]
    service.invalidate()
    assert any("données ont changé" in t for t in titles), titles
