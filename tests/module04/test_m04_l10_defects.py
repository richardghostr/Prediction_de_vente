"""M04-L10 : défauts constatés pendant l'intégration (ML-38 à ML-40), reproduits sur le code de 1849e8a.

Xfail stricts aux commits fe6bf18 / 020058b (vérifiés en XFAIL sur le code de base dans un worktree temporaire),
réussis après correction : non-régressions. N'utilise que des API existantes avant L10.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest




# --- ML-38 : devise inconnue ou non euro affichée en euros -------------------------------------------------------
def test_ml38_single_currency_is_published_with_revenue():
    from src.serve.service import _revenue_kpi
    per = pd.DataFrame({"revenue_pred": [10.0, 20.0], "currency": ["USD", "USD"]})
    k = _revenue_kpi(per)
    assert k["revenue"] == pytest.approx(30.0)
    assert k.get("revenue_currency") == "USD"


def test_ml38_unknown_currency_is_declared_unknown():
    from src.serve.service import _revenue_kpi
    k = _revenue_kpi(pd.DataFrame({"revenue_pred": [10.0, 20.0]}))
    assert "revenue_currency" in k and k["revenue_currency"] is None
    assert "devise" in (k.get("revenue_currency_motif") or "")


def test_ml38_ui_money_format_does_not_force_euro():
    src = (Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "js" / "ui.js").read_text(encoding="utf-8")
    line = next(x for x in src.splitlines() if "export const money" in x)
    body = src[src.index(line):src.index(line) + 600]
    assert 'currency: "EUR"' not in body


# --- ML-39 : méthode non déclarée annoncée comme repli ----------------------------------------------------------
def test_ml39_undeclared_method_is_not_announced_as_fallback():
    from src.inference.predict import fallback_report
    counts, warns = fallback_report(pd.Series(["non_declare"] * 14), 0, [])
    assert counts == {"non_declare": 14}
    assert not [w for w in warns if "repli" in w.lower()]


def test_ml39_selection_coverage_does_not_count_undeclared_as_fallback():
    from src.forecasting.selection import coverage
    p = pd.DataFrame({"series_key": ["a"] * 7, "origin": ["o"] * 7, "y_true": [1.0] * 7, "y_pred": [1.0] * 7,
                      "fallback_method": ["non_declare"] * 7})
    c = coverage(p)
    assert c["fallback_rows"] == 0 and c["methods"] == {"non_declare": 7}


# --- ML-40 : changement de version des données à date égale non signalé -----------------------------------------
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


# --- ML-42 : sentinelle « inconnue » publiée comme code de devise (recette HTTP L10) ------------------------------
def test_ml42_unknown_currency_sentinel_is_never_published_as_a_code():
    from src.forecasting import units
    from src.serve.service import _revenue_kpi
    per = pd.DataFrame({"revenue_pred": [10.0, 20.0], "currency": [units.UNKNOWN, units.UNKNOWN]})
    k = _revenue_kpi(per)
    assert k["revenue_currency"] is None
    assert "devise" in (k.get("revenue_currency_motif") or "")


# --- ML-43 : tableau de bord inutilisable avec plusieurs unités (recette navigateur L10) ---------------------------
def _run_charts(tmp_path, script):
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js absent : vérifié par la recette navigateur")
    js = Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "js"
    # M06-L01 : ui.js importe les modules purs errors.js et capabilities.js
    for name in ("charts.js", "ui.js", "errors.js", "capabilities.js"):
        shutil.copy(js / name, tmp_path / name)
    (tmp_path / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    # bouchon minimal : ui.js s'abonne à des événements de document au chargement ; aucun graphique n'est monté
    stub = ("globalThis.document = { addEventListener() {}, querySelector() { return null; }, "
            "querySelectorAll() { return []; }, documentElement: { dataset: {} } };\n"
            "globalThis.window = globalThis;\n"
            "globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });\n")
    (tmp_path / "probe.js").write_text(stub + script, encoding="utf-8")
    r = subprocess.run([node, str(tmp_path / "probe.js")], capture_output=True, text=True, timeout=60)
    return (r.stdout.strip() or r.stderr.strip()[-300:])


def test_ml43_total_chart_without_history_does_not_crash(tmp_path):
    out = _run_charts(tmp_path, """const { forecastChart } = await import("./charts.js");
try {
  forecastChart(null, { history: [], forecast: [{ date: "2024-07-01", y: 3, lo: null, hi: null }] });
  forecastChart(null, { history: [], forecast: [] });
  console.log("ok");
} catch (e) { console.log("crash " + e.name); }
""")
    assert out == "ok", out


def test_ml42_currency_code_helper_rejects_sentinel_and_missing_values():
    from src.forecasting import units
    from src.serve.service import currency_code
    assert currency_code("XOF") == "XOF"
    for v in (None, float("nan"), pd.NA, "", "  ", units.UNKNOWN):
        assert currency_code(v) is None, v


def test_ml43_dashboard_draws_no_common_total_for_mixed_units():
    src = (Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "js" / "views" / "dashboard.js") \
        .read_text(encoding="utf-8")
    lines = src.splitlines()
    i = next(n for n, x in enumerate(lines) if "forecastChart(" in x and "tot-chart" in x)
    assert "units_mixed" in lines[i - 1] + lines[i] and "else forecastChart(" in lines[i]
