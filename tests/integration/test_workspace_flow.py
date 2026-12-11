"""Parcours complet d'une entreprise : import d'un export de caisse → quarantaine →
entraînement (tâche) → prévision sur SES produits."""
import json

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def company(panel_factory):
    from src.workspace.ingest import ingest, set_exclusions, suggest_mapping
    from src.workspace.jobs import job_status, jobs_dir, run_job
    from src.workspace.store import create_workspace

    p = panel_factory(seed=3)
    rng = np.random.default_rng(0)
    p = p[p["quantity"] > 0].copy()                      # export « tickets » : jours sans vente absents
    p["stock"] = rng.integers(0, 40, len(p))             # quelques ruptures (stock = 0)
    raw = pd.DataFrame({"Jour": p["date"].dt.strftime("%d/%m/%Y"), "Magasin": p["store_id"],
                        "Code article": p["product_id"], "Quantite": p["quantity"].astype(int).astype(str),
                        "Prix": p["price"].map(lambda x: f"{x:.2f}".replace(".", ",")), "Promo": p["on_promo"],
                        "Stock": p["stock"]})
    ws = create_workspace("Hyper Test")
    m = suggest_mapping(list(raw.columns))
    m.update(date="Jour", product_id="Code article")
    summary = ingest(ws, raw, m, missing_days="zero", holidays="FR")
    set_exclusions(ws, summary["quality"]["corrupted"])
    # tâche exécutée dans ce processus (start_job lance la même fonction dans un sous-processus)
    jid = "test-job"
    (jobs_dir(ws.config_path) / f"{jid}.json").write_text(json.dumps(
        {"id": jid, "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat()}))
    run_job(ws.config_path, jid)
    return ws, summary, job_status(ws.config_path)


def test_ingest_summary(company):
    ws, summary, _ = company
    assert summary["plan"]["profile"].startswith("moyen")    # 365 jours d'historique
    assert summary["plan"]["test"] == ["2023-11-06", "2023-12-31"]          # 56 derniers jours
    assert summary["stats"]["n_series"] == 5 and summary["stats"]["stockout_days"] > 0
    assert summary["quality"]["corrupted"] == ["S2 / P2"]
    assert any("zéro vente" in n for n in summary["notes"])
    assert (ws.path / "upload").iterdir()


def test_job_completed_and_run_is_isolated(company):
    ws, _, status = company
    assert status["state"] == "done", status.get("error")
    run = json.loads((ws.path / "runs" / status["run_id"] / "run.json").read_text(encoding="utf-8"))
    assert run["stage"] == "production" and run["excluded_series"] == ["S2 / P2"]
    assert (ws.path / "reports" / status["run_id"] / "evaluation.md").exists()
    assert [s for s in status["steps"] if s[1].startswith("validation")]


def test_forecast_on_company_products(company):
    from src.data.load import load_sales
    from src.inference.predict import forecast
    ws, _, _ = company
    cfg = ws.config()
    assert cfg.data.stock_col == "stock"
    hist = load_sales(cfg).df
    res = forecast(hist, 14, cfg=cfg)
    assert len(res.per_series) == 14 * 4 and res.per_series["quantity_pred"].ge(0).all()
    assert res.model_info["run_id"] == ws.path.joinpath("runs").iterdir().__next__().name


def test_ui_workspace_smoke(company):
    from streamlit.testing.v1 import AppTest

    from src.config import ROOT
    ws, _, _ = company
    at = AppTest.from_file(str(ROOT / "src" / "ui" / "app.py"), default_timeout=120)
    at.session_state["space"] = ws.slug
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    [b for b in at.button if b.label == "Prévoir"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.label == "Unités prévues" for m in at.metric)
