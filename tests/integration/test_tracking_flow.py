"""Suivi de bout en bout : de nouvelles ventes arrivent après l'entraînement du modèle en service.

Le run de la session est copié dans un environnement isolé dont les données sont prolongées de
9 semaines (même processus synthétique, autre tirage, mêmes jours de la semaine) :
  - « stable »  : rien ne change => pas d'alerte de dégradation ;
  - « erratique » : chaque vente × U(0,3 ; 1,7) => « dégradée » et alerte critique.
Ce sont 2 des scénarios de la simulation qui a servi à fixer la règle (taux de fausse alerte et de
détection : docs/methodology.md §11) ; ici on vérifie la chaîne complète, pas la statistique.
Le run d'origine et les données de la session ne sont pas modifiés."""
import shutil

import numpy as np
import pandas as pd
import pytest

from src.models.registry import load_json
from conftest import make_panel, write_config, write_dataset


def _extended(kind: str) -> pd.DataFrame:
    base = make_panel()
    seed = {"stable": 2, "erratique": 1}[kind]
    new = make_panel(seed)
    new = new[(new["date"] >= "2023-01-02") & (new["date"] < "2023-03-06")].copy()
    new["date"] = new["date"] + pd.Timedelta(weeks=52)              # 2024-01-01 … 2024-03-03
    new.loc[(new["store_id"] == "S3") & (new["product_id"] == "P1"), "quantity"] = 0.0   # reste inactive
    if kind == "erratique":
        rng = np.random.default_rng(1000 + seed)
        new["quantity"] = np.round(new["quantity"] * rng.uniform(0.3, 1.7, len(new)))
    return pd.concat([base, new], ignore_index=True)


def _ctx(root, trained_run, cfg_session, kind):
    from src.config import load_config
    from src.data.load import import_sources
    from src.serve.service import Ctx
    panel = _extended(kind)
    write_dataset(root, panel)
    # write_dataset coupe aux périodes de la session : on ajoute les nouvelles semaines au fichier test
    part = panel[panel["date"] >= "2023-11-01"]
    part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(root / "original" / "test.csv", index=False)
    cfg = load_config(write_config(root))
    import_sources(cfg)
    shutil.copytree(trained_run, cfg.runs_dir / trained_run.name)
    rep = cfg_session.reports_dir / trained_run.name
    shutil.copytree(rep, cfg.reports_dir / trained_run.name)
    return Ctx(f"suivi-{kind}", "suivi", "demo", cfg, None)


@pytest.fixture(scope="module")
def tracked(cfg, trained_run, tmp_path_factory):
    from src.serve import service
    out = {}
    for kind in ("stable", "erratique"):
        ctx = _ctx(tmp_path_factory.mktemp(f"suivi-{kind}"), trained_run, cfg, kind)
        first = service.tracking(ctx)
        out[kind] = (ctx, first, service.tracking(ctx, wait=True))
    return out


def test_test_report_has_weekly_reference(cfg, trained_run):
    a = load_json(cfg.reports_dir / trained_run.name / "metrics_test.json")["analysis"]
    assert len(a["by_origin"]) >= 4 and all(r["weekly_WAPE"] >= 0 for r in a["by_origin"])


def test_no_new_data_means_no_tracking(cfg, trained_run):
    from src.serve import service
    tr = service.tracking(service.get_ctx("demo"))
    assert tr["status"] == "none" and tr["weeks"] == []
    assert tr["first_week_complete_on"] == "2024-01-07"


def test_tracking_weeks_and_steady_level(tracked, trained_run):
    ctx, first, tr = tracked["stable"]
    assert first["status"] == "computing"                       # calcul en arrière-plan
    assert tr["trained_through"] == "2023-12-31" and tr["data_end"] == "2024-03-03"
    assert [w["origin"] for w in tr["weeks"]] == [str(d.date()) for d in
                                                  pd.date_range("2023-12-31", periods=9, freq="7D")]
    # M04-L02 : couverture du stock publiée seulement si les quantiles hebdomadaires existent (contrat de
    # `tracking.per_origin`) ; ce petit jeu (4 séries, 3 origines d'étalonnage) est en abstention
    q = load_json(trained_run / "quantiles.json")
    assert all(w["n_series"] >= 3 for w in tr["weeks"])
    week90 = bool(q.get("week") and (q["week"].get("levels") or {}).get("0.9"))    # M04-L09 : niveau étalonné
    assert all((w.get("stock_coverage") is not None) == week90 for w in tr["weeks"])
    assert tr["status"] == "stable" and tr["reasons"] == [] and tr["reference"]["n_weeks"] >= 4
    saved = load_json(ctx.cfg.runs_dir / trained_run.name / "tracking.json")
    assert saved["key"] == tr["key"]                            # résultat enregistré, pas recalculé
    from src.serve import service
    assert service.tracking(ctx)["computed_at"] == tr["computed_at"]


def test_erratic_sales_are_detected_and_alerted(tracked):
    from src.serve import service
    ctx, _, tr = tracked["erratique"]
    assert tr["status"] == "degraded" and tr["reasons"]
    assert tr["recent_weekly_WAPE"] > tr["reference"]["weekly_WAPE_max"]
    alerts = service.alerts(ctx, [])
    crit = [a for a in alerts if a["level"] == "critical" and "dégradent" in a["title"]]
    assert crit and "menu Fiabilité" in crit[0]["detail"] and crit[0]["expert"]
    steady = service.alerts(tracked["stable"][0], [])
    assert not any("dégradent" in a["title"] or "surveiller" in a["title"] for a in steady)
    # 9 semaines stables (>= 8) : une mise à jour est conseillée
    assert any("mise à jour conseillée" in a["title"] for a in steady)


def test_model_and_original_run_untouched(trained_run):
    assert not (trained_run / "tracking.json").exists()
