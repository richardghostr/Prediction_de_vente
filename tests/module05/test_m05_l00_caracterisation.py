"""M05-L00 : caractérisation du « stock conseillé » existant (référence initiale, aucun nouveau moteur).

Chaque test fige un comportement ACTUEL constaté par l'audit (`docs/module_05/AUDIT_EXISTANT.md`). Un test
marqué « défaut STK-xx » décrit un défaut du registre `docs/module_05/REGISTRE_DEFAUTS_STOCK.md`. Quand le lot
prévu corrige ce défaut, le test doit être inversé dans le même commit, et le registre mis à jour.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models import uncertainty
from src.models.registry import load_json

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "src" / "web" / "assets" / "js"


def _preds(n_series=12, n_origins=6, seed=50502):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_series):
        mu = 2.0 + s
        for o in range(n_origins):
            for h in range(1, 8):
                rows.append((f"s{s}", pd.Timestamp("2026-03-01") + pd.Timedelta(weeks=o), h,
                             float(rng.poisson(mu)), mu))
    return pd.DataFrame(rows, columns=["series_key", "origin", "h", "y_true", "y_pred"])


def test_weekly_coverage_ignores_weeks_with_an_unknown_or_censored_day():
    """STK-04 : une semaine contenant un jour de rupture (vente censurée → inconnue) sort de l'étalonnage ET de la
    couverture publiée. Les semaines où le stock réel a manqué ne sont donc jamais jugées."""
    p = _preds()
    full = len(uncertainty.weekly(p))
    p.loc[(p["series_key"] == "s0") & (p["h"] == 3), "y_true"] = np.nan      # rupture : demande inconnue
    assert len(uncertainty.weekly(p)) == full - p["origin"].nunique()


def test_stock_90_depends_only_on_the_weekly_forecast_not_on_the_product():
    """STK-02 : la table hebdomadaire est commune à toutes les séries d'un espace (aucune dimension produit ou
    profil). Deux produits de même prévision hebdomadaire reçoivent le même stock conseillé, quel que soit leur
    profil (régulier, intermittent, commandes rares)."""
    t = uncertainty.fit_tables(_preds(), source="test")["week"]
    assert set(t) >= {"levels", "p_min"} and "series" not in t and "profile" not in t
    a = uncertainty.quantile(t, np.array([30.0, 30.0]), 0.9)
    assert a[0] == a[1]


def test_zero_forecast_still_gets_a_small_pooled_stock_never_a_stop():
    """STK-03 (caractérisation) : une prévision hebdomadaire nulle (Z1) ne donne ni abstention ni stock nul ;
    q = p_min · (r_0,9 − 1), donc un petit stock tiré des séries à faible volume. Il ne couvre pas une reprise de
    commande (sonde `m05_l00_couverture.json` : 7,9 % des unités servies)."""
    t = uncertainty.fit_tables(_preds(), source="test")["week"]
    q0 = float(uncertainty.quantile(t, np.array([0.0]), 0.9)[0])
    assert np.isfinite(q0) and q0 >= 0
    assert q0 < t["p_min"]


def test_daily_quantiles_are_never_summed_for_the_weekly_stock():
    """Garde-fou conforme (à conserver) : le stock de la semaine vient de la table hebdomadaire, pas de la somme
    des quantiles journaliers, qui serait plus large (les écarts journaliers se compensent en partie)."""
    t = uncertainty.fit_tables(_preds(), source="test")
    day90 = uncertainty.quantile(t["day"], np.full(7, 5.0), 0.9).sum()
    week90 = float(uncertainty.quantile(t["week"], np.array([35.0]), 0.9)[0])
    assert week90 < day90


def test_stockout_rule_reads_end_of_day_stock_only():
    """STK-07 (caractérisation) : rupture = stock de fin de journée ≤ 0 avec une vente connue. Une rupture en cours
    de journée, puis un réassort le même jour, n'est pas détectée. Aucun autre champ de stock n'est lu."""
    from src.config import load_config
    from src.data.load import censor_stockouts
    import dataclasses
    base = load_config()
    cfg = dataclasses.replace(base, data=dataclasses.replace(base.data, stock_col="stock"))
    df = pd.DataFrame({cfg.data.target: [5.0, 3.0, 4.0], "stock": [0.0, 2.0, -1.0]})
    out, n = censor_stockouts(df, cfg)
    assert n == 2 and out[cfg.data.target].isna().tolist() == [True, False, True]


def test_no_operational_inventory_fields_exist_in_the_engine_config():
    """STK-01 : ni stock disponible courant, ni commandes ouvertes, ni délai fournisseur, ni contrainte de commande.
    Le seul champ de stock sert à censurer l'historique."""
    from src.config import DataConfig
    names = set(DataConfig.__dataclass_fields__)
    assert "stock_col" in names
    assert not names & {"lead_time", "lead_time_days", "on_order", "open_orders", "moq", "pack_size",
                        "review_period", "on_hand"}


def test_ui_no_longer_promises_nine_out_of_ten_per_product():
    """STK-05 — CONFINÉ en M05-L01 (test inversé) : plus de « 9 fois sur 10 (mesuré) » par produit, plus de
    « couvre la demande ». Défaut non résolu : la table reste commune à tous les produits (L03)."""
    s = (JS / "views" / "series.js").read_text(encoding="utf-8")
    f = (JS / "views" / "forecasts.js").read_text(encoding="utf-8")
    assert "9 fois sur 10 (mesuré" not in s and "couvre la demande" not in f
    assert "étalonnage commun à tous vos produits" in s and "étalonné en commun sur tous vos produits" in f


def test_ui_no_longer_tells_to_order_the_advised_stock():
    """STK-06 et STK-10 — CONFINÉS en M05-L01 (test inversé) : aucune consigne « commandez … » tirée d'un quantile
    de ventes ou d'un biais global. Défaut non résolu : aucune quantité à commander n'est calculable (L04)."""
    ui = (JS / "ui.js").read_text(encoding="utf-8")
    svc = (ROOT / "src" / "serve" / "service.py").read_text(encoding="utf-8")
    models = (JS / "views" / "models.js").read_text(encoding="utf-8")
    for txt in (ui, svc, models):
        assert "commandez le stock conseillé" not in txt and "commandez plutôt" not in txt.lower()
        assert "Commandez un peu moins" not in txt and "commander légèrement moins" not in txt


@pytest.fixture
def week_tables(trained_run, monkeypatch):
    """Table hebdomadaire injectée (même méthode que tests/integration/test_phase2_flow.py)."""
    from src.serve import service
    vp = pd.read_csv(trained_run / "validation_predictions.csv", parse_dates=["date", "origin"])
    run = load_json(trained_run / "run.json")
    monkeypatch.setattr(uncertainty, "MIN_TAIL", 1)
    tables = uncertainty.fit_tables(vp[vp["model"] == run["selected"]], source="validation")
    monkeypatch.setattr(uncertainty, "MIN_TAIL", 5)
    real = service.extras
    monkeypatch.setattr(service, "extras", lambda ctx: {**real(ctx), "quantiles": tables})
    service.invalidate()
    yield tables
    service.invalidate()


def test_stock_90_stays_a_7_day_quantity_whatever_the_horizon(trained_run, week_tables):
    """STK-08 : le tableau des prévisions place « Stock conseillé » à côté d'une prévision sur H jours, mais il
    vaut toujours 7 jours (h 1-7). Ni le délai de livraison ni la période de révision ne sont pris en compte."""
    from src.serve import service
    ctx = service.get_ctx("demo")
    t7 = {r["key"]: r for r in service.forecast_table(ctx, 7)["rows"]}
    t28 = {r["key"]: r for r in service.forecast_table(ctx, 28)["rows"]}
    assert t7 and set(t7) == set(t28)
    for k in t7:
        assert t28[k]["stock_90"] == t7[k]["stock_90"]
        assert t28[k]["forecast"] >= t7[k]["forecast"]
