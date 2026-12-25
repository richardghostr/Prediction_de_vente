"""Suivi des prévisions dans le temps : le modèle EN SERVICE, rejoué sur les ventes arrivées APRÈS
son entraînement.

Le modèle de production est entraîné jusqu'à T (`production_trained_through`). Quand de nouvelles
ventes sont importées, on rejoue exactement ce qu'il aurait prévu chaque semaine : origines
T, T+7, T+14…, historique ≤ origine, 7 jours prévus, comparés au réel. C'est le protocole du test
(src/evaluation/backtest.py), sur des données que le modèle n'a jamais vues : les chiffres sont
directement comparables à ceux du test. Seules les semaines complètes sont comptées.

Règle (référence = les semaines du test ; erreur = WAPE hebdomadaire) :
  - « dégradée »     : la moyenne des 4 dernières semaines dépasse à la fois la PIRE semaine du test
                       et 1,25 × la moyenne du test, ou les 3 dernières semaines dépassent toutes la
                       pire semaine du test ;
  - « à surveiller » : les 2 dernières semaines dépassent la pire semaine du test, ou (sur 4 semaines)
                       le biais s'écarte de plus de 10 points de celui du test, ou le stock conseillé
                       (quantile 90 %) a suffi moins de 75 % du temps ;
  - « stable »       : sinon.
Une première version (« dégradée » dès 2 semaines au-dessus de la pire, ou moyenne > 1,25 × test ;
« à surveiller » dès 1 semaine) donnait 30 % de fausses alertes « dégradée » et 50 % de « à surveiller »
sur 9 semaines de ventes SANS changement (simulation, 40 tirages, 4 séries). Celle-ci : 5 % et 10 %,
en détectant 80 à 93 % des dérives simulées (ventes plus erratiques, grosses commandes aléatoires).
Une seule mauvaise semaine ne déclenche rien : c'est le bruit normal (cf. docs/methodology.md §11).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.evaluation.backtest import backtest
from src.evaluation.metrics import wape
from src.models import uncertainty

RECENT = 4               # semaines prises en compte pour la moyenne, le biais et la couverture
DEGRADED_RATIO = 1.25
BIAS_GAP = 0.10
MIN_COVERAGE = 0.75
REFRESH_WEEKS = 8        # au-delà, une mise à jour est conseillée même si tout va bien


def origins_after(trained_through, data_end, horizon: int, step: int = 7) -> List[pd.Timestamp]:
    """Origines hebdomadaires dont la semaine prévue est entièrement connue."""
    t, end = pd.Timestamp(trained_through), pd.Timestamp(data_end)
    out, o = [], t
    while o + pd.Timedelta(days=horizon) <= end:
        out.append(o)
        o += pd.Timedelta(days=step)
    return out


def per_origin(preds: pd.DataFrame, tables: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Une ligne par semaine prévue : réel, prévu, erreur jour et semaine, biais, couverture du stock."""
    rows = []
    for o, g0 in preds.dropna(subset=["y_true"]).groupby("origin"):
        # M04-L09 (ML-33) : une abstention n'est jamais une prévision nulle ; comptée à part
        g = g0[g0["y_pred"].notna()]
        y, p = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
        w = g.groupby("series_key")[["y_true", "y_pred"]].sum()
        r = {"origin": str(pd.Timestamp(o).date()),
             "start": str((pd.Timestamp(o) + pd.Timedelta(days=1)).date()),
             "end": str(pd.Timestamp(g["date"].max()).date()) if "date" in g else None,
             "n_series": int(g["series_key"].nunique()), "abstentions": int(len(g0) - len(g)),
             "actual": float(y.sum()), "forecast": float(p.sum()),
             "WAPE": wape(y, p), "weekly_WAPE": wape(w["y_true"], w["y_pred"]),
             "bias_pct": float((p.sum() - y.sum()) / y.sum()) if y.sum() > 0 else None}
        if tables and tables.get("week"):
            wk = uncertainty.weekly(g.assign(origin=o))
            try:
                q90 = uncertainty.quantile(tables["week"], wk["y_pred"], 0.9)
            except KeyError:
                q90 = np.full(len(wk), np.nan)
            ok = ~np.isnan(q90)
            r["stock_coverage"] = float((wk["y_true"].to_numpy(float)[ok] <= q90[ok]).mean()) if ok.any() else None
        rows.append(r)
    return rows


def reference(test_by_origin: List[Dict[str, Any]], test_overall: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Ce que le test promettait : erreur hebdomadaire moyenne et pire semaine, biais."""
    vals = [r["weekly_WAPE"] for r in test_by_origin if r.get("weekly_WAPE") is not None
            and not np.isnan(r["weekly_WAPE"])]
    if not vals:
        return None
    return {"weekly_WAPE_mean": float(np.mean(vals)), "weekly_WAPE_min": float(np.min(vals)),
            "weekly_WAPE_max": float(np.max(vals)), "bias_pct": test_overall.get("bias_pct"),
            "n_weeks": len(vals)}


def status(weeks: List[Dict[str, Any]], ref: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Applique la règle du module. Renvoie le statut et les raisons (phrases courtes)."""
    if not weeks:
        return {"status": "none", "reasons": []}
    if not ref:
        return {"status": "unknown", "reasons": ["Pas de référence de test pour comparer."]}
    w = [x["weekly_WAPE"] for x in weeks]
    last = weeks[-RECENT:]
    reasons, level = [], "stable"
    worst = ref["weekly_WAPE_max"]
    mean_recent = float(np.mean(w[-RECENT:]))
    if len(w) >= RECENT and mean_recent > max(worst, DEGRADED_RATIO * ref["weekly_WAPE_mean"]):
        level = "degraded"
        reasons.append(f"l'erreur moyenne des {RECENT} dernières semaines dépasse celle de la pire semaine "
                       "de nos vérifications")
    if len(w) >= 3 and min(w[-3:]) > worst:
        level = "degraded"
        reasons.append("les 3 dernières semaines sont toutes moins bonnes que la pire semaine de nos vérifications")
    if level != "degraded":
        if len(w) >= 2 and min(w[-2:]) > worst:
            level = "watch"
            reasons.append("les 2 dernières semaines sont moins bonnes que la pire semaine de nos vérifications")
        if len(w) >= RECENT:
            act, fc = sum(x["actual"] for x in last), sum(x["forecast"] for x in last)
            b = (fc - act) / act if act > 0 else None
            if b is not None and ref.get("bias_pct") is not None and abs(b - ref["bias_pct"]) > BIAS_GAP:
                level = "watch"
                reasons.append("les prévisions sont devenues " + ("trop basses" if b < ref["bias_pct"]
                                                                  else "trop hautes"))
            cov = [x["stock_coverage"] for x in last if x.get("stock_coverage") is not None]
            if cov and float(np.mean(cov)) < MIN_COVERAGE:
                level = "watch"
                reasons.append("le stock conseillé suffit moins souvent que promis")
    return {"status": level, "reasons": reasons, "recent_weekly_WAPE": mean_recent}


def track(model, panel: pd.DataFrame, spec, trained_through, data_end, tables=None) -> Dict[str, Any]:
    """Rejoue le modèle en service sur les semaines arrivées après son entraînement."""
    origins = origins_after(trained_through, data_end, spec.horizon)
    if not origins:
        return {"weeks": [], "predictions": None}
    preds = backtest(model, panel, origins, spec.horizon, pd.Timestamp(data_end), spec)
    return {"weeks": per_origin(preds, tables), "predictions": preds}
