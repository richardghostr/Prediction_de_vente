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
  - « stable »       : sinon ;
  - « signal insuffisant » (`insufficient_signal`, consolidation métier lot C) : remplace SEULEMENT « stable »,
                       quand la règle ne peut pas voir une dérive : moins de 4 semaines mesurables (S1), seuil
                       de biais T supérieur à 50 % (S2 : une hausse ou une baisse de moitié ne se distingue pas du
                       bruit sur ce volume), ou au moins 2 des 4 dernières semaines sans vente ou sans prévision
                       (S3). Une alerte n'est jamais masquée ; aucun score de confiance, aucun réentraînement.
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
from src.evaluation.metrics import closed_days, closed_rows, measurable, wape, with_closed_truth
from src.models import uncertainty

RECENT = 4               # semaines prises en compte pour la moyenne, le biais et la couverture
DEGRADED_RATIO = 1.25
BIAS_GAP = 0.10
BIAS_Z = 2.5             # K2 (ML-54) : écart de biais exigé au-delà du bruit, Z · √(φ̂ / F₄)
MIN_COVERAGE = 0.75
REFRESH_WEEKS = 8        # au-delà, une mise à jour est conseillée même si tout va bien
SIGNAL_MAX_T = 0.50      # lot C (S2) : au-delà, la règle de biais ne distingue pas une dérive de moitié du bruit
SIGNAL_MAX_UNDEFINED = 2  # lot C (S3) : semaines indéfinies parmi les 4 dernières
INSUFFICIENT = "insufficient_signal"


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
    # ML-55 : un jour fermé confirmé (colonne `closed`) compte pour un réel nul dans les totaux et la semaine, avec
    # sa prévision effective ; il n'entre jamais dans l'erreur quotidienne (WAPE). Sans colonne : inchangé.
    for o, g0 in preds[measurable(preds)].groupby("origin"):
        # M04-L09 (ML-33) : une abstention n'est jamais une prévision nulle ; comptée à part
        g = with_closed_truth(g0[g0["y_pred"].notna()])
        gd = g[~closed_rows(g)] if "closed" in g.columns else g
        y, p = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
        w = g.groupby("series_key")[["y_true", "y_pred"]].sum()
        r = {"origin": str(pd.Timestamp(o).date()),
             "start": str((pd.Timestamp(o) + pd.Timedelta(days=1)).date()),
             "end": str(pd.Timestamp(g["date"].max()).date()) if "date" in g else None,
             "n_series": int(g["series_key"].nunique()), "abstentions": int(len(g0) - len(g)),
             "actual": float(y.sum()), "forecast": float(p.sum()),
             "WAPE": wape(gd["y_true"].to_numpy(float), gd["y_pred"].to_numpy(float)),
             "weekly_WAPE": wape(w["y_true"], w["y_pred"]),
             "bias_pct": float((p.sum() - y.sum()) / y.sum()) if y.sum() > 0 else None}
        if "closed" in g0.columns:
            r["closed_days"] = closed_days(g0)
        if tables and tables.get("week"):
            wk = uncertainty.weekly(g.assign(origin=o))
            try:
                q90 = uncertainty.quantile(tables["week"], wk["y_pred"], 0.9)
            except KeyError:
                q90 = np.full(len(wk), np.nan)
            ok = ~np.isnan(q90)
            r["stock_coverage"] = float((wk["y_true"].to_numpy(float)[ok] <= q90[ok]).mean()) if ok.any() else None
            r["stock_coverage_n"] = int(ok.sum())          # M04-L13 (ML-51) : effectif publié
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
            "n_weeks": len(vals), "bias_dispersion": dispersion(test_by_origin)}


def dispersion(rows: List[Dict[str, Any]]) -> Optional[float]:
    """K2 (ML-54) : dispersion de Pearson des totaux hebdomadaires de la référence, Σ (A − F)² / Σ F, plancher 1.

    Sans changement, le réel cumulé sur 4 semaines varie autour de la prévision avec une variance ≈ φ·F₄ (quasi-
    Poisson, erreur du modèle comprise). None si la référence ne publie pas ses totaux (rapport antérieur)."""
    pairs = [(float(r["actual"]), float(r["forecast"])) for r in rows
             if r.get("actual") is not None and r.get("forecast") is not None and float(r["forecast"]) > 0]
    if not pairs:
        return None
    return max(1.0, sum((a - f) ** 2 for a, f in pairs) / sum(f for _, f in pairs))


def bias_threshold(ref: Dict[str, Any], forecast_4w: float) -> float:
    """Écart de biais au-delà duquel la règle alerte : max(10 % ; Z·√(φ̂ / F₄)) ; 10 % sans dispersion connue."""
    phi = ref.get("bias_dispersion")
    if phi is None or forecast_4w <= 0:
        return BIAS_GAP
    return max(BIAS_GAP, BIAS_Z * float(np.sqrt(phi / forecast_4w)))


def signal(weeks: List[Dict[str, Any]], ref: Dict[str, Any]) -> Dict[str, Any]:
    """Lot C : conditions S1 à S3 du « signal insuffisant », seuil T et écart minimal détectable (en points de biais).

    `weeks` : toutes les semaines (indéfinies comprises). T est None quand la dispersion de référence est inconnue
    (seuil plancher de 10 %, S2 non déclenchée) ; infini (publié None, motif) si F₄ est nul."""
    defined = [x for x in weeks if _measured(x.get("weekly_WAPE"))]
    out: Dict[str, Any] = {"conditions": [], "weeks_measured": len(defined), "threshold_T": None,
                           "min_detectable_bias_gap": None, "motif_T": None,
                           "undefined_recent": sum(1 for x in weeks[-RECENT:] if not _measured(x.get("weekly_WAPE")))}
    if len(defined) < RECENT:
        out["conditions"].append("S1")
    else:
        fc = sum(float(x["forecast"]) for x in defined[-RECENT:])
        phi = ref.get("bias_dispersion")
        if phi is None:
            out["motif_T"] = "dispersion de référence inconnue : seuil plancher de 10 %"
            out["threshold_T"] = out["min_detectable_bias_gap"] = BIAS_GAP
        elif fc <= 0:
            out["motif_T"] = "aucune quantité prévue sur les 4 dernières semaines : seuil infini"
            out["conditions"].append("S2")
        else:
            t = bias_threshold(ref, fc)
            out["threshold_T"] = out["min_detectable_bias_gap"] = t
            if t > SIGNAL_MAX_T:
                out["conditions"].append("S2")
    if out["undefined_recent"] >= SIGNAL_MAX_UNDEFINED:
        out["conditions"].append("S3")
    return out


_SIGNAL_REASONS = {
    "S1": "moins de {r} semaines mesurables depuis la mise en service : la règle ne peut pas encore juger une dérive",
    "S2": "volume trop faible : une hausse ou une baisse de moitié ne se distinguerait pas des variations normales",
    "S3": "au moins {u} des {r} dernières semaines sans vente ou sans prévision",
}


def status(weeks: List[Dict[str, Any]], ref: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Applique la règle du module. Renvoie le statut et les raisons (phrases courtes)."""
    if not weeks:
        return {"status": "none", "reasons": []}
    if not ref:
        return {"status": "unknown", "reasons": ["Pas de référence de test pour comparer."]}
    # M04-L13 (ML-51) : une semaine à erreur indéfinie (aucune vente, aucune prévision) n'est pas une mesure ;
    # elle est exclue de la règle et comptée, jamais lue comme une erreur nulle ou infinie
    sig = signal(weeks, ref)
    defined = [x for x in weeks if _measured(x.get("weekly_WAPE"))]
    undefined = len(weeks) - len(defined)
    not_eval = ([f"{undefined} semaine(s) sans vente ou sans prévision : erreur indéfinie, non comptée"]
                if undefined else [])
    if not defined:
        return {"status": "unknown", "reasons": ["Aucune semaine mesurable depuis la mise en service."],
                "undefined_weeks": undefined, "not_evaluated": not_eval, "recent_weekly_WAPE": None}
    weeks = defined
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
            # K2 (ML-54) : un écart de biais n'alerte qu'au-delà du bruit attendu sur ce volume
            if b is not None and ref.get("bias_pct") is not None and abs(b - ref["bias_pct"]) > bias_threshold(ref, fc):
                level = "watch"
                reasons.append("les prévisions sont devenues " + ("trop basses" if b < ref["bias_pct"]
                                                                  else "trop hautes"))
            # M04-L13 (ML-51) : couverture pondérée par l'effectif ; pas d'alerte sous n_min(0,9) valeurs
            cov = [(x["stock_coverage"], int(x.get("stock_coverage_n") or 0)) for x in last
                   if x.get("stock_coverage") is not None]
            n_cov = sum(n for _, n in cov)
            need = uncertainty.n_min(0.9)
            if cov and n_cov >= need:
                if sum(c * n for c, n in cov) / n_cov < MIN_COVERAGE:
                    level = "watch"
                    reasons.append("le stock conseillé suffit moins souvent que promis")
            elif cov:
                not_eval.append(f"couverture du stock conseillé non évaluée : effectif insuffisant ({n_cov} "
                                f"valeur(s), au moins {need})")
    if level == "stable" and sig["conditions"]:          # lot C : remplace seulement « stable »
        level = INSUFFICIENT
        reasons = [_SIGNAL_REASONS[c].format(r=RECENT, u=SIGNAL_MAX_UNDEFINED) for c in sig["conditions"]]
    return {"status": level, "reasons": reasons, "recent_weekly_WAPE": mean_recent, "undefined_weeks": undefined,
            "not_evaluated": not_eval, "signal": sig}


def _measured(v) -> bool:
    try:
        return v is not None and bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def track(model, panel: pd.DataFrame, spec, trained_through, data_end, tables=None, calendar=None) -> Dict[str, Any]:
    """Rejoue le modèle en service sur les semaines arrivées après son entraînement. `calendar` : calendrier
    d'activité COURANT de l'espace (ML-55), comme en production ; par défaut celui du modèle."""
    origins = origins_after(trained_through, data_end, spec.horizon)
    if not origins:
        return {"weeks": [], "predictions": None}
    preds = backtest(model, panel, origins, spec.horizon, pd.Timestamp(data_end), spec, calendar=calendar)
    return {"weeks": per_origin(preds, tables), "predictions": preds}


def journal_weeks(run_dir, history: pd.DataFrame, target: str, data_end, dataset_version_id=None,
                  tables=None) -> Dict[str, Any]:
    """M04-L13 (ML-50) : semaines des prévisions ÉMISES (journal), comparées aux réels INITIAUX.

    Une émission compte dès que ses 7 premiers jours sont passés (origine + 7 ≤ fin des données). Les réels
    corrigés après coup sont publiés à part (`corrected_rows`, `weekly_WAPE_corrected`), jamais à la place.
    """
    from src.data.keys import join_key
    from src.evaluation import journal
    end = pd.Timestamp(data_end)
    metas, unreadable = journal.scan(run_dir)          # M04-L14 (ML-52) : métadonnées illisibles comptées
    out = []
    for meta in metas:
        o = pd.Timestamp(meta["origin"])
        if o + pd.Timedelta(days=7) > end:
            continue
        try:
            a = journal.actuals(run_dir, meta, history, target, dataset_version_id)
        except (OSError, ValueError, KeyError):
            unreadable += 1
            continue
        a = a[a["h"] <= 7]
        D, S = meta["date_col"], meta["series_cols"]
        key = join_key(a, S)
        base = pd.DataFrame({"series_key": key, "origin": o, "h": a["h"].to_numpy(), "date": a[D].to_numpy(),
                             "y_pred": a["pred"].to_numpy(float)})
        from src.forecasting.calendar import CLOSED_COL
        if CLOSED_COL in history.columns:     # ML-55 : jours fermés confirmés de l'historique (vérité courante)
            hc = history.loc[history[CLOSED_COL].fillna(False).astype(bool), [D, *S]]
            closed = set(zip(pd.to_datetime(hc[D]), *(hc[c].astype(str) for c in S)))
            base["closed"] = [(pd.Timestamp(d), *(str(v) for v in vals)) in closed
                              for d, *vals in zip(a[D], *(a[c] for c in S))]
        first = per_origin(base.assign(y_true=a["y_initial"].to_numpy(float)), tables)
        if not first:
            continue
        w = first[0]
        cur = per_origin(base.assign(y_true=a["y_current"].to_numpy(float)))
        n_corr = int(a["corrected"].sum())
        w.update({"source": "journal", "issue_id": meta["issue_id"], "issued_at": meta["issued_at"],
                  "dataset_version_id": meta["dataset_version_id"], "scenario": meta["scenario"],
                  "model": meta["model"], "abstained_series": len(meta.get("abstained_series") or []),
                  "corrected_rows": n_corr,
                  "weekly_WAPE_corrected": (cur[0]["weekly_WAPE"] if (cur and n_corr) else None)})
        out.append(w)
    return {"weeks": out, "unreadable": unreadable}


def merge_weeks(replayed: List[Dict[str, Any]], issued: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Semaine d'origine o : la PREMIÈRE prévision émise pour o si elle existe (ce que l'utilisateur a vu),
    sinon le rejeu (marqué `source: "rejeu"`). Les origines restent celles du rejeu (semaines disjointes) : une
    émission à une autre date est publiée dans la liste des émissions, jamais mêlée à la règle d'alerte."""
    by_origin: Dict[str, Dict[str, Any]] = {}
    for w in sorted(issued, key=lambda x: x["issued_at"]):
        by_origin.setdefault(w["origin"], w)
    return [by_origin.get(r["origin"]) or {**r, "source": "rejeu"} for r in replayed]
