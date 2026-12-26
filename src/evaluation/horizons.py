"""Métriques multi-horizons et qualification des horizons (M04-L08, ML-04).

Distinctions publiées, jamais confondues :

- **erreur quotidienne** par tranche d'horizon (J1-7, J8-14, J15-28, J29-90) : MAE, WAPE, biais ;
- **semaines complètes** de 7 jours (h = 7k+1 … 7k+7, `metrics.weekly_sums`) : un bloc de 14 ou 28 jours n'est
  jamais appelé semaine ; une semaine que la fenêtre ne couvre pas est partielle, exclue et comptée ;
- **erreur cumulée à h** : |Σ prévu − Σ réel| / Σ réel sur j1 … h, par série × origine dont la fenêtre atteint h ;
- **mois civils** entièrement couverts par la fenêtre ]o, o + h] : les mois partiels sont exclus et comptés.

Population : lignes à vérité admissible ; une abstention n'a pas d'erreur et reste COMPTÉE (comparaison sur une
population commune : à faire par l'appelant, `selection.common_population`). Indéfini → `None` + motif, jamais
NaN ni epsilon. Moins de `MIN_ORIGINS` origines ou de `MIN_ROWS` lignes dans une tranche → « non évalué ».
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.evaluation.metrics import partial_weeks, weekly_sums, with_closed_truth
from src.forecasting import fallback as fb

BANDS = (("J1-7", 1, 7), ("J8-14", 8, 14), ("J15-28", 15, 28), ("J29-90", 29, 90))
HORIZONS = (7, 14, 28, 90)
MIN_ORIGINS = 3
MIN_ROWS = 200
EVALUATED, NOT_EVALUATED = "évalué", "non évalué"


def _ratio(num: float, den: float) -> Optional[float]:
    return float(num) / float(den) if den > 0 else None


def daily(p: pd.DataFrame) -> Dict[str, Any]:
    """MAE, WAPE et biais quotidiens des lignes prévues de `p` (vérité admissible)."""
    q = p.dropna(subset=["y_true", "y_pred"])
    y, f = q["y_true"].to_numpy(float), q["y_pred"].to_numpy(float)
    return {"n": int(len(q)), "MAE": float(np.mean(np.abs(f - y))) if len(q) else None,
            "WAPE": _ratio(np.abs(f - y).sum(), np.abs(y).sum()), "bias_pct": _ratio((f - y).sum(), y.sum())}


def weekly(p: pd.DataFrame) -> Dict[str, Any]:
    q = with_closed_truth(p).dropna(subset=["y_true", "y_pred"])        # ML-55 : jour fermé = réel nul
    w = weekly_sums(q) if len(q) else pd.DataFrame(columns=["y_true", "y_pred"])
    return {"weeks": int(len(w)), "partial_weeks": partial_weeks(q),
            "weekly_WAPE": _ratio((w["y_pred"] - w["y_true"]).abs().sum(), w["y_true"].abs().sum())}


def cumulative(p: pd.DataFrame, horizon: int) -> Dict[str, Any]:
    """Erreur cumulée j1 … horizon par série × origine dont la fenêtre atteint `horizon`."""
    q = with_closed_truth(p).dropna(subset=["y_true", "y_pred"])
    q = q[q["h"] <= horizon]
    reach = q.groupby("origin")["h"].transform("max")
    q = q[reach >= horizon]
    s = q.groupby(["series_key", "origin"])[["y_true", "y_pred"]].sum()
    return {"blocks": int(len(s)), "cumulative_WAPE": _ratio((s["y_pred"] - s["y_true"]).abs().sum(),
                                                             s["y_true"].abs().sum())}


def monthly(p: pd.DataFrame, date_col: str = "date") -> Dict[str, Any]:
    """WAPE des mois civils entièrement couverts par la fenêtre de chaque origine ; mois partiels comptés."""
    q = with_closed_truth(p).dropna(subset=["y_true", "y_pred"])
    if q.empty or date_col not in q.columns:
        return {"months": 0, "partial_months": 0, "monthly_WAPE": None}
    o = pd.to_datetime(q["origin"])
    last = o + pd.to_timedelta(q.groupby("origin")["h"].transform("max"), unit="D")
    per = q[date_col].dt.to_period("M")
    full = (per.dt.start_time > o) & (per.dt.end_time.dt.normalize() <= last)
    m = q[full].assign(_m=per[full]).groupby(["series_key", "origin", "_m"])[["y_true", "y_pred"]].sum()
    part = q[~full].assign(_m=per[~full]).groupby(["series_key", "origin", "_m"]).ngroups if (~full).any() else 0
    return {"months": int(len(m)), "partial_months": int(part),
            "monthly_WAPE": _ratio((m["y_pred"] - m["y_true"]).abs().sum(), m["y_true"].abs().sum())}


def _status(origins: int, rows: int) -> Dict[str, Any]:
    if origins < MIN_ORIGINS:
        return {"status": NOT_EVALUATED, "motif": f"{origins} origine(s) (minimum {MIN_ORIGINS})"}
    if rows < MIN_ROWS:
        return {"status": NOT_EVALUATED, "motif": f"{rows} ligne(s) prévue(s) admissible(s) (minimum {MIN_ROWS})"}
    return {"status": EVALUATED, "motif": None}


def evaluate(p: pd.DataFrame, horizon: int, date_col: str = "date") -> Dict[str, Any]:
    """Toutes les métriques d'un horizon : `p` = prévisions (series_key, origin, h, date, y_true, y_pred,
    fallback_method facultatif), restreintes ici à h <= horizon."""
    p = p[p["h"] <= horizon]
    truth = p[p["y_true"].notna()]
    pred = truth[truth["y_pred"].notna()]
    out: Dict[str, Any] = {
        "horizon": int(horizon), "origins": int(truth["origin"].nunique()), "rows_with_truth": int(len(truth)),
        "predicted": int(len(pred)), "abstentions": int(len(truth) - len(pred)),
        "fallback_rows": (int((~pred["fallback_method"].isin(fb.NOT_FALLBACK)).sum())       # ML-39
                          if "fallback_method" in pred else None)}
    bands = []
    for name, lo, hi in BANDS:
        if lo > horizon:
            break
        b = p[(p["h"] >= lo) & (p["h"] <= hi)]
        bt = b[b["y_true"].notna() & b["y_pred"].notna()]
        st = _status(int(bt["origin"].nunique()), int(len(bt)))
        bands.append({"band": name, "h": [lo, min(hi, horizon)], "origins": int(bt["origin"].nunique()),
                      **daily(b), **weekly(b), **st})
    out["bands"] = bands
    out.update(weekly(p))
    out.update(cumulative(p, horizon))
    out.update(monthly(p, date_col))
    bad = [b for b in bands if b["status"] != EVALUATED]
    out["status"] = EVALUATED if bands and not bad else NOT_EVALUATED
    out["motif"] = None if not bad else "; ".join(f"{b['band']} : {b['motif']}" for b in bad)
    return out


def not_evaluated(horizon: int, motif: str) -> Dict[str, Any]:
    return {"horizon": int(horizon), "status": NOT_EVALUATED, "motif": motif, "bands": []}


def complete_origins(origins: Iterable[pd.Timestamp], horizon: int, period_end) -> List[pd.Timestamp]:
    """Origines dont la fenêtre ]o, o + horizon] est entièrement dans la période évaluée."""
    end = pd.Timestamp(period_end)
    return [pd.Timestamp(o) for o in origins if pd.Timestamp(o) + pd.Timedelta(days=int(horizon)) <= end]


def qualify(model, panel: pd.DataFrame, origins: Sequence[pd.Timestamp], period_end, spec, H: int,
            chosen_preds: Optional[pd.DataFrame] = None, horizons: Sequence[int] = HORIZONS,
            scenario: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Qualification publiée par un run : pour chaque horizon, mesure sur les origines de validation à fenêtre
    complète, par le CHEMIN DE PRODUCTION (`predict_path`), ou « non évalué » + motif. Jamais déduite de H.

    `chosen_preds` : prévisions de validation du modèle retenu à l'horizon H (réutilisées pour h <= H)."""
    from src.evaluation.backtest import backtest
    from src.forecasting.availability import SANS_PLAN
    from src.inference.predict import predict_path
    out: Dict[str, Dict[str, Any]] = {}
    plan = {}
    for h in sorted(int(x) for x in horizons):
        good = complete_origins(origins, h, period_end)
        if len(good) < MIN_ORIGINS:
            out[str(h)] = not_evaluated(h, f"{len(good)} origine(s) de validation dont la fenêtre de {h} jours est "
                                           f"complète (minimum {MIN_ORIGINS}) : allongez la validation")
            continue
        plan[h] = good
    if not plan:
        return out
    if chosen_preds is not None:
        for h in [h for h in plan if h <= H]:
            out[str(h)] = {**evaluate(chosen_preds[chosen_preds["origin"].isin(plan[h])], h),
                           "path": "validation du modèle retenu (horizon d'entraînement)"}
    longer = [h for h in plan if h > H or chosen_preds is None]
    if not longer:
        return out
    # une passe par origine, à l'horizon qualifiable le plus long de cette origine (préfixes cohérents)
    reach = {o: max(h for h in longer if o in plan[h]) for o in plan[min(longer)]}
    rows = []
    for hmax in sorted(set(reach.values())):
        os_ = [o for o, r in reach.items() if r == hmax]
        rows.append(backtest(model, panel, os_, hmax, period_end, spec, scenario=scenario or SANS_PLAN,
                             predictor=lambda hist, fut: predict_path(model, hist, fut, H)[0]))
    allp = pd.concat(rows, ignore_index=True)
    for h in longer:
        out[str(h)] = {**evaluate(allp[allp["origin"].isin(plan[h])], h),
                       "path": "chemin de production (predict_path) depuis chaque origine de validation"}
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))
