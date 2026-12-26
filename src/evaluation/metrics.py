"""Métriques de prévision.

Critère principal : **WAPE** = somme |erreur| / somme des ventes réelles.
- interprétable (« X % du volume vendu est mal prévu »),
- définie malgré les jours/séries à zéro vente (contrairement au MAPE),
- pondère naturellement par le volume (ce qui compte pour les commandes).

Compléments :
- MAE / RMSE (unités) : erreur moyenne / pénalisation des grosses erreurs.
- Biais % = somme(prévision - réel) / somme(réel) : sur- ou sous-stockage systématique.
- MASE : MAE / MAE de la prévision naïve saisonnière (t-7) sur l'entraînement,
  moyenne sur les séries actives ; < 1 = meilleur que la référence.
- WAPE hebdo : erreur sur le total de chaque semaine prévue (niveau de la commande).
- R² et MAPE sont fournis à titre informatif seulement : le R² calculé sur des
  séries de niveaux différents est gonflé par l'écart entre séries, le MAPE est
  indéfini sur les zéros (calculé ici sur les jours > 0 uniquement).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
from src.data.keys import join_key


# ---------------------------------------------------------------------------------------------------------------
# Jours fermés confirmés (consolidation métier, ML-55) : colonne `closed` des prévisions de backtest
# ---------------------------------------------------------------------------------------------------------------
def closed_rows(p: pd.DataFrame) -> np.ndarray:
    """Lignes d'un jour fermé confirmé (vérité) ; aucune sans colonne `closed`."""
    if "closed" not in p.columns:
        return np.zeros(len(p), bool)
    return p["closed"].fillna(False).astype(bool).to_numpy()


def with_closed_truth(p: pd.DataFrame) -> pd.DataFrame:
    """Pour les SOMMES (semaine, cumul, agrégats) : un jour fermé confirmé compte pour un réel nul, avec sa
    prévision effective. Les erreurs quotidiennes n'utilisent jamais ce cadre (jour fermé exclu)."""
    m = closed_rows(p)
    if not m.any():
        return p
    m &= p["y_true"].isna().to_numpy()
    if not m.any():
        return p
    q = p.copy()
    q.loc[m, "y_true"] = 0.0
    return q


def measurable(p: pd.DataFrame) -> pd.Series:
    """Lignes qui entrent dans une mesure : vérité connue, ou jour fermé confirmé (réel nul dans les sommes)."""
    return p["y_true"].notna() | pd.Series(closed_rows(p), index=p.index)


def closed_days(p: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Volume prévu sur les jours fermés confirmés (None sans colonne `closed`) : une prévision > 0 un jour
    fermé est une erreur, visible ici et dans les semaines, jamais dans les erreurs quotidiennes."""
    if "closed" not in p.columns:
        return None
    m = closed_rows(p) & p["y_pred"].notna().to_numpy()
    f = p["y_pred"].to_numpy(float)
    total = float(np.nansum(f))
    vol = float(f[m].sum()) if m.any() else 0.0
    return {"rows": int(m.sum()), "forecast_positive": int((f[m] > 0).sum()), "forecast_volume": vol,
            "share_of_forecast_volume": (vol / total) if total > 0 else None}


def wape(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = np.abs(y).sum()
    return float(np.abs(y - p).sum() / denom) if denom > 0 else float("nan")


def relative_wape_gain(model_wape, reference_wape) -> Optional[float]:
    """Gain relatif `1 - modèle / référence`, indéfini pour une référence nulle.

    Les métriques absentes, non finies, négatives ou non numériques ne sont pas
    interprétables et donnent aussi `None` plutôt qu'un gain fabriqué.
    """
    def valid(value) -> Optional[float]:
        if value is None or isinstance(value, (bool, np.bool_, str, bytes)):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) and number >= 0 else None

    model, reference = valid(model_wape), valid(reference_wape)
    if model is None or reference is None or reference == 0:
        return None
    gain = 1.0 - model / reference
    return gain if math.isfinite(gain) else None


def poisson_mad(lam) -> np.ndarray:
    """E|Y - λ| si les ventes suivent une loi de Poisson de moyenne λ (achats indépendants) :
    2 λ P(Y = ⌊λ⌋), formule exacte. C'est l'écart qu'aurait une prévision PARFAITE de la demande
    moyenne : la part de l'erreur due au seul hasard des achats."""
    lam = np.clip(np.asarray(lam, float), 0, None)
    k = np.floor(lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = k * np.log(lam) - lam - np.vectorize(math.lgamma)(k + 1)
    return np.where(lam > 0, 2 * lam * np.exp(logp), 0.0)


def noise_floor(pred: pd.DataFrame) -> Optional[Dict[str, float]]:
    """Plancher d'erreur dû au hasard (WAPE au jour et sur 7 jours) pour des prévisions `y_pred`
    (series_key, origin, y_true, y_pred). Borne basse indicative : si les ventes sont plus
    dispersées que Poisson (achats par lots, grossistes), le vrai plancher est plus haut."""
    p = pred.dropna(subset=["y_true", "y_pred"])
    if p.empty or p["y_pred"].sum() <= 0:
        return None
    week = p.groupby(["series_key", "origin"])["y_pred"].sum()
    return {"WAPE": float(poisson_mad(p["y_pred"]).sum() / p["y_pred"].sum()),
            "weekly_WAPE": float(poisson_mad(week).sum() / week.sum()),
            "mean_per_day": float(p["y_true"].mean()), "method": "Poisson, prévision = demande moyenne"}


MASE_EXCLUSIONS = ("echelle_nulle", "historique_insuffisant", "sans_echelle")


def mase_scales(train: pd.DataFrame, series_cols, date_col: str, target: str, season: int = 7) -> Dict[str, float]:
    """MAE in-sample de la prévision naïve saisonnière, par série (entraînement). Échelle NaN : aucune paire
    (t, t-saison) observée (historique insuffisant) ; 0 : série constante. Les deux sont exclues de la MASE et
    COMPTÉES par `summarize` (ML-10)."""
    d = train.sort_values([*series_cols, date_col])
    key = join_key(d, series_cols)
    y = d[target].astype(float)
    diff = (y - y.groupby(key).shift(season)).abs()
    return {k: float(v) for k, v in diff.groupby(key).mean().items()}


def weekly_sums(p: pd.DataFrame) -> pd.DataFrame:
    """Sommes (y_true, y_pred) par série × origine × SEMAINE de 7 jours, h = 7k+1 … 7k+7 (M04-L08, ML-31).

    Une semaine que la fenêtre de son origine ne couvre pas jusqu'à h = 7k+7 est partielle : exclue (un bloc
    de 14 ou 28 jours n'est jamais appelé semaine, une fin de fenêtre tronquée non plus). Les jours non
    admissibles d'une semaine couverte (rupture, inconnu) sont absents des lignes, comme avant L08. À h <= 7 sur
    des fenêtres complètes, résultat identique à la somme par série × origine d'avant L08. Sans colonne `h`
    (anciennes prévisions) : un bloc par série × origine, comportement d'avant."""
    if "h" not in p.columns:
        return p.groupby(["series_key", "origin"], sort=False)[["y_true", "y_pred"]].sum()
    h = p["h"].to_numpy(int)
    week = (h - 1) // 7
    reach = p.groupby("origin", sort=False)["h"].transform("max").to_numpy(int)
    full = reach >= 7 * week + 7
    q = p.loc[full].assign(_week=week[full])
    return q.groupby(["series_key", "origin", "_week"], sort=False)[["y_true", "y_pred"]].sum()


def partial_weeks(p: pd.DataFrame) -> int:
    """Nombre de semaines série × origine écartées parce que partielles (`weekly_sums`)."""
    if "h" not in p.columns or p.empty:
        return 0
    week = (p["h"].to_numpy(int) - 1) // 7
    reach = p.groupby("origin", sort=False)["h"].transform("max").to_numpy(int)
    part = p.loc[reach < 7 * week + 7].assign(_week=week[reach < 7 * week + 7])
    return int(part.groupby(["series_key", "origin", "_week"]).ngroups) if len(part) else 0


def summarize(pred: pd.DataFrame, scales: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """`pred` : colonnes series_key, origin, y_true, y_pred (lignes sans vérité ignorées).

    M04-L05 : une ligne sans prévision (abstention déclarée) n'entre pas dans les erreurs ; elle est COMPTÉE
    (`abstentions`). Comparer des modèles exige la même population : voir `common_rows`."""
    truth = pred.dropna(subset=["y_true"])
    p = truth.dropna(subset=["y_pred"])
    abstentions = int(len(truth) - len(p))
    y, f = p["y_true"].to_numpy(float), p["y_pred"].to_numpy(float)
    e = f - y
    actual_volume = None
    if len(y) and np.isfinite(y).all():
        volume = float(np.abs(y).sum())
        actual_volume = volume if math.isfinite(volume) else None
    out = {
        "n": int(len(p)),
        "abstentions": abstentions,
        "actual_volume": actual_volume,
        "WAPE": wape(y, f),
        "MAE": float(np.mean(np.abs(e))) if len(p) else float("nan"),
        "RMSE": float(np.sqrt(np.mean(e ** 2))) if len(p) else float("nan"),
        "bias_pct": float(e.sum() / y.sum()) if y.sum() > 0 else float("nan"),
    }
    # M04-L08 (ML-31) : semaines de 7 jours complètes ; ML-55 : un jour fermé confirmé y compte pour un réel nul
    weekly = weekly_sums(with_closed_truth(pred).dropna(subset=["y_true", "y_pred"]))
    out["weekly_WAPE"] = wape(weekly["y_true"], weekly["y_pred"])
    if scales:
        ratios, excluded = [], dict.fromkeys(MASE_EXCLUSIONS, 0)
        for key, g in p.groupby("series_key"):
            sc = scales.get(key, "absent")
            if sc == "absent":
                excluded["sans_echelle"] += 1
            elif sc is None or not math.isfinite(float(sc)):
                excluded["historique_insuffisant"] += 1
            elif float(sc) <= 0:
                excluded["echelle_nulle"] += 1
            else:
                ratios.append(np.mean(np.abs(g["y_pred"] - g["y_true"])) / float(sc))
        out["MASE"] = float(np.mean(ratios)) if ratios else float("nan")
        out["MASE_coverage"] = {"evaluated": len(ratios), "excluded": excluded}
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out["R2_info"] = float(1 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")
    pos = y > 0
    out["MAPE_info_pos"] = float(np.mean(np.abs(e[pos]) / y[pos])) if pos.any() else float("nan")
    out["unavailable"] = _unavailable(out)
    cd = closed_days(pred)
    if cd is not None:
        out["closed_days"] = cd
    return out


def _unavailable(out: Dict[str, Any]) -> Dict[str, str]:
    """Motif de chaque métrique indisponible (M04-L01) : sérialisée `null`, jamais 0 ni NaN."""
    empty = out["n"] == 0
    reasons = {"WAPE": "volume_reel_nul", "weekly_WAPE": "volume_reel_nul", "bias_pct": "volume_reel_nul",
               "MAE": "aucune_observation_evaluable", "RMSE": "aucune_observation_evaluable",
               "MASE": "aucune_serie_avec_echelle", "R2_info": "variance_nulle",
               "MAPE_info_pos": "aucun_jour_vendu"}
    res = {}
    for k, why in reasons.items():
        v = out.get(k)
        if k in out and (v is None or not math.isfinite(v)):
            res[k] = "aucune_observation_evaluable" if empty else why
    return res


def by_group(pred: pd.DataFrame, keys: Iterable[str]) -> pd.DataFrame:
    """WAPE, MAE, biais et volume par groupe."""
    rows = []
    for k, g in pred.dropna(subset=["y_true", "y_pred"]).groupby(list(keys)):
        y, f = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
        rows.append({
            **dict(zip(keys, k if isinstance(k, tuple) else (k,))),
            "n": len(g), "volume": float(y.sum()), "WAPE": wape(y, f),
            "MAE": float(np.mean(np.abs(f - y))),
            "bias_pct": float((f - y).sum() / y.sum()) if y.sum() > 0 else float("nan"),
        })
    return pd.DataFrame(rows)
