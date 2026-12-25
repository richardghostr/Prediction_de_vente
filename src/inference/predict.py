"""Chemin UNIQUE de prévision (CLI, API et interface l'utilisent tous).

    from src.inference.predict import forecast
    res = forecast(history_df, horizon=14)
    res.per_series  # date, séries, quantité prévue, prix, chiffre d'affaires prévu
    res.total       # somme par date

Règles :
- le modèle est celui du run versionné (`model_production.pkl`, à défaut le
  candidat retenu ré-entraîné sur train + validation) ;
- l'historique est validé (même schéma que l'entraînement) et complété en
  calendrier continu, sans inventer de ventes ;
- les variables connues à l'avance (prix, promo) des jours futurs viennent de
  `future` si fourni ; sinon le dernier prix connu est prolongé et aucune promo
  n'est supposée — hypothèse signalée dans `warnings` ;
- au-delà de l'horizon d'entraînement H, la prévision est faite par blocs de H
  jours en réinjectant les prévisions comme historique (récursif) : la
  précision mesurée au test ne s'applique qu'aux H premiers jours.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.load import (complete_calendar, excluded_mask, series_key,
                           validate_frame)
from src.features.build import FeatureSpec
from src.forecasting import fallback as fb
from src.models.registry import get_run, library_versions, load_json, load_model
from src.utils.logging import get_logger

logger = get_logger(__name__)

MAX_HORIZON = 90


@dataclass
class ForecastResult:
    per_series: pd.DataFrame
    total: pd.DataFrame
    model_info: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)


def load_forecaster(cfg: Optional[Config] = None, run_id: Optional[str] = None):
    """Renvoie (modèle, métadonnées du run, chemin du modèle)."""
    cfg = cfg or load_config()
    run_dir = get_run(cfg, run_id)
    run = load_json(run_dir / "run.json")
    path = run_dir / "model_production.pkl"
    if not path.exists():
        path = run_dir / "candidates" / f"{run['selected']}.pkl"
    now = library_versions()
    diff = {k: (v, now.get(k)) for k, v in (run.get("versions") or {}).items()
            if k != "python" and now.get(k) != v}
    if diff:
        logger.warning("Versions différentes de l'entraînement (entraînement, actuel) : %s — "
                       "vérifiez les prévisions ou ré-entraînez dans cet environnement.", diff)
    return load_model(path), run, path


def _future_frame(hist: pd.DataFrame, horizon: int, future: Optional[pd.DataFrame],
                  cfg: Config, warnings: List[str]) -> pd.DataFrame:
    d = cfg.data
    # M04-L02 (ML-02) : même scénario d'information que le backtest (`src.forecasting.availability`) :
    # prix et variables reportées = dernière valeur connue ; variables planifiables = plan fourni, sinon 0.
    from src.forecasting.availability import PLAN, SANS_PLAN, future_frame, planned_columns
    spec = FeatureSpec.from_config(cfg)
    # une ligne par série (dernier jour observé), puis `horizon` jours à la suite — vectorisé
    last = hist.groupby(d.series_cols, sort=True).tail(1).set_index(d.series_cols)[[d.date_col]]
    last = last.loc[~last.index.duplicated(keep="last")].sort_index()
    rep = last.loc[last.index.repeat(horizon)].reset_index()
    step = np.tile(np.arange(1, horizon + 1), len(last))
    rep[d.date_col] = rep[d.date_col] + pd.to_timedelta(step, unit="D")
    keys = rep[[d.date_col, *d.series_cols]]
    origin = hist[d.date_col].max()
    plannable = planned_columns(spec)
    given = future if future is not None and len(future) else None
    # le plan est fourni maintenant : il est disponible à l'origine (aucune date `known_since` exigée)
    fut, info = future_frame(hist, keys, spec, origin, PLAN if given is not None else SANS_PLAN,
                             plan=given, require_known_since=False)
    unknown = {c: n for c, n in info["carried_unknown"].items() if n}
    if unknown:
        warnings.append("Aucune valeur connue à prolonger pour " + ", ".join(
            f"{c} ({n} jour(s))" for c, n in unknown.items()) + " : laissée inconnue, jamais inventée.")

    if given is not None:
        # une variable reportée (prix tiré des tickets) n'est pas planifiable : valeur saisie ignorée
        cols = [c for c in plannable if c in given.columns]
        missing = [c for c in d.known_future if c not in cols and c in plannable]
        if missing:
            defaults = {"price": "dernier prix connu prolongé", "on_promo": "aucune promotion supposée"}
            warnings.append("Plan futur incomplet : " + " ; ".join(
                f"{c} non fourni ({defaults.get(c, 'dernière valeur')})" for c in missing) + ".")
    else:
        warnings.append("Aucun plan futur fourni : dernier prix connu prolongé, aucune promotion supposée.")
    return fut


def horizon_warning(horizon: int, H: int) -> str:
    """Avertissement d'un horizon plus long que l'horizon évalué (prévision récursive au-delà)."""
    return (f"Horizon {horizon} > {H} jours (horizon évalué) : non évalué au-delà de J+{H} ; la prévision y est "
            "récursive, conservée à titre indicatif, et sa précision n'a pas été mesurée.")


def fallback_report(methods: pd.Series, abstained_rows: int, abstained: List[str]):
    """(décompte des méthodes par jour-série, avertissements) d'une prévision (M04-L05, ML-05). Partagé avec le
    découpage d'une prévision longue en horizons courts (`src.serve.service.base_forecast`)."""
    counts = {str(k): int(v) for k, v in methods.value_counts().items()}
    if abstained_rows:
        counts[fb.ABSTAIN] = int(abstained_rows)
    warns = []
    if abstained:
        warns.append(f"Aucune prévision pour {len(abstained)} série(s) sans historique observé ni référence "
                     f"comparable (même produit dans un autre magasin) : {abstained[:20]}"
                     f"{' …' if len(abstained) > 20 else ''}. Les totaux (par jour, magasin, produit et "
                     "entreprise) sont PARTIELS : ils n'incluent pas ces séries.")
    used = {k: v for k, v in counts.items() if k not in (fb.MODEL, fb.ABSTAIN)}
    if used:
        warns.append("Prévision de repli (historique récent de la série ou même produit dans d'autres "
                     f"magasins) pour {sum(used.values())} jour(s)-série : {used}.")
    return counts, warns


def totals_scope(abstained: List[str]) -> Dict[str, Any]:
    """Portée des agrégats d'une prévision : partiels si des séries sont en abstention (M04-L06)."""
    return {"partial": bool(abstained), "series_excluded": len(abstained),
            "detail": (f"{len(abstained)} série(s) sans prévision exclue(s) des totaux" if abstained else None)}


def forecast(history: pd.DataFrame, horizon: int, future: Optional[pd.DataFrame] = None,
             run_id: Optional[str] = None, cfg: Optional[Config] = None,
             model=None, run: Optional[Dict[str, Any]] = None) -> ForecastResult:
    cfg = cfg or load_config()
    d = cfg.data
    if not 1 <= int(horizon) <= MAX_HORIZON:
        raise ValueError(f"horizon doit être entre 1 et {MAX_HORIZON}")
    horizon = int(horizon)
    if model is None or run is None:
        model, run, _ = load_forecaster(cfg, run_id)
    H = int(run["spec"]["horizon"])

    hist, warnings = validate_frame(history, cfg, "historique")
    # M04-L01 : même politique de cible qu'à l'entraînement du run (masque d'apprentissage)
    from src.forecasting.target import M_STOCKOUT, policy_conflict, policy_of_run, prepare
    run_policy = policy_of_run(run)
    diff = policy_conflict(run, cfg)
    if diff:
        warnings.append(f"La politique de cible de la configuration diffère de celle de ce modèle ({diff}) : "
                        "relancez l'entraînement pour des prévisions cohérentes.")
    hist, trep = prepare(hist, cfg, run_policy, split_col=None)
    n_out = trep["train"]["excluded"].get(M_STOCKOUT, 0)
    if n_out:
        warnings.append(f"{n_out} jour(s) en rupture de stock ignorés dans l'historique (demande inconnue).")
    hist = hist[[d.date_col, *d.series_cols, d.target, *d.known_future]]
    hist, added = complete_calendar(hist, cfg)
    if added:
        warnings.append(f"{added} jour(s) absents ajoutés au calendrier (ventes inconnues, non inventées).")

    keys = set(series_key(hist, cfg))
    excl = hist[excluded_mask(hist, cfg)]
    if len(excl):
        warnings.append(f"Série(s) en quarantaine (données jugées corrompues) : "
                        f"{sorted(set(series_key(excl, cfg)))} — prévision non fiable.")
    known = set(run.get("series") or run.get("mase_scales", {}))
    if known and keys - known:
        warnings.append(f"Série(s) absentes de l'entraînement : {sorted(keys - known)}.")
    min_days = int(max(run["spec"]["lags"]) + max(run["spec"]["windows"]))
    short = hist.groupby(series_key(hist, cfg)).size()
    short = sorted(short[short < min_days].index)
    if short:
        warnings.append(f"Historique < {min_days} jours pour {short} : prévision dégradée.")
    if horizon > H:
        warnings.append(horizon_warning(horizon, H))

    fut = _future_frame(hist, horizon, future, cfg, warnings)
    fut = fut.sort_values([d.date_col, *d.series_cols]).reset_index(drop=True)
    first_day = hist.groupby(d.series_cols)[d.date_col].transform("max").max()
    work = hist.copy()
    preds = []
    for start in range(0, horizon, H):
        lo = fut[d.date_col].min() + pd.Timedelta(days=start)
        block = fut[(fut[d.date_col] >= lo) & (fut[d.date_col] < lo + pd.Timedelta(days=H))].copy()
        block[d.target] = np.nan
        p = model.predict(work, block)
        block["prediction"] = np.clip(p.reindex(block.index).values.astype(float), 0, None)
        trace = getattr(model, "last_fallback", None)
        block["fallback_method"] = (trace.reindex(block.index)["fallback_method"].to_numpy(object)
                                    if trace is not None else "non_declare")
        undeclared = block["prediction"].isna() & (block["fallback_method"] != fb.ABSTAIN)
        if undeclared.any():
            raise RuntimeError(f"{int(undeclared.sum())} prévision(s) manquante(s) non déclarée(s)")
        preds.append(block)
        # une abstention reste inconnue (NaN) dans l'historique des blocs suivants, jamais un 0
        filled = block.drop(columns=["prediction", "fallback_method"]).assign(**{d.target: block["prediction"].values})
        work = pd.concat([work, filled], ignore_index=True)
    out = pd.concat(preds, ignore_index=True)
    # M04-L05 (ML-05) : replis comptés ; séries en abstention retirées du résultat (aucun 0 inventé) et signalées
    abst = out["prediction"].isna()
    abstained = sorted(set(series_key(out[abst], cfg))) if abst.any() else []
    out = out[~abst]
    fallback_counts, fallback_warnings = fallback_report(out["fallback_method"], int(abst.sum()), abstained)
    warnings.extend(fallback_warnings)
    out = out.rename(columns={"prediction": f"{d.target}_pred"})
    if "price" in out.columns:
        out["revenue_pred"] = out[f"{d.target}_pred"] * out["price"]
    out["h"] = (out[d.date_col] - first_day).dt.days

    agg = {f"{d.target}_pred": "sum"}
    if "revenue_pred" in out.columns:
        agg["revenue_pred"] = "sum"
    total = out.groupby(d.date_col, as_index=False).agg(agg)

    info = {"run_id": run["run_id"], "model": run["selected"], "stage": run.get("stage"),
            "trained_through": run.get("production_trained_through") or run["periods"]["validation"][1],
            "evaluated_horizon": H, "test_evaluated": run.get("test_evaluated", False),
            "fallback": fallback_counts, "abstained_series": abstained, "fallback_warnings": fallback_warnings,
            # M04-L06 (décision L05) : un total qui omet des séries en abstention est déclaré partiel
            "totals": totals_scope(abstained)}
    for w in warnings:
        logger.warning(w)
    return ForecastResult(per_series=out, total=total, model_info=info, warnings=warnings)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Prévision à partir d'un historique CSV.")
    p.add_argument("history", help="CSV : date, séries, cible, prix, promo")
    p.add_argument("--horizon", type=int, default=7)
    p.add_argument("--future", help="CSV optionnel du plan prix/promo futur")
    p.add_argument("--run")
    p.add_argument("--out", default="forecast.csv")
    a = p.parse_args(argv)
    cfg = load_config()
    hist = pd.read_csv(a.history, dtype={c: str for c in cfg.data.series_cols})
    fut = pd.read_csv(a.future, dtype={c: str for c in cfg.data.series_cols}) if a.future else None
    res = forecast(hist, a.horizon, fut, a.run, cfg)
    res.per_series.to_csv(a.out, index=False)
    print(res.total.to_string(index=False))
    print(f"\n{res.model_info}\n→ {Path(a.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
