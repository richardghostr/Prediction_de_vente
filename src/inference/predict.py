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
- origine COMMUNE (M04-L08, ML-29) : le dernier jour du jeu ; une série arrêtée
  plus tôt reçoit des jours inconnus jusqu'à l'origine, et chaque série est
  prévue de h = 1 à l'horizon ;
- au-delà de l'horizon d'entraînement H (M04-L08, ML-28, `predict_path`) : les
  modèles directs par nature (références, ETS, intermittents) prévoient tout
  l'horizon en un appel depuis la vraie origine ; les modèles à décalages
  avancent par blocs de H jours, les prévisions réinjectées servant de décalages
  seulement, jamais de ventes observées (replis, séries sans historique) ;
- totaux et agrégats par somme des séries (`src.forecasting.hierarchy`) : partiels
  déclarés (abstentions, prix inconnus), jamais complétés par des zéros.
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


def _trace(model, index) -> pd.DataFrame:
    t = getattr(model, "last_fallback", None)
    return t.reindex(index) if t is not None else fb.frame(index, "non_declare")


def predict_path(model, history: pd.DataFrame, future: pd.DataFrame, H: int):
    """Prévision de `future` (jours h = 1 … n depuis l'origine = veille du premier jour) selon la stratégie du
    modèle (M04-L08, ML-28). Renvoie (prévisions, traçabilité des replis) alignées sur `future.index`.

    - modèle direct (`recursive_beyond_horizon` faux) : un seul appel, historique réel seulement ;
    - modèle à décalages : blocs de H jours ; chaque bloc prévu est réinjecté comme décalage du suivant, et
      `model.observed_through` = vraie origine, pour que replis et séries sans historique ne lisent que des
      ventes observées ;
    - ensemble : chaque membre selon sa propre stratégie, puis moyenne (abstention si un membre s'abstient)."""
    s = model.spec
    members = getattr(model, "members", None)
    if members and getattr(model, "recursive_beyond_horizon", False):
        from src.models.ensemble import member_trace
        preds, traces = [], {}
        for n, m in members.items():
            p, traces[n] = predict_path(m, history, future, H)
            preds.append(p)
        out = pd.concat(preds, axis=1).mean(axis=1, skipna=False)
        model.last_fallback = member_trace(traces, out.isna().to_numpy(), future.index)
        return out, model.last_fallback
    if not getattr(model, "recursive_beyond_horizon", False):
        p = model.predict(history, future)
        return p.reindex(future.index).astype(float), _trace(model, future.index)
    origin = fb.origin_of(future, s.date_col)
    n_days = int((future[s.date_col].max() - origin).days)
    pred = pd.Series(np.nan, index=future.index)
    trace = fb.frame(future.index)
    work = history
    model.observed_through = origin
    try:
        for start in range(0, n_days, H):
            lo = origin + pd.Timedelta(days=start + 1)
            block = future[(future[s.date_col] >= lo) & (future[s.date_col] < lo + pd.Timedelta(days=H))].copy()
            if block.empty:
                continue
            block[s.target] = np.nan
            p = np.clip(model.predict(work, block).reindex(block.index).to_numpy(float), 0, None)
            pred.loc[block.index] = p
            trace.loc[block.index] = _trace(model, block.index).to_numpy()
            # une abstention reste inconnue (NaN) dans les décalages des blocs suivants, jamais un 0
            work = pd.concat([work, block.assign(**{s.target: p})], ignore_index=True)
    finally:
        model.observed_through = None
    model.last_fallback = trace
    return pred, trace


def load_forecaster(cfg: Optional[Config] = None, run_id: Optional[str] = None):
    """Renvoie (modèle, métadonnées du run, chemin du modèle)."""
    cfg = cfg or load_config()
    # sans run demandé : le modèle en service, jamais un candidat (C00, TRV-02)
    run_dir = get_run(cfg, run_id, require_production=not run_id)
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


def horizon_qualification(run: Optional[Dict[str, Any]], horizon: int) -> Optional[Dict[str, Any]]:
    """Qualification MESURÉE par le run (M04-L08) qui couvre `horizon` : celle du plus petit horizon qualifié
    >= horizon. None : run d'avant L08 ou horizon non couvert."""
    q = (run or {}).get("horizons") or {}
    cover = sorted(int(h) for h in q if int(h) >= int(horizon))
    return q[str(cover[0])] if cover else None


def strategy_of(model, horizon: int, H: int) -> str:
    """Stratégie de prévision effectivement suivie (M04-L08, `predict_path`)."""
    if horizon > H and getattr(model, "recursive_beyond_horizon", False):
        return f"récursive par blocs de {H} jours"
    return "directe depuis l'origine"


def horizon_warning(horizon: int, H: int, run: Optional[Dict[str, Any]] = None,
                    strategy: Optional[str] = None) -> str:
    """Avertissement d'un horizon plus long que l'horizon d'entraînement : précision mesurée par le run (M04-L08)
    ou, à défaut, « non évalué » ; stratégie de prévision suivie au-delà de H."""
    how = f" Prévision {strategy} au-delà de J+{H}." if strategy else ""
    return _horizon_text(horizon, H, run) + how


def _horizon_text(horizon: int, H: int, run: Optional[Dict[str, Any]]) -> str:
    q = horizon_qualification(run, horizon)
    if q and q.get("status") == "évalué":
        weeks = ", ".join(f"{b['band']} {b['weekly_WAPE']:.0%}" for b in q.get("bands", [])
                          if b.get("weekly_WAPE") is not None and b["h"][0] > H)
        return (f"Horizon {horizon} > {H} jours (horizon d'entraînement) : au-delà de J+{H}, précision mesurée "
                "en validation (chemin de prévision de production) sur "
                f"{q.get('origins')} origine(s) (erreur hebdomadaire : {weeks or 'non calculable'}).")
    motif = f" ({q['motif']})" if q and q.get("motif") else ""
    return (f"Horizon {horizon} > {H} jours (horizon évalué) : non évalué au-delà de J+{H}{motif} ; la prévision y "
            "est conservée à titre indicatif, et sa précision n'a pas été mesurée.")


def hierarchy_info(per: pd.DataFrame, qty_col: str, cfg: Config, origin, horizon: int,
                   abstained: List[str]) -> Dict[str, Any]:
    """Résumé hiérarchique (M04-L08, ML-09) des séries prévues ; les séries en abstention n'y figurent pas et
    rendent TOUS les agrégats partiels (déclaré). Même résultat pour une prévision directe et pour le préfixe
    d'une prévision plus longue (`service.base_forecast`)."""
    from src.forecasting import hierarchy
    origin = pd.Timestamp(origin)
    s = hierarchy.summary(per, date_col=cfg.data.date_col, series_cols=cfg.data.series_cols, qty_col=qty_col,
                          origin=origin, last=origin + pd.Timedelta(days=int(horizon)))
    s["series_excluded"] = len(abstained)
    s["partial_by_abstention"] = bool(abstained)
    return s


def _qualification_info(run: Dict[str, Any], horizon: int, H: int) -> Dict[str, Any]:
    q = horizon_qualification(run, horizon)
    if q is None:
        if horizon <= H:
            return {"status": "évalué", "motif": "horizon d'entraînement (run d'avant L08 : tranches non publiées)"}
        return {"status": "non évalué",
                "motif": f"au-delà de l'horizon d'entraînement ({H} jours), non mesuré par ce run"}
    return {k: q.get(k) for k in ("horizon", "status", "motif", "origins", "bands", "weekly_WAPE",
                                  "cumulative_WAPE", "monthly_WAPE")}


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
    from src.forecasting import zero_rule
    from src.forecasting import calendar as cal_mod
    used = {k: v for k, v in counts.items()
            if k not in fb.NOT_FALLBACK and k not in (zero_rule.METHOD, cal_mod.METHOD)}   # ML-39, ML-55
    if counts.get(cal_mod.METHOD):
        warns.append(f"Prévision nulle pour {counts[cal_mod.METHOD]} jour(s)-série : magasin fermé selon votre "
                     "calendrier d'activité.")
    if counts.get(zero_rule.METHOD):
        warns.append(f"Prévision nulle pour {counts[zero_rule.METHOD]} jour(s)-série : ces séries n'ont rien vendu "
                     f"sur les {zero_rule.DAYS} derniers jours, tous observés (règle Z1). Une vente observée la "
                     "lève à la prévision suivante. Une longue période sans vente ne prouve pas l'arrêt du produit : "
                     "pour des commandes très espacées (achats en gros, réassorts rares), ces jours peuvent être "
                     "sous-prévus. La règle est désactivable pour votre espace (forecasting.zero_rule: false).")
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

    # M04-L09 (ML-32) : unité / devise de chaque série (colonnes `unit`, `currency` de l'historique, posées par
    # le service à partir du run) ; jamais transmises au modèle, rattachées aux prévisions et aux agrégats.
    ucols = [c for c in ("unit", "currency") if c in history.columns]
    umap = (history[[*d.series_cols, *ucols]].astype({c: str for c in d.series_cols})
            .drop_duplicates(d.series_cols) if ucols else None)
    hist, warnings = validate_frame(history.drop(columns=ucols), cfg, "historique")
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
    origin = hist[d.date_col].max()
    ends = hist.groupby(d.series_cols)[d.date_col].max()
    early = int((ends < origin).sum())
    hist, added = complete_calendar(hist, cfg, end=origin)
    if early:
        warnings.append(f"{early} série(s) s'arrêtent avant le dernier jour du jeu ({origin.date()}) : jours suivants "
                        "inconnus (jamais des ventes nulles) ; prévision depuis l'origine commune.")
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
    strategy = strategy_of(model, horizon, H)
    if horizon > H:
        warnings.append(horizon_warning(horizon, H, run, strategy))

    fut = _future_frame(hist, horizon, future, cfg, warnings)
    fut = fut.sort_values([d.date_col, *d.series_cols]).reset_index(drop=True)
    fut[d.target] = np.nan
    p, trace = predict_path(model, hist, fut, H)
    from src.forecasting import zero_rule        # M04-L12 (Z1) : seulement si le modèle porte la règle
    p, trace, n_zero = zero_rule.apply(getattr(model, "zero_rule", None), hist, fut, p, trace, d.series_cols,
                                       d.date_col, d.target, origin=origin)
    # Consolidation métier (ML-55) : calendrier COURANT de l'espace, connu à l'origine, pour tout modèle (y compris
    # entraîné avant) : jour fermé déclaré → 0, tracé « fermeture » ; écart au calendrier d'entraînement signalé
    from src.forecasting import calendar as cal_mod
    cal = cal_mod.from_config(cfg)
    p, trace, n_closed = cal_mod.apply(cal, fut, p, trace, d.date_col, d.series_cols, origin=origin)
    cal_run = (run.get("calendar") or {}).get("sha256")
    cal_now = cal_mod.fingerprint(cal)
    if cal_now != cal_run and (cal_now or "calendar" in run):
        warnings.append("Le calendrier d'activité a changé depuis l'entraînement de ce modèle : la prévision applique "
                        "le calendrier actuel ; les mesures de validation ont été faites avec l'ancien.")
    out = fut.copy()
    out["prediction"] = np.clip(p.to_numpy(float), 0, None)
    out["fallback_method"] = trace["fallback_method"].to_numpy(object)
    undeclared = out["prediction"].isna() & (out["fallback_method"] != fb.ABSTAIN)
    if undeclared.any():
        raise RuntimeError(f"{int(undeclared.sum())} prévision(s) manquante(s) non déclarée(s)")
    out["h"] = (out[d.date_col] - origin).dt.days
    if "price" in out.columns:
        out["revenue_pred"] = out["prediction"] * out["price"]
    from src.forecasting import units as units_mod
    if umap is not None:
        keyed = out[d.series_cols].astype(str).merge(umap, on=d.series_cols, how="left")
        for c in ucols:
            out[c] = keyed[c].fillna(units_mod.UNKNOWN).to_numpy(object)
    units_info = ({"status": units_mod.STATUS_UNKNOWN, "units": [], "motif": units_mod.MOTIF_NO_COLUMN}
                  if "unit" not in out.columns else
                  {**(lambda s: {"status": s["status"], "units": s["values"]})(units_mod.status_of(out["unit"])),
                   "motif": None})
    if units_info["status"] == units_mod.STATUS_MANY:
        units_info["motif"] = "plusieurs unités : un total par unité, jamais additionnés"
        warnings.append(f"Vos produits sont vendus dans plusieurs unités ({', '.join(units_info['units'])}) : "
                        "les totaux sont donnés par unité, jamais additionnés.")
    if "currency" in out.columns:
        units_info["currencies"] = units_mod.status_of(out["currency"])["values"]
    from src.forecasting import hierarchy
    hkw = dict(date_col=d.date_col, series_cols=d.series_cols, qty_col="prediction", origin=origin,
               last=origin + pd.Timedelta(days=horizon))
    # M04-L08 (ML-09, ML-30) : agrégats par somme des séries, abstentions et prix inconnus COMPTÉS
    day = hierarchy.aggregate(out, level="entreprise", period="jour", **hkw)
    total = pd.DataFrame({d.date_col: day["debut"].to_numpy(), f"{d.target}_pred": day["quantite"].to_numpy(float)})
    for c in ("unit", "currency"):                  # ML-32 : un total par jour ET par unité (ou devise)
        if c in day.columns:
            total[c] = day[c].to_numpy(object)
    if "ca" in day.columns:
        total["revenue_pred"] = day["ca"].to_numpy(float)
        total["revenue_known"] = day["ca_connu"].to_numpy(float)
        total["revenue_rows_without_price"] = day["ca_sans_prix"].to_numpy(int)
    total["missing_contributions"] = day["contributions_manquantes"].to_numpy(int)
    total["partial"] = day["partiel"].to_numpy(bool)
    # M04-L05 (ML-05) : replis comptés ; séries en abstention retirées du résultat (aucun 0 inventé) et signalées
    abst = out["prediction"].isna()
    abstained = sorted(set(series_key(out[abst], cfg))) if abst.any() else []
    out = out[~abst]
    hier = hierarchy_info(out, "prediction", cfg, origin, horizon, abstained)
    fallback_counts, fallback_warnings = fallback_report(out["fallback_method"], int(abst.sum()), abstained)
    warnings.extend(fallback_warnings)
    out = out.rename(columns={"prediction": f"{d.target}_pred"})

    info = {"run_id": run["run_id"], "model": run["selected"], "stage": run.get("stage"),
            "trained_through": run.get("production_trained_through") or run["periods"]["validation"][1],
            "evaluated_horizon": H, "test_evaluated": run.get("test_evaluated", False),
            # M04-L08 : statut mesuré de l'horizon demandé (jamais déduit de H) et stratégie de prévision
            "horizon_qualification": _qualification_info(run, horizon, H),
            "strategy": strategy,
            "fallback": fallback_counts, "abstained_series": abstained, "fallback_warnings": fallback_warnings,
            # M04-L06 (décision L05) : un total qui omet des séries en abstention est déclaré partiel
            "totals": totals_scope(abstained), "hierarchy": hier,
            "origin": str(origin.date()), "series_ending_early": early, "units": units_info,
            "calendar": {"sha256": cal_now, "closed_rows": int(n_closed),
                         "trained_with": cal_run, "changed_since_training": bool(cal_now != cal_run
                                                                                 and (cal_now or "calendar" in run))}}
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
