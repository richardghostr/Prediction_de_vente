"""Entraînement : comparaison des modèles sur la validation, sélection, ré-entraînement.

Étapes (le jeu de TEST n'est jamais chargé ici) :
1. Chargement des périodes train + validation, audit qualité sur le train.
2. Chaque candidat (références, ETS, LightGBM, ensemble) est entraîné sur le
   train puis évalué par backtest à origine glissante (une origine par semaine)
   sur la validation : mêmes données, mêmes origines, mêmes métriques.
3. Sélection selon la règle fixée dans la configuration : WAPE de validation
   la plus faible ; à moins de `tolerance` près, le modèle le plus simple.
4. Chaque candidat est ré-entraîné sur train + validation (mêmes
   hyperparamètres) et sauvegardé, prêt pour l'évaluation finale unique.
5. Profil de demande de chaque série (train) et quantiles étalonnés sur les
   prévisions de validation du modèle retenu (vérifiés plus tard sur le test).

Puis, APRÈS l'évaluation sur le test (`python -m src.evaluation.report`) :
    python -m src.models.train --production [--run RUN_ID]
ré-entraîne le modèle retenu sur toutes les données (train + validation + test).

Usage :
    python -m src.models.train                 # étapes 1-4, crée models/runs/<run_id>
    python -m src.models.train --models naive,lightgbm
"""
from __future__ import annotations

import argparse
import datetime
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from src.config import Config, load_config
from src.data import demand
from src.data.load import load_sales, series_key
from src.data.quality import quality_report
from src.data.split import rolling_origins
from src.evaluation import protocol as proto
from src.evaluation.backtest import backtest
from src.forecasting.availability import SANS_PLAN
from src.evaluation.metrics import by_group, mase_scales, measurable, summarize
from src.features.build import FeatureSpec
from src.models import uncertainty
from src.models.ensemble import EnsembleForecaster, combine
from src.models.published import MODEL
from src.models.registry import (library_versions, load_json, load_model, make_model, new_run_dir,
                                 get_run, save_json, save_model)
from src.utils.logging import get_logger

logger = get_logger(__name__)


Progress = Optional[Callable[[str], None]]


def _common_rows(preds: Dict[str, pd.DataFrame]) -> Dict[str, "pd.Series"]:
    """Masque, par candidat, des lignes de la population commune (vérité connue, prévues par tous)."""
    keys = ["origin", "series_key", "h"]
    ok = None
    for p in preds.values():
        k = pd.MultiIndex.from_frame(p.loc[measurable(p) & p["y_pred"].notna(), keys])   # ML-55 : jours fermés
        ok = k if ok is None else ok.intersection(k)
    return {n: pd.Series(pd.MultiIndex.from_frame(p[keys]).isin(ok), index=p.index) for n, p in preds.items()}


def _calendar_record(cfg: Config) -> Optional[Dict[str, Any]]:
    from src.forecasting import calendar as cal_mod
    return cal_mod.record(cal_mod.from_config(cfg))


def select_model(results: Dict[str, Dict], cfg: Config) -> Dict:
    """Décision du moteur de sélection (`src.forecasting.selection`, M04-L07) à partir des métriques de
    validation déjà calculées sur la population commune. Scores absents, NaN, infinis ou négatifs exclus du
    classement (ML-03) ; aucun score défini → statut « non_evalue », modèle le plus simple retenu par prudence ;
    départage explicable (tolérance, simplicité, référence facultative)."""
    from src.forecasting import selection as sel
    policy = sel.policy_from_config(cfg)
    stats = {}
    for name, r in results.items():
        o = r.get("overall") or {}
        cov = r.get("coverage") or {}
        rows = cov.get("rows_with_truth")
        share = (cov.get("predicted", rows - cov.get("abstentions", 0)) / rows) if rows else None
        stats[name] = {policy.metric: o.get(policy.metric), policy.fallback_metric: o.get(policy.fallback_metric),
                       "coverage": share}
    d = sel.decide(stats, policy)
    best = d["best_score_model"]
    bscore = d["scores"].get(best) if best else None
    reason = d["reason"]
    if bscore is not None and d["metric"] == "WAPE" and bscore >= 1:
        reason += (" Attention : aucun modèle ne fait mieux qu'une prévision nulle (WAPE 1,00) au niveau "
                   "jour × série ; les totaux hebdomadaires sont plus fiables.")
    elif bscore is not None and d["metric"] == "weekly_WAPE" and bscore >= 1:
        reason += " Attention : même à la semaine, aucun modèle ne fait mieux qu'une prévision nulle."
    return {**d, "tolerance": policy.tolerance, "relative": policy.relative,
            "reference": policy.reference, "reference_margin": policy.reference_margin, "reason": reason}


COVERAGE_NOTE = ("couverture empirique : résidus du modèle appris sur le train seul, appliqués au modèle "
                 "ré-entraîné sur train + validation ; aucune garantie théorique")


def calibration_tables(chosen: pd.DataFrame, protocol: Dict[str, Any], horizon: int, series_cols,
                       series_units: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Tables d'intervalles publiées (`quantiles.json`) à partir des prévisions de validation du modèle retenu
    (M04-L09). Seul le bloc d'étalonnage sert ; sans bloc, abstention motivée (jamais la sélection)."""
    from src.forecasting import units as units_mod
    cal = [*(protocol.get("calibration_prior_origins") or []), *(protocol.get("calibration_origins") or [])]
    if not cal or "block" not in chosen:
        return {"version": uncertainty.VERSION, "levels": list(uncertainty.LEVELS), "source": None,
                "status": protocol.get("calibration_status") or "étalonnage non évalué : aucun bloc d'étalonnage",
                "method": uncertainty.METHOD, "day": None, "week": None, "aggregates": None,
                "coverage_note": COVERAGE_NOTE}
    calib = chosen[chosen["block"].isin(CALIBRATION_BLOCKS)]
    prior = protocol.get("calibration_prior_origins") or []
    src = (f"validation — bloc d'étalonnage (origines {cal[0]} à {cal[-1]}), distinct du bloc de sélection"
           + (f" ; dont {len(prior)} origine(s) antérieure(s) à la validation, modèle retenu réappris sur les seules "
              "données antérieures à chaque origine" if prior else ""))
    tables = uncertainty.fit_tables(calib, source=src, horizon=horizon)
    tables["aggregates"] = uncertainty.fit_aggregates(calib, series_cols,
                                                      units_mod.unit_per_row(calib, series_cols, series_units))
    tables["status"] = calibration_status(tables.get("day"))
    tables["coverage_note"] = COVERAGE_NOTE
    return tables


CALIBRATION_BLOCKS = ("etalonnage", "etalonnage_anterieur")


def calibration_status(day: Optional[Dict[str, Any]]) -> str:
    """ML-47 (L11-BIS) : statut dérivé des niveaux RÉELLEMENT étalonnés au jour, jamais de la seule présence d'un
    bloc. « évalué » : tous les niveaux ; « évalué partiellement » : certains (lesquels manquent, motif) ;
    « étalonnage non évalué » : aucun (motif)."""
    levels = (day or {}).get("levels") or {}
    ok = [k for k, v in levels.items() if v]
    missing = [k for k, v in levels.items() if not v]
    motifs = (day or {}).get("motifs") or {}
    why = next((motifs[k] for k in missing if motifs.get(k)), None)
    if levels and not missing:
        return "évalué"
    if ok:
        return (f"évalué partiellement : niveaux {', '.join(missing)} non étalonnés"
                + (f" ({why})" if why else ""))
    return "étalonnage non évalué : " + (why or "aucun niveau étalonné")


def prior_calibration_predictions(name: str, cfg: Config, train: pd.DataFrame, panel: pd.DataFrame, origins,
                                  horizon: int, train_end, spec: FeatureSpec) -> pd.DataFrame:
    """Stratégie « anterieur » (ML-45, L11-BIS) : prévisions hors échantillon du modèle retenu (même famille, mêmes
    réglages) réappris sur les seules données antérieures à chaque origine ; jours cibles bornés à la fin du train.
    Ensemble : chaque membre réappris, puis moyenne. Aucune prévision de sélection n'est réutilisée."""
    out = []
    date_col = spec.date_col
    for o in origins:
        hist = train[train[date_col] <= o]
        model = make_model(name, cfg)
        if isinstance(model, EnsembleForecaster):
            parts = []
            for m in model.member_names:
                p = backtest(make_model(m, cfg).fit(hist), panel, [o], horizon, train_end, spec, scenario=SANS_PLAN)
                p["model"] = m
                parts.append(p)
            p = combine(parts)
        else:
            p = backtest(model.fit(hist), panel, [o], horizon, train_end, spec, scenario=SANS_PLAN)
        out.append(p)
    res = pd.concat(out, ignore_index=True)
    if len(res) and pd.to_datetime(res[date_col]).max() > pd.Timestamp(train_end):
        raise proto.ProtocolError("prévision antérieure au-delà de la fin du train")
    res["model"] = name
    res["block"] = "etalonnage_anterieur"
    return res


def run_training(cfg: Optional[Config] = None, models: Optional[List[str]] = None,
                 progress: Progress = None) -> Path:
    cfg = cfg or load_config()
    spec = FeatureSpec.from_config(cfg)
    names = models or cfg.candidates
    from src.workspace.versions import training_lineage
    lineage = training_lineage(cfg.source_file)     # M03-L06 : version vérifiée AVANT toute lecture
    run_dir = new_run_dir(cfg)
    logger.info("run %s (données : %s)", run_dir.name, lineage["dataset_version_id"] or "non versionnées")

    # 1. Données : le test n'est PAS chargé
    data = load_sales(cfg, splits=("train", "validation"))
    raw_train = load_sales(cfg, splits=("train",), drop_excluded=False).period("train")
    quality = quality_report(raw_train, cfg)
    if quality["corrupted_not_excluded"]:
        logger.warning("Séries suspectes non exclues : %s", quality["corrupted_not_excluded"])
    train, panel = data.period("train"), data.df
    v_start, v_end = data.boundaries["validation"]
    origins = rolling_origins(v_start, v_end, cfg.step_days)
    # M04-L02 : protocole unique — bloc de sélection puis bloc d'étalonnage, disjoints et chronologiques ;
    # historique insuffisant → ProtocolError (modèle non évalué), jamais d'évaluation de façade.
    strategy = str((cfg.raw.get("validation") or {}).get("calibration_strategy") or "bloc")
    blocks = proto.split_origins(origins, cfg.horizon, strategy)
    if strategy == "anterieur" and len(blocks["calibration"]) < proto.CALIBRATION_MIN_ORIGINS:
        pr = proto.prior_origins(*data.boundaries["train"], cfg.horizon)
        blocks["calibration_prior"] = pr["origins"]
        blocks["calibration_prior_too_short"] = pr["too_short"]
    origins = [*blocks["selection"], *blocks["calibration"]]      # origines purgées : ni sélection ni étalonnage
    sel_origins = set(blocks["selection"])
    protocol = proto.describe(blocks, data.boundaries, cfg.horizon, cfg.step_days, cfg.inner_holdout_days, SANS_PLAN)
    scales = mase_scales(train, spec.series_cols, spec.date_col, spec.target)
    logger.info("train %s -> %s | validation %s -> %s | %d origines (sélection %d, étalonnage %d) | %d séries",
                *[x.date() for x in data.boundaries["train"]], v_start.date(), v_end.date(),
                len(origins), len(blocks["selection"]), len(blocks["calibration"]),
                train.groupby(spec.series_cols).ngroups)

    # 2. Validation de chaque candidat dans les mêmes conditions
    results, preds_all, fitted, by_name, seconds = {}, [], {}, {}, {}
    for i, name in enumerate(names, 1):
        if progress:
            progress(f"validation {i}/{len(names)} : {name}")
        t0 = time.time()
        model = make_model(name, cfg)
        if isinstance(model, EnsembleForecaster):
            missing = [m for m in model.member_names if m not in by_name]
            if missing:
                logger.warning("ensemble ignoré : membres absents des candidats %s", missing)
                continue
            # moyenne des prévisions déjà calculées des membres : mêmes lignes, rien n'est refait
            model.members = {m: fitted[m] for m in model.member_names}
            preds = combine([by_name[m] for m in model.member_names])
        else:
            model = model.fit(train)
            preds = backtest(model, panel, origins, cfg.horizon, v_end, spec, scenario=SANS_PLAN)
        preds["model"] = name
        preds["block"] = preds["origin"].map(lambda o: "selection" if o in sel_origins else "etalonnage")
        by_name[name] = preds
        preds_all.append(preds)
        fitted[name] = model
        seconds[name] = round(time.time() - t0, 1)

    # M04-L05 (ML-05) : comparaison sur la POPULATION COMMUNE du bloc de sélection — lignes à vérité connue que
    # tous les candidats ont prévues. Une abstention retire la ligne pour tous (aucun candidat n'est noté sur des
    # cas plus faciles qu'un autre) et reste comptée pour le candidat qui s'abstient.
    # M04-L07 : la population commune est celle des candidats ADMISSIBLES (couverture suffisante) : un candidat
    # qui s'abstient beaucoup ne réduit pas la population des autres et ne peut pas gagner sur les cas faciles.
    from src.forecasting import selection as selmod
    policy = selmod.policy_from_config(cfg)
    sel_preds = {n: p[p["block"] == "selection"] for n, p in by_name.items()}
    covs = {n: selmod.coverage(p) for n, p in sel_preds.items()}
    top = max((c["share"] for c in covs.values() if c["share"] is not None), default=None)
    admissible = [n for n in sel_preds if top is None or covs[n]["share"] is None
                  or covs[n]["share"] >= top - policy.coverage_gap]
    common_idx = selmod.common_population(sel_preds, admissible)
    for name, preds in by_name.items():
        sel = sel_preds[name]
        ps = sel[pd.MultiIndex.from_frame(sel[["origin", "series_key", "h"]]).isin(common_idx)
                 & sel["y_pred"].notna()]
        truth = sel[sel["y_true"].notna()]
        results[name] = {
            "overall": summarize(ps, scales),
            "by_horizon": by_group(ps, ["h"]).to_dict("records"),
            "by_series": by_group(ps, ["series_key"]).to_dict("records"),
            "coverage": {"rows_with_truth": int(len(truth)), "common_rows": int(len(ps)),
                         "predicted": covs[name]["predicted"],
                         "abstentions": int(truth["y_pred"].isna().sum()),
                         "partial_series_origins": covs[name]["partial_series_origins"],
                         "fallback_rows": covs[name]["fallback_rows"],
                         "admissible": name in admissible,
                         "methods": ({str(k): int(v) for k, v in truth["fallback_method"].value_counts().items()}
                                     if "fallback_method" in truth.columns else None)},
            "model": fitted[name].describe(),
            "seconds": seconds[name],
        }
        o = results[name]["overall"]
        logger.info("%-15s WAPE=%s  MAE=%s  biais=%s  MASE=%s  abstentions=%d  (%.1fs)", name, o["WAPE"], o["MAE"],
                    o["bias_pct"], o.get("MASE"), results[name]["coverage"]["abstentions"], seconds[name])

    # 3. Sélection
    selection = select_model(results, cfg)
    logger.info("sélection : %s", selection["reason"])

    # M04-L08 (ML-04) : qualification de chaque horizon (7, 14, 28, 90) MESURÉE sur les origines de validation à
    # fenêtre complète, par le chemin de prévision de production, avec le modèle retenu appris sur le train
    # seul ; « non évalué » + motif sinon. Jamais déduite de l'horizon d'entraînement.
    if progress:
        progress("qualification des horizons")
    from src.evaluation import horizons as hz
    t0 = time.time()
    horizon_q = hz.qualify(fitted[selection["selected"]], panel, origins, v_end, spec, cfg.horizon,
                           chosen_preds=by_name[selection["selected"]])
    logger.info("horizons : %s (%.1fs)", {h: q["status"] for h, q in horizon_q.items()}, time.time() - t0)

    # 4. Ré-entraînement de chaque candidat sur train + validation
    if progress:
        progress("ré-entraînement des candidats sur train + validation")
    refitted = {}
    for name, model in fitted.items():
        if isinstance(model, EnsembleForecaster):
            continue
        refitted[name] = model.refit(panel)
        save_model(refitted[name], run_dir / "candidates" / f"{name}.pkl")
    for name, model in fitted.items():
        if isinstance(model, EnsembleForecaster):     # membres déjà ré-entraînés ci-dessus
            model.members = {m: refitted[m] for m in model.member_names}
            save_model(model, run_dir / "candidates" / f"{name}.pkl")

    shutil.copy2(cfg.source_file, run_dir / "config.yaml")
    save_json(run_dir / "data_quality.json", quality)
    save_json(run_dir / "validation_metrics.json", results)
    save_json(run_dir / "selection.json", selection)
    pd.concat(preds_all, ignore_index=True).to_csv(run_dir / "validation_predictions.csv", index=False)
    profiles = demand.classify(train, spec.series_cols, spec.date_col, spec.target)
    save_json(run_dir / "demand.json", demand.to_json(profiles))
    # M04-L03 : profil multidimensionnel de chaque série à l'origine de production (fin de validation),
    # descriptif seulement (aucune sélection de modèle n'en découle avant L07)
    from src.forecasting.profile import profile_panel
    save_json(run_dir / "series_profiles.json",
              profile_panel(panel, spec.date_col, spec.series_cols, spec.target, v_end,
                            excluded=cfg.data.excluded_keys(), target_report=data.target_report))
    # M04-L04 : contrat versionné des caractéristiques du modèle global (définition, provenance, disponibilité)
    from src.features import contract as feature_contract
    save_json(run_dir / "feature_contract.json", {**feature_contract.document(), "sha256": feature_contract.fingerprint()})
    chosen = by_name[selection["selected"]]
    if blocks.get("calibration_prior"):
        if progress:
            progress("étalonnage : origines antérieures à la validation")
        prior = prior_calibration_predictions(selection["selected"], cfg, train, panel, blocks["calibration_prior"],
                                              cfg.horizon, data.boundaries["train"][1], spec)
        prior.to_csv(run_dir / "calibration_prior_predictions.csv", index=False)
        chosen = pd.concat([prior, chosen], ignore_index=True)
    # M04-L09 (ML-06, ML-33 à ML-36) : résidus additifs du bloc d'étalonnage (modèle appris sur le train seul),
    # appliqués au modèle ré-entraîné ; abstentions comptées, jamais traitées comme des prévisions nulles ;
    # agrégats étalonnés directement (jamais de somme de quantiles), une unité par groupe (ML-32).
    from src.forecasting import units as units_mod
    series_units = units_mod.for_training(cfg)
    tables = calibration_tables(chosen, protocol, cfg.horizon, spec.series_cols, series_units)
    save_json(run_dir / "quantiles.json", tables)
    save_json(run_dir / "units.json", series_units)
    save_json(run_dir / "run.json", {
        "run_id": run_dir.name,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "stage": "validated",
        "selected": selection["selected"],
        # M04-L12 (D-M04-83) : règle Z1 déclarée dans le run (absente = run antérieur, jamais appliquée)
        "zero_rule": getattr(fitted.get(selection["selected"]), "zero_rule", None),
        # Consolidation métier (ML-55) : calendrier d'activité de l'entraînement (document et empreinte ; None sans)
        "calendar": _calendar_record(cfg),
        "uncertainty": uncertainty.summary(tables),
        "units": units_mod.describe(series_units),
        "candidates": list(results),
        "spec": spec.to_dict(),
        "series": sorted(set(series_key(data.df, cfg))),
        "periods": {k: [str(a.date()), str(b.date())] for k, (a, b) in data.boundaries.items()},
        "validation_origins": [str(o.date()) for o in origins],
        # M04-L02 : protocole temporel (blocs, scénario d'information, ré-entraînement, provenance des réglages)
        "protocol": protocol,
        "feature_contract": {"version": feature_contract.CONTRACT_VERSION, "sha256": feature_contract.fingerprint()},
        # M04-L07 : moteur de sélection (règle, statut, candidats exclus et alternatives dans selection.json)
        "selection_engine": {"version": selmod.SELECTION_VERSION, "level": selmod.GLOBAL,
                             "status": selection.get("status")},
        # M04-L08 : qualification mesurée par horizon (tranches, semaines complètes, cumul, mois, couverture)
        "horizons": horizon_q,
        "availability": next((p.attrs["availability"] for p in preds_all if p.attrs.get("availability")), None),
        "mase_scales": scales,
        "data_checksums": data.checksums,
        **_same_lineage(cfg, lineage),
        "excluded_series": [" / ".join(k) for k in cfg.data.excluded_keys()],
        # M04-L01 : politique de cible, empreinte et effectifs (train + validation)
        "target": data.target_report,
        "versions": library_versions(),
        "test_evaluated": False,
    })
    logger.info("artefacts : %s", run_dir)
    return run_dir


def _same_lineage(cfg: Config, lineage: Dict) -> Dict:
    """La version active ne doit pas avoir changé pendant l'entraînement (verrou de l'espace tenu)."""
    from src.workspace.versions import VersionError, training_lineage
    now = training_lineage(cfg.source_file)
    if now["dataset_version_id"] != lineage["dataset_version_id"]:
        raise VersionError("dataset_version_changed", "La version de données a changé pendant l'entraînement.")
    return lineage


def fit_production(cfg: Optional[Config] = None, run_id: Optional[str] = None, before_publish=None) -> Path:
    """Ré-entraîne le modèle retenu sur toutes les données (après l'évaluation test)."""
    cfg = cfg or load_config()
    run_dir = get_run(cfg, run_id)
    run = load_json(run_dir / "run.json")
    if not run.get("test_evaluated"):
        raise RuntimeError("Évaluez d'abord le run sur le test : python -m src.evaluation.report")
    if "dataset_version_id" in run:                 # M03-L06 ; run antérieur : historique, empreintes seules
        from src.workspace.versions import require_run_version
        require_run_version(cfg.source_file, run)
    if run.get("stage") == "production" and (run_dir / MODEL).exists():    # immuable : nouvelle version = nouvel entraînement
        logger.info("entraînement %s déjà publié : rien n'est réécrit", run_dir.name)
        return run_dir
    from src.forecasting.target import policy_of_run, require_same_policy
    data = load_sales(cfg, policy=policy_of_run(run))      # M04-L02 : politique du run, jamais celle du jour
    changed = [k for k, v in run["data_checksums"].items() if data.checksums.get(k) != v]
    if changed:
        raise RuntimeError(f"Données sources modifiées depuis l'entraînement de ce run : {changed}")
    require_same_policy(run, cfg)
    model = load_model(run_dir / "candidates" / f"{run['selected']}.pkl").refit(data.df)
    if before_publish is not None:
        before_publish()
    save_model(model, run_dir / "model_production.pkl")
    run.update(stage="production", production_trained_through=str(data.df[cfg.data.date_col].max().date()),
               production_at=datetime.datetime.now().isoformat(timespec="seconds"),
               production_target={k: data.target_report.get(k) for k in ("policy_sha256", "train", "rows")})
    save_json(run_dir / "run.json", run)
    logger.info("modèle de production (%s) : %s", run["selected"], run_dir / "model_production.pkl")
    return run_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validation, sélection et ré-entraînement des modèles.")
    p.add_argument("--models", help="Sous-ensemble de candidats, ex. naive,lightgbm")
    p.add_argument("--production", action="store_true", help="Ré-entraîner le modèle retenu sur toutes les données")
    p.add_argument("--run", help="Run ciblé (défaut : le plus récent)")
    args = p.parse_args(argv)
    cfg = load_config()
    from src.workspace.jobs import _worker_slot, workspace_operation_lock
    with workspace_operation_lock(cfg.source_file, blocking=False):
        with _worker_slot(blocking=False):
            if args.production:
                fit_production(cfg, args.run)
            else:
                models = [m.strip() for m in args.models.split(",")] if args.models else None
                run_training(cfg, models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
