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
from typing import Callable, Dict, List, Optional

import pandas as pd

from src.config import Config, load_config
from src.data import demand
from src.data.load import load_sales, series_key
from src.data.quality import quality_report
from src.data.split import rolling_origins
from src.evaluation import protocol as proto
from src.evaluation.backtest import backtest
from src.forecasting.availability import SANS_PLAN
from src.evaluation.metrics import by_group, mase_scales, relative_wape_gain, summarize
from src.features.build import FeatureSpec
from src.models import uncertainty
from src.models.ensemble import EnsembleForecaster, combine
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
        k = pd.MultiIndex.from_frame(p.loc[p["y_true"].notna() & p["y_pred"].notna(), keys])
        ok = k if ok is None else ok.intersection(k)
    return {n: pd.Series(pd.MultiIndex.from_frame(p[keys]).isin(ok), index=p.index) for n, p in preds.items()}


def select_model(results: Dict[str, Dict], cfg: Config) -> Dict:
    """Règle fixée à l'avance : meilleure métrique, puis le plus simple à `tolerance` près
    (relative au meilleur score si `selection_relative`, absolue pour les anciennes configurations)."""
    metric = cfg.selection_metric
    scores = {name: r["overall"][metric] for name, r in results.items()}
    best_name = min(scores, key=scores.get)
    best = scores[best_name]
    tol = cfg.selection_tolerance
    limit = best * (1 + tol) if cfg.selection_relative else best + tol
    eligible = [m for m in cfg.complexity_order if m in scores and scores[m] <= limit]
    chosen = eligible[0] if eligible else best_name
    tol_txt = f"{100 * tol:.0f} % du meilleur score" if cfg.selection_relative else f"{tol:.2f}"
    reason = (
        f"{metric} de validation la plus faible : {best_name} ({best:.4f}). "
        + (f"{chosen} ({scores[chosen]:.4f}) est à moins de {tol_txt} et plus simple : retenu."
           if chosen != best_name else "Aucun modèle plus simple à moins de la tolérance : retenu.")
    )
    ref, margin = cfg.selection_reference, cfg.selection_reference_margin
    if ref and ref in scores and chosen != ref:
        reference_score = scores[ref]
        gain = relative_wape_gain(scores[chosen], reference_score)
        if gain is None:
            if reference_score == 0:
                reason = (f"{ref} est une référence parfaite ({metric} de validation = 0) : le gain relatif "
                          "n'est pas défini, la référence est conservée.")
                chosen = ref
            else:
                reason += (f" Comparaison relative avec la référence {ref} indisponible : métriques absentes, "
                           "non finies ou invalides ; la sélection précédente est conservée.")
        elif gain < margin:
            reason = (f"{ref} est le modèle de référence ({metric} de validation {reference_score:.4f}) : il n'est "
                      f"remplacé que si un autre fait au moins {100 * margin:.0f} % mieux. Le gain relatif de "
                      f"{chosen} est {100 * gain:+.0f} %, insuffisant : référence retenue.")
            chosen = ref
        else:
            reason += (f" Gain relatif de {chosen} : {100 * gain:+.0f} % par rapport à la référence {ref} "
                       f"({reference_score:.4f}), au-delà des {100 * margin:.0f} % exigés.")
    if metric == "WAPE" and best >= 1:
        reason += (" Attention : aucun modèle ne fait mieux qu'une prévision nulle (WAPE 1,00) au niveau "
                   "jour × série ; les totaux hebdomadaires sont plus fiables.")
    elif metric == "weekly_WAPE" and best >= 1:
        reason += " Attention : même à la semaine, aucun modèle ne fait mieux qu'une prévision nulle."
    return {"metric": metric, "tolerance": tol, "relative": cfg.selection_relative, "scores": scores,
            "reference": ref, "reference_margin": margin,
            "best_score_model": best_name, "selected": chosen, "reason": reason}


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
    blocks = proto.split_origins(origins, cfg.horizon)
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
    common = _common_rows({n: p[p["block"] == "selection"] for n, p in by_name.items()})
    for name, preds in by_name.items():
        sel = preds[preds["block"] == "selection"]
        ps = sel[common[name]]
        truth = sel[sel["y_true"].notna()]
        results[name] = {
            "overall": summarize(ps, scales),
            "by_horizon": by_group(ps, ["h"]).to_dict("records"),
            "by_series": by_group(ps, ["series_key"]).to_dict("records"),
            "coverage": {"rows_with_truth": int(len(truth)), "common_rows": int(len(ps)),
                         "abstentions": int(truth["y_pred"].isna().sum()),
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
    calib = chosen[chosen["block"] == "etalonnage"].dropna(subset=["y_pred"])   # abstentions : pas d'erreur
    if len(blocks["calibration"]):
        tables = uncertainty.fit_tables(calib, source="validation — bloc d'étalonnage (origines "
                                        f"{protocol['calibration_origins'][0]} à {protocol['calibration_origins'][-1]}),"
                                        " distinct du bloc de sélection")
    else:                                   # abstention : jamais étalonné sur les prévisions de sélection
        tables = {"levels": list(uncertainty.LEVELS), "source": None, "status": blocks["calibration_status"],
                  "method": "rapport réel/prévu par tranche de niveau", "day": None, "week": None}
    tables["abstention"] = {lvl: (f"moins de {uncertainty.MIN_ROWS} cas (ou de {uncertainty.MIN_PER_BIN} "
                                  "prévisions positives) dans le bloc d'étalonnage : fourchette non publiée")
                            for lvl in ("day", "week") if not tables.get(lvl)}
    save_json(run_dir / "quantiles.json", tables)
    save_json(run_dir / "run.json", {
        "run_id": run_dir.name,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "stage": "validated",
        "selected": selection["selected"],
        "candidates": list(results),
        "spec": spec.to_dict(),
        "series": sorted(set(series_key(data.df, cfg))),
        "periods": {k: [str(a.date()), str(b.date())] for k, (a, b) in data.boundaries.items()},
        "validation_origins": [str(o.date()) for o in origins],
        # M04-L02 : protocole temporel (blocs, scénario d'information, ré-entraînement, provenance des réglages)
        "protocol": protocol,
        "feature_contract": {"version": feature_contract.CONTRACT_VERSION, "sha256": feature_contract.fingerprint()},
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
