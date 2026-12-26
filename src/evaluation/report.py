"""Évaluation finale UNIQUE sur le jeu de test + analyse d'erreurs + rapport.

Le modèle retenu sur la validation (sélection déjà figée dans le run) est
évalué sur le trimestre de test par le même backtest à origine glissante.
Les autres candidats, entraînés dans les mêmes conditions (train+validation),
sont évalués à titre de comparaison : leurs scores de test ne peuvent plus
changer la sélection.

Sorties : reports/<run_id>/evaluation.md, metrics_test.json,
test_predictions.csv, figures/*.png ; le run est marqué `test_evaluated`.

Usage :
    python -m src.evaluation.report [--run RUN_ID]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Config, load_config  # noqa: E402
from src.data import demand  # noqa: E402
from src.data.load import load_sales  # noqa: E402
from src.data.split import rolling_origins  # noqa: E402
from src.evaluation.backtest import backtest  # noqa: E402
from src.forecasting.availability import ORACLE, SANS_PLAN, SCENARIO_LABELS, planned_columns  # noqa: E402
from src.evaluation import tracking  # noqa: E402
from src.evaluation.metrics import (by_group, noise_floor, relative_wape_gain, summarize, wape,  # noqa: E402
                                    with_closed_truth)
from src.features.build import FeatureSpec  # noqa: E402
from src.models import uncertainty  # noqa: E402
from src.models.ensemble import EnsembleForecaster, combine  # noqa: E402
from src.models.uncertainty import weekly  # noqa: E402
from src.models.registry import get_run, load_json, load_model, save_json, uses_known_future  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)
WEEKDAYS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]


from src.utils.jsonsafe import json_compatible as _json_compatible  # noqa: E402  (M04-L01 : partagé)


def _save_metrics_json(path: Path, metrics: dict) -> None:
    content = json.dumps(_json_compatible(metrics), indent=2, ensure_ascii=False, allow_nan=False, default=str)
    path.write_text(content, encoding="utf-8")


def _metric_number(value) -> Optional[float]:
    if value is None or isinstance(value, (bool, np.bool_, str, bytes)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _weekly_wape_by_series(sel: pd.DataFrame) -> dict:
    """Erreur sur le total des 7 jours de chaque origine, par série (lecture « à la semaine »)."""
    w = weekly(sel)
    out = {}
    for k, g in w.groupby("series_key"):
        out[k] = wape(g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)) if g["y_true"].sum() > 0 else None
    return out


def extra_analysis(run_dir: Path, sel: pd.DataFrame, spec: FeatureSpec) -> dict:
    """Analyses de phase 2 sur les prévisions de test du modèle retenu :
    couverture des quantiles (étalonnés sur la validation), erreur par profil de demande,
    erreur du total magasin (somme des produits) au jour et à la semaine."""
    out: dict = {}
    qpath = run_dir / "quantiles.json"
    tables = load_json(qpath) if qpath.exists() else None
    if tables:
        out["quantile_coverage"] = uncertainty.coverage(tables, sel)
    # part de l'erreur due au seul hasard des achats : dit si un écart élevé est un défaut du modèle
    floor = noise_floor(sel)
    if floor:
        out["noise_floor"] = floor
    # erreur de chaque semaine du test : la référence du suivi dans le temps (src/evaluation/tracking.py)
    out["by_origin"] = tracking.per_origin(sel, tables)
    dpath = run_dir / "demand.json"
    if dpath.exists():
        classes = load_json(dpath)["series"]
        s = sel.assign(profile=sel["series_key"].map(classes).fillna("new"))
        rows = []
        for c, g in s.groupby("profile"):
            m = summarize(g)
            rows.append({"profile": c, "n_series": int(g["series_key"].nunique()), "volume": float(g["y_true"].sum()),
                         "WAPE": m["WAPE"], "weekly_WAPE": m["weekly_WAPE"], "bias_pct": m["bias_pct"]})
        out["by_profile"] = rows
    store = spec.series_cols[0]
    if store in sel:
        day = sel.dropna(subset=["y_true"]).groupby([store, "origin", spec.date_col])[["y_true", "y_pred"]].sum()
        wk = with_closed_truth(sel).dropna(subset=["y_true"]).groupby([store, "origin"])[["y_true", "y_pred"]].sum()
        out["store_total"] = {
            "WAPE": wape(day["y_true"].to_numpy(float), day["y_pred"].to_numpy(float)),
            "weekly_WAPE": wape(wk["y_true"].to_numpy(float), wk["y_pred"].to_numpy(float)),
            "bias_pct": float((day["y_pred"].sum() - day["y_true"].sum()) / day["y_true"].sum())
            if day["y_true"].sum() > 0 else None,
            "n_stores": int(sel[store].nunique())}
    return out


def enrich_run(cfg: Config, run_id: Optional[str] = None) -> Path:
    """Ajoute à un run DÉJÀ évalué les artefacts de phase 2 (profils, quantiles, analyses), calculés
    à partir des fichiers enregistrés : prévisions de validation pour l'étalonnage, prévisions de test
    pour la vérification ; plus la mesure « sans plan » (le modèle de test rejoué, voir without_plan).
    Aucun modèle n'est ré-entraîné ; les métriques du test et la sélection ne changent pas."""
    spec = FeatureSpec.from_config(cfg)
    run_dir = get_run(cfg, run_id)
    run = load_json(run_dir / "run.json")
    if not (run_dir / "demand.json").exists():
        train = load_sales(cfg, splits=("train",)).period("train")
        save_json(run_dir / "demand.json",
                  demand.to_json(demand.classify(train, spec.series_cols, spec.date_col, spec.target)))
    if not (run_dir / "quantiles.json").exists():
        vp = pd.read_csv(run_dir / "validation_predictions.csv", parse_dates=[spec.date_col, "origin"])
        vp = vp[vp["model"] == run["selected"]]
        # M04-L09 : mêmes tables que l'entraînement (bloc d'étalonnage seul ; run antérieur à M04-L02 sans bloc
        # distinct de la sélection → abstention motivée, ML-06)
        from src.forecasting import units as units_mod
        from src.models.train import calibration_tables
        proto = run.get("protocol") or {"calibration_status": "étalonnage non évalué : run antérieur à M04-L02, "
                                                              "aucun bloc d'étalonnage distinct de la sélection"}
        save_json(run_dir / "quantiles.json",
                  calibration_tables(vp, proto, int(run["spec"]["horizon"]), spec.series_cols,
                                     units_mod.for_run(run_dir)))
    mpath = cfg.reports_dir / run_dir.name / "metrics_test.json"
    if mpath.exists():
        metrics = load_json(mpath)
        tp = pd.read_csv(cfg.reports_dir / run_dir.name / "test_predictions.csv",
                         parse_dates=[spec.date_col, "origin"], dtype={c: str for c in spec.series_cols})
        sel = tp[tp["model"] == run["selected"]]
        metrics["analysis"].update(extra_analysis(run_dir, sel, spec))
        wk = _weekly_wape_by_series(sel)
        for r in metrics["analysis"]["by_series"]:
            r["weekly_WAPE"] = wk.get(r["series_key"])
        if "without_plan" not in metrics["analysis"] and run.get("test_origins"):
            data = load_sales(cfg)
            wp = without_plan(load_model(run_dir / "candidates" / f"{run['selected']}.pkl"), data.df,
                              [pd.Timestamp(o) for o in run["test_origins"]], data.boundaries["test"][1], spec,
                              sel.drop(columns=["model", "dayofweek"], errors="ignore"), cfg.horizon,
                              sel_scenario=metrics.get("information_scenario", ORACLE))
            if wp:
                metrics["analysis"]["without_plan"] = wp
            _save_metrics_json(mpath, metrics)

    logger.info("run %s complété (profils, quantiles, analyses)", run_dir.name)
    return run_dir


def _pct(x) -> str:
    value = _metric_number(x)
    return "n/a" if value is None else f"{100 * value:.1f} %"


def _num(x, nd=2) -> str:
    value = _metric_number(x)
    return "n/a" if value is None else f"{value:,.{nd}f}".replace(",", " ")


def _percentage_point_delta(current, previous) -> str:
    current_value, previous_value = _metric_number(current), _metric_number(previous)
    if current_value is None or previous_value is None:
        return "n/a"
    delta = 100 * (current_value - previous_value)
    return f"{delta:+.1f} pt" if math.isfinite(delta) else "n/a"


def without_plan(model, panel: pd.DataFrame, origins, t_end, spec: FeatureSpec, sel: pd.DataFrame,
                 horizon: int, sel_scenario: str = SANS_PLAN) -> Optional[dict]:
    """Ce que vaut un plan des promotions : le test rejoué par le MÊME modèle, mêmes origines et mêmes
    lignes, dans l'autre scénario d'information.

    Depuis M04-L02, les métriques du test sont « sans plan » (ce que fait la production sans plan) ;
    `with_plan` est le rejeu « oracle » (promotions réellement observées des jours prévus) : un plan
    parfait, borne OPTIMISTE, mesure seulement. Pour un rapport antérieur à L02 (`sel_scenario` oracle),
    `without_plan` est le rejeu sans plan. None si le modèle n'utilise aucune variable planifiable."""
    plannable = planned_columns(spec)
    if not plannable or not uses_known_future(model):
        return None
    other = ORACLE if sel_scenario == SANS_PLAN else SANS_PLAN
    p = backtest(model, panel, origins, horizon, t_end, spec, scenario=other)
    with_p, without_p = (p, sel) if other == ORACLE else (sel, p)
    out = {"variables": plannable, "with_plan": summarize(with_p), "without_plan": summarize(without_p),
           "scenarios": {"with_plan": SCENARIO_LABELS[ORACLE], "without_plan": SCENARIO_LABELS[SANS_PLAN],
                         "test_metrics": sel_scenario}}
    if "on_promo" in plannable and "on_promo" in sel:
        key = [spec.date_col, "series_key", "origin"]
        on = (sel["on_promo"].fillna(0) > 0).to_numpy()   # promotion réellement observée (colonne de résultat)
        if on.any():
            a = sel[on][key].merge(with_p, on=key, how="left")
            b = sel[on][key].merge(without_p, on=key, how="left")
            tot = float(sel["y_true"].sum())
            out["promo_days"] = {"share_rows": float(on.mean()),
                                 "share_volume": float(sel.loc[on, "y_true"].sum() / tot) if tot > 0 else None,
                                 "with_plan": summarize(a), "without_plan": summarize(b)}
    return out


def evaluate_test(cfg: Optional[Config] = None, run_id: Optional[str] = None,
                  progress: Optional[Callable[[str], None]] = None) -> Path:
    cfg = cfg or load_config()
    spec = FeatureSpec.from_config(cfg)
    run_dir = get_run(cfg, run_id)
    run = load_json(run_dir / "run.json")
    if run.get("test_evaluated"):
        logger.warning("Ce run a déjà été évalué sur le test (%s) : rapport régénéré à l'identique, "
                       "aucune décision ne doit en découler.", run.get("test_evaluated_at"))
    selected = run["selected"]
    if "dataset_version_id" in run:                    # M03-L06 : jamais de test sur une autre version
        from src.workspace.versions import require_run_version
        require_run_version(cfg.source_file, run)

    from src.evaluation.protocol import check_disjoint
    from src.forecasting.target import policy_of_run, policy_source, require_same_policy
    data = load_sales(cfg, policy=policy_of_run(run))      # M04-L02 : politique du run, jamais celle du jour
    for name, h in run["data_checksums"].items():
        if data.checksums.get(name) != h:
            raise RuntimeError(f"{name} a changé depuis l'entraînement du run {run_dir.name}.")
    require_same_policy(run, cfg)
    run["target_test_policy_source"] = policy_source(run)
    run["target_test"] = (data.target_report.get("by_split") or {}).get("test")   # M04-L01 : effectifs du test
    t_start, t_end = data.boundaries["test"]
    origins = rolling_origins(t_start, t_end, cfg.step_days)
    if run.get("protocol"):                 # M04-L02 : aucune origine de test dans les blocs de validation
        check_disjoint(run["protocol"], origins, cfg.horizon)
    scales = run["mase_scales"]

    preds, results, by_name = [], {}, {}
    for i, name in enumerate(run["candidates"], 1):
        if progress:
            progress(f"test {i}/{len(run['candidates'])} : {name}")
        model = load_model(run_dir / "candidates" / f"{name}.pkl")
        if isinstance(model, EnsembleForecaster) and all(m in by_name for m in model.member_names):
            p = combine([by_name[m] for m in model.member_names])   # mêmes lignes, rien n'est refait
        else:
            p = backtest(model, data.df, origins, cfg.horizon, t_end, spec, scenario=SANS_PLAN)
        p["model"] = name
        by_name[name] = p
        preds.append(p)
    # M04-L05 : même population pour tous les candidats (abstentions comptées, jamais retirées pour un seul)
    from src.models.train import _common_rows
    common = _common_rows(by_name)
    for name, p in by_name.items():
        results[name] = {"overall": summarize(p[common[name]], scales),
                         "abstentions": int((p["y_true"].notna() & p["y_pred"].isna()).sum())}
        logger.info("test %-15s WAPE=%s", name, results[name]["overall"]["WAPE"])
    pred = pd.concat(preds, ignore_index=True)
    pred["dayofweek"] = pred[spec.date_col].dt.dayofweek
    sel = pred[pred["model"] == selected]

    val = load_json(run_dir / "validation_metrics.json")
    analysis = extra_analysis(run_dir, sel, spec)
    analysis.update({
        "by_horizon": by_group(sel, ["h"]).to_dict("records"),
        "by_series": by_group(sel, ["series_key"]).sort_values("volume", ascending=False).to_dict("records"),
        "by_weekday": by_group(sel, ["dayofweek"]).to_dict("records"),
        "by_promo": by_group(sel, ["on_promo"]).to_dict("records") if "on_promo" in sel else [],
        "by_month": by_group(sel.assign(month=sel[spec.date_col].dt.to_period("M").astype(str)),
                             ["month"]).to_dict("records"),
    })
    weekly_by_series = _weekly_wape_by_series(sel)
    for r in analysis["by_series"]:
        r["weekly_WAPE"] = weekly_by_series.get(r["series_key"])
    if progress:
        progress("test : sans plan des promotions")
    wp = without_plan(load_model(run_dir / "candidates" / f"{selected}.pkl"), data.df, origins, t_end, spec,
                      sel.drop(columns=["model", "dayofweek"]), cfg.horizon)
    if wp:
        analysis["without_plan"] = wp
        logger.info("test %-15s WAPE=%.4f sans plan (avec : %.4f)", selected, wp["without_plan"]["WAPE"],
                    wp["with_plan"]["WAPE"])

    out_dir = cfg.reports_dir / run_dir.name
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _figures(pred, sel, val, results, selected, spec, fig_dir)
    pred.to_csv(out_dir / "test_predictions.csv", index=False)
    _save_metrics_json(out_dir / "metrics_test.json", {
        "selected": selected, "results": results, "analysis": analysis,
        "dataset_version_id": run.get("dataset_version_id"),
        "information_scenario": SANS_PLAN,       # M04-L02 : métriques du test = production sans plan
    })
    _write_markdown(out_dir / "evaluation.md", run, val, results, analysis, selected, data, cfg)

    run.update(test_evaluated=True, test_evaluated_at=datetime.datetime.now().isoformat(timespec="seconds"),
               test_origins=[str(o.date()) for o in origins], report_dir=str(out_dir))
    save_json(run_dir / "run.json", run)
    logger.info("rapport : %s", out_dir / "evaluation.md")
    return out_dir


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

MAX_SERIES_PANELS = 24


def _figures(pred, sel, val, results, selected, spec, fig_dir: Path) -> None:
    date = spec.date_col
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Total quotidien : réel vs modèle retenu vs naïf saisonnier
    fig, ax = plt.subplots(figsize=(11, 4))
    tot = pred.groupby(["model", date])[["y_true", "y_pred"]].sum().reset_index()
    real = tot[tot["model"] == selected]
    ax.plot(real[date], real["y_true"], color="black", lw=1.6, label="Réel")
    ax.plot(real[date], real["y_pred"], color="#1f77b4", lw=1.4, label=f"Prévision {selected}")
    if "seasonal_naive" in results and selected != "seasonal_naive":
        sn = tot[tot["model"] == "seasonal_naive"]
        ax.plot(sn[date], sn["y_pred"], color="#ff7f0e", lw=1, ls="--", label="Naïf saisonnier")
    ax.set_title("Test : ventes totales quotidiennes (toutes séries évaluées)")
    ax.set_ylabel("unités")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "test_total.png")
    plt.close(fig)

    # 2. WAPE validation vs test par modèle
    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = list(results)
    x = np.arange(len(names))
    def pct(m):            # métrique indisponible (null) : barre absente, jamais 0
        v = _metric_number(m["overall"].get("WAPE"))
        return np.nan if v is None else 100 * v
    ax.bar(x - 0.2, [pct(val[n]) for n in names], 0.4, label="Validation", color="#9ecae1")
    ax.bar(x + 0.2, [pct(results[n]) for n in names], 0.4, label="Test", color="#3182bd")
    ax.set_xticks(x, names, rotation=20)
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Comparaison des modèles (mêmes origines, mêmes données)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "wape_val_vs_test.png")
    plt.close(fig)

    # 3. WAPE par horizon (test)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name, g in pred.groupby("model"):
        bh = by_group(g, ["h"])
        ax.plot(bh["h"], bh["WAPE"] * 100, marker="o", lw=2.2 if name == selected else 1,
                label=name)
    ax.set_xlabel("horizon (jours après l'origine)")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Test : erreur selon l'horizon")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "wape_by_horizon.png")
    plt.close(fig)

    # 4. Séries : réel vs prévu (modèle retenu). Limité aux plus gros volumes : au-delà de
    # quelques dizaines de panneaux la figure devient illisible (et ingérable en mémoire).
    vol = sel.groupby("series_key")["y_true"].sum().sort_values(ascending=False)
    keys = sorted(vol.index[:MAX_SERIES_PANELS])
    ncol = 4
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.4 * nrow), sharex=True, squeeze=False)
    for ax, key in zip(axes.flat, keys):
        g = sel[sel["series_key"] == key]
        ax.plot(g[date], g["y_true"], color="black", lw=1)
        ax.plot(g[date], g["y_pred"], color="#1f77b4", lw=1)
        ax.set_title(key, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    more = f" — {len(keys)} plus gros volumes sur {len(vol)}" if len(vol) > len(keys) else ""
    fig.suptitle(f"Test : réel (noir) vs prévision {selected} (bleu) par série{more}")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig_dir / "test_by_series.png")
    plt.close(fig)

    # 5. Résidus
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    res = sel["y_pred"] - sel["y_true"]
    axes[0].hist(res, bins=50, color="#3182bd")
    axes[0].axvline(0, color="black", lw=1)
    axes[0].set_title("Distribution des erreurs (prévu - réel)")
    data = [res[sel["dayofweek"] == d] for d in range(7)]
    axes[1].boxplot(data, showfliers=False)
    axes[1].set_xticks(range(1, 8), WEEKDAYS)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_title("Erreur par jour de semaine")
    fig.tight_layout()
    fig.savefig(fig_dir / "residuals.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def _write_markdown(path: Path, run, val, results, analysis, selected, data, cfg) -> None:
    sel_val, sel_test = val[selected]["overall"], results[selected]["overall"]
    sn_test = results.get("seasonal_naive", {}).get("overall")
    L = [f"# Évaluation finale — run `{run['run_id']}`", ""]
    L += [f"- Modèle retenu (sur la validation, avant ce rapport) : **{selected}**",
          f"- Périodes : train {run['periods']['train'][0]} → {run['periods']['train'][1]}, "
          f"validation {run['periods']['validation'][0]} → {run['periods']['validation'][1]}, "
          f"test {data.boundaries['test'][0].date()} → {data.boundaries['test'][1].date()}",
          f"- Protocole : backtest à origine glissante, "
          f"{len(rolling_origins(*data.boundaries['test'], cfg.step_days))} "
          f"origines hebdomadaires, horizon {cfg.horizon} jours, cible `{cfg.data.target}` (unités)",
          f"- Séries exclues (quarantaine) : {', '.join(run['excluded_series']) or 'aucune'}",
          ""]
    L += ["## 1. Résultat principal", "",
          "| | WAPE | WAPE hebdo | MAE (unités) | RMSE | Biais | MASE |",
          "|---|---|---|---|---|---|---|"]
    for label, m in [("Validation", sel_val), ("**Test**", sel_test)]:
        L.append(f"| {label} | {_pct(m['WAPE'])} | {_pct(m['weekly_WAPE'])} | {_num(m['MAE'])} | {_num(m['RMSE'])} "
                 f"| {_pct(m['bias_pct'])} | {_num(m.get('MASE'), 3)} |")
    L.append("")
    if isinstance(sn_test, dict):
        reference_wape = sn_test.get("WAPE")
        model_wape = sel_test.get("WAPE")
        gain = relative_wape_gain(model_wape, reference_wape)
        if gain is not None:
            L.append(f"Gain relatif par rapport à la prévision naïve saisonnière "
                     f"(même jour la semaine précédente) : **{100 * gain:+.0f} %** "
                     f"(WAPE {_pct(reference_wape)} → {_pct(model_wape)}).")
        else:
            reference_value = _metric_number(reference_wape)
            actual_volume = _metric_number(sn_test.get("actual_volume"))
            if reference_value == 0 and actual_volume is not None and actual_volume > 0:
                explanation = ("La référence naïve saisonnière est parfaite (WAPE 0) ; le gain relatif "
                               "n'est pas défini car le dénominateur de la formule est nul.")
            elif reference_value is None and actual_volume == 0:
                explanation = ("La WAPE de la référence est indéfinie car la somme des ventes réelles du test "
                               "est nulle ; aucun gain relatif ne peut être calculé.")
            else:
                explanation = ("Le gain relatif est indisponible : une WAPE est absente, non finie ou invalide.")
            L.append(explanation)
        L.append("")
    L += ["## 2. Tous les candidats (même protocole)", "",
          "La sélection a été figée sur la validation ; les scores de test ci-dessous sont informatifs.", "",
          "| Modèle | WAPE validation | WAPE test | Écart | MAE test | Biais test | MASE test |",
          "|---|---|---|---|---|---|---|"]
    def order(kv):         # indisponible (null) en dernier
        v = _metric_number(val[kv[0]]["overall"].get("WAPE"))
        return (v is None, v or 0.0)
    for name, r in sorted(results.items(), key=order):
        v, t = val[name]["overall"], r["overall"]
        mark = " ✔" if name == selected else ""
        L.append(f"| {name}{mark} | {_pct(v['WAPE'])} | {_pct(t['WAPE'])} | "
                 f"{_percentage_point_delta(t.get('WAPE'), v.get('WAPE'))} "
                 f"| {_num(t['MAE'])} | {_pct(t['bias_pct'])} | {_num(t.get('MASE'), 3)} |")
    L += ["", "![](figures/wape_val_vs_test.png)", "", "![](figures/test_total.png)", ""]

    L += ["## 3. Analyse des erreurs du modèle retenu", "", "### Par horizon", "",
          "| h | WAPE | biais |", "|---|---|---|"]
    L += [f"| {int(r['h'])} | {_pct(r['WAPE'])} | {_pct(r['bias_pct'])} |" for r in analysis["by_horizon"]]
    L += ["", "![](figures/wape_by_horizon.png)", "", "### Par série (triées par volume)", "",
          "| Série | Volume test | WAPE | Biais |", "|---|---|---|---|"]
    L += [f"| {r['series_key']} | {_num(r['volume'], 0)} | {_pct(r['WAPE'])} | {_pct(r['bias_pct'])} |"
          for r in analysis["by_series"]]
    L += ["", "![](figures/test_by_series.png)", "", "### Par jour de semaine", "",
          "| Jour | WAPE | Biais |", "|---|---|---|"]
    L += [f"| {WEEKDAYS[int(r['dayofweek'])]} | {_pct(r['WAPE'])} | {_pct(r['bias_pct'])} |"
          for r in analysis["by_weekday"]]
    if analysis["by_promo"]:
        L += ["", "### Promotion", "", "| on_promo | jours×séries | WAPE | Biais |", "|---|---|---|---|"]
        L += [f"| {int(r['on_promo'])} | {r['n']} | {_pct(r['WAPE'])} | {_pct(r['bias_pct'])} |"
              for r in analysis["by_promo"]]
    L += ["", "### Par mois", "", "| Mois | WAPE | Biais |", "|---|---|---|"]
    L += [f"| {r['month']} | {_pct(r['WAPE'])} | {_pct(r['bias_pct'])} |" for r in analysis["by_month"]]
    L += ["", "![](figures/residuals.png)", ""]
    if analysis.get("by_profile"):
        L += ["### Par profil de demande (classé sur le train)", "",
              "| Profil | Séries | Volume test | WAPE jour | WAPE semaine | Biais |", "|---|---|---|---|---|---|"]
        L += [f"| {r['profile']} | {r['n_series']} | {_num(r['volume'], 0)} | {_pct(r['WAPE'])} "
              f"| {_pct(r['weekly_WAPE'])} | {_pct(r['bias_pct'])} |" for r in analysis["by_profile"]]
        L.append("")
    if analysis.get("store_total"):
        st = analysis["store_total"]
        L += [f"**Total magasin** (somme des produits) : WAPE jour {_pct(st['WAPE'])}, semaine "
              f"{_pct(st['weekly_WAPE'])}, biais {_pct(st['bias_pct'])}.", ""]
    if analysis.get("quantile_coverage"):
        L += ["### Quantiles (étalonnés sur la validation, vérifiés ici)", "",
              "Couverture unilatérale = part des cas où le réel est ≤ au quantile ; elle doit être proche du niveau. "
              "Couverture empirique, prévisions en abstention exclues et comptées (M04-L09).", "",
              "| Niveau | Couverture jour | Couverture semaine |", "|---|---|---|"]
        qc = analysis["quantile_coverage"]
        day, week = qc.get("day") or {}, qc.get("week") or {}

        def _cov(d, a):
            return _pct((d.get(a) or {}).get("coverage")) if isinstance(d.get(a), dict) or d.get(a) is None else "—"
        for a in [k for k in day if k.replace(".", "", 1).isdigit()]:
            L.append(f"| {float(a):.1%} | {_cov(day, a)} | {_cov(week, a)} |")
        iv = day.get("intervals") or {}
        if any(iv.get(k) for k in ("50", "80", "95")):
            L += ["", "| Intervalle central | Couverture jour | Largeur moyenne | Lignes |", "|---|---|---|---|"]
            for k in ("50", "80", "95"):
                r = iv.get(k)
                L.append(f"| {k} % | {_pct(r['coverage'])} | {_num(r['width'])} | {r['n']} |" if r
                         else f"| {k} % | non étalonné | — | — |")
            L.append(f"\nPrévisions en abstention (sans quantile) : {iv.get('abstentions', 0)}.")
        L.append("")
    L += ["## 4. Lecture", "",
          "- **WAPE** : part du volume vendu mal prévue (jour par jour). **WAPE hebdo** : même mesure sur le total "
          "de chaque semaine prévue, le niveau qui compte pour une commande hebdomadaire.",
          "- **Biais** positif = surestimation (risque de surstock / gaspillage), négatif = sous-estimation "
          "(risque de rupture).",
          "- **MASE** < 1 : meilleur que la prévision naïve saisonnière calculée sur l'entraînement.",
          "- Le R² et le MAPE ne sont pas utilisés pour décider (voir docs/methodology.md).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Évaluation finale sur le test + rapport.")
    p.add_argument("--run", help="Run ciblé (défaut : le plus récent)")
    args = p.parse_args(argv)
    cfg = load_config()
    from src.workspace.jobs import workspace_operation_lock
    with workspace_operation_lock(cfg.source_file, blocking=False):
        evaluate_test(cfg, args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
