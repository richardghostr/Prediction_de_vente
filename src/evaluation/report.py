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
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Config, load_config  # noqa: E402
from src.data.load import load_sales  # noqa: E402
from src.data.split import rolling_origins  # noqa: E402
from src.evaluation.backtest import backtest  # noqa: E402
from src.evaluation.metrics import by_group, summarize  # noqa: E402
from src.features.build import FeatureSpec  # noqa: E402
from src.models.ensemble import EnsembleForecaster, combine  # noqa: E402
from src.models.registry import get_run, load_json, load_model, save_json  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)
WEEKDAYS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f} %"


def _num(x, nd=2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{nd}f}".replace(",", " ")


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

    data = load_sales(cfg)
    for name, h in run["data_checksums"].items():
        if data.checksums.get(name) != h:
            raise RuntimeError(f"{name} a changé depuis l'entraînement du run {run_dir.name}.")
    t_start, t_end = data.boundaries["test"]
    origins = rolling_origins(t_start, t_end, cfg.step_days)
    scales = run["mase_scales"]

    preds, results, by_name = [], {}, {}
    for i, name in enumerate(run["candidates"], 1):
        if progress:
            progress(f"test {i}/{len(run['candidates'])} : {name}")
        model = load_model(run_dir / "candidates" / f"{name}.pkl")
        if isinstance(model, EnsembleForecaster) and all(m in by_name for m in model.member_names):
            p = combine([by_name[m] for m in model.member_names])   # mêmes lignes, rien n'est refait
        else:
            p = backtest(model, data.df, origins, cfg.horizon, t_end, spec)
        p["model"] = name
        by_name[name] = p
        preds.append(p)
        results[name] = {"overall": summarize(p, scales)}
        logger.info("test %-15s WAPE=%.4f", name, results[name]["overall"]["WAPE"])
    pred = pd.concat(preds, ignore_index=True)
    pred["dayofweek"] = pred[spec.date_col].dt.dayofweek
    sel = pred[pred["model"] == selected]

    val = load_json(run_dir / "validation_metrics.json")
    analysis = {
        "by_horizon": by_group(sel, ["h"]).to_dict("records"),
        "by_series": by_group(sel, ["series_key"]).sort_values("volume", ascending=False).to_dict("records"),
        "by_weekday": by_group(sel, ["dayofweek"]).to_dict("records"),
        "by_promo": by_group(sel, ["on_promo"]).to_dict("records") if "on_promo" in sel else [],
        "by_month": by_group(sel.assign(month=sel[spec.date_col].dt.to_period("M").astype(str)),
                             ["month"]).to_dict("records"),
    }

    out_dir = cfg.reports_dir / run_dir.name
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _figures(pred, sel, val, results, selected, spec, fig_dir)
    pred.to_csv(out_dir / "test_predictions.csv", index=False)
    save_json(out_dir / "metrics_test.json", {"selected": selected, "results": results, "analysis": analysis})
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
    ax.bar(x - 0.2, [val[n]["overall"]["WAPE"] * 100 for n in names], 0.4, label="Validation", color="#9ecae1")
    ax.bar(x + 0.2, [results[n]["overall"]["WAPE"] * 100 for n in names], 0.4, label="Test", color="#3182bd")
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
    if sn_test:
        gain = 1 - sel_test["WAPE"] / sn_test["WAPE"]
        L.append(f"Par rapport à la prévision naïve saisonnière (même jour la semaine précédente), "
                 f"l'erreur est réduite de **{100 * gain:.0f} %** sur le test "
                 f"(WAPE {_pct(sn_test['WAPE'])} → {_pct(sel_test['WAPE'])}).")
        L.append("")
    L += ["## 2. Tous les candidats (même protocole)", "",
          "La sélection a été figée sur la validation ; les scores de test ci-dessous sont informatifs.", "",
          "| Modèle | WAPE validation | WAPE test | Écart | MAE test | Biais test | MASE test |",
          "|---|---|---|---|---|---|---|"]
    for name, r in sorted(results.items(), key=lambda kv: val[kv[0]]["overall"]["WAPE"]):
        v, t = val[name]["overall"], r["overall"]
        mark = " ✔" if name == selected else ""
        L.append(f"| {name}{mark} | {_pct(v['WAPE'])} | {_pct(t['WAPE'])} | {100 * (t['WAPE'] - v['WAPE']):+.1f} pt "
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
    evaluate_test(load_config(), args.run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
