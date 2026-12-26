"""Sonde M04-L01 : conséquences de la politique de cible sur les baselines (données synthétiques).

Scénario : l'entreprise longue du banc L00 (graine de développement, une série par profil), exportée comme
un fichier qui n'écrit que certains jours ; à l'import, l'utilisateur a choisi « jour absent = zéro vente »
(statut `imputed`). Une part des jours absents avait en réalité des ventes (valeur cachée connue ici). Des
retours sont ajoutés sur une part des jours.

Comparaisons, toujours sur la MÊME population d'évaluation (jours admissibles dans toutes les politiques
comparées, donc jamais un zéro imputé) :

- `admit` (comportement L00 : zéro imputé appris ET évalué) ;
- `train_only` (défaut L01 : appris, jamais évalué) ;
- `exclude` (ni appris ni évalué).

La cible nette (`kind: net`) est une autre grandeur : elle est rapportée à part, jamais comparée à la brute.
Aucune amélioration n'est recherchée : la sonde mesure un effet, elle ne règle rien.

    python -X utf8 tests/performance/probe_m04_l01_target.py [--save f.json]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import m04_synth  # noqa: E402
from benchmark_m04_reference import spec_for  # noqa: E402
from src.data.split import rolling_origins  # noqa: E402
from src.evaluation.backtest import backtest  # noqa: E402
from src.evaluation.metrics import summarize  # noqa: E402
from src.forecasting.target import EVAL_TARGET, prepare  # noqa: E402
from src.models.baselines import NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster  # noqa: E402
from src.utils.jsonsafe import dumps_strict  # noqa: E402

ABSENT_SHARE, HIDDEN_SALES_SHARE, RETURN_SHARE = 0.08, 0.5, 0.05
MODELS = {"naive": NaiveForecaster, "seasonal_naive": SeasonalNaiveForecaster, "weekday_mean": WeekdayMeanForecaster}


def scenario(seed: int = m04_synth.DEV_SEED):
    raw, _ = m04_synth.company(seed, series_per_profile=1)
    rng = np.random.default_rng(seed + 1)
    df = raw.copy()
    status = np.where(df["stock"] <= 0, "stockout", np.where(df["quantity"] > 0, "observed", "explicit_zero"))
    # jours absents de l'export : sans vente (vrai zéro non écrit) ou avec ventes perdues (valeur cachée)
    absent = (rng.random(len(df)) < ABSENT_SHARE) & (status != "stockout")
    hidden = absent & (df["quantity"] > 0) & (rng.random(len(df)) < HIDDEN_SALES_SHARE)
    absent &= (df["quantity"] == 0) | hidden
    df["hidden_quantity"] = np.where(absent, df["quantity"], np.nan)
    df.loc[absent, "quantity"] = 0.0
    status = np.where(absent, "imputed", status)
    ret = (rng.random(len(df)) < RETURN_SHARE) & ~absent
    df["quantity_returned"] = np.where(ret, rng.integers(1, 3, len(df)), 0).astype(float)
    df["day_status"] = status
    return df, int(absent.sum()), int(hidden.sum())


def cfg_for(policy):
    data = SimpleNamespace(target="quantity", stock_col="stock", unreliable_periods=[], date_col="date",
                           series_cols=["store_id", "product_id"])
    return SimpleNamespace(data=data, raw={"target": policy})


def run(save=None):
    df, n_absent, n_hidden = scenario()
    sp = m04_synth.splits(df)
    spec = spec_for(sp)
    v0, v1 = sp["validation"]
    t0, t1 = sp["test"]
    policies = {"admit": {"imputed": "admit"}, "train_only": {"imputed": "train_only"},
                "exclude": {"imputed": "exclude"}}
    prepared = {k: prepare(df, cfg_for(p), split_col=None) for k, p in policies.items()}
    common = np.logical_and.reduce([pdf[EVAL_TARGET].notna().to_numpy() for pdf, _ in prepared.values()])
    keys = df.loc[common, ["date", "store_id", "product_id"]].assign(_common=True)
    out = {"scenario": {"seed": m04_synth.DEV_SEED, "rows": int(len(df)), "imputed_days": n_absent,
                        "imputed_days_with_hidden_sales": n_hidden, "common_eval_rows": int(common.sum())},
           "counts": {k: {"train": r["train"], "eval": r["eval"]} for k, (_, r) in prepared.items()},
           "results": {}}
    for name, cls in MODELS.items():
        res = {}
        for pol, (pdf, _) in prepared.items():
            panel = pdf.drop(columns=["stock", "hidden_quantity", "quantity_returned", "day_status"])
            row = {}
            for block, (a, b), fit_end in (("validation", (v0, v1), sp["train"][1]), ("test_dev", (t0, t1), v1)):
                model = cls(spec).fit(panel[panel["date"] <= fit_end])
                p = backtest(model, panel, rolling_origins(a, b, 7), 7, b, spec)
                own = summarize(p)                        # population propre à la politique (effectif publié)
                p = p.merge(keys, on=["date", "store_id", "product_id"], how="left")
                p = p[p["_common"].eq(True)].drop(columns="_common")
                s = summarize(p)
                row[block] = {"common": {k: s[k] for k in ("n", "WAPE", "weekly_WAPE", "bias_pct")},
                              "own_population": {k: own[k] for k in ("n", "WAPE", "weekly_WAPE", "bias_pct")}}
            res[pol] = row
        out["results"][name] = res
    # cible nette : autre grandeur, rapportée seule
    pdf, rep = prepare(df, cfg_for({"kind": "net"}), split_col=None)
    out["net"] = {"train": rep["train"], "returns": rep["returns"]}
    text = dumps_strict(out, indent=2)
    if save:
        Path(save).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    a = ap.parse_args()
    run(a.save)
