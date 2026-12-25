"""Expériences M04-L07 : sélection adaptative évaluée par simulation imbriquée sur la validation de DÉVELOPPEMENT.

Protocole et règles de décision fixés avant exécution : `docs/module_04/PROTOCOLE_L07.md`.

Deux phases, l'une après l'autre (un seul traitement lourd à la fois) :

1. `produce` : pour chaque entreprise de développement (« long », « court », « large »), un sous-processus
   entraîne chaque candidat sur le train, produit les prévisions du bloc de SÉLECTION de la validation (h = 7,
   `sans_plan`) et les profils L03 de chaque série à chaque origine ; résultat dans un fichier temporaire QA.
   Ni le bloc d'étalonnage, ni test-dev, ni le jeu final ne sont lus.
2. `simulate` (sans entraînement) : stratégies de sélection simulées par `selection.nested` (routage appris
   sur les origines closes avant chaque origine évaluée), métriques sur les lignes évaluées, par profil, avec
   couverture et regret de diagnostic.

    python -X utf8 tests/performance/experiment_m04_l07.py produce --work DIR
    python -X utf8 tests/performance/experiment_m04_l07.py simulate --work DIR --save f.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import m04_synth  # noqa: E402
from benchmark_m04_reference import (COMPANIES, MIN_FREE_GIB, free_gib, make, model_params,  # noqa: E402
                                     peak_rss_mib, spec_for)

OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}
THREADS = 4
CANDIDATES = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm")
ENSEMBLE_MEMBERS = ("weekday_mean", "ets", "lightgbm")
LGB_SEEDS = (42, 7)
# « large » : 3e entreprise de développement, plus de séries par profil (routage par profil mieux alimenté).
COMPANY_DEF = {**COMPANIES, "large": dict(days=730, series_per_profile=8)}
COMPANY_SEED = {"long": 0, "court": 1, "large": 2}
HORIZON = 7


def load(company: str):
    raw, truth = m04_synth.company(m04_synth.DEV_SEED + COMPANY_SEED[company], **COMPANY_DEF[company])
    sp = m04_synth.splits(raw)
    return m04_synth.engine_view(raw), truth, sp


def selection_origins(sp):
    from src.data.split import rolling_origins
    from src.evaluation.protocol import split_origins
    v0, v1 = sp["validation"]
    return split_origins(rolling_origins(v0, v1, 7), HORIZON)["selection"]


# --------------------------------------------------------------------------- phase 1 : prévisions
def produce_child(company: str, out: str) -> int:
    from src.evaluation.backtest import backtest
    from src.forecasting.profile import profile_panel
    from src.models.ensemble import combine
    from src.models.global_gbm import GlobalGBMForecaster
    df, truth, sp = load(company)
    spec = spec_for(sp)
    tr1, v1 = sp["train"][1], sp["validation"][1]
    train = df[df["date"] <= tr1]
    origins = selection_origins(sp)
    keep = ["series_key", "origin", "date", "h", "y_true", "y_pred",
            "fallback_method", "fallback_source", "fallback_motif"]
    preds, cost = {}, {}
    for name in CANDIDATES:
        seeds = LGB_SEEDS if name == "lightgbm" else (42,)
        for seed in seeds:
            if name == "lightgbm":
                params, hold = model_params("lightgbm", sp)
                params = {**params, "n_jobs": THREADS}
                model = GlobalGBMForecaster(spec, params, seed=seed, inner_holdout_days=hold)
            else:
                model = make(name, spec, sp, seed)
            t = time.perf_counter()
            model.fit(train)
            fit_s = time.perf_counter() - t
            t = time.perf_counter()
            p = backtest(model, df, origins, HORIZON, v1, spec)
            key = name if seed == 42 else f"{name}_seed{seed}"
            p["model"] = key
            preds[key] = p[keep + ["model"]].reset_index(drop=True)
            cost[key] = {"fit_s": round(fit_s, 2), "backtest_s": round(time.perf_counter() - t, 2)}
    t = time.perf_counter()
    preds["ensemble"] = combine([preds[m] for m in ENSEMBLE_MEMBERS])[keep].assign(model="ensemble")
    cost["ensemble"] = {"fit_s": 0.0, "backtest_s": round(time.perf_counter() - t, 2)}
    t = time.perf_counter()
    classes = []
    for o in origins:
        pr = profile_panel(df, "date", ["store_id", "product_id"], "quantity", o)
        for k, s in pr["series"].items():
            c = s["classes"]
            classes.append((pd.Timestamp(o), k, c["demande"], c["historique"]))
    prof_s = round(time.perf_counter() - t, 2)
    res = {"company": company, "preds": preds, "cost": cost, "truth": truth, "profile_s": prof_s,
           "classes": pd.DataFrame(classes, columns=["origin", "series_key", "classe", "historique"]),
           "origins": [str(pd.Timestamp(o).date()) for o in origins], "peak_rss_mib": peak_rss_mib(),
           "splits": {k: [str(v[0].date()), str(v[1].date())] for k, v in sp.items()
                      if k in ("train", "validation", "test")}}
    with open(out, "wb") as fh:
        pickle.dump(res, fh)
    return 0


def produce(work: Path, companies) -> None:
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "PYTHONDONTWRITEBYTECODE": "1"}
    for c in companies:
        if free_gib() < MIN_FREE_GIB:
            raise SystemExit(f"moins de {MIN_FREE_GIB} Gio libres : arrêt")
        t = time.perf_counter()
        r = subprocess.run([sys.executable, "-X", "utf8", __file__, "_child", c, str(work / f"{c}.pkl")], env=env)
        if r.returncode:
            raise SystemExit(f"échec du sous-processus {c}")
        print(f"{c} : {time.perf_counter() - t:.1f} s", flush=True)


# --------------------------------------------------------------------------- phase 2 : simulation
def _wape(y, f):
    d = float(np.abs(y).sum())
    return round(float(np.abs(f - y).sum()) / d, 4) if d > 0 else None


def metrics(p: pd.DataFrame) -> dict:
    if p.empty:
        return {"n": 0}
    y, f = p["y_true"].to_numpy(float), p["y_pred"].to_numpy(float)
    w = p.groupby(["series_key", "origin"])[["y_true", "y_pred"]].sum()
    return {"n": int(len(p)), "weekly_WAPE": _wape(w["y_true"].to_numpy(), w["y_pred"].to_numpy()),
            "WAPE": _wape(y, f), "MAE": round(float(np.mean(np.abs(f - y))), 4),
            "bias_pct": round(float((f - y).sum() / y.sum()), 4) if y.sum() > 0 else None}


STRATEGIES = {
    # (niveau, politique) — PROTOCOLE_L07 §4
    "G_ref25": ("global", dict(reference="lightgbm", reference_margin=0.25)),
    "G_ref10": ("global", dict(reference="lightgbm", reference_margin=0.10)),
    "G_ref05": ("global", dict(reference="lightgbm", reference_margin=0.05)),
    "G_m0": ("global", {}),
    "G_tol0": ("global", dict(tolerance=0.0)),
    "G_tol3": ("global", dict(tolerance=0.03)),
    "P_demande": ("profil", {}),
    "S_serie": ("serie", {}),
}


def simulate(work: Path, companies, min_learning: int) -> dict:
    from src.forecasting import selection as sel
    out = {"lot": "M04-L07", "horizon": HORIZON, "min_learning_origins": min_learning, "companies": {}}
    for c in companies:
        with open(work / f"{c}.pkl", "rb") as fh:
            r = pickle.load(fh)
        cand = {k: v for k, v in r["preds"].items() if not k.endswith("_seed7")}
        truth, classes = r["truth"], r["classes"]
        t0 = time.perf_counter()
        strat, decisions, timing = {}, {}, {}
        for name, (level, kw) in STRATEGIES.items():
            t = time.perf_counter()
            sim = sel.nested(cand, classes, sel.Policy(**kw), level, HORIZON, min_learning)
            timing[name] = round(time.perf_counter() - t, 2)
            strat[name] = sim.predictions
            decisions[name] = sim.decisions
        eval_origins = sorted(strat["G_m0"]["origin"].unique())
        fixed = {f"toujours_{m}": p[p["origin"].isin(eval_origins)] for m, p in cand.items()}
        allp = {**strat, **fixed}
        # lignes évaluées : vérité connue, prévues par TOUTES les stratégies (couverture publiée à part)
        common = sel.common_population(allp)
        res = {}
        for n, p in allp.items():
            t = p[p["y_true"].notna()]
            sub = p[pd.MultiIndex.from_frame(p[list(sel.KEYS)]).isin(common)]
            prof = sub.assign(profil=sub["series_key"].map(truth))
            res[n] = {"overall": metrics(sub), "coverage": sel.coverage(p),
                      "rows_with_truth": int(len(t)),
                      "by_profile": {k: metrics(g) for k, g in prof.groupby("profil")},
                      "routes": ({str(k): int(v) for k, v in p["route_model"].value_counts().items()}
                                 if "route_model" in p.columns else None),
                      "levels": ({str(k): int(v) for k, v in p["route_level"].value_counts().items()}
                                 if "route_level" in p.columns else None)}
        # regret de DIAGNOSTIC : meilleur candidat rétrospectif par (série, origine) et par série — jamais réalisable
        base = {m: p[pd.MultiIndex.from_frame(p[list(sel.KEYS)]).isin(common)] for m, p in fixed.items()}
        err = pd.concat([b.assign(err=(b["y_pred"] - b["y_true"]))[["series_key", "origin", "h", "y_true", "y_pred"]]
                         .assign(m=m) for m, b in base.items()])
        wk = err.groupby(["m", "series_key", "origin"])[["y_true", "y_pred"]].sum()
        wk["ae"] = (wk["y_pred"] - wk["y_true"]).abs()
        denom = float(wk.xs(next(iter(base)), level="m")["y_true"].abs().sum())
        oracle_so = wk.groupby(["series_key", "origin"])["ae"].min().sum() / denom if denom else None
        per_series = (wk.groupby(["m", "series_key"])["ae"].sum().groupby("series_key").min().sum() / denom
                      if denom else None)
        diag = {"oracle_serie_origine_weekly_WAPE": round(oracle_so, 4) if oracle_so is not None else None,
                "oracle_serie_weekly_WAPE": round(per_series, 4) if per_series is not None else None,
                "note": "meilleur candidat choisi APRÈS coup : diagnostic de regret, jamais une performance réalisable"}
        for n in res:
            w = res[n]["overall"].get("weekly_WAPE")
            o = diag["oracle_serie_weekly_WAPE"]
            res[n]["regret_vs_oracle_serie"] = round(w - o, 4) if w is not None and o is not None else None
        # stabilité du routage selon la graine de LightGBM (même politique, lightgbm graine 7)
        alt = {**cand, "lightgbm": r["preds"]["lightgbm_seed7"]}
        alt["ensemble"] = cand["ensemble"]          # ensemble non recalculé (membre graine 42) : routage seul
        stab = {}
        for name in ("G_m0", "P_demande", "S_serie"):
            level, kw = STRATEGIES[name]
            s7 = sel.nested(alt, classes, sel.Policy(**kw), level, HORIZON, min_learning)
            a = strat[name].set_index(list(sel.KEYS))["route_model"]
            b = s7.predictions.set_index(list(sel.KEYS))["route_model"]
            j = a.index.intersection(b.index)
            stab[name] = {"same_route_share": round(float((a.loc[j] == b.loc[j]).mean()), 4) if len(j) else None,
                          "weekly_WAPE_seed7": metrics(s7.predictions[pd.MultiIndex.from_frame(
                              s7.predictions[list(sel.KEYS)]).isin(common)])["weekly_WAPE"]}
        out["companies"][c] = {
            "series": int(len(truth)), "selection_origins": r["origins"], "evaluated_origins":
            [str(pd.Timestamp(o).date()) for o in eval_origins], "common_rows": int(len(common)),
            "results": res, "diagnostic": diag, "seed_stability": stab, "decisions": decisions,
            "classes_count": {str(k): int(v) for k, v in classes["classe"].value_counts().items()},
            "historique_count": {str(k): int(v) for k, v in classes["historique"].value_counts().items()},
            "cost": r["cost"], "profile_s": r["profile_s"], "produce_peak_rss_mib": r["peak_rss_mib"],
            "simulation_s": timing, "simulate_total_s": round(time.perf_counter() - t0, 2), "splits": r["splits"]}
    out["simulate_peak_rss_mib"] = peak_rss_mib()
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_child":
        return produce_child(argv[1], argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "simulate"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--companies", default="long,large,court")
    ap.add_argument("--min-learning", type=int, default=2)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    work = Path(a.work)
    comps = a.companies.split(",")
    if a.phase == "produce":
        produce(work, comps)
        return 0
    doc = simulate(work, comps, a.min_learning)
    doc["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                   text=True).stdout.strip()
    doc["src_modified"] = subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True,
                                         text=True).stdout.strip().splitlines()
    text = json.dumps(doc, ensure_ascii=False, indent=1, default=str, allow_nan=False)
    if a.save:
        Path(a.save).write_text(text, encoding="utf-8")
    for c, d in doc["companies"].items():
        print(f"== {c} : {d['series']} séries, origines évaluées {len(d['evaluated_origins'])}, "
              f"lignes communes {d['common_rows']}")
        for n, r in d["results"].items():
            o = r["overall"]
            print(f"  {n:24s} wWAPE={o.get('weekly_WAPE')} biais={o.get('bias_pct')} "
                  f"abst={r['coverage']['abstentions']} routes={r['routes']}")
        print("  diagnostic", d["diagnostic"])
        print("  stabilité", d["seed_stability"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
