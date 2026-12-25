"""Expériences M04-L06 : requalification des réglages hérités de LightGBM sur la validation de DÉVELOPPEMENT.

Protocole et règles de décision fixés avant exécution : `docs/module_04/PROTOCOLE_L06.md`. Entreprises DEV
« long » et « court » (graines de développement ; jamais les graines finales ; le test-dev n'est pas lu), bloc
de SÉLECTION de la validation, horizon 7, scénario « sans_plan », graines d'apprentissage 42 et 7, 4 threads.

Une configuration par sous-processus (pic RSS propre), l'une après l'autre ; refus de démarrer sous 1 Gio libre.

    python -X utf8 tests/performance/experiment_m04_l06.py --configs REF,A_abs,... [--baselines] [--oracle]
           [--ref-long 0.1035] [--save f.json]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_m04_reference import MIN_FREE_GIB, free_gib, load, model_params, peak_rss_mib, spec_for  # noqa: E402

SEEDS = (42, 7)
THREADS = 4
OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}
BASELINES = ("naive", "seasonal_naive", "weekday_mean", "ets")

# Configurations pré-enregistrées (PROTOCOLE_L06 §4) : écarts à REF (réglage hérité de L05).
CONFIGS = {
    "REF": {},
    "A_abs": {"scaling": False},
    "A_auto": {"scaling": "auto"},
    "B_nocal": {"calendar_events": False},
    "B_cal_us": {"holiday_country": "US"},
    "C_sansplan": {"promo_training": "sans_plan"},
    "C_mixte": {"promo_training": "mixte"},
    "H_leaves31": {"params": {"num_leaves": 31}},
    "H_leaves15": {"params": {"num_leaves": 15}},
    "H_depth6": {"params": {"max_depth": 6}},
    "H_mcs20": {"params": {"min_child_samples": 20}},
    "H_mcs300": {"params": {"min_child_samples": 300}},
    "H_lambda10": {"params": {"reg_lambda": 10.0}},
    "H_lr10": {"params": {"learning_rate": 0.1}},
    "H_es50": {"early_stopping_rounds": 50},
    "H_nobag": {"params": {"subsample": 1.0, "subsample_freq": 0, "colsample_bytree": 1.0}},
}


def parse_config(name: str) -> dict:
    """Nom pré-enregistré, ou combinaison « A+B » de configurations pré-enregistrées (étape 2)."""
    out: dict = {}
    for part in name.split("+"):
        c = CONFIGS[part]
        for k, v in c.items():
            if k == "params":
                out.setdefault("params", {}).update(v)
            else:
                out[k] = v
    return out


def _make(name: str, sp, seed: int):
    from src.models.global_gbm import GlobalGBMForecaster
    cfg = parse_config(name)
    spec = spec_for(sp)
    spec = dataclasses.replace(spec, **{k: cfg[k] for k in ("calendar_events", "holiday_country") if k in cfg})
    params, hold = model_params("lightgbm", sp)
    params = {**params, "params": {**params.get("params", {}), **cfg.get("params", {})}, "n_jobs": THREADS}
    for k in ("scaling", "promo_training", "early_stopping_rounds"):
        if k in cfg:
            params[k] = cfg[k]
    return GlobalGBMForecaster(spec, params, seed=seed, inner_holdout_days=hold), spec


def _origins(sp, horizon=7):
    from src.data.split import rolling_origins
    from src.evaluation.protocol import split_origins
    v0, v1 = sp["validation"]
    return split_origins(rolling_origins(v0, v1, 7), horizon)["selection"]


def _keep(p):
    cols = ["series_key", "origin", "date", "h", "y_true", "y_pred"]
    return p[cols + [c for c in ("fallback_method",) if c in p.columns]].reset_index(drop=True)


def child(kind: str, name: str, companies: list, seeds: list, oracle: bool, ref_long, out_path: str) -> int:
    import joblib
    from src.evaluation.backtest import backtest
    from src.forecasting.availability import ORACLE
    res = {"runs": {}, "truth": {}}
    for company in companies:
        df, truth, sp = load(company, False)
        res["truth"][company] = truth
        tr1, v1 = sp["train"][1], sp["validation"][1]
        train = df[df["date"] <= tr1]
        origins = _origins(sp)
        for seed in seeds:
            if kind == "baseline":
                from benchmark_m04_reference import make
                spec = spec_for(sp)
                model = make(name, spec, sp, seed)
            else:
                model, spec = _make(name, sp, seed)
            t = time.perf_counter()
            model.fit(train)
            fit_s = time.perf_counter() - t
            t = time.perf_counter()
            p = backtest(model, df, origins, 7, v1, spec)
            bt_s = time.perf_counter() - t
            run = {"pred": _keep(p), "fit_s": round(fit_s, 2), "backtest_s": round(bt_s, 2), "origins": len(origins)}
            if kind != "baseline":
                with tempfile.TemporaryDirectory() as d:
                    f = Path(d) / "m.pkl"
                    joblib.dump(model, f)
                    run["artifact_kib"] = round(f.stat().st_size / 1024, 1)
                run.update(best_iteration=model.best_iteration, scaled=bool(getattr(model, "scaled", False)),
                           rows=model.info.get("rows"), features=len(model.columns),
                           holdout_weekly_WAPE=model.info.get("holdout_weekly_WAPE"),
                           training=model.describe().get("training"))
                if oracle:
                    run["pred_oracle"] = _keep(backtest(model, df, origins, 7, v1, spec, scenario=ORACLE))
            res["runs"][f"{company}|{seed}"] = run
            if kind != "baseline" and ref_long is not None and company == "long" and seed == seeds[0]:
                from src.evaluation.metrics import summarize
                w = summarize(p)["weekly_WAPE"]
                if w > 1.10 * ref_long:            # PROTOCOLE §4 : non compétitive, graine 7 non lancée
                    res["stopped"] = f"long graine {seed} : weekly_WAPE {w:.4f} > 1,10 × REF {ref_long:.4f}"
                    seeds = seeds[:1]
            if kind == "baseline":
                break                              # baselines : indépendantes de la graine
    res["peak_rss_mib"] = peak_rss_mib()
    with open(out_path, "wb") as fh:
        pickle.dump(res, fh)
    return 0


# --------------------------------------------------------------------------- agrégation (parent)
def _wape(y, f):
    d = float(np.abs(y).sum())
    return round(float(np.abs(f - y).sum()) / d, 4) if d > 0 else None


def metrics(p: pd.DataFrame, scales: dict) -> dict:
    if p.empty:
        return {"n": 0}
    y, f = p["y_true"].to_numpy(float), p["y_pred"].to_numpy(float)
    w = p.groupby(["series_key", "origin"])[["y_true", "y_pred"]].sum()
    ratios = [float(np.mean(np.abs(g["y_pred"] - g["y_true"]))) / scales[k] for k, g in p.groupby("series_key")
              if scales.get(k) is not None and np.isfinite(scales[k]) and scales[k] > 0]
    return {"n": int(len(p)), "weekly_WAPE": _wape(w["y_true"].to_numpy(), w["y_pred"].to_numpy()),
            "WAPE": _wape(y, f), "MAE": round(float(np.mean(np.abs(f - y))), 4),
            "MASE": round(float(np.mean(ratios)), 4) if ratios else None,
            "bias_pct": round(float((f - y).sum() / y.sum()), 4) if y.sum() > 0 else None}


def _scales(company):
    from src.evaluation.metrics import mase_scales
    df, _, sp = load(company, False)
    spec = spec_for(sp)
    return mase_scales(df[df["date"] <= sp["train"][1]], spec.series_cols, spec.date_col, spec.target)


def run_all(names, baselines: bool, oracle: bool, ref_long, companies, tmp: Path) -> dict:
    raw, notes = {}, {}
    jobs = [("baseline", b) for b in (BASELINES if baselines else ())] + [("gbm", n) for n in names]
    for kind, name in jobs:
        if free_gib() < MIN_FREE_GIB:
            notes[name] = "non mesuré : mémoire libre insuffisante"
            continue
        out = tmp / f"{name.replace('+', '_')}.pkl"
        t = time.perf_counter()
        r = subprocess.run([sys.executable, "-X", "utf8", __file__, "--child", kind, name, ",".join(companies),
                            ",".join(map(str, SEEDS)), "1" if oracle else "0", str(ref_long or ""), str(out)],
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            notes[name] = "échec : " + (r.stderr.strip().splitlines() or ["?"])[-1][:300]
            continue
        with open(out, "rb") as fh:
            raw[name] = pickle.load(fh)
        raw[name]["wall_s"] = round(time.perf_counter() - t, 1)
        print(f"[{time.strftime('%H:%M:%S')}] {name} : {raw[name]['wall_s']} s", file=sys.stderr, flush=True)
    doc = {"notes": notes, "companies": {}}
    keys = ["series_key", "origin", "date"]
    for company in companies:
        scales = _scales(company)
        base = None
        for name, r in raw.items():
            for rk, run in r["runs"].items():
                if rk.startswith(company + "|"):
                    p = run["pred"]
                    ok = p.loc[p["y_true"].notna() & p["y_pred"].notna(), keys]
                    base = ok if base is None else base.merge(ok, on=keys)
        if base is None:
            continue
        cdoc = {"common_rows": int(len(base)), "configs": {}}
        for name, r in raw.items():
            truth = r["truth"][company]
            entry = {"seeds": {}, "stopped": r.get("stopped"), "peak_rss_mib": r["peak_rss_mib"],
                     "wall_s": r["wall_s"]}
            for rk, run in r["runs"].items():
                if not rk.startswith(company + "|"):
                    continue
                seed = rk.split("|")[1]
                p = run["pred"]
                cp = p.merge(base, on=keys)
                cp["profil"] = cp["series_key"].map(truth)
                tr = p[p["y_true"].notna()]
                e = {"overall": metrics(cp, scales),
                     "by_profile": {k: metrics(g, scales) for k, g in cp.groupby("profil")},
                     "abstentions": int(tr["y_pred"].isna().sum()),
                     "methods": tr["fallback_method"].value_counts().to_dict() if "fallback_method" in tr else None,
                     **{k: v for k, v in run.items() if k not in ("pred", "pred_oracle")}}
                if "pred_oracle" in run:
                    po = run["pred_oracle"].merge(base, on=keys)
                    po["profil"] = po["series_key"].map(truth)
                    e["oracle"] = {"overall": metrics(po, scales),
                                   "promotions": metrics(po[po["profil"] == "promotions"], scales)}
                entry["seeds"][seed] = e
            ws = [s["overall"]["weekly_WAPE"] for s in entry["seeds"].values() if s["overall"].get("weekly_WAPE")]
            if len(ws) == 2:
                entry["mean_weekly_WAPE"] = round(float(np.mean(ws)), 4)
                entry["seed_gap"] = round(abs(ws[0] - ws[1]) / min(ws), 4)
            elif len(ws) == 1:
                entry["mean_weekly_WAPE"] = ws[0]
            cdoc["configs"][name] = entry
        doc["companies"][company] = cdoc
    return doc


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--child":
        _, kind, name, comps, seeds, oracle, ref, out = argv
        return child(kind, name, comps.split(","), [int(s) for s in seeds.split(",")], oracle == "1",
                     float(ref) if ref else None, out)
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--ref-long", type=float)
    ap.add_argument("--companies", default="long,court")
    ap.add_argument("--label", default="")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    names = [n for n in a.configs.split(",") if n]
    for n in names:
        parse_config(n)                              # configuration inconnue : erreur avant tout calcul
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip())
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Horizon-QA"
    base.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="horizon-qa-l06-", dir=base) as d:
        tmp = Path(d)
        (tmp / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
        doc = run_all(names, a.baselines, a.oracle, a.ref_long, a.companies.split(","), tmp)
    doc = {"lot": "M04-L06", "label": a.label, "commit": sha, "src_modified": dirty, "seeds": list(SEEDS),
           "threads": THREADS, "split": "validation, bloc de sélection (développement)", "scenario": "sans_plan",
           "horizon": 7, "configs_definition": {n: parse_config(n) for n in names},
           "total_wall_s": round(time.perf_counter() - t0, 1), **doc}
    from src.utils.jsonsafe import dumps_strict
    text = dumps_strict(doc, indent=1)
    if a.save:
        Path(a.save).write_text(text + "\n", encoding="utf-8")
    print(text[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
