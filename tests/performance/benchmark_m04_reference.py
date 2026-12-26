"""Benchmark de référence du moteur de prévision ACTUEL (M04-L00), avant toute refonte.

Reproduit les étapes 2 et 3 du pipeline (`src.models.train.run_training`, `src.evaluation.report.evaluate_test`)
avec les composants de production, sur les entreprises synthétiques de `m04_synth` (jeu DEV uniquement) :

- chaque candidat est appris sur le train, évalué par backtest à origine glissante sur la validation,
  ré-appris sur train + validation (mêmes hyperparamètres), puis évalué sur le test de DÉVELOPPEMENT ;
- la règle de sélection de la configuration est appliquée aux métriques de validation (`select_model`) ;
- l'ensemble est la moyenne des membres (`combine`), comme en production ;
- horizons 14, 28 et 90 : prévision RÉCURSIVE par blocs de 7 jours, comme `src.inference.predict.forecast`
  (seul chemin existant au-delà de 7 jours) ;
- promotions : LightGBM évalué aussi « sans plan » (`ProductionDefaults`), ce que la production fait sans
  plan de l'entreprise ;
- stabilité : LightGBM réappris avec une autre graine.

M04-L02 : le backtest du moteur est désormais « sans plan » par défaut (ML-02). Pour que ce banc reproduise la
référence L00 publiée, ses backtests demandent explicitement le scénario `oracle` (promotions réelles des
jours prévus, comportement L00) ; la mesure « sans plan » reste `ProductionDefaults`. Ce banc décrit L00 ; il
ne sert ni à sélectionner ni aux critères (`PLAN_VALIDATION.md` §4.2).

Un modèle par sous-processus, l'un après l'autre (pic de mémoire propre à chaque modèle) ; refus de démarrer
un modèle si moins de 1 Gio de RAM est libre (« non mesuré »).

    python -X utf8 tests/performance/benchmark_m04_reference.py [--quick] [--save docs/module_04/benchmark/reference_l00.json]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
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

import m04_synth  # noqa: E402

MODELS = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm")
COMPANIES = {"long": dict(days=730, series_per_profile=4),
             "court": dict(days=160, series_per_profile=4, profiles=m04_synth.SHORT_PROFILES)}
MIN_FREE_GIB = 1.0            # > 3 fois le pic mesuré le plus haut (LightGBM, 317 Mio, banc complet L00)
RECURSIVE_HORIZONS = (14, 28, 90)
L00_SCENARIO = "oracle"       # comportement du backtest L00 (voir l'en-tête)


# --------------------------------------------------------------------------- mémoire
def _pmc():
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    get(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc


def peak_rss_mib():
    """Pic du working set (RSS) du processus ; enfants du pool ETS non comptés (signalé dans le rapport)."""
    try:
        return round(_pmc().PeakWorkingSetSize / 2 ** 20, 1)
    except (AttributeError, OSError):
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def free_gib():
    try:
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    except AttributeError:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


# --------------------------------------------------------------------------- données et spec
def load(company: str, quick: bool):
    kw = dict(COMPANIES[company])
    if quick:
        kw["series_per_profile"] = 1
    raw, truth = m04_synth.company(m04_synth.DEV_SEED + (0 if company == "long" else 1), **kw)
    sp = m04_synth.splits(raw)
    return m04_synth.engine_view(raw), truth, sp


def spec_for(sp):
    from src.features.build import FeatureSpec
    feats = {"lags": [7, 14, 21, 28], "windows": [7, 28]}
    feats.update((sp["overrides"] or {}).get("features", {}))
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], 7,
                       list(feats["lags"]), list(feats["windows"]), True, "FR", ["price"])


def model_params(name: str, sp, seed: int = 42):
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    params = dict(cfg["models"].get(name) or {})
    if name == "lightgbm":
        hold = (sp["overrides"] or {}).get("validation", {}).get("inner_holdout_days",
                                                                 cfg["validation"]["inner_holdout_days"])
        return params, hold
    return params, None


def make(name: str, spec, sp, seed: int = 42):
    from src.models.registry import MODEL_CLASSES
    params, hold = model_params(name, sp)
    cls = MODEL_CLASSES[name]
    if name == "lightgbm":
        return cls(spec, params, seed=seed, inner_holdout_days=hold)
    return cls(spec, params, seed=seed)


def recursive(model, panel, origin, horizon, spec):
    """Prévision au-delà de H par blocs de H jours réinjectés (comme `src.inference.predict.forecast`).
    Variables connues : dernier prix (reporté), aucune promotion (ce que fait la production sans plan)."""
    H = spec.horizon
    hist = panel[panel["date"] <= origin].copy()
    truth = panel[(panel["date"] > origin) & (panel["date"] <= origin + pd.Timedelta(days=horizon))]
    last_price = hist.dropna(subset=["price"]).sort_values("date").groupby(["store_id", "product_id"])["price"].last()
    keys = truth[["store_id", "product_id"]].drop_duplicates()
    out = []
    work = hist[["date", "store_id", "product_id", "quantity", "price", "on_promo"]]
    for start in range(0, horizon, H):
        days = pd.date_range(origin + pd.Timedelta(days=start + 1), periods=min(H, horizon - start), freq="D")
        block = keys.merge(pd.DataFrame({"date": days}), how="cross")
        block["quantity"] = np.nan
        block["price"] = pd.MultiIndex.from_frame(block[["store_id", "product_id"]]).map(last_price.to_dict()).to_numpy(float)
        block["on_promo"] = 0.0
        p = model.predict(work, block)
        block["y_pred"] = np.clip(p.to_numpy(float), 0, None)
        out.append(block)
        work = pd.concat([work, block.drop(columns="y_pred").assign(quantity=block["y_pred"].to_numpy())],
                         ignore_index=True)
    pred = pd.concat(out, ignore_index=True).drop(columns="quantity")
    res = pred.merge(truth[["date", "store_id", "product_id", "quantity"]], on=["date", "store_id", "product_id"],
                     how="left").rename(columns={"quantity": "y_true"})
    res["h"] = (res["date"] - origin).dt.days
    res["series_key"] = res["store_id"] + " / " + res["product_id"]
    res["origin"] = origin
    return res


# --------------------------------------------------------------------------- un modèle (sous-processus)
def run_one(name: str, company: str, out: Path, quick: bool) -> dict:
    from src.data.split import rolling_origins
    from src.evaluation.backtest import ProductionDefaults, backtest
    df, truth, sp = load(company, quick)
    spec = spec_for(sp)
    (_, tr1), (v0, v1), (t0, t1) = sp["train"], sp["validation"], sp["test"]
    train = df[df["date"] <= tr1]
    trval = df[df["date"] <= v1]
    rec = {"model": name, "company": company, "rows": int(len(df)), "series": int(df.groupby(["store_id", "product_id"]).ngroups)}
    t = time.perf_counter()
    m = make(name, spec, sp).fit(train)
    rec["fit_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    pv = backtest(m, trval, rolling_origins(v0, v1, 7), 7, v1, spec, scenario=L00_SCENARIO)
    rec["val_predict_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    m2 = m.refit(trval)
    rec["refit_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    pt = backtest(m2, df, rolling_origins(t0, t1, 7), 7, t1, spec, scenario=L00_SCENARIO)
    rec["test_predict_s"] = round(time.perf_counter() - t, 2)
    pv.to_csv(out / f"{company}_{name}_val.csv", index=False)
    pt.to_csv(out / f"{company}_{name}_test.csv", index=False)
    if name in ("lightgbm", "seasonal_naive", "weekday_mean"):
        rec["recursive"] = {}
        for h in RECURSIVE_HORIZONS:
            origins = [o for o in rolling_origins(t0, t1, 7) if o + pd.Timedelta(days=h) <= t1]
            if not origins:
                rec["recursive"][str(h)] = "non mesuré (test trop court)"
                continue
            origins = origins[::max(1, h // 7)]          # fenêtres disjointes
            r = pd.concat([recursive(m2, df, o, h, spec) for o in origins], ignore_index=True)
            r.to_csv(out / f"{company}_{name}_rec{h}.csv", index=False)
            rec["recursive"][str(h)] = {"origins": len(origins)}
    if name == "lightgbm":
        pn = backtest(ProductionDefaults(m2, spec), df, rolling_origins(t0, t1, 7), 7, t1, spec, scenario=L00_SCENARIO)
        pn.to_csv(out / f"{company}_{name}_test_noplan.csv", index=False)
        t = time.perf_counter()
        m3 = make(name, spec, sp, seed=7).fit(trval)
        rec["refit_seed7_s"] = round(time.perf_counter() - t, 2)
        backtest(m3, df, rolling_origins(t0, t1, 7), 7, t1, spec, scenario=L00_SCENARIO).to_csv(out / f"{company}_{name}_test_seed7.csv", index=False)
        rec["describe"] = {k: v for k, v in m2.describe().items() if k in ("best_iteration", "n_features", "rows",
                                                                           "scaled", "yearly", "holdout_weekly_WAPE")}
    rec["peak_rss_mib"] = peak_rss_mib()
    return rec


# --------------------------------------------------------------------------- agrégation
def _metrics(p, scales):
    from src.evaluation.metrics import summarize
    s = summarize(p, scales)
    keep = ("n", "WAPE", "weekly_WAPE", "MAE", "RMSE", "bias_pct", "MASE")
    return {k: (None if isinstance(s.get(k), float) and not np.isfinite(s[k]) else
                (round(s[k], 4) if isinstance(s.get(k), float) else s.get(k))) for k in keep}


def aggregate(out: Path, company: str, records: dict, quick: bool) -> dict:
    from src.evaluation.metrics import mase_scales, wape
    from src.models.ensemble import combine
    from src.models.train import select_model
    import yaml
    df, truth, sp = load(company, quick)
    train = df[df["date"] <= sp["train"][1]]
    scales = mase_scales(train, ["store_id", "product_id"], "date", "quantity")
    cfgraw = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    preds = {}
    for name in records:
        if (out / f"{company}_{name}_val.csv").exists():
            preds[name] = {s: pd.read_csv(out / f"{company}_{name}_{s}.csv", parse_dates=["date", "origin"])
                           for s in ("val", "test")}
    members = cfgraw["models"]["ensemble"]["members"]
    if all(m in preds for m in members):
        preds["ensemble"] = {s: combine([preds[m][s] for m in members]) for s in ("val", "test")}
    res = {"company": company, "splits": {k: [str(a.date()), str(b.date())] for k, (a, b) in
                                          ((k, sp[k]) for k in ("train", "validation", "test"))},
           "split_profile": sp["profile"], "models": {}}
    for name, pr in preds.items():
        r = {"validation": _metrics(pr["val"], scales), "test_dev": _metrics(pr["test"], scales)}
        prof = {}
        t = pr["test"].dropna(subset=["y_true"]).copy()
        t["profile"] = t["series_key"].map(truth)
        for pf, g in t.groupby("profile"):
            w = wape(g["y_true"], g["y_pred"])
            wk = g.groupby(["series_key", "origin"])[["y_true", "y_pred"]].sum()
            ww = wape(wk["y_true"], wk["y_pred"])
            prof[pf] = {"weekly_WAPE": None if not np.isfinite(ww) else round(ww, 4),
                        "WAPE": None if not np.isfinite(w) else round(w, 4),
                        "bias_pct": None if g["y_true"].sum() <= 0 else round(float((g["y_pred"] - g["y_true"]).sum() / g["y_true"].sum()), 4),
                        "volume": float(g["y_true"].sum()), "pred_volume": round(float(g["y_pred"].sum()), 1)}
        r["test_dev_by_profile"] = prof
        r["by_h"] = {int(h): round(wape(g["y_true"], g["y_pred"]), 4)
                     for h, g in pr["test"].dropna(subset=["y_true"]).groupby("h")}
        r.update({k: v for k, v in records.get(name, {}).items()
                  if k in ("fit_s", "val_predict_s", "refit_s", "test_predict_s", "peak_rss_mib", "describe", "refit_seed7_s")})
        rec = {}
        for h in RECURSIVE_HORIZONS:
            f = out / f"{company}_{name}_rec{h}.csv"
            if f.exists():
                g = pd.read_csv(f).dropna(subset=["y_true"])
                buckets = {"1-7": (1, 7), "8-14": (8, 14), "15-28": (15, 28), "29-90": (29, 90)}
                rec[str(h)] = {"origins": int(pd.read_csv(f)["origin"].nunique()),
                               **{b: round(wape(x["y_true"], x["y_pred"]), 4)
                                  for b, (a, z) in buckets.items()
                                  for x in [g[(g["h"] >= a) & (g["h"] <= z)]] if len(x)}}
            elif name in records and isinstance(records[name].get("recursive", {}).get(str(h)), str):
                rec[str(h)] = records[name]["recursive"][str(h)]
        if rec:
            r["recursive_test_dev"] = rec
        res["models"][name] = r
    lg = out / f"{company}_lightgbm_test_noplan.csv"
    if lg.exists() and "lightgbm" in preds:
        pn = pd.read_csv(lg, parse_dates=["date", "origin"])
        promo_keys = [k for k, v in truth.items() if v == "promotions"]
        a = preds["lightgbm"]["test"]
        res["promotions_plan_vs_noplan"] = {
            "all_with_plan": _metrics(a, scales)["weekly_WAPE"], "all_without_plan": _metrics(pn, scales)["weekly_WAPE"],
            "promo_series_with_plan": _metrics(a[a["series_key"].isin(promo_keys)], scales)["weekly_WAPE"],
            "promo_series_without_plan": _metrics(pn[pn["series_key"].isin(promo_keys)], scales)["weekly_WAPE"]}
    s7 = out / f"{company}_lightgbm_test_seed7.csv"
    if s7.exists() and "lightgbm" in preds:
        b = pd.read_csv(s7, parse_dates=["date", "origin"])
        res["lightgbm_seed_stability"] = {"seed42": _metrics(preds["lightgbm"]["test"], scales)["weekly_WAPE"],
                                          "seed7": _metrics(b, scales)["weekly_WAPE"]}

    class C:
        selection_metric = cfgraw["selection"]["metric"]
        selection_tolerance = cfgraw["selection"]["relative_tolerance"]
        selection_relative = True
        complexity_order = cfgraw["selection"]["complexity_order"]
        selection_reference = cfgraw["selection"]["reference"]
        selection_reference_margin = cfgraw["selection"]["reference_margin"]
    sel = select_model({n: {"overall": {C.selection_metric: (v["validation"][C.selection_metric]
                                                             if v["validation"][C.selection_metric] is not None else float("nan"))}}
                        for n, v in res["models"].items()}, C())
    best_test = min((v["test_dev"]["weekly_WAPE"], n) for n, v in res["models"].items()
                    if v["test_dev"]["weekly_WAPE"] is not None)
    res["selection"] = {"selected_on_validation": sel["selected"], "reason": sel["reason"],
                        "best_on_test_dev": best_test[1]}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=3, metavar=("MODEL", "COMPANY", "OUT"))
    ap.add_argument("--quick", action="store_true", help="une série par profil (développement du script)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--companies", default="long,court")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    if a.one:
        name, company, out = a.one
        print(json.dumps(run_one(name, company, Path(out), a.quick)))
        return 0
    work = Path(tempfile.mkdtemp(prefix="horizon-qa-m04-bench-"))
    (work / ".horizon-owner.json").write_text(json.dumps({"owner": "horizon", "project": "prediction-de-vente",
                                                          "kind": "qa-run"}), encoding="utf-8")
    import platform
    import lightgbm
    import statsmodels
    result = {"generator": {"dev_seed": m04_synth.DEV_SEED, "profiles": list(m04_synth.PROFILES)},
              "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                              "lightgbm": lightgbm.__version__, "statsmodels": statsmodels.__version__,
                              "cpu": os.cpu_count(), "platform": platform.platform()},
              "quick": a.quick, "companies": {}}
    for company in a.companies.split(","):
        records = {}
        for name in a.models.split(","):
            free = free_gib()
            if free < MIN_FREE_GIB:
                records[name] = {"status": f"non mesuré : {free:.1f} Gio libres < {MIN_FREE_GIB}"}
                print(f"[{company}] {name}: non mesuré (RAM)", flush=True)
                continue
            cmd = [sys.executable, "-X", "utf8", __file__, "--one", name, company, str(work)] + (["--quick"] if a.quick else [])
            t = time.perf_counter()
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))
            if r.returncode != 0:
                records[name] = {"status": "échec", "stderr_tail": r.stderr[-1500:]}
                print(f"[{company}] {name}: ÉCHEC\n{r.stderr[-1500:]}", flush=True)
                continue
            records[name] = json.loads(r.stdout.strip().splitlines()[-1])
            print(f"[{company}] {name}: {time.perf_counter() - t:.0f} s, pic {records[name]['peak_rss_mib']} Mio", flush=True)
        agg = aggregate(work, company, records, a.quick)
        agg["failures"] = {n: r for n, r in records.items() if "status" in r}
        result["companies"][company] = agg
    result["scratch_dir"] = work.name          # dossier QA hors dépôt (%TEMP%), chemin complet non publié
    text = json.dumps(result, ensure_ascii=False, indent=1, default=str)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(text + "\n", encoding="utf-8")
    print(text[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
