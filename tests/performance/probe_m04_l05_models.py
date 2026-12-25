"""Sonde M04-L05 : candidats de référence et modèles statistiques sur le bloc de SÉLECTION de la validation.

Données de développement uniquement (entreprises `long` et `court` du banc L00, graine de développement ; jamais
les graines du jeu final ; le test-dev n'est pas lu). Pour chaque entreprise et chaque candidat :

- apprentissage sur le train ;
- backtest « sans plan » sur les origines du bloc de sélection (`protocol.split_origins`) ;
- un candidat par sous-processus, l'un après l'autre (pic de mémoire propre ; processus enfants du pool ETS
  comptés à part quand il y en a) ; refus de démarrer si moins de 1 Gio de RAM est libre (« non mesuré »).

Le parent compare les candidats sur la POPULATION COMMUNE : lignes à vérité connue que TOUS les candidats ont
prévues (une abstention retire la ligne pour tous, et est comptée pour celui qui s'abstient). Les métriques sont
aussi publiées par profil de série (profil connu par construction des données synthétiques ; jamais utilisé par
les modèles). Aucun réglage n'est choisi d'après ces chiffres : la sélection adaptative appartient à L07.

    python -X utf8 tests/performance/probe_m04_l05_models.py [--horizon 7] [--models a,b] [--quick] [--save f.json]
"""
from __future__ import annotations

import argparse
import dataclasses
import ctypes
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

from benchmark_m04_reference import MIN_FREE_GIB, free_gib, load, make, peak_rss_mib, spec_for  # noqa: E402

DEFAULT_MODELS = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "croston", "sba", "tsb")
INTERMITTENT = {"croston": "CrostonForecaster", "sba": "SBAForecaster", "tsb": "TSBForecaster"}
OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}


def _children_peak_mib() -> dict:
    """Pic du working set de chaque processus du pool ETS encore vivant (Windows) ; {} sinon."""
    try:
        from src.models import baselines as bl
        pool = getattr(bl, "_POOL", None)
        if not pool:
            return {}
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                        ("d", ctypes.c_size_t), ("e", ctypes.c_size_t), ("f", ctypes.c_size_t)]
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        get = ctypes.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        out = {}
        for pid in list(pool[0]._processes):
            h = k32.OpenProcess(0x1000, False, pid)
            if not h:
                continue
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            if get(h, ctypes.byref(pmc), pmc.cb):
                out[str(pid)] = round(pmc.PeakWorkingSetSize / 2 ** 20, 1)
            k32.CloseHandle(h)
        return out
    except (AttributeError, OSError, ImportError):
        return {}


def child(company: str, model_name: str, horizon: int, quick: bool, out_path: str) -> int:
    from src.data.split import rolling_origins
    from src.evaluation.backtest import backtest
    from src.evaluation.protocol import split_origins

    df, truth, sp = load(company, quick)
    spec = spec_for(sp)
    spec = dataclasses.replace(spec, horizon=horizon)
    (_, tr1), (v0, v1) = sp["train"], sp["validation"]
    train = df[df["date"] <= tr1]
    origins = split_origins(rolling_origins(v0, v1, 7), horizon)["selection"]
    t = time.perf_counter()
    if model_name in INTERMITTENT:
        from src.models import intermittent
        model = getattr(intermittent, INTERMITTENT[model_name])(spec, {})
    else:
        model = make(model_name, spec, sp)
    model.fit(train)
    fit_s = time.perf_counter() - t
    t = time.perf_counter()
    p = backtest(model, df, origins, horizon, v1, spec)
    bt_s = time.perf_counter() - t
    keep = ["series_key", "origin", "date", "h", "y_true", "y_pred"]
    keep += [c for c in ("fallback_method", "fallback_source", "fallback_motif") if c in p.columns]
    res = {"pred": p[keep].reset_index(drop=True), "fit_s": round(fit_s, 2), "backtest_s": round(bt_s, 2),
           "origins": len(origins), "peak_rss_mib": peak_rss_mib(), "children_peak_mib": _children_peak_mib(),
           "fallback_attrs": p.attrs.get("fallback"), "truth": truth}
    with open(out_path, "wb") as fh:
        pickle.dump(res, fh)
    return 0


def _wape(y, f):
    d = float(np.abs(y).sum())
    return round(float(np.abs(f - y).sum()) / d, 4) if d > 0 else None


def metrics(p: pd.DataFrame, scales: dict) -> dict:
    if p.empty:
        return {"n": 0}
    y, f = p["y_true"].to_numpy(float), p["y_pred"].to_numpy(float)
    w = p.groupby(["series_key", "origin"])[["y_true", "y_pred"]].sum()
    ratios = []
    for k, g in p.groupby("series_key"):
        sc = scales.get(k)
        if sc is not None and np.isfinite(sc) and sc > 0:
            ratios.append(float(np.mean(np.abs(g["y_pred"] - g["y_true"]))) / sc)
    return {"n": int(len(p)), "weekly_WAPE": _wape(w["y_true"].to_numpy(), w["y_pred"].to_numpy()),
            "WAPE": _wape(y, f), "MAE": round(float(np.mean(np.abs(f - y))), 4),
            "MASE": round(float(np.mean(ratios)), 4) if ratios else None, "MASE_series": len(ratios),
            "bias_pct": round(float((f - y).sum() / y.sum()), 4) if y.sum() > 0 else None}


def company_report(company: str, models, horizon: int, quick: bool, tmp: Path) -> dict:
    from src.evaluation.metrics import mase_scales
    runs, notes = {}, {}
    for m in models:
        if free_gib() < MIN_FREE_GIB:
            notes[m] = "non mesuré : mémoire libre insuffisante"
            continue
        out = tmp / f"{company}_{m}_{horizon}.pkl"
        t = time.perf_counter()
        r = subprocess.run([sys.executable, "-X", "utf8", __file__, "--child", company, m, str(horizon),
                            "1" if quick else "0", str(out)], capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            notes[m] = "échec : " + r.stderr.strip().splitlines()[-1][:300]
            continue
        with open(out, "rb") as fh:
            runs[m] = pickle.load(fh)
        runs[m]["wall_s"] = round(time.perf_counter() - t, 1)
    if not runs:
        return {"notes": notes}
    df, truth, sp = load(company, quick)
    spec = spec_for(sp)
    train = df[df["date"] <= sp["train"][1]]
    scales = mase_scales(train, spec.series_cols, spec.date_col, spec.target)
    keys = ["series_key", "origin", "date"]
    base = None
    for m, r in runs.items():
        p = r["pred"]
        ok = p.loc[p["y_true"].notna() & p["y_pred"].notna(), keys]
        base = ok if base is None else base.merge(ok, on=keys)
    out = {"profile": sp["profile"], "horizon": horizon, "common_rows": int(len(base)), "candidates": {},
           "notes": notes}
    for m, r in runs.items():
        p = r["pred"]
        truth_rows = p[p["y_true"].notna()]
        fb = (truth_rows["fallback_method"].value_counts().to_dict() if "fallback_method" in p.columns
              else {"non_trace": int(len(truth_rows))})
        common = p.merge(base, on=keys)
        common["profil"] = common["series_key"].map(r["truth"])
        per = {prof: metrics(g, scales) for prof, g in common.groupby("profil")}
        silent0 = None
        if "fallback_method" not in p.columns:
            # avant L05 : prévisions nulles pour une série sans aucune valeur observée à l'origine
            silent0 = "non tracé (pas de colonne fallback_method)"
        out["candidates"][m] = {
            "overall": metrics(common, scales), "by_profile": per,
            "rows_with_truth": int(len(truth_rows)),
            "abstentions": int(truth_rows["y_pred"].isna().sum()), "methods": fb,
            "silent_zero_note": silent0,
            "fit_s": r["fit_s"], "backtest_s": r["backtest_s"], "wall_s": r["wall_s"], "origins": r["origins"],
            "peak_rss_mib": r["peak_rss_mib"], "children_peak_mib": r["children_peak_mib"],
            "children_peak_sum_mib": round(sum(r["children_peak_mib"].values()), 1)}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--child":
        _, company, m, h, quick, out = argv
        return child(company, m, int(h), quick == "1", out)
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--companies", default="long,court")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    import subprocess as sp_
    sha = sp_.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(sp_.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip())
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Horizon-QA"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="horizon-qa-l05-", dir=base) as d:
        tmp = Path(d)
        (tmp / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
        doc = {"lot": "M04-L05", "label": a.label, "commit": sha, "src_modified": dirty,
               "split": "validation, bloc de sélection (développement)", "scenario": "sans_plan",
               "companies": {c: company_report(c, a.models.split(","), a.horizon, a.quick, tmp)
                             for c in a.companies.split(",")}}
    from src.utils.jsonsafe import dumps_strict
    text = dumps_strict(doc, indent=1)
    print(text)
    if a.save:
        Path(a.save).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
