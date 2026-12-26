"""Banc M04-L12 (protocole pré-enregistré `docs/module_04/PROTOCOLE_L12.md`).

`produce` : un apprentissage (configuration livrée) par scénario de `m04_scenarios`, un sous-processus à la fois.
`analyse` : mesures par scénario et par type de série, puis règles Z1 (séries nulles) et H1 (deux composantes),
évaluées SANS réapprentissage sur les prévisions de test-dev, ici et sur les runs de 730 jours du banc L11-BIS.

    python -X utf8 tests/performance/experiment_m04_l12.py produce --work %TEMP%/horizon-qa-l12
    python -X utf8 tests/performance/experiment_m04_l12.py analyse --work %TEMP%/horizon-qa-l12 \
        --l11bis %TEMP%/horizon-qa-l11bis --save f.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_m04_l11bis as l11b  # noqa: E402
import m04_scenarios as sc  # noqa: E402
import m04_synth  # noqa: E402
import runner_m04_l11 as rn  # noqa: E402

Z_WINDOW = 56
H_WEEKS, H_PRIOR, H_MIN_SALES = 12, 4.0, 3
RARE = ("intermittent", "faible_volume", "tres_faible_rotation")


def prepare(name: str, data_dir: Path, run_dir: Path) -> Dict[str, Any]:
    df, truth = sc.scenario(name)
    sp = m04_synth.splits(df)
    data_dir.mkdir(parents=True, exist_ok=True)
    view = df.drop(columns=["unit"])
    for split in ("train", "validation", "test"):
        a, b = sp[split]
        part = view[(view["date"] >= a) & (view["date"] <= b)]
        part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / f"{split}.csv", index=False)
    units = df.groupby(["store_id", "product_id"])["unit"].first().reset_index()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "labels.json").write_text(json.dumps({"units": {"unit_column": "unit", "currency_column": None,
                                                               "series": [{**r, "currency": None} for r in
                                                                          units.to_dict("records")]}},
                                                    ensure_ascii=False), encoding="utf-8")
    return {"overrides": sp["overrides"], "profile": sp["profile"], "series": len(truth)}


def produce(work: Path) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = l11b.THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(l11b.OWNER, encoding="utf-8")
    sha = l11b._sha()
    t0 = time.perf_counter()
    for name in sc.BUILDERS:
        base = work / name
        rd = base / "run"
        info = prepare(name, base / "data", rd)
        key = hashlib.sha256(json.dumps([name, sha, info], sort_keys=True, default=str).encode()).hexdigest()
        res_path = rd / "bench.json"
        if res_path.exists() and json.loads(res_path.read_text(encoding="utf-8")).get("key") == key:
            print(f"{name} : en cache", flush=True)
            continue
        rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, 42, info["overrides"])
        r = rn.run_child("m04", rd, work, ROOT)
        res_path.write_text(json.dumps({"key": key, "scenario": name, "sha": sha, "info": info, "result": r},
                                       ensure_ascii=False, default=str), encoding="utf-8")
        print(f"{name} : {r.get('status')} ({r.get('wall_s')} s) cumul {time.perf_counter() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------- règles
def z1(pred: pd.DataFrame, view: pd.DataFrame) -> pd.DataFrame:
    """Z1 : 56 derniers jours tous OBSERVÉS et nuls à l'origine → 0 ; sinon prévision inchangée."""
    v = view.assign(series_key=view["store_id"] + " / " + view["product_id"])
    out = pred.copy()
    out["z1"] = False
    for (o, k), idx in out.groupby(["origin", "series_key"]).groups.items():
        o_ts = pd.Timestamp(o)
        s = v[(v["series_key"] == k) & (v["date"] <= o_ts) & (v["date"] > o_ts - pd.Timedelta(days=Z_WINDOW))]
        if len(s) == Z_WINDOW and s["quantity"].notna().all() and (s["quantity"] == 0).all():
            out.loc[idx, "y_pred"] = 0.0
            out.loc[idx, "z1"] = True
    return out


def h1(keys: pd.DataFrame, view: pd.DataFrame) -> pd.DataFrame:
    """H1 : p(jour de semaine) × taille moyenne d'une vente, données ≤ origine seulement."""
    v = view.assign(series_key=view["store_id"] + " / " + view["product_id"])
    rows = []
    for (o, k), g in keys.groupby(["origin", "series_key"]):
        o_ts = pd.Timestamp(o)
        s = v[(v["series_key"] == k) & (v["date"] <= o_ts)].dropna(subset=["quantity"])
        if s.empty:
            continue
        w = s[s["date"] > o_ts - pd.Timedelta(weeks=H_WEEKS)]
        rate = float((w["quantity"] > 0).mean()) if len(w) else float((s["quantity"] > 0).mean())
        pos = w.loc[w["quantity"] > 0, "quantity"]
        if len(pos) < H_MIN_SALES:
            pos = s.loc[s["quantity"] > 0, "quantity"]
        size = float(pos.mean()) if len(pos) else 0.0
        by = w.assign(d=w["date"].dt.dayofweek, sale=w["quantity"] > 0).groupby("d")["sale"].agg(["sum", "count"])
        for _, r in g.iterrows():
            d = pd.Timestamp(r["date"]).dayofweek
            n_s, n_o = (by.loc[d, "sum"], by.loc[d, "count"]) if d in by.index else (0.0, 0.0)
            p = (n_s + H_PRIOR * rate) / (n_o + H_PRIOR)
            rows.append({**r.to_dict(), "y_pred": p * size, "p_sale": p})
    return pd.DataFrame(rows)


def mae(df):
    d = df.dropna(subset=["y_true", "y_pred"])
    return float(np.abs(d["y_pred"] - d["y_true"]).mean()) if len(d) else None


def brier(df):
    d = df.dropna(subset=["y_true", "p_sale"])
    return float(np.mean((d["p_sale"] - (d["y_true"] > 0)) ** 2)) if len(d) else None


def _metrics(df: pd.DataFrame) -> Dict[str, Any]:
    u = rn.unit_metrics(df)
    return {"weekly_WAPE": u["weekly_WAPE"], "WAPE": u["WAPE"], "bias_pct": u["bias_pct"], "MAE": mae(df),
            "rows": u["rows"], "motif": u["motif"]}


def evaluate_rules(tp: pd.DataFrame, selected: str, view: pd.DataFrame, truth: Dict[str, str]) -> Dict[str, Any]:
    tp = tp[tp["h"] <= 7].assign(origin=lambda d: d["origin"].astype(str))
    sel = tp[tp["model"] == selected]
    zz = z1(sel, view)
    kinds = sel["series_key"].map(truth)
    out: Dict[str, Any] = {"z1": {}, "h1": {}}
    for kind in sorted(set(kinds.dropna())):
        m = kinds == kind
        a, b = sel[m], zz[m]
        out["z1"][kind] = {"rows": int(m.sum()), "touched": int(b["z1"].sum()),
                           "positive_before": float((a["y_pred"] > 0).mean()) if len(a) else None,
                           "positive_after": float((b["y_pred"] > 0).mean()) if len(b) else None,
                           "units_before": float(a.loc[a["y_true"] == 0, "y_pred"].sum()),
                           "units_after": float(b.loc[b["y_true"] == 0, "y_pred"].sum()),
                           "MAE_before": mae(a), "MAE_after": mae(b)}
    rare = sel[kinds.isin(RARE)]
    if len(rare):
        hh = h1(rare[["series_key", "origin", "h", "date", "y_true"]].assign(date=lambda d: pd.to_datetime(d["date"])),
                view)
        hh = hh.assign(date=hh["date"].astype(str)) if len(hh) else hh
        for kind in RARE:
            ks = {k for k, v in truth.items() if v == kind}
            if not ks:
                continue
            res = {}
            keyset = None
            frames = {"H1": hh, "retenu": sel, **{m: tp[tp["model"] == m] for m in ("ets", "weekday_mean")}}
            for n, f in frames.items():
                f = f[f["series_key"].isin(ks)]
                k = set(rn._key(f.dropna(subset=["y_true", "y_pred"])))
                keyset = k if keyset is None else keyset & k
            for n, f in frames.items():
                f = f[f["series_key"].isin(ks)]
                f = f[[x in keyset for x in rn._key(f)]]
                res[n] = _metrics(f)
                if n == "H1":
                    res[n]["brier"] = brier(f)
                    if len(f):
                        dec = pd.qcut(f["p_sale"], 5, duplicates="drop")
                        res[n]["calibration"] = [{"p_mean": float(g["p_sale"].mean()),
                                                  "sale_rate": float((g["y_true"] > 0).mean()), "n": int(len(g))}
                                                 for _, g in f.groupby(dec, observed=True)]
            out["h1"][kind] = res
    return out


def scenario_metrics(r: Dict[str, Any], truth: Dict[str, str]) -> Dict[str, Any]:
    run_dir, rep = Path(r["run_dir"]), Path(r["report_dir"])
    run = l11b._load(run_dir / "run.json")
    tp = pd.read_csv(rep / "test_predictions.csv")
    tp = tp[tp["h"] <= 7].assign(origin=lambda d: d["origin"].astype(str))
    engines = {"retenu": tp[tp["model"] == run["selected"]], **{m: tp[tp["model"] == m] for m in
                                                                ("weekday_mean", "seasonal_naive", "ets")}}
    keys = None
    for f in engines.values():
        k = set(rn._key(f.dropna(subset=["y_true", "y_pred"])))
        keys = k if keys is None else keys & k
    sel = engines["retenu"]
    truth_rows = sel[sel["y_true"].notna()]
    out: Dict[str, Any] = {
        "selected": run["selected"],
        "uncertainty_status": (run.get("uncertainty") or {}).get("status"),
        "abstention_share": float(truth_rows["y_pred"].isna().mean()) if len(truth_rows) else None,
        "fallback": (truth_rows["fallback_method"].value_counts().to_dict()
                     if "fallback_method" in truth_rows else None),
        "by_kind": {}, "intervals": l11b.interval_metrics(run_dir, rep)["intervals"]}
    for kind in sorted(set(truth.values())):
        ks = {k for k, v in truth.items() if v == kind}
        res = {}
        for n, f in engines.items():
            common = pd.Series([x in keys for x in rn._key(f)], index=f.index)
            res[n] = _metrics(f[f["series_key"].isin(ks) & common])
        out["by_kind"][kind] = res
    return out


def analyse(work: Path, l11bis: Optional[Path], save: Optional[Path]) -> None:
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_L12.md", "sha": l11b._sha(), "scenarios": {},
                           "rules_l11bis": []}
    for name in sc.BUILDERS:
        b = work / name / "run" / "bench.json"
        if not b.exists():
            doc["scenarios"][name] = {"status": "non mesuré", "motif": "run absent"}
            continue
        d = l11b._load(b)
        r = d["result"]
        row = {"status": r.get("status"), "wall_s": r.get("wall_s"), "train_s": r.get("train_s"),
               "peak_rss_tree_mib": r.get("peak_rss_tree_mib"), "info": d["info"]}
        if r.get("status") == "ok":
            df, truth = sc.scenario(name)
            row.update(scenario_metrics(r, truth))
            run = l11b._load(Path(r["run_dir"]) / "run.json")
            tp = pd.read_csv(Path(r["report_dir"]) / "test_predictions.csv")
            row["rules"] = evaluate_rules(tp, run["selected"], df.drop(columns=["unit"]), truth)
        else:
            row["motif"] = r.get("motif")
        doc["scenarios"][name] = row
    if l11bis:
        for b in sorted(l11bis.glob("h730_s*/bloc/bench.json")):
            d = l11b._load(b)
            r = d["result"]
            if r.get("status") != "ok":
                continue
            raw, truth = l11b.company(730, d["seed"])
            run = l11b._load(Path(r["run_dir"]) / "run.json")
            tp = pd.read_csv(Path(r["report_dir"]) / "test_predictions.csv")
            doc["rules_l11bis"].append({"seed": d["seed"], "group": "A" if d["seed"] in l11b.SEEDS["A"] else "B",
                                        **evaluate_rules(tp, run["selected"], m04_synth.engine_view(raw), truth)})
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, save)
    print(f"{len(doc['scenarios'])} scénarios, {len(doc['rules_l11bis'])} runs L11-BIS")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--l11bis")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt")
    if a.phase == "produce":
        produce(work)
    else:
        analyse(work, Path(a.l11bis).resolve() if a.l11bis else None, Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
