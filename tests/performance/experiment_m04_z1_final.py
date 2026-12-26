"""Arbitrage final de Z1 (M04) : moteur actuel contre moteur identique avec `forecasting.zero_rule: false`.

Protocole pré-enregistré : `docs/module_04/PROTOCOLE_CONSOLIDATION_METIER.md` §8 (commit 88cd6d6, avant mesure).
Pipeline complet pour les deux variantes (la sélection est donc incluse), données de développement seulement :
Iowa (partie de développement du banc K5 ; parties scellées jamais lues) et scénarios synthétiques L12
« alimentaire » et « pieces_detachees ».

    python -X utf8 tests/performance/experiment_m04_z1_final.py produce --work <dossier>
    python -X utf8 tests/performance/experiment_m04_z1_final.py analyse --work <dossier> [--save f.json]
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment_m04_k5_reel as k5  # noqa: E402
import experiment_m04_l12 as l12  # noqa: E402
import m04_scenarios as sc  # noqa: E402

ROOT, rn = k5.ROOT, k5.rn
JEUX = ("alimentaire", "pieces_detachees", "iowa_liquor")          # synthétiques en premier (plus légers)
VARIANTS = {"z1": {}, "sans_z1": {"forecasting": {"zero_rule": False}}}
WINDOW = 56
# Garde mémoire par jeu, fondée sur le RSS mesuré (alimentaire 250 Mio ; Iowa 3,6 Gio en K5 et au lot B)
MIN_FREE_GIB = {"alimentaire": 0.75, "pieces_detachees": 0.75, "iowa_liquor": 4.0}
OWNER = k5.OWNER


def _prepare(jeu: str, base: Path) -> Dict[str, Any]:
    if jeu == "iowa_liquor":
        info = k5.engine_data(jeu, base / "data")
        hist = k5.canonical(jeu)
        return {"overrides": info["overrides"], "splits": info["splits"], "truth": None,
                "history": hist}
    df, truth = sc.scenario(jeu)
    info = l12.prepare(jeu, base / "data", base / "labels")
    return {"overrides": info["overrides"], "splits": None, "truth": truth,
            "history": df.drop(columns=["unit"])}


def produce(work: Path) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = k5.THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(OWNER, encoding="utf-8")
    sha = k5._sha()
    t0 = time.perf_counter()
    for jeu in JEUX:
        base = work / jeu
        prep = _prepare(jeu, base)
        for name, extra in VARIANTS.items():
            rd = base / name
            over = rn._deep_merge(prep["overrides"], extra)
            key = hashlib.sha256(json.dumps([jeu, name, sha, over], sort_keys=True, default=str).encode()).hexdigest()
            res_path = rd / "bench.json"
            cached = k5._load(res_path) if res_path.exists() else {}
            if cached.get("key") == key and (cached.get("result") or {}).get("status") == "ok":
                print(f"{jeu} {name} : en cache", flush=True)
                continue
            if jeu != "iowa_liquor":                       # unités de la version (comme le banc L12)
                rd.mkdir(parents=True, exist_ok=True)
                (rd / "labels.json").write_bytes((base / "labels" / "labels.json").read_bytes())
            rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, k5.TRAIN_SEED, over)
            rn.MIN_FREE_GIB = MIN_FREE_GIB[jeu]
            r = rn.run_child("m04", rd, work, ROOT)
            res_path.write_text(json.dumps({"key": key, "jeu": jeu, "variant": name, "sha": sha, "result": r},
                                           ensure_ascii=False, default=str), encoding="utf-8")
            print(f"{jeu} {name} : {r.get('status')} ({r.get('wall_s')} s, {r.get('peak_rss_tree_mib')} Mio) "
                  f"cumul {time.perf_counter() - t0:.0f} s", flush=True)


def _selected(rd: Path) -> Dict[str, Any]:
    r = k5._load(rd / "bench.json")["result"]
    run = k5._load(Path(r["run_dir"]) / "run.json")
    tp = pd.read_csv(Path(r["report_dir"]) / "test_predictions.csv").assign(origin=lambda d: d["origin"].astype(str))
    sel = tp[(tp["model"] == run["selected"]) & (tp["h"] <= 7)].copy()
    return {"selected": run["selected"], "frame": sel, "zero_rule": run.get("zero_rule"),
            "resources": {k: r.get(k) for k in ("status", "wall_s", "peak_rss_tree_mib")}}


def _eligible(frame: pd.DataFrame, hist: pd.DataFrame) -> pd.Series:
    """Lignes dont la série avait ses 56 jours avant l'origine tous OBSERVÉS et nuls (calcul sur les données)."""
    h = hist.assign(series_key=hist["store_id"].astype(str) + " / " + hist["product_id"].astype(str))
    m = h.pivot_table(index="date", columns="series_key", values="quantity", aggfunc="sum", dropna=False)
    known = h[h["quantity"].notna()].pivot_table(index="date", columns="series_key", values="quantity",
                                                 aggfunc="count")
    m = m.where(known.reindex_like(m).fillna(0) > 0)
    m = m.reindex(pd.date_range(h["date"].min(), h["date"].max()))
    ok = {}
    for s, o in frame[["series_key", "origin"]].drop_duplicates().itertuples(index=False):
        if s not in m.columns:
            ok[(s, o)] = False
            continue
        o_ts = pd.Timestamp(o)
        win = m[s].reindex(pd.date_range(o_ts - pd.Timedelta(days=WINDOW - 1), o_ts))
        ok[(s, o)] = bool(win.notna().all() and (win == 0).all())
    return pd.Series([ok[(s, o)] for s, o in zip(frame["series_key"], frame["origin"])], index=frame.index)


def _metrics(d: pd.DataFrame) -> Dict[str, Any]:
    u = rn.unit_metrics(d)
    y, f = d["y_true"].to_numpy(float), d["y_pred"].to_numpy(float)
    return {"rows": int(len(d)), "weekly_WAPE": u["weekly_WAPE"], "MAE": float(np.mean(np.abs(f - y))) if len(d)
            else None, "bias_pct": u["bias_pct"], "motif": u["motif"]}


def analyse_jeu(work: Path, jeu: str) -> Dict[str, Any]:
    base = work / jeu
    prep = _prepare(jeu, base)
    runs = {n: _selected(base / n) for n in VARIANTS}
    keys = None
    for r in runs.values():
        ok = r["frame"].dropna(subset=["y_true", "y_pred"])
        k = set(rn._key(ok))
        keys = k if keys is None else keys & k
    out: Dict[str, Any] = {"common_rows": len(keys), "variants": {}}
    hist = prep["history"]
    pos = None
    if jeu == "iowa_liquor":           # séries sans aucune vente connue jusqu'à la fin de la validation
        h = hist[(hist["date"] <= pd.Timestamp(_iowa_validation_end())) & hist["quantity"].notna()]
        pos = set((h["store_id"].astype(str) + " / " + h["product_id"].astype(str))[h["quantity"] > 0])
    for name, r in runs.items():
        f = r["frame"]
        f = f[pd.Series([x in keys for x in rn._key(f)], index=f.index)].copy()
        el = _eligible(f, hist)
        if prep["truth"] is not None:
            always = f["series_key"].map(prep["truth"]) == "toujours_nul"
        else:
            always = ~f["series_key"].isin(pos)
        v: Dict[str, Any] = {"selected": r["selected"], "zero_rule_declared": bool(r["zero_rule"]),
                             "resources": r["resources"], "global": _metrics(f)}
        a = f[always]
        v["always_zero"] = {"series": int(a["series_key"].nunique()), "rows": int(len(a)),
                            "positive_share": float((a["y_pred"] > 0).mean()) if len(a) else None,
                            "units_predicted": float(a["y_pred"].sum())}
        e = f[el]
        v["z1_eligible"] = {"rows": int(len(e)), "actual": float(e["y_true"].sum()),
                            "forecast": float(e["y_pred"].sum()),
                            "missed_sales": float(np.maximum(e["y_true"] - e["y_pred"], 0).sum()),
                            "rows_with_sales": int((e["y_true"] > 0).sum())}
        if prep["truth"] is not None:
            kinds = f["series_key"].map(prep["truth"])
            v["by_kind"] = {k: _metrics(f[kinds == k]) for k in sorted(set(kinds.dropna()))}
        out["variants"][name] = v
    return out


def _iowa_validation_end() -> str:
    from src.workspace.ingest import plan_splits
    view = k5.canonical("iowa_liquor")
    return str(pd.Timestamp(plan_splits(view["date"].min(), view["date"].max())["validation"][1]).date())


def _rel(a, b):
    return None if a is None or b is None or b == 0 else a / b


def decide(res: Dict[str, Any]) -> Dict[str, Any]:
    io = res["iowa_liquor"]["variants"]
    z, s = io["z1"]["global"], io["sans_z1"]["global"]
    za = (_rel(s["weekly_WAPE"], z["weekly_WAPE"]) is not None and s["weekly_WAPE"] <= 0.98 * z["weekly_WAPE"]
          and s["MAE"] <= 1.02 * z["MAE"] and abs(s["bias_pct"]) <= abs(z["bias_pct"]) - 0.05)
    al = res["alimentaire"]["variants"]["sans_z1"]["always_zero"]["positive_share"]
    zb = al is not None and al <= 0.05
    zc_detail = {}
    for jeu in ("alimentaire", "pieces_detachees"):
        a, b = res[jeu]["variants"]["z1"]["global"], res[jeu]["variants"]["sans_z1"]["global"]
        metric = "weekly_WAPE" if a["weekly_WAPE"] is not None and b["weekly_WAPE"] is not None else "MAE"
        zc_detail[jeu] = {"metric": metric, "ratio": _rel(b[metric], a[metric])}
    zc = all(d["ratio"] is not None and d["ratio"] <= 1.02 for d in zc_detail.values())
    return {"Z-a_iowa": bool(za), "Z-b_toujours_nul": bool(zb), "Z-c_synthetique": bool(zc),
            "Z-c_detail": zc_detail, "desactivation_par_defaut_adoptee": bool(za and zb and zc),
            "desactivation_par_espace_documentee": bool(za and not (zb and zc))}


def analyse(work: Path, save: Optional[Path]) -> Dict[str, Any]:
    res = {jeu: analyse_jeu(work, jeu) for jeu in JEUX}
    doc = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_METIER.md §8", "sha": k5._sha(),
           "label": "développement seulement", "results": res, "decision": decide(res)}
    text = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        tmp = save.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(save)
    for jeu, r in res.items():
        for n, v in r["variants"].items():
            g = v["global"]
            print(jeu, n, v["selected"], {k: g[k] for k in ("weekly_WAPE", "MAE", "bias_pct")},
                  "toujours nul", v["always_zero"], "éligibles Z1", v["z1_eligible"], flush=True)
    print(doc["decision"], flush=True)
    return doc


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    if a.phase == "produce":
        produce(Path(a.work))
    else:
        analyse(Path(a.work), Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
