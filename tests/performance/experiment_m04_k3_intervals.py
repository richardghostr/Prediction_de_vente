"""Banc K3 (protocole de la consolidation complémentaire §4) : intervalles des historiques courts, critère C5-D.

H-K3 : avec l'étalonnage `anterieur` (2 origines antérieures à la validation, sélection intacte), les fourchettes
des historiques de 160 et 180 jours satisfont C5-D : pour τ ∈ {0,025 ; 0,1 ; 0,9 ; 0,975}, P(Y < q_τ) ≤ τ + m et
P(Y ≤ q_τ) ≥ τ − m (`uncertainty.discrete_check`), au cumul des 3 graines d'un groupe et par classe de fréquence
des zéros (0 et > 30 %, classes sous n_min(τ) publiées, non jugées) ; et largeur relative 80 % ≤ 1,25 × celle des
historiques de 365 jours `bloc` des graines d'ajustement. Décision : satisfait sur les deux groupes, à 160 ET 180.

Lignes : `test_predictions.csv`, modèle retenu, h ≤ 7, réel et prévision renseignés (= `interval_metrics`).
Exploration (§4.2, sans décision) : `--explore` lit les runs du diagnostic ML-45 (graines A et B consultées).

    python -X utf8 tests/performance/experiment_m04_k3_intervals.py produce --group ajustement --work W
    python -X utf8 tests/performance/experiment_m04_k3_intervals.py analyse --group ajustement --work ... --save f.json
    python -X utf8 tests/performance/experiment_m04_k3_intervals.py explore --work W --save f.json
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

import experiment_m04_l11bis as lb  # noqa: E402

rn, ROOT = lb.rn, lb.ROOT
SEEDS = {"ajustement": (32101, 32102, 32103), "verification": (32201, 32202, 32203)}
SHORT = (160, 180)
LONG_REF = 365
LEVELS = (0.025, 0.1, 0.9, 0.975)
WIDTH_FACTOR = 1.25
ZERO_CLASSES = {"0": lambda z: z == 0, ">0,3": lambda z: z > 0.3}


def _jobs(group: str):
    jobs = [(h, s, "anterieur") for h in SHORT for s in SEEDS[group]]
    if group == "ajustement":
        jobs += [(LONG_REF, s, "bloc") for s in SEEDS[group]]
    return jobs


def produce(work: Path, group: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = lb.THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(lb.OWNER, encoding="utf-8")
    sha = lb._sha()
    t0 = time.perf_counter()
    for hist, seed, variant in _jobs(group):
        base = work / f"h{hist}_s{seed}"
        info = lb.prepare(hist, seed, base / "data")
        rd = base / variant
        over = rn._deep_merge(info["overrides"], {"validation": {"calibration_strategy": variant}})
        key = hashlib.sha256(json.dumps([hist, seed, variant, sha, over], sort_keys=True).encode()).hexdigest()
        res_path = rd / "bench.json"
        if res_path.exists() and json.loads(res_path.read_text(encoding="utf-8")).get("key") == key:
            continue
        rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, 42, over)
        r = rn.run_child("m04", rd, work, ROOT)
        doc = {"key": key, "hist": hist, "seed": seed, "group": group, "variant": variant, "sha": sha,
               "info": info, "result": r}
        res_path.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"h{hist} s{seed} {variant} : {r.get('status')} ({r.get('wall_s')} s) cumul "
              f"{time.perf_counter() - t0:.0f} s", flush=True)


def rows_of(run_dir: Path, report_dir: Path, data_dir: Path) -> pd.DataFrame:
    from src.models import uncertainty
    run, q = lb._load(run_dir / "run.json"), lb._load(run_dir / "quantiles.json")
    tp = pd.read_csv(report_dir / "test_predictions.csv")
    p = tp[(tp["model"] == run["selected"]) & (tp["h"] <= 7) & tp["y_true"].notna() & tp["y_pred"].notna()].copy()
    qq = uncertainty.quantiles(q.get("day"), p["y_pred"].to_numpy(float)) if q.get("day") else {}
    for a in (*LEVELS, 0.5):
        v = qq.get(a)
        p[f"q{a}"] = np.asarray(v, float) if v is not None else np.nan
    hist = pd.concat([pd.read_csv(data_dir / f"{s}.csv") for s in ("train", "validation")], ignore_index=True)
    hist = hist.assign(series_key=hist["store_id"].astype(str) + " / " + hist["product_id"].astype(str))
    zf = hist[hist["quantity"].notna()].groupby("series_key")["quantity"].apply(lambda s: float((s == 0).mean()))
    p["zero_freq"] = p["series_key"].map(zf)
    return p


def judge(p: pd.DataFrame) -> Dict[str, Any]:
    from src.models import uncertainty
    y = p["y_true"].to_numpy(float)
    out: Dict[str, Any] = {"n": int(len(p)), "levels": {}, "classes": {}}
    for a in LEVELS:
        out["levels"][str(a)] = uncertainty.discrete_check(y, p[f"q{a}"].to_numpy(float), a)
    for name, f in ZERO_CLASSES.items():
        sub = p[f(p["zero_freq"].fillna(-1))]
        ys = sub["y_true"].to_numpy(float)
        out["classes"][name] = {"n": int(len(sub)), "levels": {
            str(a): uncertainty.discrete_check(ys, sub[f"q{a}"].to_numpy(float), a) for a in LEVELS}}
    lo, hi, lo95, hi95 = (p[c].to_numpy(float) for c in ("q0.1", "q0.9", "q0.025", "q0.975"))
    ybar = float(np.mean(y)) if len(y) else 0.0
    out["coverage_80_inclusive"] = float(np.mean((y >= lo) & (y <= hi))) if len(y) else None
    out["coverage_95_inclusive"] = float(np.mean((y >= lo95) & (y <= hi95))) if len(y) else None
    out["width_80_mean"] = float(np.mean(hi - lo)) if len(y) else None
    out["width_80_relative"] = (out["width_80_mean"] / ybar) if ybar > 0 else None
    pins = [rn._pinball(y, p[f"q{a}"].to_numpy(float), a) for a in (0.1, 0.5, 0.9)]
    out["pinball_10_50_90"] = float(np.mean(pins)) if all(np.isfinite(pins)) else None
    judged = [v for v in out["levels"].values()] + [v for c in out["classes"].values() for v in c["levels"].values()]
    out["c5d_ok"] = bool(all(v["ok"] is not False for v in judged) and all(v["ok"] is not None
                                                                           for v in out["levels"].values()))
    return out


def _collect(work: Path, seeds) -> Dict[tuple, pd.DataFrame]:
    frames: Dict[tuple, List[pd.DataFrame]] = {}
    for b in sorted(work.glob("h*_s*/*/bench.json")):
        d = lb._load(b)
        if d["seed"] not in seeds:
            continue
        r = d["result"]
        if r.get("status") != "ok":
            raise RuntimeError(f"{b} : {r.get('status')} {r.get('motif')}")
        p = rows_of(Path(r["run_dir"]), Path(r["report_dir"]), b.parent.parent / "data").assign(seed=d["seed"])
        frames.setdefault((d["hist"], d["variant"]), []).append(p)
    return {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}


def analyse(work: Path, group: str, save: Optional[Path], width_ref: Optional[float] = None) -> Dict[str, Any]:
    data = _collect(work, SEEDS[group])
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §4",
                           "sha": lb._sha(), "group": group, "seeds": SEEDS[group], "results": {}}
    for (hist, variant), p in sorted(data.items()):
        doc["results"][f"{hist}/{variant}"] = judge(p)
    if width_ref is None:
        ref = doc["results"].get(f"{LONG_REF}/bloc")
        width_ref = ref["width_80_relative"] if ref else None
    doc["width_reference_365_bloc"] = width_ref
    verdicts = {}
    for hist in SHORT:
        r = doc["results"].get(f"{hist}/anterieur")
        if r is None:
            verdicts[str(hist)] = None
            continue
        w_ok = width_ref is not None and r["width_80_relative"] is not None and \
            r["width_80_relative"] <= WIDTH_FACTOR * width_ref
        verdicts[str(hist)] = {"c5d": r["c5d_ok"], "width": bool(w_ok), "ok": bool(r["c5d_ok"] and w_ok)}
    doc["verdicts"] = verdicts
    doc["group_ok"] = all(v and v["ok"] for v in verdicts.values())
    _save(doc, save)
    print(json.dumps(verdicts, ensure_ascii=False), "->", doc["group_ok"])
    return doc


def explore(work: Path, save: Optional[Path]) -> None:
    data = _collect(work, lb.SEEDS["A"] + lb.SEEDS["B"])
    doc = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §4.2 (exploration, sans décision)",
           "sha": lb._sha(), "seeds": lb.SEEDS,
           "results": {f"{h}/{v}": judge(p) for (h, v), p in sorted(data.items())}}
    _save(doc, save)
    for k, r in doc["results"].items():
        print(k, "C5-D", r["c5d_ok"], {a: (round(v["below"], 3), round(v["at_or_below"], 3), v["ok"])
                                       for a, v in r["levels"].items()})


def _save(doc, save):
    if save:
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str), encoding="utf-8")
        os.replace(tmp, save)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse", "explore"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--group", choices=tuple(SEEDS))
    ap.add_argument("--width-ref", type=float, help="largeur relative 80 %% de référence (365 j, ajustement)")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt")
    save = Path(a.save) if a.save else None
    if a.phase == "produce":
        produce(work, a.group)
    elif a.phase == "analyse":
        analyse(work, a.group, save, a.width_ref)
    else:
        explore(work, save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
