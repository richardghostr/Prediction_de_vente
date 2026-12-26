"""K4 — H-S1 (protocole de la consolidation complémentaire §5) : variables « an dernier » dès 421 jours
d'apprentissage au lieu de 730.

Entreprises synthétiques de 730 jours (profils longs de `m04_synth`, 4 séries par profil), graines de
DÉVELOPPEMENT nouvelles : ajustement 32301-32303, vérification 32401-32403 (aucune graine finale). Deux codes, à
configuration égale : `actuel` (dépôt courant) et `hs1` (export `git archive` du même commit où seule la constante
`YEARLY_MIN_DAYS` passe à 421 ; remplacement vérifié unique). Un sous-processus lourd à la fois (garde-fou de 2 Gio
du runner L11), threads bornés.

    python -X utf8 tests/performance/experiment_m04_k4_yearly.py produce --group ajustement --work %TEMP%/horizon-qa-k4
    python -X utf8 tests/performance/experiment_m04_k4_yearly.py analyse --group ajustement --work ... --save f.json

Mesure principale : celle de L11-BIS (prévision livrée, test de développement, h <= 7, weekly_WAPE, population
commune à toutes les variantes et baselines). Mesure secondaire publiée : tous horizons. Règle d'adoption r1-r4
de L11-BIS §2, sur le groupe d'ajustement ; confirmation r1-r3 sur la vérification.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_m04_l11bis as l11  # noqa: E402
import runner_m04_l11 as rn  # noqa: E402

SEEDS = {"ajustement": (32301, 32302, 32303), "verification": (32401, 32402, 32403)}
HIST = 730
VARIANTS = ("actuel", "hs1")
HS1_DAYS = 421
CONST_OLD = "YEARLY_MIN_DAYS = 2 * 365"
BASELINES = ("weekday_mean", "seasonal_naive", "naive")
THREADS = "4"
OWNER = '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}'


def _sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def hs1_code(work: Path, sha: str) -> Path:
    """Export du commit courant (fichiers suivis seulement) avec la seule constante modifiée."""
    dest = work / f"code-hs1-{sha[:12]}"
    target = dest / "src" / "models" / "global_gbm.py"
    if target.exists():
        return dest
    blob = subprocess.run(["git", "archive", "--format=tar", sha, "src", "configs"], cwd=ROOT,
                          capture_output=True, check=True).stdout
    tmp = dest.with_name(dest.name + ".part")
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(tmp, filter="data")
    p = tmp / "src" / "models" / "global_gbm.py"
    txt = p.read_text(encoding="utf-8")
    if txt.count(CONST_OLD) != 1:
        raise SystemExit(f"constante introuvable ou ambiguë dans global_gbm.py : {CONST_OLD!r}")
    p.write_text(txt.replace(CONST_OLD, f"YEARLY_MIN_DAYS = {HS1_DAYS}"), encoding="utf-8")
    os.replace(tmp, dest)
    return dest


def produce(work: Path, group: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(OWNER, encoding="utf-8")
    sha = _sha()
    codes = {"actuel": ROOT, "hs1": hs1_code(work, sha)}
    t0 = time.perf_counter()
    for seed in SEEDS[group]:
        base = work / f"h{HIST}_s{seed}"
        info = l11.prepare(HIST, seed, base / "data")
        for v in VARIANTS:
            rd = base / v
            key = hashlib.sha256(json.dumps([HIST, seed, v, sha, info["overrides"]], sort_keys=True)
                                 .encode()).hexdigest()
            res_path = rd / "bench.json"
            if res_path.exists() and json.loads(res_path.read_text(encoding="utf-8")).get("key") == key:
                print(f"s{seed} {v} : en cache", flush=True)
                continue
            rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, 42, info["overrides"])
            r = rn.run_child("m04", rd, work, codes[v])
            doc = {"key": key, "hist": HIST, "seed": seed, "variant": v, "sha": sha, "info": info, "result": r}
            res_path.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
            print(f"s{seed} {v} : {r.get('status')} ({r.get('wall_s')} s) cumul {time.perf_counter() - t0:.0f} s",
                  flush=True)


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _gbm_info(run_dir: Path) -> Dict[str, Any]:
    """Variables « an dernier » réellement construites ? Lu sur le candidat LightGBM du run (artefact produit par
    ce banc, jamais un modèle d'un espace)."""
    from src.models.registry import load_model
    m = load_model(run_dir / "candidates" / "lightgbm.pkl")
    return {"yearly": bool(getattr(m, "yearly", False)), "features": len(getattr(m, "columns", []) or [])}


def _measure(seed: int, base: Path) -> Dict[str, Any]:
    _, truth = l11.company(HIST, seed)
    frames, meta = {}, {}
    for v in VARIANTS:
        r = _load(base / v / "bench.json")["result"]
        if r.get("status") != "ok":
            return {"seed": seed, "status": "incomplet", "motif": {v: r.get("motif")}}
        run_dir, rep = Path(r["run_dir"]), Path(r["report_dir"])
        run = _load(run_dir / "run.json")
        tp = l11._keyed(pd.read_csv(rep / "test_predictions.csv"))
        frames[v] = tp[tp["model"] == run["selected"]]
        frames[f"{v}:lightgbm"] = tp[tp["model"] == "lightgbm"]
        if v == "actuel":
            for b in BASELINES:
                frames[b] = tp[tp["model"] == b]
        info = _gbm_info(run_dir)
        meta[v] = {"selected": run["selected"], "yearly": info.get("yearly"), "features": info.get("features"),
                   "train_s": r.get("train_s"), "wall_s": r.get("wall_s"),
                   "peak_rss_tree_mib": r.get("peak_rss_tree_mib")}
    out: Dict[str, Any] = {"seed": seed, "status": "ok", "runs": meta}
    for label, hmax in (("h7", 7), ("tous_h", None)):
        keys = None
        for f in frames.values():
            ff = f[f["y_true"].notna() & f["y_pred"].notna()]
            if hmax:
                ff = ff[ff["h"] <= hmax]
            k = set(rn._key(ff))
            keys = k if keys is None else keys & k
        res: Dict[str, Any] = {"common_rows": len(keys), "global": {}, "profiles": {}}
        for n, f in frames.items():
            ff = f[[x in keys for x in rn._key(f)]]
            res["global"][n] = rn.unit_metrics(ff)
            for prof in sorted(set(truth.values())):
                res["profiles"].setdefault(prof, {})[n] = rn.unit_metrics(ff[ff["series_key"].map(truth) == prof])
        out[label] = res
    return out


def _w(rows: List[Dict[str, Any]], prof: Optional[str], name: str, label: str = "h7") -> Optional[float]:
    vals = []
    for m in rows:
        src = m[label]["global"] if prof is None else m[label]["profiles"].get(prof, {})
        v = (src.get(name) or {}).get("weekly_WAPE")
        if v is None:
            return None
        vals.append(v)
    return float(np.mean(vals)) if vals else None


def decide(rows: List[Dict[str, Any]], label: str = "h7") -> Dict[str, Any]:
    """Règle L11-BIS §2 appliquée à `hs1` contre `actuel` (prévisions livrées)."""
    profs = sorted({p for m in rows for p in m[label]["profiles"]})
    best_b = min(x for x in (_w(rows, "saison_tendance", b, label) for b in BASELINES) if x is not None)
    st = _w(rows, "saison_tendance", "hs1", label)
    st_act = _w(rows, "saison_tendance", "actuel", label)
    others = {p: _w(rows, p, "hs1", label) / _w(rows, p, "actuel", label) - 1
              for p in profs if p != "saison_tendance" and _w(rows, p, "actuel", label)}
    g, g_act = _w(rows, None, "hs1", label), _w(rows, None, "actuel", label)
    per_seed = [m[label]["global"]["hs1"]["weekly_WAPE"] < m[label]["global"]["actuel"]["weekly_WAPE"]
                for m in rows]
    gain = 1 - g / g_act
    r1, r2, r3 = st / best_b <= 1.05, all(x <= 0.02 for x in others.values()), g <= g_act
    r4_reject = gain < 0.01 and not all(per_seed)
    return {"best_baseline_saison_tendance": best_b, "saison_tendance_ratio_hs1": st / best_b,
            "saison_tendance_ratio_actuel": st_act / best_b, "other_profiles_rel": others,
            "worst_other": max(others, key=others.get) if others else None, "global_actuel": g_act,
            "global_hs1": g, "global_gain": gain, "seeds_better": int(sum(per_seed)), "r1": bool(r1),
            "r2": bool(r2), "r3": bool(r3), "r4_reject": bool(r4_reject),
            "passes": bool(r1 and r2 and r3 and not r4_reject), "confirms": bool(r1 and r2 and r3)}


def analyse(work: Path, group: str, save: Optional[Path]) -> Dict[str, Any]:
    rows = [_measure(s, work / f"h{HIST}_s{s}") for s in SEEDS[group]]
    ok = [m for m in rows if m["status"] == "ok"]
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §5",
                           "group": group, "seeds": list(SEEDS[group]), "hist": HIST, "hs1_days": HS1_DAYS,
                           "sha": _sha(), "runs": rows}
    if len(ok) == len(rows):
        doc["decision_h7"] = decide(ok, "h7")
        doc["secondaire_tous_h"] = decide(ok, "tous_h")
    else:
        doc["decision_h7"] = {"motif": "runs incomplets : aucune décision"}
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, save)
    for m in ok:
        print(m["seed"], {v: m["runs"][v]["yearly"] for v in VARIANTS},
              {n: round(m["h7"]["global"][n]["weekly_WAPE"], 4)
               for n in ("actuel", "hs1", "actuel:lightgbm", "hs1:lightgbm")})
    d = doc["decision_h7"]
    if "passes" in d:
        print(f"ST hs1 {d['saison_tendance_ratio_hs1']:.3f} (actuel {d['saison_tendance_ratio_actuel']:.3f}) "
              f"gain {d['global_gain']:+.4f} pire {d['worst_other']} "
              f"{d['other_profiles_rel'].get(d['worst_other'], 0):+.3f} r1={d['r1']} r2={d['r2']} r3={d['r3']} "
              f"rejet4={d['r4_reject']} -> adopte={d['passes']} confirme={d['confirms']}")
    return doc


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse"))
    ap.add_argument("--group", choices=tuple(SEEDS), required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    if a.phase == "produce":
        produce(Path(a.work), a.group)
    else:
        analyse(Path(a.work), a.group, Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
