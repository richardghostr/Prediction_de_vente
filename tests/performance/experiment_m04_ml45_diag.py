"""Diagnostic ML-45 (décision du propriétaire du 26/12/2026) : pourquoi la bande 80 % « court » couvre trop.

Données : prédictions de DÉVELOPPEMENT de la variante `anterieur` (L11-BIS), historiques 160 et 180 jours, graines
A et B de `experiment_m04_l11bis.SEEDS` (déjà consultées, aucune graine nouvelle). Les runs sont régénérés sur le
code courant (le dossier de L11-BIS a été nettoyé), même configuration, même graine ; l'écart à la couverture
publiée par L11-BIS (au 5bf93a6) est publié, jamais masqué. Aucun jeu final n'est lu.

Lignes : `test_predictions.csv`, modèle retenu, h ≤ 7, réel et prévision renseignés (= `interval_metrics`).
Bornes : `uncertainty.quantiles(table « day », y_pred)`, niveaux 0,1 et 0,9. Chaque ligne est classée une fois :

- `deux_bornes` : les deux bornes coïncident et le réel est dessus (compté une seule fois) ;
- `borne_basse` / `borne_haute` : réel égal à la borne (|écart| ≤ 1e-9 unité) ;
- `interieur_strict` ; `sous` ; `au_dessus`.

Couverture officielle INCLUSIVE = intérieur strict + bornes (contrôlée égale à `interval_metrics`) ; couverture
stricte = intérieur strict seulement (lecture, jamais critère). Ventilations : origine de test (rang), niveau prévu
(`y_pred` : [0, 1), [1, 3), [3, 10), ≥ 10 unités), fréquence des zéros de la série sur train + validation (avant
toute origine de test : 0, ]0 ; 0,1], ]0,1 ; 0,3], > 0,3). Cellule de moins de 50 lignes (n_min(0,9)) : publiée et
marquée « effectif insuffisant », jamais lue. Largeur 80 % en unités (moyenne, médiane, relative au réel moyen),
pinball 0,1 / 0,5 / 0,9 et moyenne.

RÈGLES DE LECTURE (fixées avant toute mesure ; appliquées au cumul, puis à A et à B séparément) :

- D « valeurs discrètes » : couverture inclusive > 85 %, couverture stricte ≤ 85 % et part sur les bornes ≥ 3 pts ;
- S « erreur asymétrique » : |sous − au_dessus| ≥ 5 pts au cumul, même signe dans ≥ 10 des 12 runs (≥ 5 sur 6
  par groupe) ;
- L « fourchettes trop larges » : couverture stricte > 85 %, sous < 10 % et au_dessus < 10 % (les deux queues sous
  leur valeur nominale), S non vérifiée ;
- « ne permet pas de trancher » : aucune règle vérifiée, ou A et B ne vérifient pas les mêmes règles.

Conséquence pré-enregistrée : D seule → l'excès vient des valeurs discrètes sous une couverture inclusive ; aucune
variante d'étalonnage n'est justifiée (resserrer sous la masse des zéros rendrait la borne basse fausse) et la
limite produit est publiée. S ou L → UNE variante peut être proposée, pré-enregistrée avant toute mesure.

    python -X utf8 tests/performance/experiment_m04_ml45_diag.py produce --work %TEMP%/horizon-qa-ml45diag
    python -X utf8 tests/performance/experiment_m04_ml45_diag.py analyse --work %TEMP%/horizon-qa-ml45diag --save f.json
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
HISTS = (160, 180)
VARIANT = "anterieur"
TOL = 1e-9
LEVEL_BINS = (0.0, 1.0, 3.0, 10.0, np.inf)
ZERO_BINS = (-np.inf, 0.0, 0.1, 0.3, np.inf)          # 0 | ]0 ; 0,1] | ]0,1 ; 0,3] | > 0,3
MIN_CELL = 50
CLASSES = ("interieur_strict", "borne_basse", "borne_haute", "deux_bornes", "sous", "au_dessus")
THRESH = {"cov_max": 0.85, "ties_min": 0.03, "asym_min": 0.05, "tail_nominal": 0.10}
# couverture 80 % publiée par L11-BIS (variante anterieur, 5bf93a6), pour le contrôle de reproduction
PUBLISHED_COV80 = {(160, 30101): 0.8973214285714286, (160, 30102): 0.9040178571428571,
                   (160, 30103): 0.8459821428571429, (160, 30201): 0.8370535714285714,
                   (160, 30202): 0.8482142857142857, (160, 30203): 0.8995535714285714,
                   (180, 30101): 0.8683035714285714, (180, 30102): 0.8169642857142857,
                   (180, 30103): 0.8415178571428571, (180, 30201): 0.8816964285714286,
                   (180, 30202): 0.890625, (180, 30203): 0.8928571428571429}


def produce(work: Path) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = lb.THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(lb.OWNER, encoding="utf-8")
    sha = lb._sha()
    t0 = time.perf_counter()
    for hist in HISTS:
        for g in ("A", "B"):
            for seed in lb.SEEDS[g]:
                base = work / f"h{hist}_s{seed}"
                info = lb.prepare(hist, seed, base / "data")
                rd = base / VARIANT
                over = rn._deep_merge(info["overrides"], {"validation": {"calibration_strategy": VARIANT}})
                key = hashlib.sha256(json.dumps([hist, seed, VARIANT, sha, over], sort_keys=True).encode()).hexdigest()
                res_path = rd / "bench.json"
                if res_path.exists() and json.loads(res_path.read_text(encoding="utf-8")).get("key") == key:
                    continue
                rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, 42, over)
                r = rn.run_child("m04", rd, work, ROOT)
                doc = {"key": key, "hist": hist, "seed": seed, "group": g, "variant": VARIANT, "sha": sha,
                       "info": info, "result": r}
                res_path.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
                print(f"h{hist} s{seed} : {r.get('status')} ({r.get('wall_s')} s) cumul "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)


def classify(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    on_lo, on_hi = np.abs(y - lo) <= TOL, np.abs(y - hi) <= TOL
    both = on_lo & on_hi
    out = np.where(y < lo, "sous", np.where(y > hi, "au_dessus", "interieur_strict")).astype(object)
    out[on_lo & ~both] = "borne_basse"
    out[on_hi & ~both] = "borne_haute"
    out[both] = "deux_bornes"
    return out


def rows_of(run_dir: Path, report_dir: Path, data_dir: Path) -> pd.DataFrame:
    from src.models import uncertainty
    run, q = lb._load(run_dir / "run.json"), lb._load(run_dir / "quantiles.json")
    tp = pd.read_csv(report_dir / "test_predictions.csv")
    p = tp[(tp["model"] == run["selected"]) & (tp["h"] <= 7) & tp["y_true"].notna() & tp["y_pred"].notna()].copy()
    qq = uncertainty.quantiles(q.get("day"), p["y_pred"].to_numpy(float)) if q.get("day") else {}
    if qq.get(0.1) is None or qq.get(0.9) is None:
        raise RuntimeError(f"{run_dir} : bande 80 % non étalonnée (abstention)")
    p["lo"], p["q50"], p["hi"] = qq[0.1], qq[0.5], qq[0.9]
    p["classe"] = classify(p["y_true"].to_numpy(float), p["lo"].to_numpy(float), p["hi"].to_numpy(float))
    hist = pd.concat([pd.read_csv(data_dir / f"{s}.csv") for s in ("train", "validation")], ignore_index=True)
    hist = hist.assign(series_key=hist["store_id"].astype(str) + " / " + hist["product_id"].astype(str))
    zf = hist[hist["quantity"].notna()].groupby("series_key")["quantity"].apply(lambda s: float((s == 0).mean()))
    p["zero_freq"] = p["series_key"].map(zf)
    order = {o: i + 1 for i, o in enumerate(sorted(p["origin"].unique()))}
    p["origine"] = p["origin"].map(order)
    p["niveau"] = pd.cut(p["y_pred"], LEVEL_BINS, right=False,
                         labels=["[0;1)", "[1;3)", "[3;10)", ">=10"]).astype(str)
    p["zeros"] = pd.cut(p["zero_freq"], ZERO_BINS, labels=["0", "]0;0,1]", "]0,1;0,3]", ">0,3"]).astype(str)
    return p


def shares(p: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(p))
    if not n:
        return {"n": 0}
    vc = p["classe"].value_counts()
    s = {c: float(vc.get(c, 0)) / n for c in CLASSES}
    y, lo, hi = (p[c].to_numpy(float) for c in ("y_true", "lo", "hi"))
    w = hi - lo
    ybar = float(y.mean())
    out = {"n": n, **s, "cov_inclusive": s["interieur_strict"] + s["borne_basse"] + s["borne_haute"]
           + s["deux_bornes"], "cov_stricte": s["interieur_strict"],
           "bornes": s["borne_basse"] + s["borne_haute"] + s["deux_bornes"],
           "largeur_moy": float(w.mean()), "largeur_med": float(np.median(w)),
           "largeur_rel": (float(w.mean()) / ybar) if ybar > 0 else None,
           "zeros_reels": float((y == 0).mean()), "borne_basse_nulle": float((lo <= TOL).mean())}
    pin = {str(a): float(rn._pinball(y, p[c].to_numpy(float), a)) for a, c in ((0.1, "lo"), (0.5, "q50"), (0.9, "hi"))}
    out["pinball"] = {**pin, "moyenne": float(np.mean(list(pin.values())))}
    if n < MIN_CELL:
        out["motif"] = f"effectif insuffisant (< {MIN_CELL} lignes) : publié, non lu"
    return out


def verdict(runs: List[Dict[str, Any]], pooled: Dict[str, Any]) -> Dict[str, Any]:
    t = THRESH
    signs = [np.sign(r["global"]["sous"] - r["global"]["au_dessus"]) for r in runs]
    need = len(runs) - max(1, len(runs) // 6)                      # 10 sur 12, 5 sur 6
    pooled_sign = np.sign(pooled["sous"] - pooled["au_dessus"])
    same = int(sum(1 for s in signs if s == pooled_sign and s != 0))
    D = pooled["cov_inclusive"] > t["cov_max"] and pooled["cov_stricte"] <= t["cov_max"] \
        and pooled["bornes"] >= t["ties_min"]
    S = abs(pooled["sous"] - pooled["au_dessus"]) >= t["asym_min"] and same >= need
    L = pooled["cov_stricte"] > t["cov_max"] and pooled["sous"] < t["tail_nominal"] \
        and pooled["au_dessus"] < t["tail_nominal"] and not S
    return {"D": bool(D), "S": bool(S), "L": bool(L), "runs_meme_signe": same, "requis": need,
            "regles": [k for k, v in (("D", D), ("S", S), ("L", L)) if v]}


def analyse(work: Path, save: Optional[Path]) -> Dict[str, Any]:
    runs, frames = [], []
    for b in sorted(work.glob(f"h*_s*/{VARIANT}/bench.json")):
        d = lb._load(b)
        r = d["result"]
        if r.get("status") != "ok":
            raise RuntimeError(f"{b} : {r.get('status')} {r.get('motif')}")
        run_dir, report_dir = Path(r["run_dir"]), Path(r["report_dir"])
        p = rows_of(run_dir, report_dir, b.parent.parent / "data")
        p = p.assign(hist=d["hist"], seed=d["seed"], group=d["group"])
        official = lb.interval_metrics(run_dir, report_dir)["intervals"]["80"]["coverage"]
        g = shares(p)
        if abs(g["cov_inclusive"] - official) > 1e-12:
            raise RuntimeError(f"{b} : couverture inclusive {g['cov_inclusive']} ≠ officielle {official}")
        pub = PUBLISHED_COV80.get((d["hist"], d["seed"]))
        runs.append({"hist": d["hist"], "seed": d["seed"], "group": d["group"], "sha": d["sha"],
                     "selected": lb._load(run_dir / "run.json")["selected"], "global": g,
                     "cov80_publiee_l11bis": pub, "ecart_reproduction": (g["cov_inclusive"] - pub) if pub else None})
        frames.append(p)
    allp = pd.concat(frames, ignore_index=True)
    doc: Dict[str, Any] = {"mission": "décision du propriétaire du 26/12/2026, ML-45 diagnostic",
                           "sha": lb._sha(), "variant": VARIANT, "hists": list(HISTS), "seeds": lb.SEEDS,
                           "tolerance_unite": TOL, "seuils": THRESH, "runs": runs, "groupes": {}}
    parts = [("cumul", allp, runs)] + [(g, allp[allp["group"] == g], [r for r in runs if r["group"] == g])
                                       for g in ("A", "B")]
    for name, sub, rr in parts:
        pooled = shares(sub)
        doc["groupes"][name] = {
            "global": pooled, "verdict": verdict(rr, pooled),
            "par_historique": {str(h): shares(sub[sub["hist"] == h]) for h in HISTS},
            "par_origine": {str(o): shares(sub[sub["origine"] == o]) for o in sorted(sub["origine"].unique())},
            "par_niveau": {k: shares(sub[sub["niveau"] == k]) for k in ("[0;1)", "[1;3)", "[3;10)", ">=10")},
            "par_zeros": {k: shares(sub[sub["zeros"] == k]) for k in ("0", "]0;0,1]", "]0,1;0,3]", ">0,3")}}
    va, vb = doc["groupes"]["A"]["verdict"]["regles"], doc["groupes"]["B"]["verdict"]["regles"]
    vc = doc["groupes"]["cumul"]["verdict"]["regles"]
    doc["conclusion"] = ("ne permet pas de trancher" if (not vc or set(va) != set(vb)) else "+".join(vc))
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, save)
    print(f"{len(runs)} runs ; règles cumul {vc}, A {va}, B {vb} -> {doc['conclusion']}")
    return doc


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt")
    if a.phase == "produce":
        produce(work)
    else:
        analyse(work, Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
