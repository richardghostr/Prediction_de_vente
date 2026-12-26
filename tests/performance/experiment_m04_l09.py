"""Banc M04-L09 : étalonnage de l'incertitude (protocole `docs/module_04/PROTOCOLE_L09.md`).

Phase `produce` (un sous-processus par entreprise de développement, garde-fou RAM) : modèle global LightGBM de
production appris sur le train seul (A) → prévisions des origines de validation (blocs sélection S et
étalonnage C) et du test-dev ; puis A ré-entraîné sur train + validation (B, comme la production) → prévisions
du test-dev. Phase `analyse` : décision sur la validation seulement (étalonner sur S, évaluer sur C), puis
mesures descriptives au test-dev (aucune décision). Jeu final scellé jamais utilisé (graines réservées à L11).

    python -X utf8 tests/performance/experiment_m04_l09.py produce --work %TEMP%/horizon-qa-l09 [--companies court]
    python -X utf8 tests/performance/experiment_m04_l09.py analyse --work %TEMP%/horizon-qa-l09 --save f.json
"""
from __future__ import annotations

import argparse
import json
import math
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

from benchmark_m04_reference import free_gib, model_params, peak_rss_mib, spec_for  # noqa: E402
from experiment_m04_l07 import load  # noqa: E402

OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}
THREADS = 4
MIN_FREE = 2.0                      # Gio libres exigés avant chaque sous-processus (protocole §9)
BUDGET_S = 30 * 60                  # budget indicatif (protocole §9)
H = 7
KEEP = ["series_key", "store_id", "product_id", "origin", "date", "h", "y_true", "y_pred"]
CORE = (0.1, 0.5, 0.9)


# --------------------------------------------------------------------------- phase 1 : prévisions
def produce_child(company: str, out: str) -> int:
    from src.data.demand import classify, to_json
    from src.data.split import rolling_origins
    from src.evaluation.backtest import backtest
    from src.evaluation.protocol import split_origins
    from src.models.global_gbm import GlobalGBMForecaster
    df, _, sp = load(company)
    (t0, t1), (v0, v1), (x0, x1) = sp["train"], sp["validation"], sp["test"]
    spec = spec_for(sp)
    params, hold = model_params("lightgbm", sp)
    m = GlobalGBMForecaster(spec, {**params, "n_jobs": THREADS}, seed=42, inner_holdout_days=hold)
    blocks = split_origins(rolling_origins(v0, v1, 7), H)
    test_origins = rolling_origins(x0, x1, 7)
    cost = {}
    t = time.perf_counter()
    m.fit(df[df["date"] <= t1])
    cost["fit_A_s"] = time.perf_counter() - t
    t = time.perf_counter()
    dv = df[df["date"] <= v1]
    val = backtest(m, dv, [*blocks["selection"], *blocks["calibration"]], H, v1, spec)[KEEP]
    val["block"] = np.where(val["origin"].isin(blocks["calibration"]), "etalonnage", "selection")
    test_a = backtest(m, df, test_origins, H, x1, spec)[KEEP]
    cost["predict_A_s"] = time.perf_counter() - t
    t = time.perf_counter()
    m.refit(dv)                                              # B : comme la production (train + validation)
    cost["fit_B_s"] = time.perf_counter() - t
    t = time.perf_counter()
    test_b = backtest(m, df, test_origins, H, x1, spec)[KEEP]
    cost["predict_B_s"] = time.perf_counter() - t
    prof = to_json(classify(df[df["date"] <= t1], spec.series_cols, spec.date_col, spec.target))["series"]
    res = {"company": company, "val": val, "test_a": test_a, "test_b": test_b, "profiles": prof,
           "blocks": {k: [str(pd.Timestamp(o).date()) for o in blocks[k]] for k in ("selection", "calibration",
                                                                                    "purged")},
           "test_origins": [str(o.date()) for o in test_origins], "cost": {k: round(v, 2) for k, v in cost.items()},
           "peak_rss_mib": peak_rss_mib(),
           "splits": {k: [str(sp[k][0].date()), str(sp[k][1].date())] for k in ("train", "validation", "test")}}
    with open(out, "wb") as fh:
        pickle.dump(res, fh)
    return 0


def produce(work: Path, companies) -> None:
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
    env = {**os.environ, "OMP_NUM_THREADS": str(THREADS), "PYTHONDONTWRITEBYTECODE": "1"}
    t0 = time.perf_counter()
    for c in companies:
        if time.perf_counter() - t0 > BUDGET_S:
            print(f"budget de {BUDGET_S // 60} min dépassé : {c} non produit (non évalué)", flush=True)
            continue
        if free_gib() < MIN_FREE:
            raise SystemExit(f"moins de {MIN_FREE} Gio libres : arrêt")
        t = time.perf_counter()
        r = subprocess.run([sys.executable, "-X", "utf8", __file__, "_child", c, str(work / f"{c}.pkl")], env=env)
        if r.returncode:
            raise SystemExit(f"échec du sous-processus {c}")
        print(f"{c} : {time.perf_counter() - t:.1f} s", flush=True)


# --------------------------------------------------------------------------- phase 2 : analyse
def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def _ev(table, df) -> dict:
    """Mesures compactes d'une table sur un jeu : intervalles, couverture unilatérale, pinball, effectifs."""
    from src.models import uncertainty as U
    e = U.evaluate(table, df)
    if e is None:
        return {"status": "non étalonné"}
    iv = e["intervals"]
    out = {"n": iv["n"], "abstentions": iv["abstentions"],
           "origins": int(df["origin"].nunique()) if "origin" in df else None,
           "pinball_10_50_90": _r(iv.get("pinball_10_50_90")),
           "pinball_all": _r(np.mean([v["pinball"] for k, v in e.items() if k != "intervals" and v])
                             if any(v for k, v in e.items() if k != "intervals") else None)}
    for k in ("50", "80", "95"):
        r = iv.get(k)
        out[f"cov{k}"] = _r(r["coverage"]) if r else None
        out[f"width{k}"] = _r(r["width"], 3) if r else None
        out[f"relwidth{k}"] = _r(r["relative_width"]) if r else None
    out["one_sided"] = {k: _r(v["coverage"]) for k, v in e.items() if k != "intervals" and v}
    d = df.dropna(subset=["y_true", "y_pred"])
    if len(d):
        q = U.quantiles(table, d["y_pred"].to_numpy(float))
        arr = np.vstack([v for v in q.values()])
        ok = ~np.isnan(arr)
        out["finite_ordered_nonneg"] = bool((arr[ok] >= 0).all() and np.isfinite(arr[ok]).all()
                                            and all((np.diff(arr[:, j][ok[:, j]]) >= 0).all()
                                                    for j in range(arr.shape[1])))
        out["crossings_before_rearrangement"] = U.crossings(table, d["y_pred"].to_numpy(float))
    return out


def _per_origin(table, df) -> dict:
    vals = [(_ev(table, g).get("cov80")) for _, g in df.groupby("origin")]
    vals = [v for v in vals if v is not None]
    return {"cov80_min": _r(min(vals)) if vals else None, "cov80_max": _r(max(vals)) if vals else None,
            "origins": len(vals)}


def _levels_status(table) -> dict:
    if not table:
        return {"status": "absent"}
    if "levels" in table and isinstance(table["levels"], dict):
        return {"calibrated": sorted(k for k, v in table["levels"].items() if v), "motifs": table["motifs"],
                "n": table["n"], "origins": table["origins"]}
    return {"calibrated": sorted(table["zero"]), "n": table.get("n")}


def analyse_company(r: dict) -> dict:
    from src.models import uncertainty as U
    val, ta, tb = r["val"], r["test_a"], r["test_b"]
    S, C = val[val["block"] == "selection"], val[val["block"] == "etalonnage"]
    out = {"company": r["company"], "splits": r["splits"], "blocks": r["blocks"], "test_origins": r["test_origins"],
           "cost": r["cost"], "peak_rss_mib": r["peak_rss_mib"], "series": int(val["series_key"].nunique())}
    # --- 1. décision (validation seulement) : étalonner sur S, évaluer sur C
    dec = {}
    fits = (("multiplicative", U.fit_ratio_tables), ("additive", lambda d: U.fit_tables(d, method=U.ADDITIVE)),
            ("multiplicative_corrigee", lambda d: U.fit_tables(d, method=U.RATIO_V2)))
    for name, fit in fits:              # la règle (decide) ne compare que additive et multiplicative
        t = fit(S)
        dec[name] = {"day": _ev(t["day"], C), "week": _ev(t["week"], U.weekly(C)),
                     "levels_day": _levels_status(t["day"])}
    t_add = U.fit_tables(S, method=U.ADDITIVE)["day"]
    dec["additive_by_h"] = {"h1-3": _ev(t_add, C[C["h"] <= 3]), "h4-7": _ev(t_add, C[C["h"] >= 4])}
    out["decision_phase"] = dec
    # --- 2. étalonnage de production (bloc C) ; test-dev descriptif : A (sans ré-entraînement) et B (production)
    prod = {"additive": U.fit_tables(C, method=U.ADDITIVE), "multiplicative": U.fit_ratio_tables(C),
            "multiplicative_corrigee": U.fit_tables(C, method=U.RATIO_V2)}
    desc = {}
    for name, t in prod.items():
        desc[name] = {"levels_day": _levels_status(t["day"]), "levels_week": _levels_status(t["week"]),
                      "A_day": _ev(t["day"], ta), "B_day": _ev(t["day"], tb),
                      "A_week": _ev(t["week"], U.weekly(ta)), "B_week": _ev(t["week"], U.weekly(tb)),
                      "B_day_per_origin": _per_origin(t["day"], tb)}
    # profils (≥ 200 lignes)
    prof = tb["series_key"].map(r["profiles"]).fillna("new")
    for name in ("additive", "multiplicative_corrigee"):
        desc[name]["B_day_by_profile"] = {
            p: _ev(prod[name]["day"], g) for p, g in tb.groupby(prof) if len(g) >= 200}
        desc[name]["B_day_by_h"] = {"h1-3": _ev(prod[name]["day"], tb[tb["h"] <= 3]),
                                    "h4-7": _ev(prod[name]["day"], tb[tb["h"] >= 4])}
    # agrégats : étalonnage direct sur les erreurs agrégées du bloc C, évaluation sur l'agrégat du test-dev (B)
    agg = U.fit_aggregates(C, ["store_id", "product_id"])
    desc["aggregates"] = {}
    for lvl, tables in agg.items():
        t = (tables or {}).get(U.UNKNOWN_UNIT)
        desc["aggregates"][lvl] = {"levels": _levels_status(t),
                                   "B": _ev(t, U.aggregate_errors(tb, lvl, ["store_id", "product_id"])) if t
                                   else {"status": "non étalonné"}}
    # contrôle négatif : étalonnage sur les lignes évaluées elles-mêmes (fuite délibérée, borne optimiste)
    desc["oracle_leak_control"] = _ev(U.fit_tables(tb, method=U.RATIO_V2)["day"], tb)
    out["test_dev_descriptive"] = desc
    return out


def decide(results: list) -> dict:
    votes, detail = 0, {}
    for r in results:
        a, m = r["decision_phase"]["additive"]["day"], r["decision_phase"]["multiplicative"]["day"]
        ok_cov = ok_pin = None
        if a.get("cov80") is not None and m.get("cov80") is not None:
            ok_cov = abs(a["cov80"] - 0.8) <= abs(m["cov80"] - 0.8) + 0.02
        if a.get("pinball_10_50_90") is not None and m.get("pinball_10_50_90") is not None:
            ok_pin = a["pinball_10_50_90"] <= 1.02 * m["pinball_10_50_90"]
        win = bool(ok_cov and ok_pin)
        votes += win
        detail[r["company"]] = {"cov80_additive": a.get("cov80"), "cov80_multiplicative": m.get("cov80"),
                                "pinball_additive": a.get("pinball_10_50_90"),
                                "pinball_multiplicative": m.get("pinball_10_50_90"),
                                "rule_coverage": ok_cov, "rule_pinball": ok_pin, "additive_wins": win}
    gaps = {r["company"]: (lambda b: None if b["h1-3"].get("cov80") is None or b["h4-7"].get("cov80") is None
                           else _r(abs(b["h1-3"]["cov80"] - b["h4-7"]["cov80"])))(r["decision_phase"]["additive_by_h"])
            for r in results}
    complement = sum(1 for g in gaps.values() if g is not None and g > 0.05) >= 2
    return {"rule": "additive si, pour au moins 2 entreprises sur 3 au jour (bloc C de la validation) : "
                    "|cov80 − 0,80| ≤ référence + 0,02 ET pinball(0,1/0,5/0,9) ≤ 1,02 × référence",
            "companies": detail, "votes_additive": votes, "chosen": "additive" if votes >= 2 else "multiplicative",
            "complement_rule": "méthode par tranche d'horizon évaluée seulement si l'écart de cov80 h1-3 / h4-7 "
                               "dépasse 5 points pour au moins 2 entreprises",
            "complement_gaps_cov80": gaps, "complement_evaluated": complement}


def analyse(work: Path, companies) -> dict:
    results = []
    for c in companies:
        p = work / f"{c}.pkl"
        if not p.exists():
            results.append({"company": c, "status": "non produit (non évalué)"})
            continue
        with open(p, "rb") as fh:
            results.append(analyse_company(pickle.load(fh)))
    done = [r for r in results if "decision_phase" in r]
    return {"protocol": "docs/module_04/PROTOCOLE_L09.md", "decision": decide(done), "companies": results,
            "note": "test-dev lu après la décision, en lecture seule, aucune décision ; couverture empirique, "
                    "lignes dépendantes (effectif indépendant ≈ nombre d'origines)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["produce", "analyse", "_child"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--companies", default="court,long,large")
    a = ap.parse_args(argv)
    companies = a.companies.split(",")
    if a.phase == "_child":
        return produce_child(a.args[0], a.args[1])
    t = time.perf_counter()
    if a.phase == "produce":
        produce(a.work, companies)
        print(f"total : {time.perf_counter() - t:.1f} s")
        return 0
    res = analyse(a.work, companies)
    res["seconds"] = round(time.perf_counter() - t, 1)
    text = json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if a.save:
        a.save.write_text(text, encoding="utf-8")
    print(text[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
