"""Banc K2 (protocole de la consolidation complémentaire §3) : surveillance évaluée SEMAINE PAR SEMAINE.

Le statut est recalculé chaque semaine pendant 12 semaines après la mise en service (comme à chaque consultation),
au lieu d'une lecture unique après 9 semaines (banc L13). Prévision simulée : moyenne glissante des 8 dernières
semaines observées (`weekday_mean`) ; référence : semaines de test simulées avant la mise en service (8, ou 4 pour
« court »), comme `tracking.reference` ; stock conseillé q90 = prévu × quantile 90 % des rapports réel/prévu de la
référence (banc L13).

Règles comparées : ACTUELLE (`tracking.status`, seuils L13 inchangés) et ACTUELLE + R-DURABLE (`durable`) :
`watch` si les 3 dernières semaines mesurables ont toutes un biais hebdomadaire (prévu − réel) / réel hors de
l'étendue [min, max] des biais des semaines de référence, du même côté, et une prévision cumulée ≥ n_min(0,9) = 50
unités sur ces 3 semaines (sinon : non évaluée). Le biais (prévu − réel) / réel est une transformation monotone
décroissante de l'écart (réel − prévu) / prévu du protocole : « hors de l'étendue, du même côté » est identique.

Lecture des conditions d'adoption (fixée avant mesure) :
1. et 2. faux positifs PROPRES à R-DURABLE (au moins une alerte R-DURABLE en 12 semaines) : « stable » ≤ 5 % à
   4 et 30 séries ; « intermittent » ≤ 10 % à 4 et 30 séries ;
3. règle combinée : détection de « hausse » (×1,5) dans les 8 semaines ≥ 80 % à 30 séries, et à 4 séries pas
   inférieure à la règle actuelle ;
4. règle combinée : faux positifs sur « erratique » au plus 5 points au-dessus de la règle actuelle (4 et 30).
Groupe « ajustement » (graine 32501 + tirage) puis « vérification » (32601 + tirage), 200 tirages chacun.

    python -X utf8 tests/performance/experiment_m04_k2_monitoring.py --group ajustement --save f.json

Amendement §3-bis (H-K2b, ML-54) : `--hk2b` compare la règle ACTUELLE (`tracking.py` au d239c39, relue par git)
et la règle CORRIGÉE (code courant : seuil de biais max(10 % ; 2,5·√(φ̂ / F₄))), mêmes tirages, conditions a-d.

    python -X utf8 tests/performance/experiment_m04_k2_monitoring.py --hk2b --group ajustement --save f.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SEEDS = {"ajustement": 32501, "verification": 32601}
DRAWS = 200
WEEKS = 12
RUN = 3
MIN_UNITS = 50
WEEKDAY = np.array([0.8, 0.9, 1.0, 1.0, 1.1, 1.4, 0.8])
SCENARIOS = ("stable", "erratique", "hausse", "baisse", "hausse_progressive", "court_stable", "court_hausse",
             "intermittent", "intermittent_hausse")
# Consolidation métier, lot C (`PROTOCOLE_CONSOLIDATION_METIER.md` §3) : graines neuves, scénarios descriptifs ajoutés
SIGNAL_SEEDS = {"ajustement": 33101, "verification": 33201}
SIGNAL_SCENARIOS = SCENARIOS + ("rare", "petit_volume")
SIGNAL_BASE_SHA = "67d672c"          # H-K2b telle qu'en service avant le lot C
SIGNAL_CANDIDATE_SHA = "ade7043"     # candidat mesuré (journal 328), non adopté : C-b non tenue, retiré du moteur
ALERTS = ("watch", "degraded")


def durable(weeks: List[Dict[str, Any]], ref: Dict[str, Any]) -> Optional[str]:
    """R-DURABLE : « hausse » ou « baisse » durable, None sinon (y compris non évaluée)."""
    lo, hi = ref.get("bias_week_min"), ref.get("bias_week_max")
    m = [w for w in weeks if w.get("bias_pct") is not None]
    if lo is None or hi is None or len(m) < RUN:
        return None
    last = m[-RUN:]
    if sum(w["forecast"] for w in last) < MIN_UNITS:
        return None
    if all(w["bias_pct"] < lo for w in last):
        return "hausse"              # prévu trop bas : ventes durablement au-dessus
    if all(w["bias_pct"] > hi for w in last):
        return "baisse"
    return None


def _demand(rng, scenario: str, n: int, week: int, lam: np.ndarray) -> np.ndarray:
    if scenario == "rare":                       # lot C : ventes rares (1 jour sur 20), sans changement
        return (rng.random((n, 7)) < 0.05) * (rng.poisson(2, (n, 7)) + 1)
    if scenario == "petit_volume":               # lot C : petits volumes (λ ÷ 20), sans changement
        return rng.poisson(lam / 20)
    if scenario.startswith("intermittent"):
        p = 0.25 * (1.5 if scenario == "intermittent_hausse" and week >= 1 else 1.0)
        return (rng.random((n, 7)) < p) * (rng.poisson(3, (n, 7)) + 1)
    mult = 1.0
    if scenario in ("hausse", "court_hausse") and week >= 1:
        mult = 1.5
    elif scenario == "baisse" and week >= 1:
        mult = 0.6
    elif scenario == "hausse_progressive" and week >= 1:
        mult = 1 + 0.3 * min(week, 6) / 6
    elif scenario == "erratique" and week >= 1:
        mult = rng.uniform(0.3, 1.7, size=(n, 7))
    return rng.poisson(lam * mult)


def simulate(scenario: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    lam = rng.uniform(2, 12, size=(n, 1)) * WEEKDAY
    n_ref = 4 if scenario.startswith("court") else 8
    warm = 8 if not scenario.startswith("court") else 4
    hist = [_demand(rng, scenario, n, 0, lam) for _ in range(warm + n_ref)]

    def forecast(h):
        return np.mean(h[-8:], axis=0)
    ref_w, ratios, biases, ref_tot = [], [], [], []
    for i in range(warm, warm + n_ref):
        f, y = forecast(hist[:i]), hist[i]
        ref_tot.append((float(y.sum()), float(f.sum())))
        if y.sum() > 0:
            ref_w.append(float(np.abs(y.sum(1) - f.sum(1)).sum() / y.sum()))
            biases.append(float((f.sum() - y.sum()) / y.sum()))
        ratios.extend((y.sum(1) / np.maximum(f.sum(1), 1e-9)).tolist())
    r90 = float(np.quantile(ratios, 0.9))
    from src.evaluation import tracking
    phi = tracking.dispersion([{"actual": a, "forecast": f} for a, f in ref_tot])
    ref = {"weekly_WAPE_mean": float(np.mean(ref_w)), "weekly_WAPE_min": float(np.min(ref_w)),
           "weekly_WAPE_max": float(np.max(ref_w)), "bias_pct": 0.0, "n_weeks": len(ref_w),
           "bias_week_min": float(np.min(biases)), "bias_week_max": float(np.max(biases)),
           "bias_dispersion": phi}
    weeks, h = [], list(hist)
    for k in range(1, WEEKS + 1):
        f = forecast(h)
        y = _demand(rng, scenario, n, k, lam)
        ys, fs = y.sum(1), f.sum(1)
        weeks.append({"weekly_WAPE": float(np.abs(ys - fs).sum() / ys.sum()) if ys.sum() > 0 else float("nan"),
                      "actual": float(ys.sum()), "forecast": float(fs.sum()),
                      "bias_pct": float((fs.sum() - ys.sum()) / ys.sum()) if ys.sum() > 0 else None,
                      "stock_coverage": float((ys <= fs * r90).mean()), "stock_coverage_n": int(n)})
        h.append(y)
    return weeks, ref


def first_alerts(weeks, ref):
    """Première semaine d'alerte (1..12) de la règle actuelle, de R-DURABLE seule et de la règle combinée."""
    from src.evaluation import tracking
    cur = dur = None
    for k in range(1, len(weeks) + 1):
        st = tracking.status(weeks[:k], ref)["status"]
        if cur is None and st in ("watch", "degraded"):
            cur = k
        if dur is None and durable(weeks[:k], ref):
            dur = k
    comb = min([x for x in (cur, dur) if x is not None], default=None)
    return {"actuelle": cur, "durable": dur, "combinee": comb}


def summarize(firsts: List[Optional[int]]) -> Dict[str, Any]:
    det = [f for f in firsts if f is not None]
    n = len(firsts)
    return {"any_12": len(det) / n, "by_4": sum(f <= 4 for f in det) / n, "by_8": sum(f <= 8 for f in det) / n,
            "median_delay_weeks": float(np.median(det)) if det else None, "draws": n}


def decide(res: Dict[str, Any]) -> Dict[str, Any]:
    g = res
    c1 = all(g[f"{n}/stable"]["durable"]["any_12"] <= 0.05 for n in (4, 30))
    c2 = all(g[f"{n}/intermittent"]["durable"]["any_12"] <= 0.10 for n in (4, 30))
    c3 = (g["30/hausse"]["combinee"]["by_8"] >= 0.80
          and g["4/hausse"]["combinee"]["by_8"] >= g["4/hausse"]["actuelle"]["by_8"])
    c4 = all(g[f"{n}/erratique"]["combinee"]["any_12"] - g[f"{n}/erratique"]["actuelle"]["any_12"] <= 0.05
             for n in (4, 30))
    return {"c1_stable": c1, "c2_intermittent": c2, "c3_detection": c3, "c4_erratique": c4,
            "adoptable": bool(c1 and c2 and c3 and c4)}


BASE_SHA = "d239c39"


def _base_tracking(sha: str = BASE_SHA):
    src = subprocess.run(["git", "show", f"{sha}:src/evaluation/tracking.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True, encoding="utf-8").stdout
    spec = importlib.util.spec_from_loader(f"tracking_{sha}", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, f"tracking_{sha}", "exec"), mod.__dict__)
    return mod


def run_signal(seed0: int) -> Dict[str, Any]:
    """Lot C : H-K2b (`SIGNAL_BASE_SHA`) contre H-K2b + « signal insuffisant » (`SIGNAL_CANDIDATE_SHA`), mêmes
    semaines, mêmes tirages. Les deux règles sont relues par git : le moteur en service n'est pas modifié."""
    base = _base_tracking(SIGNAL_BASE_SHA)
    tracking = _base_tracking(SIGNAL_CANDIDATE_SHA)
    res: Dict[str, Any] = {}
    for n in (4, 30):
        for sc in SIGNAL_SCENARIOS:
            acc = {"insufficient_8": 0, "insufficient_12": 0, "stable_8_new": 0, "stable_8_hk2b": 0,
                   "no_alert_8": 0, "insufficient_among_no_alert_8": 0, "alert_mismatches": 0,
                   "conditions_8": {"S1": 0, "S2": 0, "S3": 0}, "T_8": []}
            for d in range(DRAWS):
                weeks, ref = simulate(sc, n, seed0 + d)
                for k in range(1, WEEKS + 1):
                    new, old = tracking.status(weeks[:k], ref), base.status(weeks[:k], ref)["status"]
                    if (old in ALERTS or new["status"] in ALERTS) and new["status"] != old:
                        acc["alert_mismatches"] += 1
                    if k in (8, 12) and new["status"] == tracking.INSUFFICIENT:
                        acc[f"insufficient_{k}"] += 1
                    if k == 8:
                        acc["stable_8_new"] += new["status"] == "stable"
                        acc["stable_8_hk2b"] += old == "stable"
                        if new["status"] not in ALERTS:
                            acc["no_alert_8"] += 1
                            acc["insufficient_among_no_alert_8"] += new["status"] == tracking.INSUFFICIENT
                        sig = new.get("signal") or {}
                        for c in sig.get("conditions", []):
                            acc["conditions_8"][c] += 1
                        if sig.get("threshold_T") is not None:
                            acc["T_8"].append(sig["threshold_T"])
            r = {k: (v / DRAWS if k in ("insufficient_8", "insufficient_12", "stable_8_new", "stable_8_hk2b")
                     else v) for k, v in acc.items() if k != "T_8"}
            r["insufficient_among_no_alert_8"] = (acc["insufficient_among_no_alert_8"] / acc["no_alert_8"]
                                                  if acc["no_alert_8"] else None)
            r["T_8_median"] = float(np.median(acc["T_8"])) if acc["T_8"] else None
            res[f"{n}/{sc}"] = r
            print(f"{n:>2} {sc:<20} insuffisant 8s {r['insufficient_8']:.1%} 12s {r['insufficient_12']:.1%} | "
                  f"stable 8s {r['stable_8_new']:.1%} (H-K2b {r['stable_8_hk2b']:.1%}) | parmi sans alerte "
                  f"{r['insufficient_among_no_alert_8']} | T méd. {r['T_8_median']} | écarts d'alerte "
                  f"{r['alert_mismatches']}", flush=True)
    return res


def decide_signal(r: Dict[str, Any]) -> Dict[str, Any]:
    a = r["30/stable"]["insufficient_8"] <= 0.05
    b_vals = {s: r[f"4/{s}"]["insufficient_among_no_alert_8"] for s in ("intermittent", "intermittent_hausse")}
    b = all(v is not None and v >= 0.80 for v in b_vals.values())
    c = all(r[f"30/{s}"]["insufficient_8"] <= 0.05 for s in ("hausse", "baisse"))
    d = all(v["alert_mismatches"] == 0 for v in r.values())
    e = all(r[f"4/{s}"]["stable_8_new"] <= r[f"4/{s}"]["stable_8_hk2b"]
            for s in ("hausse", "baisse", "intermittent_hausse"))
    return {"C-a_stable_30": a, "C-b_intermittent_4": b, "C-b_values": b_vals, "C-c_derive_30": c,
            "C-d_alertes_identiques": d, "C-e_stable_a_tort": e, "adoptable": bool(a and b and c and d and e)}


def _first(mod, weeks, ref):
    for k in range(1, len(weeks) + 1):
        if mod.status(weeks[:k], ref)["status"] in ("watch", "degraded"):
            return k
    return None


def decide_hk2b(r: Dict[str, Any]) -> Dict[str, Any]:
    ns = (4, 30)
    a = all(r[f"{n}/intermittent"]["corrigee"]["any_12"] <= 0.5 * r[f"{n}/intermittent"]["actuelle"]["any_12"]
            for n in ns)
    b = all(r[f"{n}/{s}"]["corrigee"]["any_12"] - r[f"{n}/{s}"]["actuelle"]["any_12"] <= 0.01
            for n in ns for s in ("stable", "court_stable"))
    c = all(r[f"{n}/{s}"]["corrigee"]["by_8"] >= r[f"{n}/{s}"]["actuelle"]["by_8"] - 0.02
            for n in ns for s in ("hausse", "baisse", "court_hausse"))
    d = all(r[f"{n}/hausse_progressive"]["corrigee"]["by_8"] >= r[f"{n}/hausse_progressive"]["actuelle"]["by_8"] - 0.05
            for n in ns)
    disc = {f"{n}/{v}": r[f"{n}/intermittent_hausse"][v]["by_8"] - r[f"{n}/intermittent"][v]["any_12"]
            for n in ns for v in ("actuelle", "corrigee")}
    return {"a_intermittent": a, "b_stable": b, "c_detection": c, "d_progressive": d,
            "discrimination_intermittent": disc, "adoptable": bool(a and b and c and d)}


def run_hk2b(seed0: int) -> Dict[str, Any]:
    from src.evaluation import tracking
    base = _base_tracking()
    res: Dict[str, Any] = {}
    for n in (4, 30):
        for sc in SCENARIOS:
            fa = {"actuelle": [], "corrigee": []}
            for d in range(DRAWS):
                weeks, ref = simulate(sc, n, seed0 + d)
                fa["actuelle"].append(_first(base, weeks, ref))
                fa["corrigee"].append(_first(tracking, weeks, ref))
            res[f"{n}/{sc}"] = {k: summarize(v) for k, v in fa.items()}
            r = res[f"{n}/{sc}"]
            print(f"{n:>2} {sc:<20} " + " | ".join(
                f"{k} 12s {v['any_12']:.1%} 8s {v['by_8']:.1%} délai {v['median_delay_weeks']}"
                for k, v in r.items()), flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=tuple(SEEDS), required=True)
    ap.add_argument("--hk2b", action="store_true")
    ap.add_argument("--signal", action="store_true", help="lot C : statut « signal insuffisant »")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    if a.signal:
        out = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_METIER.md §3", "group": a.group,
               "seed0": SIGNAL_SEEDS[a.group], "draws": DRAWS, "weeks": WEEKS, "base_sha": SIGNAL_BASE_SHA,
               "candidate_sha": SIGNAL_CANDIDATE_SHA,
               "results": run_signal(SIGNAL_SEEDS[a.group])}
        out["decision"] = decide_signal(out["results"])
        print(out["decision"])
        if a.save:
            tmp = Path(a.save).with_name(Path(a.save).name + ".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
            os.replace(tmp, a.save)
        return 0
    if a.hk2b:
        out = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §3-bis", "group": a.group,
               "seed0": SEEDS[a.group], "draws": DRAWS, "weeks": WEEKS, "base_sha": BASE_SHA,
               "results": run_hk2b(SEEDS[a.group])}
        out["decision"] = decide_hk2b(out["results"])
        print(out["decision"])
        if a.save:
            tmp = Path(a.save).with_name(Path(a.save).name + ".tmp")
            tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
            os.replace(tmp, a.save)
        return 0
    seed0 = SEEDS[a.group]
    out: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §3",
                           "group": a.group, "seed0": seed0, "draws": DRAWS, "weeks": WEEKS, "results": {}}
    for n in (4, 30):
        for sc in SCENARIOS:
            fa = [first_alerts(*simulate(sc, n, seed0 + d)) for d in range(DRAWS)]
            r = {k: summarize([f[k] for f in fa]) for k in ("actuelle", "durable", "combinee")}
            out["results"][f"{n}/{sc}"] = r
            print(f"{n:>2} {sc:<20} " + " | ".join(
                f"{k} 12s {v['any_12']:.1%} 4s {v['by_4']:.1%} 8s {v['by_8']:.1%} délai {v['median_delay_weeks']}"
                for k, v in r.items()), flush=True)
    out["decision"] = decide(out["results"])
    print(out["decision"])
    if a.save:
        tmp = Path(a.save).with_name(Path(a.save).name + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        os.replace(tmp, a.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
