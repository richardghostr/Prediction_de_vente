"""M04-L13 : fausses alertes et détection de la règle de suivi, avant (3b5319f) et après ML-51.

Règle d'évaluation fixée AVANT exécution (RAPPORT_L13 §3) : 200 tirages par scénario et par taille, graine
31301 + tirage ; 4 séries (taille de la simulation d'origine, methodology.md §11) et 30 séries.
- « stable » : mêmes lois qu'à la référence → toute alerte est fausse ;
- « erratique » : ventes × U(0,3 ; 1,7) ; « hausse » : ventes × 1,5 à partir de la semaine 1 ; « baisse » × 0,6.
Prévision = moyenne par jour de semaine des 8 semaines précédant l'origine (`weekday_mean`), quantile 90 % de la
semaine = prévision × quantile 0,9 du rapport réel / prévu des semaines de référence (même règle pour les deux
versions). Aucune donnée réelle ; aucune graine des jeux finaux.

    python -X utf8 tests/performance/experiment_m04_l13_alerts.py [--save f.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SEED0 = 31301
DRAWS = 200
WEEKS_REF, WEEKS_TRACK = 8, 9


def _old_tracking():
    src = subprocess.run(["git", "show", "3b5319f:src/evaluation/tracking.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True, encoding="utf-8").stdout
    spec = importlib.util.spec_from_loader("tracking_avant_l13", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, "tracking_avant_l13", "exec"), mod.__dict__)
    return mod


def _week_rows(rng, lam, mult, n_series):
    """Ventes d'une semaine (n_series × 7) et prévision weekday_mean (moyenne de 8 semaines déjà vues)."""
    y = rng.poisson(lam * mult(rng, n_series))
    return y


def simulate(scenario: str, n_series: int, draw: int):
    rng = np.random.default_rng(SEED0 + draw)
    lam = rng.uniform(2, 12, size=(n_series, 1)) * np.array([0.8, 0.9, 1.0, 1.0, 1.1, 1.4, 0.8])
    hist = [rng.poisson(lam) for _ in range(8 + WEEKS_REF)]
    mults = {"stable": lambda r, n: 1.0,
             "erratique": lambda r, n: r.uniform(0.3, 1.7, size=(n, 7)),
             "hausse": lambda r, n: 1.5, "baisse": lambda r, n: 0.6}

    def forecast(h):
        return np.mean(h[-8:], axis=0)
    ref_w, ratios = [], []
    for i in range(8, 8 + WEEKS_REF):
        f = forecast(hist[:i])
        y = hist[i]
        ref_w.append(float(np.abs(y.sum(1) - f.sum(1)).sum() / y.sum()))
        ratios.extend((y.sum(1) / np.maximum(f.sum(1), 1e-9)).tolist())
    r90 = float(np.quantile(ratios, 0.9))
    ref = {"weekly_WAPE_mean": float(np.mean(ref_w)), "weekly_WAPE_min": float(np.min(ref_w)),
           "weekly_WAPE_max": float(np.max(ref_w)), "bias_pct": 0.0, "n_weeks": WEEKS_REF}
    weeks = []
    h = list(hist)
    for _ in range(WEEKS_TRACK):
        f = forecast(h)
        y = rng.poisson(lam * mults["stable" if scenario == "stable" else scenario](rng, n_series))
        ys, fs = y.sum(1), f.sum(1)
        q90 = fs * r90
        weeks.append({"weekly_WAPE": float(np.abs(ys - fs).sum() / ys.sum()) if ys.sum() > 0 else float("nan"),
                      "actual": float(ys.sum()), "forecast": float(fs.sum()),
                      "stock_coverage": float((ys <= q90).mean()), "stock_coverage_n": int(n_series)})
        h.append(y)
    return weeks, ref


def main(argv=None) -> int:
    from src.evaluation import tracking as new
    old = _old_tracking()
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    out = {"protocol": __doc__.split("\n\n")[1], "draws": DRAWS, "seed0": SEED0, "results": {}}
    for n in (4, 30):
        for sc in ("stable", "erratique", "hausse", "baisse"):
            cnt = {v: {"stable": 0, "watch": 0, "degraded": 0, "unknown": 0} for v in ("avant", "apres")}
            cov_reason = {"avant": 0, "apres": 0}
            for d in range(DRAWS):
                weeks, ref = simulate(sc, n, d)
                for v, mod in (("avant", old), ("apres", new)):
                    st = mod.status(weeks, ref)
                    cnt[v][st["status"]] = cnt[v].get(st["status"], 0) + 1
                    cov_reason[v] += any("stock" in r for r in st["reasons"])
            out["results"][f"{n}_series/{sc}"] = {
                v: {"alert_rate": (cnt[v]["watch"] + cnt[v]["degraded"]) / DRAWS,
                    "degraded_rate": cnt[v]["degraded"] / DRAWS, "coverage_alerts": cov_reason[v] / DRAWS,
                    "counts": cnt[v]} for v in ("avant", "apres")}
            r = out["results"][f"{n}_series/{sc}"]
            print(f"{n:>2} séries {sc:<9} alertes avant {r['avant']['alert_rate']:.1%} après {r['apres']['alert_rate']:.1%}"
                  f" | « dégradée » {r['avant']['degraded_rate']:.1%} / {r['apres']['degraded_rate']:.1%}"
                  f" | couverture {r['avant']['coverage_alerts']:.1%} / {r['apres']['coverage_alerts']:.1%}")
    if a.save:
        Path(a.save).write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
