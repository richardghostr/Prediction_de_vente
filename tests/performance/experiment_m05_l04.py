"""M05-L04 : rejeu des données de développement L03 dans les quatre politiques (aucun nouveau seuil, aucune
nouvelle graine, aucune campagne d'amélioration).

But : vérifier sur une population entière qu'aucune politique ne contourne la qualification A/B/C et publier la
répartition des issues (commande théorique, aucune commande, quantité incertaine, abstention). Ce n'est **pas** une
mesure de performance des politiques (simulation L07, sélection L08) ni une preuve indépendante (mêmes données que
L03, graines 50510 et 50511).

    python -X utf8 tests/performance/experiment_m05_l04.py [--out docs/module_05/benchmark/m05_l04_developpement.json]

Paramètres de scénario (déclarés, identiques pour toutes les séries) : (s, Q) et (s, S) en révision continue, délai
5 j calendaires (P = 5) ; Q et l'écart S − s = 7 jours de prévision centrale arrondis à l'unité supérieure (un
paramètre déclaré, pas une optimisation : L05) ; (R, S) R = 7, délai 5 (P = 12), ancre = T ; couverture 12 jours.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inventory import contract as C  # noqa: E402
from src.inventory import eligibility as E  # noqa: E402
from src.inventory import policies as POL  # noqa: E402
from src.inventory import position as P  # noqa: E402
from src.inventory import protection as PR  # noqa: E402
from src.inventory.policies import base as BS  # noqa: E402
from tests.performance import experiment_m05_l03 as X  # noqa: E402

T, H, ORG = X.T, X.H, X.ORG


def main(out_path):
    t0 = time.time()
    data = X.generate(np.random.default_rng(X.SEED_SALES))
    preds, central, hist = X.build(data)
    cls_cal = X.classes_at(hist, X.CAL_END - pd.Timedelta(days=1))
    cls_t = X.classes_at(hist, T - pd.Timedelta(days=1))
    groups = {k: c["demande"] for k, c in cls_cal.items()}
    gen = {k: k.split("#")[0] for k in hist}
    th = PR.Thresholds()
    keys = sorted(hist)
    win = {d: PR.disjoint(PR.windows(preds, d), d) for d in (5, 12)}
    snap = pd.DataFrame([{"store_id": "S", "product_id": k, "measure": m, "quantity": "10",
                          "effective_date": str((T - pd.Timedelta(days=1)).date()),
                          "known_at": str((T - pd.Timedelta(days=1)).date()), "unit": "u", "source": "dev",
                          "organization_id": ORG} for k in keys for m in ("final", "disponible")])
    snap = C.validate("stock_snapshot", snap, ORG).frame
    days = pd.date_range(T, periods=H)
    cons = pd.DataFrame([{"organization_id": ORG, "store_id": "S", "product_id": k, "date": d,
                          "quantity": (float(central[k][i]) if central[k] is not None else np.nan), "unit": "u",
                          "issued_at": T - pd.Timedelta(days=1), "version": "dev-l03", "source": "prévision"}
                         for k in keys for i, d in enumerate(days)])
    calr = pd.DataFrame([{"kind": kd, "store_id": "S", "day_status": "ouvert", "effective_date": str(d.date()),
                          "known_at": "2026-12-01", "source": "dev"} for kd in ("ouverture", "livraison")
                         for d in pd.date_range(T, periods=H + 2)])
    calr = C.validate("calendar", calr, ORG).frame
    pr = P.project(T, H, cons, ORG, snapshots=snap, calendars=calr, intraday=P.RECEIPTS_FIRST,
                   max_age_days=th.freshness_days)
    deliv = {d: "ouvert" for d in pd.date_range(T, periods=H + 2)}
    periods = {5: PR.protection_period(T, review=PR.CONTINUOUS, lead_days=5, lead_unit=PR.CALENDAR_DAYS,
                                       delivery_calendar=deliv),
               12: PR.protection_period(T, review=PR.PERIODIC, review_days=X.REVIEW, lead_days=5,
                                        lead_unit=PR.CALENDAR_DAYS, delivery_calendar=deliv)}
    res = {"objet": "rejeu des données de développement L03 dans les politiques L04 (aucune nouvelle graine)",
           "graines": [X.SEED_SALES], "decision": str(T.date()), "seuils_empreinte": th.digest(),
           "parametres": {"sQ_sS": "continue, délai 5 j, Q = écart S − s = ⌈7 × prévision centrale journalière⌉",
                          "RS": "R = 7, délai 5, ancre = date de décision", "couverture": "12 jours"},
           "resultats": {}}
    for lv in X.LEVELS:
        tabs = {d: PR.calibrate(win[d], lv, T, groups=groups, calibration_end=X.CAL_END, thresholds=th)
                for d in (5, 12)}
        ctrls = {d: PR.control(tabs[d], win[d], T, groups=groups, thresholds=th) for d in (5, 12)}
        counts = {}
        bypass = 0
        for k in keys:
            row = pr.series[pr.series["product_id"] == k].iloc[0].to_dict()
            dates, y, st = hist[k]
            m = st != "absent"
            hf = PR.history_flags(dates[m], y[m], st[m], T, th)
            inputs = {}
            for d, per in periods.items():
                cen = None if central[k] is None else float(np.sum(central[k][:d]))
                prot = PR.protect(k, period=per, central={d: cen}, central_kind=PR.MEAN, level=lv,
                                  scoped={d: PR.select_scope(k, groups.get(k), tabs[d], ctrls[d])}, thresholds=th)
                dec = E.qualify(k, projection_row=row, projection_pins=pr.pins, protection=prot, history=hf,
                                profile_classes=cls_t[k], open_orders_known=True, horizon_evaluated=H, thresholds=th)
                inputs[d] = BS.Inputs(k, "S", k, T, pr, per, prot, dec, "u", th)
            daily = None if central[k] is None else float(np.mean(central[k][:7]))
            q = None if daily is None else float(max(1, math.ceil(7 * daily)))
            runs = {POL.REORDER_POINT: (inputs[5], {"service_level": lv, "Q": q, "unit": "u"}),
                    POL.MIN_MAX: (inputs[5], {"service_level": lv, "gap": q, "unit": "u"}),
                    POL.PERIODIC: (inputs[12], {"service_level": lv, "review_days": X.REVIEW,
                                                "review_anchor": str(T.date())}),
                    POL.COVERAGE: (inputs[12], {"cover_days": 12})}
            for name, (x, p) in runs.items():
                r = POL.evaluate(name, x, p)
                if {E.A: 0, E.B: 1, E.C: 2}[r["level"]] < {E.A: 0, E.B: 1, E.C: 2}[x.decision.level] or \
                        (r["level"] == E.C and r["quantity"] is not None):
                    bypass += 1
                c = counts.setdefault(name, {}).setdefault(gen[k], {})
                key = f"{r['level']} / {r['outcome']}"
                c[key] = c.get(key, 0) + 1
                tot = counts[name].setdefault("_total", {})
                tot[key] = tot.get(key, 0) + 1
        res["resultats"][f"tau={lv:.2f}"] = {"contournements": bypass, "issues_par_politique_et_profil": counts}
    res["duree_s"] = round(time.time() - t0, 1)
    text = json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False, sort_keys=True)
    if out_path:
        Path(out_path).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    main(ap.parse_args().out)
