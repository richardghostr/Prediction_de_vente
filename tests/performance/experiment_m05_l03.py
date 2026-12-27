"""Mesure de développement M05-L03 : couverture des quantiles de protection par profil et parts A/B/C.

Protocole pré-enregistré : `docs/module_05/CONTRAT_PROTECTION.md` §7 (commit `3204afd`, publié avant cette mesure).
Données synthétiques seulement, graines de développement M05 50510 (ventes) et 50511 (délais). Aucun entraînement,
aucune donnée réelle ni finale. La prévision est une prévision simple de développement (moyenne des 28 derniers jours
observés non censurés × facteurs de jour de semaine sur 84 jours), émise à chaque origine avec le passé seulement :
la mesure éprouve l'étalonnage et les règles, pas la qualité du modèle M04.

    python -X utf8 tests/performance/experiment_m05_l03.py [--out docs/module_05/benchmark/m05_l03_developpement.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forecasting import profile as M04P  # noqa: E402
from src.inventory import contract as C  # noqa: E402
from src.inventory import eligibility as E  # noqa: E402
from src.inventory import position as P  # noqa: E402
from src.inventory import protection as PR  # noqa: E402

SEED_SALES, SEED_LEAD = 50510, 50511
T = pd.Timestamp("2026-12-10")
N_DAYS, N_SERIES, H = 1092, 30, 14
CAL_END = T - pd.Timedelta(days=365)
LEVELS = (0.90, 0.95)
DURATIONS = (5, 12)
VAR_LEADS = (3, 4, 5, 6, 7)
REVIEW = 7
ORG = "org-dev"
PRE_REGISTRATION = "3204afd"
# Règle initiale (pré-enregistrée) : résultats archivés dans m05_l03_developpement_regle_initiale.json. Ce fichier
# applique en plus le durcissement D-M05-28 (dispersion par série bloquante), décidé après la mesure initiale.


def _weekday(n):
    return np.array([0.8, 0.9, 1.0, 1.0, 1.2, 1.5, 0.6])[(np.arange(n) + T.dayofweek - N_DAYS) % 7]


def generate(rng):
    """profil → liste de (ventes observées, statut) sur N_DAYS jours se terminant à T − 1."""
    n = N_DAYS
    doy = np.arange(n) * 2 * np.pi / 365.0
    out = {}
    for prof in ("regulier", "saisonnier", "saisonnier_tendance", "faible_volume", "commandes_rares", "correle",
                 "z1_reprise", "historique_court", "censure_forte"):
        series = []
        for s in range(N_SERIES):
            st = np.array(["observed"] * n, dtype=object)
            if prof == "regulier":
                y = rng.poisson(20.0, n).astype(float)
            elif prof in ("saisonnier", "saisonnier_tendance"):
                mu = 10.0 * _weekday(n) * (1 + 0.3 * np.sin(doy + s))
                if prof == "saisonnier_tendance":
                    mu = mu * (1 + 0.4 * np.arange(n) / 365.0)
                y = rng.poisson(mu).astype(float)
            elif prof == "faible_volume":
                y = rng.poisson(0.5, n).astype(float)
            elif prof == "commandes_rares":
                y = (rng.random(n) < 0.03) * 40.0
            elif prof == "correle":
                shock = np.repeat(np.exp(0.4 * rng.standard_normal(n // 7 + 1) - 0.08), 7)[:n]
                y = rng.poisson(8.0 * shock).astype(float)
            elif prof == "z1_reprise":
                y = rng.poisson(5.0, n).astype(float)
                y[n - 120:n - 30] = 0.0
                if s % 2:
                    y[n - 30:] = 0.0
            elif prof == "historique_court":
                y = rng.poisson(10.0, n).astype(float)
                y[:n - 150] = np.nan
                st[:n - 150] = "absent"
            else:                                            # censure forte : ruptures ≈ 10 % des jours
                y = rng.poisson(15.0, n).astype(float)
                out_days = np.zeros(n, bool)
                i = 0
                while i < n:
                    if rng.random() < 0.03:
                        k = int(rng.geometric(0.3))
                        out_days[i:i + k] = True
                        i += k
                    i += 1
                y = np.where(out_days, np.floor(y * rng.random(n) * 0.3), y)
                st[out_days] = "stockout"
            st[(st == "observed") & (y == 0)] = "explicit_zero"
            series.append((y, st))
        out[prof] = series
    return out


def forecast(y, st, o, horizon):
    """Prévision émise au soir du jour d'indice o (passé ≤ o seulement) pour les jours o + 1 … o + horizon."""
    ok = (st[:o + 1] != "stockout") & ~np.isnan(y[:o + 1]) & (st[:o + 1] != "absent")
    idx = np.flatnonzero(ok)
    last28 = idx[idx > o - 28]
    if len(last28) < 14:
        return None
    m = float(y[last28].mean())
    w84 = idx[idx > o - 84]
    dow = (w84 + T.dayofweek - N_DAYS) % 7
    base = y[w84].mean()
    fac = np.ones(7)
    if base > 0:
        for d in range(7):
            sel = y[w84][dow == d]
            if len(sel) >= 6:
                fac[d] = sel.mean() / base
    days = np.arange(o + 1, o + 1 + horizon)
    return m * fac[(days + T.dayofweek - N_DAYS) % 7]


def build(data):
    dates = pd.date_range(T - pd.Timedelta(days=N_DAYS), periods=N_DAYS)
    rows, central, hist = [], {}, {}
    for prof, series in data.items():
        for s, (y, st) in enumerate(series):
            key = f"{prof}#{s:02d}"
            hist[key] = (dates, y, st)
            for o in range(27, N_DAYS - H, 7):
                f = forecast(y, st, o, H)
                if f is None:
                    continue
                for h in range(1, H + 1):
                    rows.append((key, dates[o], h, y[o + h], f[h - 1], st[o + h] == "stockout"))
            central[key] = forecast(y, st, N_DAYS - 1, H)
    preds = pd.DataFrame(rows, columns=["series_key", "origin", "h", "y_true", "y_pred", "censored"])
    return preds, central, hist


def classes_at(hist, origin):
    out = {}
    for key, (dates, y, st) in hist.items():
        m = (dates <= origin) & (st != "absent")
        if not m.any():                                  # série pas encore commencée : classe explicite, jamais omise
            out[key] = {"historique": "insuffisant", "demande": "indetermine"}
            continue
        yy = np.where(st[m] == "stockout", np.nan, y[m])
        p = M04P.profile_series(dates[m].to_numpy(), yy, st[m], origin)
        out[key] = p["classes"]
    return out


def diag(w, tb, groups, gen, lv):
    """Diagnostic seulement (le profil généré est inconnu en réalité) : couverture de contrôle de chaque profil
    généré sous le quantile de son groupe M04."""
    c = w[(w["origin"] >= CAL_END) & (w["last_day"] < T) & (w["p_cum"] > 0)]
    out = {}
    for prof in sorted(set(gen.values())):
        sub = c[c["series_key"].map(gen) == prof]
        rq = sub["series_key"].map(lambda k: (tb["groups"].get(groups.get(k)) or {}).get("ratio_quantile"))
        ok = rq.notna()
        if not ok.any():
            out[prof] = {"n": 0, "couverture": None}
            continue
        y, q = sub.loc[ok, "y_cum"].to_numpy(float), (sub.loc[ok, "p_cum"] * rq[ok].astype(float)).to_numpy()
        out[prof] = {"n": int(ok.sum()), "couverture": float(np.mean(y <= q + 1e-9))}
    return out


def strip(tb):
    return {k: v for k, v in tb.items() if k != "ratios"}


def main(out_path):
    t0 = time.time()
    rng = np.random.default_rng(SEED_SALES)
    data = generate(rng)
    preds, central, hist = build(data)
    cls_cal = classes_at(hist, CAL_END - pd.Timedelta(days=1))
    cls_t = classes_at(hist, T - pd.Timedelta(days=1))
    groups = {k: c["demande"] for k, c in cls_cal.items()}
    gen = {k: k.split("#")[0] for k in hist}
    th = PR.Thresholds()
    res = {"protocole": "docs/module_05/CONTRAT_PROTECTION.md §7", "pre_enregistrement": PRE_REGISTRATION,
           "graines": [SEED_SALES, SEED_LEAD], "decision": str(T.date()), "fin_etalonnage": str(CAL_END.date()),
           "seuils": th.as_dict(), "seuils_empreinte": th.digest(),
           "profils_generes_x_classes_M04": pd.crosstab(pd.Series(gen), pd.Series(groups)).to_dict(orient="index"),
           "fixes": {}, "delai_variable": {}, "reference_somme_quantiles_journaliers": {}}
    win, tabs, ctrls = {}, {}, {}
    for d in sorted(set(DURATIONS) | {REVIEW + lead for lead in VAR_LEADS} | {1}):
        win[d] = PR.disjoint(PR.windows(preds, d), d)
    for lv in LEVELS:
        for d in sorted(win):
            tb = PR.calibrate(win[d], lv, T, groups=groups, calibration_end=CAL_END, thresholds=th)
            tabs[(lv, d)], ctrls[(lv, d)] = tb, PR.control(tb, win[d], T, groups=groups, thresholds=th)
        for d in DURATIONS:
            tb, ct = tabs[(lv, d)], ctrls[(lv, d)]
            scope = {}
            for k in hist:
                sc = PR.select_scope(k, groups.get(k), tb, ct)
                scope.setdefault(gen[k], {}).setdefault(str(sc[0]), 0)
                scope[gen[k]][str(sc[0])] += 1
            res["fixes"][f"tau={lv:.2f} P={d}"] = {
                "exclusions": tb["excluded"], "controle_exclusions_prevision_nulle": {
                    k: ct[k] for k in ("excluded_zero_forecast", "excluded_zero_forecast_with_sales")},
                "groupes": {g: {"etalonnage": strip(tb["groups"][g]), "controle": ct["groups"].get(g)}
                            for g in tb["groups"]},
                "global": {"etalonnage": strip(tb["global"]), "controle": ct["global"]},
                "series_qualifiees_a_leur_portee_propre": sum(
                    1 for c in ct["series"].values() if c["verdict"] in (PR.QUALIFIED, PR.QUALIFIED_DISCRETE)),
                "series_avec_table_propre": len(ct["series"]),
                "portee_retenue_par_profil_genere": scope,
                "diagnostic_couverture_par_profil_genere_sous_quantile_du_groupe": diag(win[d], tb, groups, gen, lv)}
        # référence (jamais une méthode du moteur) : somme des quantiles journaliers = prévision cumulée × rapport
        # journalier, comparée au quantile direct du total sur P = 12
        t1, c12 = tabs[(lv, 1)], tabs[(lv, 12)]
        w12 = win[12]
        w12 = w12[(w12["origin"] >= CAL_END) & (w12["last_day"] < T) & (w12["p_cum"] > 0)]
        ref = {}
        for g in sorted({groups[k] for k in hist if gen[k] in ("regulier", "correle")}):
            for prof in ("regulier", "correle"):
                keys = [k for k in hist if gen[k] == prof and groups[k] == g]
                sub = w12[w12["series_key"].isin(keys)]
                rd, rt = t1["groups"].get(g, {}).get("ratio_quantile"), c12["groups"].get(g, {}).get("ratio_quantile")
                if sub.empty or rd is None or rt is None:
                    continue
                y, p = sub["y_cum"].to_numpy(), sub["p_cum"].to_numpy()
                ref[f"{prof} / {g}"] = {"n": int(len(sub)),
                                        "couverture_somme_journaliere": float(np.mean(y <= p * rd + 1e-9)),
                                        "couverture_directe": float(np.mean(y <= p * rt + 1e-9)),
                                        "largeur_relative_somme_journaliere": float(rd - 1),
                                        "largeur_relative_directe": float(rt - 1)}
        res["reference_somme_quantiles_journaliers"][f"tau={lv:.2f} P=12"] = ref
        # délai variable mesuré : 12 délais observés par série (uniformes 3 … 7), mélange des durées 10 … 14
        lrng = np.random.default_rng(SEED_LEAD)
        cov = {}
        for k in sorted(hist):
            obs = lrng.choice(VAR_LEADS, 12).tolist()
            per = PR.protection_period(T, review=PR.PERIODIC, review_days=REVIEW, observed_leads=obs, lead_unit=None)
            picks = {d: PR.select_scope(k, groups.get(k), tabs[(lv, d)], ctrls[(lv, d)]) for d in per["durations"]}
            if any(v[0] is None for v in picks.values()):
                cov.setdefault(gen[k], {"n": 0, "couverts": 0, "series_sans_quantile": 0})["series_sans_quantile"] += 1
                continue
            frames = {d: win[d][(win[d]["series_key"] == k) & (win[d]["origin"] >= CAL_END)
                                & (win[d]["last_day"] < T)].set_index("origin")
                      for d in (REVIEW + lead for lead in VAR_LEADS)}
            common = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
            common = [o for i, o in enumerate(common) if i == 0 or (o - common[0]).days % 14 == 0]
            c = cov.setdefault(gen[k], {"n": 0, "couverts": 0, "series_sans_quantile": 0})
            for o in common:
                vals, wts = [], []
                for d, prob in per["durations"].items():
                    r = np.asarray(picks[d][1]["ratios"], float)
                    vals.append(frames[d].loc[o, "p_cum"] * r)
                    wts.append(np.full(len(r), prob / len(r)))
                q = PR._weighted_quantile(np.concatenate(vals), np.concatenate(wts), lv)
                real = REVIEW + int(lrng.choice(VAR_LEADS))
                c["n"] += 1
                c["couverts"] += int(frames[real].loc[o, "y_cum"] <= q + 1e-9)
        for v in cov.values():
            v["couverture"] = v["couverts"] / v["n"] if v["n"] else None
        res["delai_variable"][f"tau={lv:.2f}"] = cov
    # niveaux A/B/C à T (données opérationnelles standard), τ = 95 %, P = 12
    abc = {}
    for lv in LEVELS:
        tb, ct = tabs[(lv, 12)], ctrls[(lv, 12)]
        keys = sorted(hist)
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
        per = PR.protection_period(T, review=PR.PERIODIC, review_days=REVIEW, lead_days=5,
                                   lead_unit=PR.CALENDAR_DAYS,
                                   delivery_calendar={d: "ouvert" for d in pd.date_range(T, periods=H + 2)})
        decisions = {}
        for k in keys:
            row = pr.series[pr.series["product_id"] == k].iloc[0].to_dict()
            cen = None if central[k] is None else float(np.sum(central[k][:12]))
            prot = PR.protect(k, period=per, central={12: cen}, central_kind=PR.MEAN, level=lv,
                              scoped={12: PR.select_scope(k, groups.get(k), tb, ct)}, thresholds=th)
            dates, y, st = hist[k]
            m = st != "absent"
            hf = PR.history_flags(dates[m], y[m], st[m], T, th)
            decisions[k] = E.qualify(k, projection_row=row, projection_pins=pr.pins, protection=prot, history=hf,
                                     profile_classes=cls_t[k], open_orders_known=True, horizon_evaluated=H,
                                     thresholds=th)
        by = {}
        for prof in sorted(set(gen.values())):
            by[prof] = E.shares([v for k, v in decisions.items() if gen[k] == prof])
        abc[f"tau={lv:.2f} P=12"] = {"total": E.shares(decisions.values()), "par_profil_genere": by}
    res["niveaux_ABC"] = abc
    res["duree_s"] = round(time.time() - t0, 1)
    res["lignes_de_prevision"] = int(len(preds))
    text = json.dumps(res, ensure_ascii=False, indent=1, default=float, allow_nan=False)
    if out_path:
        Path(out_path).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    main(ap.parse_args().out)
