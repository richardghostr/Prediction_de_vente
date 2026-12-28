"""Mesures de développement M05-L06 : robustesse statistique et profils commerciaux difficiles.

Protocole pré-enregistré : `docs/module_05/PROTOCOLE_L06.md` (commit `e7ac934`, publié avant toute mesure).
Données synthétiques seulement ; graines de développement M05 réservées à L06 (aucune graine de sélection ni finale,
aucune donnée réelle, aucun entraînement M04). La prévision est la prévision simple de développement de L03.

Blocs : étalonnage (fin < T − 730), contrôle (origine ≥ T − 730, fin < D_q = T − 365), vérification indépendante
(origine ≥ D_q, fin < T). La qualification est figée à D_q ; la vérification ne sert jamais à qualifier.

    python -X utf8 tests/performance/experiment_m05_l06.py principal --seed 50560 [--out f.json]
    python -X utf8 tests/performance/experiment_m05_l06.py faisabilite [--out f.json]
    python -X utf8 tests/performance/experiment_m05_l06.py z1 [--out f.json]
    python -X utf8 tests/performance/experiment_m05_l06.py delais --seed 50567 [--out f.json]

Un processus par sous-commande et par graine (jamais deux en parallèle) ; arrêt si moins de 1,5 Go de RAM libre.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forecasting import profile as M04P  # noqa: E402
from src.inventory import contract as C  # noqa: E402
from src.inventory import eligibility as E  # noqa: E402
from src.inventory import grouping as GR  # noqa: E402
from src.inventory import position as P  # noqa: E402
from src.inventory import protection as PR  # noqa: E402
from src.models import uncertainty as U  # noqa: E402
from src.utils import memory as MEM  # noqa: E402

PRE_REGISTRATION = "e7ac934"
SEEDS = {"ajustement": (50560, 50561), "verification": (50570, 50571), "faisabilite": (50565,), "z1": (50566,),
         "delais_ajustement": (50567,), "delais_verification": (50575,)}
T = pd.Timestamp("2026-12-10")
N_DAYS, N_SER, H = 1460, 20, 21
DQ = T - pd.Timedelta(days=365)                  # date de qualification
CAL_END = T - pd.Timedelta(days=730)
IQ = N_DAYS - 365                                # indice du jour D_q
LEVELS = (0.90, 0.95)
DURATIONS = (5, 12)
REVIEW = 7
ORG = "org-dev"
PROFILES = ("regulier", "correle", "saisonnier", "saisonnier_tendance", "faible_volume", "intermittent",
            "commandes_rares", "censure_forte", "croissance", "baisse", "rupture_avant", "rupture_apres",
            "promotions", "fermeture", "z1_reprise", "inactif", "historique_court")
STABLE = ("regulier", "correle", "saisonnier", "faible_volume", "commandes_rares", "intermittent")
DATES = pd.date_range(T - pd.Timedelta(days=N_DAYS), periods=N_DAYS)
DOW = DATES.dayofweek.to_numpy()
METHODS = ("M0", "M1", "M2")


def ram_guard(min_gib: float = 1.5) -> None:
    a = MEM.available_bytes()
    if a is not None and a < min_gib * 2 ** 30:
        raise SystemExit(f"RAM libre insuffisante ({a / 2 ** 30:.2f} Gio < {min_gib} Gio) : mesure non lancée.")


# --------------------------------------------------------------------------------------------- générateur
def generate(rng):
    """profil → liste de (ventes, statut[, chocs hebdomadaires]). Étiquettes de profil : évaluation seulement."""
    n = N_DAYS
    i = np.arange(n)
    doy = i * 2 * np.pi / 365.0
    wd = np.array([0.8, 0.9, 1.0, 1.0, 1.2, 1.5, 0.6])[DOW]
    out = {}
    for prof in PROFILES:
        series = []
        for s in range(N_SER):
            st = np.array(["observed"] * n, dtype=object)
            shock = None
            if prof == "regulier":
                y = rng.poisson(20.0, n).astype(float)
            elif prof == "correle":
                shock = np.repeat(np.exp(0.4 * rng.standard_normal(n // 7 + 1) - 0.08), 7)[:n]
                y = rng.poisson(8.0 * shock).astype(float)
            elif prof in ("saisonnier", "saisonnier_tendance"):
                mu = 10.0 * wd * (1 + 0.3 * np.sin(doy + s))
                if prof == "saisonnier_tendance":
                    mu = mu * (1 + 0.4 * i / 365.0)
                y = rng.poisson(mu).astype(float)
            elif prof == "faible_volume":
                y = rng.poisson(0.5, n).astype(float)
            elif prof == "intermittent":                 # pièce détachée : rares, petites quantités
                y = (rng.random(n) < 0.05) * (1.0 + rng.poisson(1.0, n))
            elif prof == "commandes_rares":              # rares et volumineuses
                y = (rng.random(n) < 0.03) * 40.0
            elif prof == "censure_forte":
                y = rng.poisson(15.0, n).astype(float)
                out_days = np.zeros(n, bool)
                k = 0
                while k < n:
                    if rng.random() < 0.03:
                        g = int(rng.geometric(0.3))
                        out_days[k:k + g] = True
                        k += g
                    k += 1
                y = np.where(out_days, np.floor(y * rng.random(n) * 0.3), y)
                st[out_days] = "stockout"
            elif prof == "croissance":
                y = rng.poisson(10.0 * (1 + i / n)).astype(float)
            elif prof == "baisse":
                y = rng.poisson(20.0 * (1 - 0.6 * i / n)).astype(float)
            elif prof == "rupture_avant":
                y = rng.poisson(np.where(i >= IQ - 42, 20.0, 10.0)).astype(float)
            elif prof == "rupture_apres":
                y = rng.poisson(np.where(i >= IQ + 60, 20.0, 10.0)).astype(float)
            elif prof == "promotions":                   # promotions exceptionnelles inconnues de la prévision
                mu = np.full(n, 10.0)
                for start in np.flatnonzero(rng.random(n) < 6 / 365):
                    mu[start:start + 7] = 30.0
                y = rng.poisson(mu).astype(float)
            elif prof == "fermeture":                    # fermeture déclarée de 45 jours, réouverture à D_q − 20
                y = rng.poisson(12.0, n).astype(float)
                y[IQ - 65:IQ - 20] = np.nan
                st[IQ - 65:IQ - 20] = "closed"
            elif prof == "z1_reprise":
                y = rng.poisson(5.0, n).astype(float)
                y[IQ - 120:IQ + 30] = 0.0
            elif prof == "inactif":
                y = rng.poisson(5.0, n).astype(float)
                y[IQ - 100:] = 0.0
            else:                                        # historique court : 150 jours avant D_q
                y = rng.poisson(10.0, n).astype(float)
                y[:IQ - 150] = np.nan
                st[:IQ - 150] = "absent"
            st[(st == "observed") & (y == 0)] = "explicit_zero"
            series.append((y, st, shock))
        out[prof] = series
    return out


def forecast(y, st, o, horizon):
    """Prévision émise au soir du jour o (passé ≤ o seulement) pour o + 1 … o + horizon. Jours fermés déclarés
    (calendrier connu) : prévision 0 ; jamais lus comme ventes nulles."""
    ok = np.isin(st[:o + 1], ("observed", "explicit_zero")) & ~np.isnan(y[:o + 1])
    idx = np.flatnonzero(ok)
    last28 = idx[idx > o - 28]
    if len(last28) < 14:
        return None
    m = float(y[last28].mean())
    w84 = idx[idx > o - 84]
    base = y[w84].mean()
    fac = np.ones(7)
    if base > 0:
        for d in range(7):
            sel = y[w84][DOW[w84] == d]
            if len(sel) >= 6:
                fac[d] = sel.mean() / base
    days = np.arange(o + 1, min(o + 1 + horizon, N_DAYS))
    f = m * fac[DOW[days]]
    return np.where(st[days] == "closed", 0.0, f)


def build(data):
    rows, central, hist, shocks = [], {}, {}, {}
    for prof, series in data.items():
        for s, (y, st, shock) in enumerate(series):
            key = f"{prof}#{s:02d}"
            hist[key] = (y, st)
            shocks[key] = shock
            for o in range(27, N_DAYS - H, 7):
                f = forecast(y, st, o, H)
                if f is None:
                    continue
                hh = np.arange(1, H + 1)
                rows.append(pd.DataFrame({"series_key": key, "origin": DATES[o], "h": hh, "y_true": y[o + hh],
                                          "y_pred": f, "censored": st[o + hh] == "stockout",
                                          "closed": st[o + hh] == "closed"}))
            central[key] = forecast(y, st, IQ - 1, H)
    preds = pd.concat(rows, ignore_index=True)
    return preds, central, hist, shocks


def classes_at(hist, i_end):
    out = {}
    origin = DATES[i_end]
    for key, (y, st) in hist.items():
        m = (np.arange(N_DAYS) <= i_end) & (st != "absent")
        if not m.any():
            out[key] = {"historique": "insuffisant", "demande": "indetermine"}
            continue
        yy = np.where(np.isin(st[m], ("stockout", "closed")), np.nan, y[m])
        out[key] = M04P.profile_series(DATES[m].to_numpy(), yy, st[m], origin)["classes"]
    return out


# --------------------------------------------------------------------------------------------- M1 : groupes
def m1_groups(hist, w):
    """M1 = code produit `src/inventory/grouping.py` (étalonnage seulement)."""
    h = {k: (DATES, y, st) for k, (y, st) in hist.items()}
    return GR.mapping(GR.homogeneous_groups(h, w, CAL_END))


# --------------------------------------------------------------------------------------------- M2 : mutualisation
def m2_tables(tb, w, groups, lv, th):
    """Quantile rétréci par série q_s = (n_s·q̂_s + n0·q̂_g)/(n_s + n0), n0 = n_min(τ) ; contrôle au niveau du
    groupe M1 avec le quantile propre à chaque série (verdict, critère discret, dispersion binomiale de L03)."""
    n0 = th.n_min(lv)
    cal = w[(w["last_day"] < CAL_END) & (w["p_cum"] > 0)]
    qs = {}
    for k, g in cal.groupby("series_key"):
        grp = tb["groups"].get(groups.get(k)) or {}
        qg = grp.get("ratio_quantile")
        if qg is None:
            continue
        r = np.sort((g["y_cum"] / g["p_cum"]).to_numpy(float))
        if len(r) < 10:
            qs[k] = qg
        else:
            qs[k] = (len(r) * U._order_stat(r, lv) + n0 * qg) / (len(r) + n0)
    ctl = w[(w["origin"] >= CAL_END) & (w["last_day"] < DQ) & (w["p_cum"] > 0)]
    ctl = ctl[ctl["series_key"].isin(qs.keys())]
    ctrl = {}
    for g, sub in ctl.groupby(ctl["series_key"].map(groups)):
        rq = sub["series_key"].map(qs).to_numpy(float)
        scaled = sub.assign(p_cum=sub["p_cum"].to_numpy(float) * rq)
        c = PR._cover(scaled, 1.0, lv, th, pooled=True)
        p = sub["p_cum"].to_numpy(float)
        c["relative_width"] = float((p * rq - p).sum() / p.sum()) if p.sum() > 0 else None
        ctrl[g] = c
    return qs, ctrl


def scope_for(method, k, g, tb, ct, m2):
    if method != "M2":
        return PR.select_scope(k, g, tb, ct)
    qs, ctrl = m2
    if k not in qs or g not in ctrl:
        return PR.select_scope(k, g, tb, ct)
    tabs = {**tb, "groups": {g: dict(tb["groups"][g], ratio_quantile=qs[k], ratios=None)}}
    cts = {**ct, "groups": {g: ctrl[g]}}
    return PR.select_scope(k, g, tabs, cts)


# --------------------------------------------------------------------------------------------- R1 : régime
def regime_flag_b(y, st, i_dec):
    """R1b (EXPLORATOIRE, conçue après lecture des résultats de R1 sur les graines d'ajustement) : même rapport,
    mais l'écart est rapporté à la dispersion des moyennes de 28 jours de la série sur [D − 364, D − 28) au lieu du
    bruit de Poisson (les ventes groupées ne sont pas poissonniennes)."""
    ok = np.isin(st[:i_dec], ("observed", "explicit_zero")) & ~np.isnan(y[:i_dec])
    idx = np.flatnonzero(ok)
    rec = idx[idx >= i_dec - 28]
    bas = idx[(idx >= i_dec - 364) & (idx < i_dec - 28)]
    if len(rec) < 14 or len(bas) < 28:
        return None
    m28, mb = float(y[rec].mean()), float(y[bas].mean())
    blocks = [y[bas[(bas >= a) & (bas < a + 28)]] for a in range(i_dec - 364, i_dec - 28 - 27, 28)]
    means = np.array([b.mean() for b in blocks if len(b) >= 14])
    if len(means) < 6:
        return None
    sd = float(means.std(ddof=1))
    if mb == 0:
        return m28 > 0
    if sd == 0:
        return bool(not (2 / 3 <= m28 / mb <= 1.5))
    return bool(not (2 / 3 <= m28 / mb <= 1.5) and abs(m28 - mb) / sd > 3)


def regime_flag(y, st, i_dec):
    """R1 (pré-enregistrée) : moyenne des 28 derniers jours observés vs [D − 364, D − 28) ; alerte si le rapport
    sort de [2/3 ; 3/2] et |écart| / √(mb/28) > 3. Moins de 56 jours observés : non évaluable."""
    ok = np.isin(st[:i_dec], ("observed", "explicit_zero")) & ~np.isnan(y[:i_dec])
    idx = np.flatnonzero(ok)
    rec = idx[idx >= i_dec - 28]
    bas = idx[(idx >= i_dec - 364) & (idx < i_dec - 28)]
    if len(rec) + len(bas) < 56 or len(rec) < 14 or len(bas) < 28:
        return None
    m28, mb = float(y[rec].mean()), float(y[bas].mean())
    if mb == 0:
        return m28 > 0
    return bool(not (2 / 3 <= m28 / mb <= 1.5) and abs(m28 - mb) / math.sqrt(mb / 28) > 3)


# --------------------------------------------------------------------------------------------- principal
def _projection(keys, central, th):
    d0 = DQ - pd.Timedelta(days=1)
    snap = pd.DataFrame([{"store_id": "S", "product_id": k, "measure": m, "quantity": "10",
                          "effective_date": str(d0.date()), "known_at": str(d0.date()), "unit": "u", "source": "dev",
                          "organization_id": ORG} for k in keys for m in ("final", "disponible")])
    snap = C.validate("stock_snapshot", snap, ORG).frame
    days = pd.date_range(DQ, periods=H)
    cons = pd.DataFrame([{"organization_id": ORG, "store_id": "S", "product_id": k, "date": d,
                          "quantity": (float(central[k][i]) if central[k] is not None else np.nan), "unit": "u",
                          "issued_at": d0, "version": "dev-l06", "source": "prévision"}
                         for k in keys for i, d in enumerate(days)])
    calr = pd.DataFrame([{"kind": kd, "store_id": "S", "day_status": "ouvert", "effective_date": str(d.date()),
                          "known_at": str(d0.date()), "source": "dev"} for kd in ("ouverture", "livraison")
                         for d in pd.date_range(DQ, periods=H + 2)])
    calr = C.validate("calendar", calr, ORG).frame
    return P.project(DQ, H, cons, ORG, snapshots=snap, calendars=calr, intraday=P.RECEIPTS_FIRST,
                     max_age_days=th.freshness_days)


def _binom_expect(sizes, lv, gap):
    probs = [PR._binom_cdf(int(math.ceil(round((lv - gap) * int(m), 9))) - 1, int(m), lv) for m in sizes]
    return float(sum(probs)), float(math.sqrt(sum(x * (1 - x) for x in probs)))


def verify(keys, rq, wver, lv, th, gen):
    """Couverture sur le bloc de vérification (jamais lu pour qualifier) des séries `keys` avec leur quantile figé."""
    sub = wver[wver["series_key"].isin(keys)]
    if sub.empty:
        return {"series": 0, "n": 0}
    q = sub["p_cum"].to_numpy(float) * sub["series_key"].map(rq).to_numpy(float)
    y = sub["y_cum"].to_numpy(float)
    cov = y <= q + U.DISCRETE_TOL
    per = sub.assign(_c=cov).groupby("series_key")["_c"].agg(["mean", "size"])
    meas = per[per["size"] >= th.series_spread_min_windows]
    below = int((meas["mean"] < lv - 0.10).sum())
    exp, sd = _binom_expect(meas["size"], lv, 0.10)
    pin = np.where(y > q, lv * (y - q), (1 - lv) * (q - y))
    byprof = {}
    for prof, g in sub.assign(_c=cov).groupby(sub["series_key"].map(gen)):
        byprof[prof] = {"series": int(g["series_key"].nunique()), "n": int(len(g)), "couverture": float(g["_c"].mean())}
    p = sub["p_cum"].to_numpy(float)
    return {"series": int(sub["series_key"].nunique()), "n": int(len(sub)), "couverture": float(cov.mean()),
            "ecart_type_entre_series": float(per["mean"].std(ddof=0)) if len(per) > 1 else None,
            "series_sous_tau_moins_10": below, "attendu_binomial": exp, "limite_attendu_plus_2et": exp + 2 * sd,
            "largeur_relative": float((q - p).sum() / p.sum()) if p.sum() > 0 else None,
            "perte_pinball_relative": float(pin.sum() / max(y.sum(), 1e-12)) if y.sum() > 0 else None,
            "par_profil": byprof}


def criteria(v, lv, gen_counts_a, newly):
    c1 = v.get("couverture") is not None and v["couverture"] >= lv - 0.05
    c2 = all(p["couverture"] >= lv - 0.05 for prof, p in (v.get("par_profil") or {}).items()
             if gen_counts_a.get(prof, 0) >= 5)
    c3 = v.get("series_sous_tau_moins_10", 0) <= v.get("limite_attendu_plus_2et", 0) + 1e-9
    c4 = None
    if newly is not None and newly.get("series"):
        c4 = bool(newly["couverture"] >= lv - 0.05 and all(
            p["couverture"] >= lv - 0.05 for p in newly["par_profil"].values() if p["series"] >= 5))
    return {"C1": bool(c1), "C2": bool(c2), "C3": bool(c3), "C4": c4}


def principal(seed):
    ram_guard()
    t0 = time.time()
    tracemalloc.start()
    rng = np.random.default_rng(seed)
    data = generate(rng)
    preds, central, hist, _ = build(data)
    gen = {k: k.split("#")[0] for k in hist}
    keys = sorted(hist)
    th = PR.Thresholds()
    cls_cal = classes_at(hist, int(np.searchsorted(DATES, CAL_END)) - 1)
    cls_q = classes_at(hist, IQ - 1)
    win = {d: PR.disjoint(PR.windows(preds, d), d) for d in DURATIONS}
    groups = {"M0": {k: c["demande"] for k, c in cls_cal.items()}}
    pr = _projection(keys, central, th)
    deliv = {d: "ouvert" for d in pd.date_range(DQ, periods=H + 2)}
    periods = {5: PR.protection_period(DQ, review=PR.CONTINUOUS, lead_days=5, lead_unit=PR.CALENDAR_DAYS,
                                       delivery_calendar=deliv),
               12: PR.protection_period(DQ, review=PR.PERIODIC, review_days=REVIEW, lead_days=5,
                                        lead_unit=PR.CALENDAR_DAYS, delivery_calendar=deliv)}
    rows = {k: pr.series[pr.series["product_id"] == k].iloc[0].to_dict() for k in keys}
    hfl = {}
    for k in keys:
        y, st = hist[k]
        m = st != "absent"
        hfl[k] = PR.history_flags(DATES[m], y[m], st[m], DQ, th)
    res = {"protocole": "docs/module_05/PROTOCOLE_L06.md", "pre_enregistrement": PRE_REGISTRATION, "graine": seed,
           "qualification": str(DQ.date()), "fin_etalonnage": str(CAL_END.date()), "fin_verification": str(T.date()),
           "series": len(keys), "seuils_empreinte": th.digest(), "configurations": {},
           "regime_R1": {}, "groupes": {}}
    # R1 à D_q (passé seulement)
    r1, alert = {}, {"R1": set(), "R1b": set()}
    for k in keys:
        y, st = hist[k]
        for name, fn in (("R1", regime_flag), ("R1b", regime_flag_b)):
            f = fn(y, st, IQ)
            c = r1.setdefault(name, {}).setdefault(gen[k], {"alertes": 0, "evaluables": 0})
            if f is not None:
                c["evaluables"] += 1
                c["alertes"] += int(f)
                if f:
                    alert[name].add(k)
    for name in r1:
        st_ = [r1[name][p_] for p_ in STABLE]
        sh = [r1[name][p_] for p_ in ("rupture_avant",)]
        ev_st = max(1, sum(c["evaluables"] for c in st_))
        ev_sh = max(1, sum(c["evaluables"] for c in sh))
        r1[name]["_fausses_alertes_stables"] = sum(c["alertes"] for c in st_) / ev_st
        r1[name]["_detection_rupture_avant"] = sum(c["alertes"] for c in sh) / ev_sh
    r1["R1b"]["_statut"] = "exploratoire (conçue après lecture de R1 sur 50560 et 50561)"
    res["regime_R1"] = r1
    for d in DURATIONS:
        groups[f"M1@{d}"] = m1_groups(hist, win[d])
    for d in DURATIONS:
        res["groupes"][f"P={d}"] = {
            "M0": pd.crosstab(pd.Series(gen), pd.Series(groups["M0"])).to_dict(orient="index"),
            "M1": pd.crosstab(pd.Series(gen), pd.Series(groups[f"M1@{d}"])).to_dict(orient="index")}
    for lv in LEVELS:
        for d in DURATIONS:
            w = win[d]
            wver = w[(w["origin"] >= DQ) & (w["last_day"] < T) & (w["p_cum"] > 0)]
            levels, rqs, scopes, codes_nc = {}, {}, {}, {}
            out = {}
            for meth in METHODS:
                g = groups["M0"] if meth == "M0" else groups[f"M1@{d}"]
                tb = PR.calibrate(w, lv, DQ, groups=g, calibration_end=CAL_END, thresholds=th)
                ct = PR.control(tb, w, DQ, groups=g, thresholds=th)
                m2 = m2_tables(tb, w, g, lv, th) if meth == "M2" else None
                decs, rq, sc = {}, {}, {}
                for k in keys:
                    s = scope_for(meth, k, g.get(k), tb, ct, m2)
                    cen = None if central[k] is None else float(np.sum(central[k][:d]))
                    prot = PR.protect(k, period=periods[d], central={d: cen}, central_kind=PR.MEAN, level=lv,
                                      scoped={d: s}, thresholds=th)
                    decs[k] = E.qualify(k, projection_row=rows[k], projection_pins=pr.pins, protection=prot,
                                        history=hfl[k], profile_classes=cls_q[k], open_orders_known=True,
                                        horizon_evaluated=H, thresholds=th)
                    sc[k] = s[0]
                    if s[1] is not None:
                        rq[k] = float(s[1]["ratio_quantile"])
                levels[meth], rqs[meth], scopes[meth] = {k: v.level for k, v in decs.items()}, rq, sc
                codes_nc[meth] = {k: {r["code"] for r in v.reasons} - CALIB_CODES for k, v in decs.items()}
                a_keys = [k for k in keys if decs[k].level == E.A]
                prim = {}
                for v in decs.values():
                    if v.primary:
                        prim[v.primary] = prim.get(v.primary, 0) + 1
                gtab = {gn: {"n": t_["n"], "n_series": t_["n_series"], "motif": t_["motif"],
                             "controle": (ct["groups"].get(gn) or {}).get("verdict") if meth != "M2"
                             else (m2[1].get(gn) or {}).get("verdict")}
                        for gn, t_ in tb["groups"].items()}
                out[meth] = {"abc": E.shares(decs.values()),
                             "abc_par_profil": {p_: E.shares([v for k, v in decs.items() if gen[k] == p_])
                                                for p_ in PROFILES},
                             "portees": {str(s_): sum(1 for v in sc.values() if v == s_) for s_ in set(sc.values())},
                             "motifs_principaux": dict(sorted(prim.items(), key=lambda x: -x[1])),
                             "groupes": gtab,
                             "verification_A": verify(a_keys, rq, wver, lv, th, gen),
                             "verification_toutes_portees_qualifiees": verify(list(rq), rq, wver, lv, th, gen)}
                out[meth]["A_avec_alerte_regime"] = {
                    n_: _count([k for k in a_keys if k in alert[n_]], gen) for n_ in alert}
                ga = {}
                for k in a_keys:
                    ga[gen[k]] = ga.get(gen[k], 0) + 1
                out[meth]["A_par_profil"] = ga
            for meth in ("M1", "M2"):
                new = [k for k in keys if levels[meth][k] == E.A and levels["M0"][k] != E.A]
                lost = [k for k in keys if levels["M0"][k] == E.A and levels[meth][k] != E.A]
                nv = verify(new, rqs[meth], wver, lv, th, gen)
                out[meth]["nouveaux_A"] = {"n": len(new), "par_profil": _count(new, gen), "verification": nv}
                out[meth]["A_perdus"] = {"n": len(lost), "par_profil": _count(lost, gen)}
                out[meth]["C5_motifs_hors_etalonnage_identiques"] = all(
                    codes_nc[meth][k] == codes_nc["M0"][k] for k in keys)
                out[meth]["criteres"] = criteria(out[meth]["verification_A"], lv, out[meth]["A_par_profil"], nv)
            out["M0"]["criteres"] = criteria(out["M0"]["verification_A"], lv, out["M0"]["A_par_profil"], None)
            res["configurations"][f"tau={lv:.2f} P={d}"] = out
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    res["duree_s"] = round(time.time() - t0, 1)
    res["memoire_pic_python_mio"] = round(peak / 2 ** 20, 1)
    res["lignes_de_prevision"] = int(len(preds))
    return res


CALIB_CODES = {"quantile_non_qualifie", "couverture_insuffisante", "couverture_excessive", "groupe_heterogene",
               "etalonnage_commun_seulement", "profil_intermittent_REEL_BIAIS", "profil_intermittent_non_qualifie",
               "stock_securite_negatif", PR.INSUFFICIENT, PR.EXCESSIVE, PR.HETEROGENEOUS}


def _count(keys, gen):
    out = {}
    for k in keys:
        out[gen[k]] = out.get(gen[k], 0) + 1
    return out


# --------------------------------------------------------------------------------------------- L06-D
def faisabilite():
    """Effectifs de fenêtres disjointes et Monte-Carlo de l'estimation du quantile et du risque de faux A."""
    ram_guard()
    t0 = time.time()
    th = PR.Thresholds()
    rng = np.random.default_rng(SEEDS["faisabilite"][0])
    lengths = (90, 180, 365, 730, 1095, 1460)
    eff = {}
    for L in lengths:
        for P_ in (5, 7, 12, 14, 28):
            step = 7 * math.ceil(P_ / 7)                    # origines hebdomadaires, fenêtres disjointes
            usable = L - 28 - P_                             # 28 jours d'amorçage de la prévision
            n = usable // step + 1 if usable >= 0 else 0
            for lv in LEVELS:
                nm = th.n_min(lv)
                eff[f"L={L} P={P_} tau={lv:.2f}"] = {
                    "fenetres_disjointes": int(n), "n_min": nm, "un_bloc_propre": n >= nm,
                    "deux_blocs_propres": n >= 2 * nm,
                    "series_homogenes_pour_un_bloc": (math.ceil(nm / n) if n else None),
                    "series_homogenes_pour_deux_blocs": (math.ceil(nm / (n // 2)) if n >= 2 else None)}
    # Monte-Carlo : rapports ~ lognormaux (σ 0,3), étalonnage n, contrôle m, couverture vraie F(q̂)
    from statistics import NormalDist
    nd = NormalDist()
    mc = {}
    for lv in LEVELS:
        for n in (26, 50, 100, 200, 400):
            for m in (26, 52, 104):
                if m < th.n_min(lv):
                    mc[f"tau={lv:.2f} n={n} m={m}"] = {"controle": "non_mesurable (m < n_min)"}
                    continue
                cov_true, passed, bad_pass, good_fail, bad, good = [], 0, 0, 0, 0, 0
                for _ in range(4000):
                    r = np.sort(np.exp(0.3 * rng.standard_normal(n)))
                    q = U._order_stat(r, lv)
                    c = nd.cdf(math.log(q) / 0.3)
                    cov_true.append(c)
                    k = rng.binomial(m, c)
                    ok = abs(k / m - lv) <= th.tolerance + 1e-12 or k / m > lv
                    passed += ok
                    if c < lv - 0.05:
                        bad += 1
                        bad_pass += ok
                    elif c >= lv - 0.02:
                        good += 1
                        good_fail += not ok
                ct = np.array(cov_true)
                mc[f"tau={lv:.2f} n={n} m={m}"] = {
                    "couverture_vraie_moyenne": float(ct.mean()), "couverture_vraie_p05": float(np.quantile(ct, .05)),
                    "part_vraie_sous_tau_moins_5": float(np.mean(ct < lv - 0.05)),
                    "taux_passage_controle": passed / 4000,
                    "faux_A_parmi_mal_etalonnees": (bad_pass / bad if bad else None), "mal_etalonnees": bad,
                    "rejet_a_tort_parmi_bien_etalonnees": (good_fail / good if good else None)}
    # mutualisation : k séries d'échelles différentes (hétérogénéité σ_h) partageant un quantile de groupe
    pool = {}
    for lv in LEVELS:
        for k in (5, 10, 20):
            for sh in (0.0, 0.1, 0.2):
                covs = []
                for _ in range(400):
                    scale = np.exp(sh * rng.standard_normal(k))
                    r = (np.exp(0.3 * rng.standard_normal((k, 50))) * scale[:, None]).ravel()
                    q = U._order_stat(np.sort(r), lv)
                    covs.extend(nd.cdf(float(v)) for v in (math.log(q) - np.log(scale)) / 0.3)
                cv = np.array(covs)
                pool[f"tau={lv:.2f} k={k} sigma_h={sh}"] = {
                    "couverture_vraie_moyenne_par_serie": float(cv.mean()),
                    "part_series_sous_tau_moins_10": float(np.mean(cv < lv - 0.10)),
                    "part_series_sous_tau_moins_5": float(np.mean(cv < lv - 0.05))}
    return {"protocole": "docs/module_05/PROTOCOLE_L06.md §5 H2", "graine": SEEDS["faisabilite"][0],
            "effectifs": eff, "monte_carlo_qualification_propre": mc, "mutualisation": pool,
            "hypothese_monte_carlo": "rapports lognormaux σ = 0,3, indépendants ; contrôle = tolérance ±5 points ou "
                                     "au-dessus (critère discret supposé satisfait) — borne optimiste",
            "duree_s": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------------------------- L06-E
def z1():
    """Stock minimal déclaré m (révision quotidienne, délai 5 j, ventes perdues) sur l'année de vérification."""
    ram_guard()
    t0 = time.time()
    out = {}
    for rep, ss in enumerate(np.random.SeedSequence(SEEDS["z1"][0]).spawn(2)):
        rng = np.random.default_rng(ss)
        data = generate(rng)
        for prof in ("z1_reprise", "inactif", "intermittent", "faible_volume", "commandes_rares"):
            for m in (0, 1, 2, 5):
                lost = served = demand = excess = under = days_dem = 0.0
                lost_reprise = 0.0
                for y, st, _ in data[prof]:
                    d = np.nan_to_num(y[IQ:])
                    stock, pipe = float(m), []
                    for j, dem in enumerate(d):
                        stock += sum(q for (a, q) in pipe if a == j)
                        pipe = [(a, q) for (a, q) in pipe if a > j]
                        s_ = min(stock, dem)
                        stock -= s_
                        served += s_
                        lost += dem - s_
                        demand += dem
                        if prof == "z1_reprise" and 30 <= j < 60:
                            lost_reprise += dem - s_
                        if dem > 0:
                            days_dem += 1
                            under += s_ < dem
                        excess += stock
                        pos = stock + sum(q for _, q in pipe)
                        if pos < m:
                            pipe.append((j + 5, m - pos))
                n = len(data[prof])
                r = out.setdefault(f"{prof} m={m}", {})
                r[f"tirage_{rep}"] = {"unites_non_satisfaites": lost, "demande": demand,
                                      "taux_service_quantites": (served / demand if demand else None),
                                      "unites_perdues_a_la_reprise_30j": (lost_reprise if prof == "z1_reprise"
                                                                          else None),
                                      "stock_moyen_par_serie": excess / (n * 365),
                                      "jours_sous_couverts_sur_jours_avec_demande": (
                                          under / days_dem if days_dem else None)}
    return {"protocole": "docs/module_05/PROTOCOLE_L06.md §5 H3", "graine": SEEDS["z1"][0],
            "tirages": "SeedSequence(50566).spawn(2)", "resultats": out,
            "nature": "diagnostic de développement (L07-L08 pour la validation)", "duree_s": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------------------------- L06-G
LEAD_SCEN = {"constant": ([5], [1.0]), "faible": ([4, 5, 6], [1 / 3] * 3),
             "forte": (list(range(3, 11)), [1 / 8] * 8), "retards_exceptionnels": ([5, 14], [0.9, 0.1])}


def delais(seed):
    ram_guard()
    t0 = time.time()
    th = PR.Thresholds()
    rng = np.random.default_rng(seed)
    data = generate(rng)
    data = {k: v for k, v in data.items() if k in ("regulier", "correle")}
    preds, central, hist, shocks = build(data)
    durs = sorted({REVIEW + ld for leads, _ in LEAD_SCEN.values() for ld in leads} | {REVIEW + 9})
    allw = {d: PR.windows(preds, d) for d in durs}
    win = {d: PR.disjoint(allw[d], d) for d in durs}             # étalonnage : fenêtres disjointes
    lrng = np.random.default_rng(seed + 1000)
    res = {"protocole": "docs/module_05/PROTOCOLE_L06.md §5 H5", "graine": seed, "scenarios": {},
           "biais_commandes_non_recues": {}}
    for lv in LEVELS:
        # tables par famille (régulières / corrélées) : le mélange est éprouvé sur une population homogène
        tabs = {fam: {d: PR.calibrate(win[d][win[d]["series_key"].str.startswith(fam)], lv, DQ,
                                      calibration_end=CAL_END, thresholds=th) for d in durs}
                for fam in ("regulier", "correle")}
        scen = dict(LEAD_SCEN)
        scen["dependant_demande"] = ([5, 9], [0.5, 0.5])
        for name, (leads, probs) in scen.items():
            prof = "correle" if name == "dependant_demande" else "regulier"
            keys = [k for k in hist if k.startswith(prof)]
            dist = {REVIEW + ld: p for ld, p in zip(leads, probs)}
            blocks = {}
            for blk, (lo, hi) in {"controle": (CAL_END, DQ), "verification": (DQ, T)}.items():
                cov = []
                for k in keys:
                    frames = {d: allw[d][(allw[d]["series_key"] == k) & (allw[d]["origin"] >= lo)
                                         & (allw[d]["last_day"] < hi)].set_index("origin") for d in dist}
                    tbs = {d: tabs[prof][d]["global"] for d in dist}
                    if any(t_["ratios"] is None for t_ in tbs.values()):
                        continue
                    common = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
                    common = [o for i, o in enumerate(common) if i == 0 or (o - common[0]).days % 21 == 0]
                    for o in common:
                        vals, wts = [], []
                        for d, pr_ in dist.items():
                            r = np.asarray(tbs[d]["ratios"], float)
                            vals.append(frames[d].loc[o, "p_cum"] * r)
                            wts.append(np.full(len(r), pr_ / len(r)))
                        q = PR._weighted_quantile(np.concatenate(vals), np.concatenate(wts), lv)
                        if name == "dependant_demande":
                            i0 = int(np.searchsorted(DATES, o))
                            sh = shocks[k]
                            real = REVIEW + (9 if sh[min(i0 + 1, N_DAYS - 1)] > np.median(sh) else 5)
                        else:
                            real = REVIEW + int(lrng.choice(leads, p=probs))
                        if o not in frames[real].index:
                            continue
                        cov.append(frames[real].loc[o, "y_cum"] <= q + U.DISCRETE_TOL)
                n = len(cov)
                c = float(np.mean(cov)) if n else None
                blocks[blk] = {"n": n, "couverture": c,
                               "G1_qualifie": bool(n >= th.n_min(lv) and c is not None and abs(c - lv) <= 0.05 + 1e-12)}
            res["scenarios"][f"tau={lv:.2f} {name}"] = blocks
    # biais d'exclusion des commandes non reçues : commandes hebdomadaires, délais observés à la décision
    # 12 dernières commandes hebdomadaires (âges 1, 8, …, 78 jours), 4 000 dates de décision
    age = 1 + 7 * np.arange(12)
    for name, (leads, probs) in LEAD_SCEN.items():
        true = lrng.choice(leads, size=(4000, 12), p=probs)
        done = true <= age[None, :]
        obs = np.where(done, true, np.nan)
        long_ = max(leads)
        res["biais_commandes_non_recues"][name] = {
            "moyenne_vraie": float(true.mean()), "moyenne_observee_recues": float(np.nanmean(obs)),
            "part_delai_max_vraie": float(np.mean(true == long_)),
            "part_delai_max_observee": float(np.nansum(obs == long_) / np.sum(done)),
            "commandes_ouvertes_exclues_par_decision": float((~done).sum(axis=1).mean())}
    res["duree_s"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("principal", "faisabilite", "z1", "delais"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    allowed = {s for v in SEEDS.values() for s in v}
    if a.seed is not None and a.seed not in allowed:
        raise SystemExit(f"Graine {a.seed} hors du protocole L06.")
    if a.cmd == "principal":
        res = principal(a.seed)
    elif a.cmd == "faisabilite":
        res = faisabilite()
    elif a.cmd == "z1":
        res = z1()
    else:
        res = delais(a.seed)
    text = json.dumps(res, ensure_ascii=False, indent=1, default=float, allow_nan=False, sort_keys=True)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text[:4000])


if __name__ == "__main__":
    main()
