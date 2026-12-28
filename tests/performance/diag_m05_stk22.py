"""Diagnostic STK-22 (M05-L10-BIS §5) : pourquoi le banc L10 passe de 65 A à 100 références à 0 A à 1 000.

Diagnostic seulement : aucun seuil, aucune méthode, aucune règle n'est modifié ; les fonctions RÉELLES
(`protection.calibrate`, `control`, `_cover`, `select_scope`) sont appelées telles quelles. Aucune graine réservée :
les tirages dérivent de la graine de test 20261227 (`SeedSequence([20261227, scénario, réplique])`).

Deux modes :

- `artefacts <dossier> <slug> <org>` : calcul réel sur un espace préparé par `benchmark_inventory_l10.py prepare` ;
  `protection.control` est observé (jamais modifié) pour publier, par durée et par groupe : effectifs, quantile,
  couverture, séries sous τ − 10 points (observé, attendu binomial, limite), couverture par série selon le volume ;
- `synthetique` : populations contrôlées A à G (§5 de la mission), fenêtres disjointes de 10 jours, 20 fenêtres
  d'étalonnage et 36 de contrôle par série (banc L10 : délai 3 j + revue 7 j, contrôle d'un an), prévision = moyenne
  de 4 périodes passées (comme `weekday_mean`), vérité de Poisson ou binomiale négative.

    python -X utf8 tests/performance/diag_m05_stk22.py artefacts <dossier> <slug> <org> [--out f.json]
    python -X utf8 tests/performance/diag_m05_stk22.py synthetique [--reps 20] [--out f.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
SEED = 20261227
LEVEL = 0.90
D = 10
M_CAL, M_CTL = 20, 36


# ------------------------------------------------------------------------------------------- artefacts réels
def artefacts(work: str, slug: str, org: str) -> dict:
    from benchmark_inventory_l10 import _env
    _env(Path(work))
    from src.inventory import protection as PR
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    seen = []
    real = PR.control

    def spy(tables, w, t, *, groups=None, thresholds=PR.Thresholds()):
        out = real(tables, w, t, groups=groups, thresholds=thresholds)
        seen.append((tables, w, t, dict(groups or {}), out, thresholds))
        return out
    PR.control = spy
    ws = get_workspace(slug)
    R.compute(ws, organization_id=org, actor="diag-stk22")
    PR.control = real
    res = []
    for tables, w, t, groups, out, th in seen:
        start = pd.Timestamp(tables["calibration_end"])
        cw = w[(w["origin"] >= start) & (w["last_day"] < pd.Timestamp(t)) & (w["p_cum"] > 0)]
        for name, ct in out["groups"].items():
            members = [k for k, g in groups.items() if g == name]
            sub = cw[cw["series_key"].isin(members)]
            rq = tables["groups"][name]["ratio_quantile"]
            res.append({"duree": tables["duration"], "groupe": name, **_group_stats(sub, rq, ct, th)})
        g = out.get("global")
        if g:
            res.append({"duree": tables["duration"], "groupe": "<global>",
                        **_group_stats(cw, tables["global"]["ratio_quantile"], g, th)})
    return {"mode": "artefacts", "groupes": res}


def _group_stats(sub: pd.DataFrame, rq: float, ct: dict, th) -> dict:
    """Statistiques publiées par `_cover` + couverture par série selon le volume (diagnostic)."""
    y, p = sub["y_cum"].to_numpy(float), sub["p_cum"].to_numpy(float)
    from src.models import uncertainty as U
    cov = sub.assign(_c=(y <= p * rq + U.DISCRETE_TOL), _p=p).groupby("series_key").agg(
        cov=("_c", "mean"), n=("_c", "size"), vol=("_p", "mean"))
    cov = cov[cov["n"] >= th.series_spread_min_windows]
    q = pd.qcut(cov["vol"], 4, labels=["Q1 faible", "Q2", "Q3", "Q4 fort"], duplicates="drop") \
        if len(cov) >= 8 else None
    by_vol = ({str(k): {"series": int(len(g)), "couverture_moyenne": round(float(g["cov"].mean()), 3),
                        "sous_tau_moins_10": int((g["cov"] < LEVEL - th.series_spread_gap).sum())}
               for k, g in cov.groupby(q, observed=True)} if q is not None else None)
    exp, lim = ct.get("series_below_gap_expected"), ct.get("series_below_gap_limit")
    # contrefactuel DIAGNOSTIQUE (jamais adopté) : même attendu binomial, au niveau de couverture OBSERVÉ du groupe
    cf = None
    if ct.get("coverage") is not None and len(cov):
        c = float(ct["coverage"])
        probs = [_binom_cdf(int(math.ceil(round((LEVEL - th.series_spread_gap) * int(m), 9))) - 1, int(m), c)
                 for m in cov["n"]]
        e = sum(probs)
        sd = math.sqrt(sum(x * (1 - x) for x in probs))
        cf = {"attendu": round(e, 2), "limite": round(e + th.heterogeneity_z * sd, 2)}
    return {"series": int(sub["series_key"].nunique()), "fenetres": int(len(sub)), "quantile": rq,
            "couverture": ct.get("coverage"), "verdict": ct.get("verdict"),
            "sous_tau_moins_10": ct.get("series_below_gap"), "attendu": None if exp is None else round(exp, 2),
            "limite": None if lim is None else round(lim, 2), "heterogene": ct.get("heterogeneous"),
            "contrefactuel_attendu_a_la_couverture_observee": cf, "par_volume": by_vol}


def _binom_cdf(k, n, p):
    return float(sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(0, max(-1, k) + 1)))


# ------------------------------------------------------------------------------------------- populations
def _windows(rng, mus, disp=None, prefix="S"):
    """Fenêtres disjointes : origine tous les D jours ; prévision = moyenne de 4 périodes passées de même loi."""
    mus = np.asarray(mus, float)
    n, m = len(mus), M_CAL + M_CTL
    mu = np.repeat(mus[:, None], m, axis=1)
    if disp is None:
        y = rng.poisson(mu)
        past = rng.poisson(mu[..., None], (n, m, 4))
    else:
        k = np.repeat(np.asarray(disp, float)[:, None], m, axis=1)
        y = rng.negative_binomial(k, k / (k + mu))
        past = rng.negative_binomial(k[..., None], (k / (k + mu))[..., None], (n, m, 4))
    p = past.mean(axis=2)
    t0 = pd.Timestamp("2024-01-01")
    origins = t0 + pd.to_timedelta(D * np.arange(m), unit="D")
    return pd.DataFrame({"series_key": np.repeat([f"{prefix}{i:05d}" for i in range(n)], m),
                         "origin": np.tile(origins, n), "y_cum": y.ravel().astype(float),
                         "p_cum": p.ravel().astype(float),
                         "last_day": np.tile(origins + pd.Timedelta(days=D), n)})


def _verdict(w: pd.DataFrame, groups: dict) -> dict:
    from src.inventory import protection as PR
    w = w.copy()
    w.attrs["duration"] = D
    cal_end = pd.Timestamp("2024-01-01") + pd.Timedelta(days=D * M_CAL)
    t = pd.Timestamp("2024-01-01") + pd.Timedelta(days=D * (M_CAL + M_CTL) + 1)
    tb = PR.calibrate(w, LEVEL, t, groups=groups, calibration_end=cal_end)
    ct = PR.control(tb, w, t, groups=groups)
    return {"tables": tb, "control": ct, "cal_end": cal_end}


def _summ(rows):
    a = pd.DataFrame(rows)
    out = {"repliques": int(len(a)), "taux_heterogene": round(float(a["heterogene"].mean()), 3),
           "taux_qualifie": round(float(a["qualifie"].mean()), 3)}
    for c in ("couverture", "sous", "attendu", "limite"):
        out[c + "_moyen"] = round(float(a[c].mean()), 3)
    return out


def _one(w, groups, name="g"):
    v = _verdict(w, groups)
    g = v["control"]["groups"].get(name) or {}
    return {"heterogene": bool(g.get("heterogeneous")),
            "qualifie": g.get("verdict") in ("qualifie", "qualifie_discret"),
            "verdict": g.get("verdict"), "couverture": g.get("coverage"), "sous": g.get("series_below_gap"),
            "attendu": g.get("series_below_gap_expected"), "limite": g.get("series_below_gap_limit")}


def synthetique(reps: int) -> dict:
    from src.inventory import protection as PR
    out = {"mode": "synthetique", "fenetres_par_serie": {"etalonnage": M_CAL, "controle": M_CTL}, "duree": D,
           "niveau": LEVEL, "verdicts_qualifies": [PR.QUALIFIED, PR.QUALIFIED_DISCRETE]}

    def rng(sc, r):
        return np.random.default_rng(np.random.SeedSequence([SEED, sc, r]))
    # A — séries homogènes (même volume λ·D = 60) à 100 puis 1 000
    # B — volumes différents (λ 2 à 12 par jour), même loi de Poisson : profils identiques
    # D — groupes croissants, distributions comparables (λ 2 à 12)
    for label, sc, low, high, sizes in (("A_homogene_lambda6", 1, 6, 6, (100, 1000)),
                                        ("B_D_volumes_2_a_12", 2, 2, 12, (50, 100, 200, 500, 1000, 2000)),
                                        ("A2_homogene_fort_volume_lambda12", 9, 12, 12, (100, 1000))):
        res = {}
        for n in sizes:
            rows = []
            for r in range(reps):
                g = rng(sc * 100 + n, r)
                mus = g.uniform(low, high, n) * D
                w = _windows(g, mus)
                rows.append(_one(w, {k: "g" for k in w["series_key"].unique()}))
            res[str(n)] = _summ(rows)
        out[label] = res
    # C — groupes de même taille (200), distributions différentes
    res = {}
    for label, sc, mk in (("poisson_lambda6", 3, lambda g, n: (np.full(n, 6.0 * D), None)),
                          ("binomiale_negative_k3_lambda6", 4, lambda g, n: (np.full(n, 6.0 * D), np.full(n, 3.0))),
                          ("poisson_lambda_2_a_12", 5, lambda g, n: (g.uniform(2, 12, n) * D, None))):
        rows = []
        for r in range(reps):
            g = rng(sc, r)
            mus, disp = mk(g, 200)
            w = _windows(g, mus, disp)
            rows.append(_one(w, {k: "g" for k in w["series_key"].unique()}))
        res[label] = _summ(rows)
    out["C_meme_taille_200"] = res
    # E — minorité atypique : 1 000 séries λ = 6 dont 5 % surdispersées (binomiale négative k = 1)
    rows, stable_down = [], []
    for r in range(reps):
        g = rng(6, r)
        n = 1000
        disp = np.where(np.arange(n) < 50, 1.0, np.nan)
        w = pd.concat([_windows(g, np.full(50, 6.0 * D), np.full(50, 1.0), "X"),
                       _windows(g, np.full(950, 6.0 * D), None, "S")], ignore_index=True)
        o = _one(w, {k: "g" for k in w["series_key"].unique()})
        rows.append(o)
        stable_down.append(950 if o["heterogene"] else 0)
        del disp
    out["E_minorite_atypique_5pct"] = {**_summ(rows), "series_stables_declassees_moyenne": float(np.mean(stable_down))}
    # F — une même série, avant et après l'ajout d'autres séries du même groupe
    rows = []
    for r in range(reps):
        g = rng(7, r)
        base = _windows(g, g.uniform(2, 12, 100) * D, None, "S")
        more = _windows(g, g.uniform(2, 12, 900) * D, None, "T")
        alone = _one(base, {k: "g" for k in base["series_key"].unique()})
        both = pd.concat([base, more], ignore_index=True)
        joined = _one(both, {k: "g" for k in both["series_key"].unique()})
        rows.append({"qualifie_a_100": alone["qualifie"], "qualifie_apres_ajout_de_900": joined["qualifie"]})
    a = pd.DataFrame(rows)
    out["F_meme_serie_avant_apres_ajout"] = {
        "repliques": reps, "groupe_qualifie_a_100": round(float(a["qualifie_a_100"].mean()), 3),
        "groupe_qualifie_a_1000": round(float(a["qualifie_apres_ajout_de_900"].mean()), 3),
        "repliques_ou_les_100_series_existantes_perdent_la_qualification": int(
            (a["qualifie_a_100"] & ~a["qualifie_apres_ajout_de_900"]).sum())}
    # G — séries similaires réparties dans 10 espaces de 100 (groupes indépendants) contre un espace de 1 000
    rows = []
    for r in range(reps):
        g = rng(8, r)
        w = _windows(g, g.uniform(2, 12, 1000) * D, None, "S")
        keys = sorted(w["series_key"].unique())
        one = _one(w, {k: "g" for k in keys})
        split = [_one(w[w["series_key"].isin(keys[i:i + 100])], {k: "g" for k in keys[i:i + 100]})
                 for i in range(0, 1000, 100)]
        rows.append({"un_espace_qualifie": one["qualifie"],
                     "espaces_qualifies_sur_10": sum(s["qualifie"] for s in split)})
    a = pd.DataFrame(rows)
    out["G_dix_espaces_de_100_contre_un_de_1000"] = {
        "repliques": reps, "un_espace_de_1000_qualifie": round(float(a["un_espace_qualifie"].mean()), 3),
        "espaces_de_100_qualifies_en_moyenne_sur_10": round(float(a["espaces_qualifies_sur_10"].mean()), 2)}
    # H — dispersion de l'effectif « sous τ − 10 » sous l'hypothèse nulle : variance réelle contre binomiale
    rows = []
    for r in range(reps):
        g = rng(10, r)
        w = _windows(g, np.full(1000, 6.0 * D), None, "S")
        rows.append(_one(w, {k: "g" for k in w["series_key"].unique()}))
    a = pd.DataFrame(rows)
    out["H_independance_lambda6_1000"] = {
        "ecart_type_observe_entre_repliques": round(float(a["sous"].std(ddof=1)), 2),
        "ecart_type_binomial_suppose": round(float(((a["limite"] - a["attendu"]) / 2.0).mean()), 2),
        "couverture_min_max": [round(float(a["couverture"].min()), 3), round(float(a["couverture"].max()), 3)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["artefacts", "synthetique"])
    ap.add_argument("arg", nargs="*")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args()
    res = artefacts(*a.arg) if a.mode == "artefacts" else synthetique(a.reps)
    txt = json.dumps(res, ensure_ascii=False, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt[:6000])


if __name__ == "__main__":
    main()
