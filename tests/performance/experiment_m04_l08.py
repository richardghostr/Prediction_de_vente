"""Expériences M04-L08 : multi-horizons (7, 14, 28, 90), stratégies directe et récursive, hiérarchie.

Protocole et règles de décision fixés avant exécution : `docs/module_04/PROTOCOLE_L08.md`.

Trois phases, l'une après l'autre (un seul traitement lourd à la fois) :

1. `produce` : pour chaque entreprise de développement, un sous-processus ré-apprend chaque modèle à chaque
   origine (données <= o) et prévoit la fenêtre ]o, o + h_max] par la stratégie étudiée. Seules les données
   jusqu'à la fin de la validation de développement sont lues (ni test-dev, ni jeu final).
2. `analyse` (sans apprentissage) : métriques par horizon et par tranche sur la population commune, règles D1 à
   D3, cohérence et précision hiérarchiques.
3. `probe` (sans apprentissage) : sonde D5 sur les prévisions L07 de développement (abstention sur les séries
   difficiles et sélection).

    python -X utf8 tests/performance/experiment_m04_l08.py produce --work DIR
    python -X utf8 tests/performance/experiment_m04_l08.py analyse --work DIR --save f.json
    python -X utf8 tests/performance/experiment_m04_l08.py probe --l07 DIR_L07 --save g.json
"""
from __future__ import annotations

import argparse
import dataclasses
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

from benchmark_m04_reference import free_gib, make, model_params, peak_rss_mib, spec_for  # noqa: E402
from experiment_m04_l07 import load  # noqa: E402

OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}
THREADS = 4
MIN_FREE = 2.0                      # Gio libres exigés avant chaque sous-processus (protocole §8)
BUDGET_S = 45 * 60                  # budget total annoncé (protocole §8)
H = 7                               # horizon d'entraînement de production
STEP = 14                           # pas entre origines (protocole §3)
PLAN = {"long": ((7, 14, 28, 90), 4), "large": ((7, 14, 28, 90), 4), "court": ((7, 14, 28), 3)}
BASELINES = ("naive", "seasonal_naive", "weekday_mean")
REFERENCES = ("seasonal_naive", "weekday_mean")
ENSEMBLE_MEMBERS = ("weekday_mean", "ets", "gbm_recursif")
GAIN_DIRECT = 0.05                  # D2 : gain relatif exigé sur J8-90
J17_TOLERANCE = 0.01                # D2 : dégradation tolérée sur J1-7
REF_MARGIN = 0.05                   # D1 : écart à la meilleure référence signalé


def origins_for(sp, horizons, n):
    """Dernière origine dont la fenêtre du plus long horizon tient avant la fin de validation, puis tous les
    STEP jours en remontant (protocole §3)."""
    v1 = pd.Timestamp(sp["validation"][1])
    last = v1 - pd.Timedelta(days=max(horizons))
    return sorted(last - pd.Timedelta(days=STEP * k) for k in range(n))


# --------------------------------------------------------------------------- phase 1 : prévisions
def old_recursive(model, history, future, block):
    """Chemin d'AVANT L08 (diagnostic D3, ML-28) : blocs réinjectés comme ventes observées."""
    s = model.spec
    origin = future[s.date_col].min() - pd.Timedelta(days=1)
    n = int((future[s.date_col].max() - origin).days)
    pred = pd.Series(np.nan, index=future.index)
    traces = []
    work = history
    for start in range(0, n, block):
        lo = origin + pd.Timedelta(days=start + 1)
        b = future[(future[s.date_col] >= lo) & (future[s.date_col] < lo + pd.Timedelta(days=block))].copy()
        b[s.target] = np.nan
        p = np.clip(model.predict(work, b).reindex(b.index).to_numpy(float), 0, None)
        pred.loc[b.index] = p
        traces.append(model.last_fallback.reindex(b.index))
        work = pd.concat([work, b.assign(**{s.target: p})], ignore_index=True)
    trace = pd.concat(traces).reindex(future.index)
    model.last_fallback = trace
    return pred


def produce_child(company: str, out: str) -> int:
    from src.evaluation.backtest import backtest
    from src.inference.predict import predict_path
    from src.models.ensemble import combine
    from src.models.global_gbm import GlobalGBMForecaster
    df, _, sp = load(company)
    v1 = pd.Timestamp(sp["validation"][1])
    df = df[df["date"] <= v1].reset_index(drop=True)          # ni test-dev, ni jeu final
    horizons, n = PLAN[company]
    hmax = max(horizons)
    spec = spec_for(sp)
    origins = origins_for(sp, horizons, n)
    keep = ["series_key", "store_id", "product_id", "origin", "date", "h", "y_true", "y_pred",
            "fallback_method", "fallback_source", "fallback_motif"]
    preds, cost = {}, {}

    def add(name, p, fit_s, pred_s):
        p = p[keep].assign(model=name)
        preds.setdefault(name, []).append(p)
        c = cost.setdefault(name, {"fit_s": 0.0, "predict_s": 0.0})
        c["fit_s"] += fit_s
        c["predict_s"] += pred_s

    def gbm(h):
        params, hold = model_params("lightgbm", sp)
        return GlobalGBMForecaster(dataclasses.replace(spec, horizon=h), {**params, "n_jobs": THREADS},
                                   seed=42, inner_holdout_days=hold)

    for o in origins:
        train = df[df["date"] <= o]
        by_name = {}
        for name in (*BASELINES, "ets"):
            m = make(name, spec, sp)
            t = time.perf_counter()
            m.fit(train)
            fit_s = time.perf_counter() - t
            t = time.perf_counter()
            p = backtest(m, df, [o], hmax, v1, spec)                 # direct : un appel sur tout l'horizon
            add(name, p, fit_s, time.perf_counter() - t)
            by_name[name] = p.assign(model=name)
            if name == "ets":
                t = time.perf_counter()
                p = backtest(m, df, [o], hmax, v1, spec,
                             predictor=lambda hist, fut, m=m: old_recursive(m, hist, fut, H))
                add("ets_recursif_ancien", p, 0.0, time.perf_counter() - t)
        m = gbm(H)
        t = time.perf_counter()
        m.fit(train)
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        p = backtest(m, df, [o], hmax, v1, spec, predictor=lambda hist, fut, m=m: predict_path(m, hist, fut, H)[0])
        add("gbm_recursif", p, fit_s, time.perf_counter() - t)
        by_name["gbm_recursif"] = p.assign(model="gbm_recursif")
        for h in horizons:
            if h == H:
                continue
            m = gbm(h)
            t = time.perf_counter()
            m.fit(train)
            fit_s = time.perf_counter() - t
            t = time.perf_counter()
            p = backtest(m, df, [o], h, v1, dataclasses.replace(spec, horizon=h))   # direct dans son horizon
            add(f"gbm_direct_{h}", p, fit_s, time.perf_counter() - t)
        t = time.perf_counter()
        ens = combine([by_name[x] for x in ENSEMBLE_MEMBERS])
        add("ensemble", ens.assign(model="ensemble"), 0.0, time.perf_counter() - t)
        print(f"  {company} origine {o.date()} : {sum(c['fit_s'] + c['predict_s'] for c in cost.values()):.0f} s",
              flush=True)
    res = {"company": company, "origins": [str(o.date()) for o in origins], "horizons": list(horizons),
           "preds": {k: pd.concat(v, ignore_index=True) for k, v in preds.items()},
           "cost": {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in cost.items()},
           "peak_rss_mib": peak_rss_mib(), "series": int(df["series_key"].nunique()) if "series_key" in df else
           int(df.groupby(["store_id", "product_id"]).ngroups),
           "splits": {k: [str(v[0].date()), str(v[1].date())] for k, v in sp.items()
                      if k in ("train", "validation", "test")}}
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
KEYS = ["origin", "series_key", "h"]


def common(frames):
    ok = None
    for p in frames:
        k = pd.MultiIndex.from_frame(p.loc[p["y_true"].notna() & p["y_pred"].notna(), KEYS])
        ok = k if ok is None else ok.intersection(k)
    return ok


def restrict(p, idx):
    return p[pd.MultiIndex.from_frame(p[KEYS]).isin(idx)]


def _rel(a, b):
    return None if a is None or b is None or b == 0 else (a - b) / b


def weekly_beyond(p, lo):
    """WAPE hebdomadaire des semaines complètes dont tous les jours sont >= lo (J8-90 : lo = 8)."""
    from src.evaluation.metrics import weekly_sums
    q = p.dropna(subset=["y_true", "y_pred"])
    w = weekly_sums(q).reset_index()
    w = w[w["_week"] * 7 + 1 >= lo]
    d = float(w["y_true"].abs().sum())
    return float((w["y_pred"] - w["y_true"]).abs().sum()) / d if d > 0 else None


def hierarchy_accuracy(p, horizon):
    """Précision des agrégats COMPLETS (toutes séries prévues et admissibles) : magasin et entreprise, par
    semaine (depuis l'origine) et par mois civil ; agrégats partiels comptés."""
    q = p[p["h"] <= horizon].copy()
    nser = q.groupby("store_id")["series_key"].nunique()
    q["_ok"] = q["y_true"].notna() & q["y_pred"].notna()
    q["_week"] = (q["h"] - 1) // 7
    q["_month"] = q["date"].dt.to_period("M")
    out = {}
    for level, by in (("magasin", ["store_id"]), ("entreprise", [])):
        for period, col in (("semaine", "_week"), ("mois", "_month")):
            g = q.groupby(["origin", *by, col])
            agg = g.agg(y_true=("y_true", "sum"), y_pred=("y_pred", "sum"), ok=("_ok", "all"),
                        days=("date", "nunique"), series=("series_key", "nunique"),
                        first=("date", "min"), last=("date", "max")).reset_index()
            expected = (agg["store_id"].map(nser) if by else len(q["series_key"].unique()))
            if period == "semaine":
                full_period = agg["days"] == 7
            else:
                mstart = agg["_month"].dt.start_time
                mend = agg["_month"].dt.end_time.dt.normalize()
                full_period = (agg["first"] == mstart) & (agg["last"] == mend)
            complete = agg["ok"] & full_period & (agg["series"] == expected)
            a = agg[complete]
            d = float(a["y_true"].abs().sum())
            out[f"{level}/{period}"] = {"agregats": int(complete.sum()), "partiels": int((~complete).sum()),
                                        "WAPE": float((a["y_pred"] - a["y_true"]).abs().sum()) / d if d > 0 else None}
    return out


def hierarchy_coherence(p, horizon):
    from src.forecasting import hierarchy
    q = p[(p["h"] <= horizon) & p["y_pred"].notna()]
    res = {}
    for o, g in q.groupby("origin"):
        c = hierarchy.check(g, date_col="date", series_cols=["store_id", "product_id"], qty_col="y_pred",
                            origin=pd.Timestamp(o), last=pd.Timestamp(o) + pd.Timedelta(days=horizon))
        res[str(pd.Timestamp(o).date())] = c["ok"]
    return {"origines_controlees": len(res), "toutes_coherentes": all(res.values())}


def analyse(work: Path, companies) -> dict:
    from src.evaluation.horizons import evaluate
    out = {"protocol": "docs/module_04/PROTOCOLE_L08.md", "companies": {}}
    for c in companies:
        f = work / f"{c}.pkl"
        if not f.exists():
            out["companies"][c] = {"status": "non évalué", "motif": "prévisions non produites"}
            continue
        r = pickle.load(open(f, "rb"))
        P = r["preds"]
        comp = {"origins": r["origins"], "series": r["series"], "cost": r["cost"], "peak_rss_mib": r["peak_rss_mib"],
                "horizons": {}}
        for h in r["horizons"]:
            names = [*BASELINES, "ets", "gbm_recursif", "ensemble"] + ([f"gbm_direct_{h}"] if h != H else [])
            frames = {n: P[n][P[n]["h"] <= h] for n in names}
            idx = common(frames.values())
            block = {"common_rows": int(len(idx)), "strategies": {}}
            for n, p in frames.items():
                truth = p[p["y_true"].notna()]
                ev = evaluate(restrict(p, idx), h)
                ev["coverage"] = {"rows_with_truth": int(len(truth)), "predicted": int(truth["y_pred"].notna().sum()),
                                  "abstentions": int(truth["y_pred"].isna().sum()),
                                  "fallback_rows": int((~truth["fallback_method"].fillna("modele")
                                                        .isin(["modele", "abstention"])).sum())}
                ev["weekly_WAPE_J8plus"] = weekly_beyond(restrict(p, idx), 8) if h > H else None
                block["strategies"][n] = ev
            # D1 : écart à la meilleure référence, par tranche
            refs = {}
            for b_i, band in enumerate(block["strategies"]["ets"]["bands"]):
                vals = {n: block["strategies"][n]["bands"][b_i]["weekly_WAPE"] for n in REFERENCES}
                vals = {k: v for k, v in vals.items() if v is not None}
                best = min(vals.values()) if vals else None
                refs[band["band"]] = {"best_reference": min(vals, key=vals.get) if vals else None, "value": best,
                                      "worse_than_reference_by_5pct": [
                                          n for n in names if n not in REFERENCES and best is not None
                                          and (block["strategies"][n]["bands"][b_i]["weekly_WAPE"] or 0) >
                                          best * (1 + REF_MARGIN)]}
            block["references"] = refs
            # D2 : direct contre récursif
            if h > H:
                rec, dire = block["strategies"]["gbm_recursif"], block["strategies"][f"gbm_direct_{h}"]
                j17 = (rec["bands"][0]["weekly_WAPE"], dire["bands"][0]["weekly_WAPE"])
                block["D2"] = {"recursif_J8plus": rec["weekly_WAPE_J8plus"],
                               "direct_J8plus": dire["weekly_WAPE_J8plus"],
                               "gain_relatif_direct": (None if rec["weekly_WAPE_J8plus"] in (None, 0) else
                                                       (rec["weekly_WAPE_J8plus"] - dire["weekly_WAPE_J8plus"])
                                                       / rec["weekly_WAPE_J8plus"]),
                               "J1_7_recursif": j17[0], "J1_7_direct": j17[1], "J1_7_ecart": _rel(j17[1], j17[0])}
            # D3 : ETS par blocs réinjectés (avant L08) contre ETS direct, population commune des deux
            old = P["ets_recursif_ancien"][P["ets_recursif_ancien"]["h"] <= h]
            i2 = common([frames["ets"], old])
            e_new, e_old = evaluate(restrict(frames["ets"], i2), h), evaluate(restrict(old, i2), h)
            a_new = restrict(frames["ets"], i2).sort_values(KEYS)["y_pred"].to_numpy()
            a_old = restrict(old, i2).sort_values(KEYS)["y_pred"].to_numpy()
            block["D3"] = {"ets_direct": e_new["weekly_WAPE"], "ets_recursif_ancien": e_old["weekly_WAPE"],
                           "ecart_relatif": _rel(e_old["weekly_WAPE"], e_new["weekly_WAPE"]),
                           "lignes_differentes": int((~np.isclose(a_new, a_old, rtol=1e-9, atol=1e-9)).sum()),
                           "methodes_ancien": {str(k): int(v)
                                               for k, v in old["fallback_method"].value_counts().items()},
                           "methodes_direct": {str(k): int(v) for k, v in frames["ets"]["fallback_method"]
                                               .value_counts().items()}}
            block["hierarchie"] = {n: {"coherence": hierarchy_coherence(frames[n], h),
                                       "precision": hierarchy_accuracy(restrict(frames[n], idx), h)}
                                   for n in ("gbm_recursif", "ets", "ensemble")}
            comp["horizons"][str(h)] = block
        if c == "court":
            comp["horizons"]["90"] = {"status": "non évalué",
                                      "motif": "aucune origine avec 90 jours de vérité avant la fin de validation "
                                               "et au moins 56 jours d'historique (protocole §3)"}
        out["companies"][c] = comp
    # décision D2 (long ET large, horizon 90 : J8-90)
    d2 = {c: out["companies"][c]["horizons"].get("90", {}).get("D2") for c in ("long", "large")
          if c in out["companies"] and "horizons" in out["companies"][c]}
    gains = [v["gain_relatif_direct"] for v in d2.values() if v]
    j17 = [v["J1_7_ecart"] for v in d2.values() if v]
    adopt = (len(gains) == 2 and all(g is not None and g >= GAIN_DIRECT for g in gains)
             and all(x is not None and x <= J17_TOLERANCE for x in j17))
    out["decision_D2"] = {"par_entreprise": d2, "adopter_direct": adopt,
                          "regle": f"gain >= {GAIN_DIRECT:.0%} sur J8-90 (long ET large) et J1-7 dégradé <= "
                                   f"{J17_TOLERANCE:.0%}"}
    return out


# --------------------------------------------------------------------------- phase 3 : sonde D5
def probe(l07: Path) -> dict:
    from src.forecasting import selection as sel
    r = pickle.load(open(l07 / "long.pkl", "rb"))
    names = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "ensemble")
    preds = {n: r["preds"][n] for n in names}
    pol = sel.Policy()
    base = sel.select(preds, pol)
    best = base["best_score_model"]
    p = preds[best]
    q = p.dropna(subset=["y_true", "y_pred"])
    err = (q.assign(e=(q["y_pred"] - q["y_true"]).abs()).groupby("series_key")
           .agg(e=("e", "sum"), y=("y_true", "sum")))
    order = (err["e"] / err["y"].where(err["y"] > 0)).fillna(np.inf).sort_values(ascending=False).index.tolist()
    n_series = len(order)
    out = {"source": "prévisions L07 de développement, entreprise « long », bloc de sélection, h = 7",
           "reference_decision": {"selected": base["selected"], "best_score_model": best}, "cases": {}}
    for share in (0.04, 0.12):
        k = max(1, math.floor(share * n_series))
        hard = set(order[:k])
        sly = p.copy()
        m = sly["series_key"].isin(hard)
        sly.loc[m, "y_pred"] = np.nan
        sly.loc[m, "fallback_method"] = "abstention"
        name = f"{best}_abstient"
        d = sel.select({**preds, name: sly}, pol)
        out["cases"][f"{share:.0%}"] = {
            "series_en_abstention": k, "part_des_series": k / n_series,
            "admissible": name not in d["excluded"], "motif_exclusion": d["excluded"].get(name),
            "selected": d["selected"], "best_score_model": d["best_score_model"], "common_rows": d["common_rows"],
            "score_abstient": d["metrics"].get(name, {}).get("weekly_WAPE"),
            "score_original_meme_population": d["metrics"].get(best, {}).get("weekly_WAPE"),
            "gagne_par_abstention": d["selected"] == name and base["selected"] != best}
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["produce", "analyse", "probe", "_child"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--work", type=Path)
    ap.add_argument("--l07", type=Path)
    ap.add_argument("--save", type=Path)
    ap.add_argument("--companies", default="long,large,court")
    a = ap.parse_args(argv)
    companies = a.companies.split(",")
    if a.phase == "_child":
        return produce_child(a.args[0], a.args[1])
    t = time.perf_counter()
    if a.phase == "produce":
        produce(a.work, companies)
        print(f"total : {time.perf_counter() - t:.1f} s")
        return 0
    res = analyse(a.work, companies) if a.phase == "analyse" else probe(a.l07)
    res["seconds"] = round(time.perf_counter() - t, 1)
    text = json.dumps(res, ensure_ascii=False, indent=1, default=_json_default, allow_nan=False)
    if a.save:
        a.save.write_text(text, encoding="utf-8")
    print(text[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
