"""Consolidation métier M04, lot B : biais sur Iowa (commandes de détaillants), développement seulement.

Protocole pré-enregistré : `docs/module_04/PROTOCOLE_CONSOLIDATION_METIER.md` §2 (diagnostic, H-B1 à H-B3,
règle d'adoption B-a à B-f). Réutilise les runs du banc K5 (`experiment_m04_k5_reel.py produce`) : aucune
nouvelle exécution du moteur, aucune lecture des parties scellées.

    python -X utf8 tests/performance/experiment_m04_metier_iowa.py diagnostic --jeu iowa_liquor --work <dossier>
    python -X utf8 tests/performance/experiment_m04_metier_iowa.py hypotheses --jeu iowa_liquor --work <dossier>

Les quantités d'Iowa sont des **commandes de détaillants** (achats auprès du distributeur), jamais une demande de
consommateurs. Ajustement = prévisions de validation du run M04 (modèle appris sur le train seul) ; vérification =
prévisions de test du développement (modèle réentraîné sur train + validation), déjà lues en K5 : vérification
non aveugle, déclarée.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment_m04_k5_reel as k5  # noqa: E402

ROOT, rn = k5.ROOT, k5.rn
BOOTSTRAP_SEED = 33301          # pré-enregistrée (lot B), hors des graines finales
BOOTSTRAP_N = 2000
WEEKS_BACK = 8                  # H-B1 et H-B3 : 8 dernières semaines connues
H_B3_CLASSES = ("intermittent", "sporadique_volumineux")
H_B3_MIN_KNOWN_DAYS = 28        # H-B3 : moins de 28 jours connus sur 56 → prévision M04 conservée (déclaré)
R_BOUNDS = (0.5, 2.0)
LEVELS = (0.1, 0.5, 0.9)
Z1 = "zero_observe"


# ------------------------------------------------------------------------------------------------ données
def _runs(jeu: str, work: Path) -> Dict[str, Any]:
    b = k5._load(work / jeu / "m04" / "bench.json")
    r = b["result"]
    if r.get("status") != "ok":
        raise SystemExit(f"run M04 non disponible : {r.get('status')} {r.get('motif')}")
    run_dir, rep = Path(r["run_dir"]), Path(r["report_dir"])
    run = k5._load(run_dir / "run.json")
    vp = pd.read_csv(run_dir / "validation_predictions.csv").assign(origin=lambda d: d["origin"].astype(str))
    tp = pd.read_csv(rep / "test_predictions.csv").assign(origin=lambda d: d["origin"].astype(str))
    for d in (vp, tp):
        d["date"] = pd.to_datetime(d["date"])
    prof = k5._load(run_dir / "series_profiles.json")["series"]
    out = {"bench": b, "run_dir": run_dir, "run": run, "selected": run["selected"], "val": vp, "test": tp,
           "demand": {k: v["classes"]["demande"] for k, v in prof.items()},
           "quantiles": k5._load(run_dir / "quantiles.json") or {}}
    l00 = work / jeu / "l00" / "l00_test.csv"
    out["l00_test"] = (pd.read_csv(l00).assign(origin=lambda d: d["origin"].astype(str)) if l00.exists() else None)
    return out


def _history(jeu: str) -> pd.DataFrame:
    c = k5.canonical(jeu)
    c["series_key"] = c["store_id"] + " / " + c["product_id"]
    return c


def _matrix(hist: pd.DataFrame) -> pd.DataFrame:
    """Quantité par jour (lignes) et série (colonnes) ; jour absent ou inconnu = NaN."""
    m = hist.pivot_table(index="date", columns="series_key", values="quantity", aggfunc="sum", dropna=False)
    known = hist[hist["quantity"].notna()].pivot_table(index="date", columns="series_key", values="quantity",
                                                       aggfunc="count")
    m = m.where(known.reindex_like(m).fillna(0) > 0)
    return m.reindex(pd.date_range(hist["date"].min(), hist["date"].max()))


# ------------------------------------------------------------------------------------------------ diagnostic
def diagnostic(jeu: str, work: Path) -> Dict[str, Any]:
    R = _runs(jeu, work)
    hist = _history(jeu)
    sp = R["bench"]["info"]["splits"]
    val_end = pd.Timestamp(sp["validation"][1])
    h = hist[hist["date"] <= val_end].copy()            # test du développement exclu du diagnostic
    doc: Dict[str, Any] = {"perimetre": f"développement, du {sp['train'][0]} au {sp['validation'][1]} "
                                        "(test du développement exclu)",
                           "nature": "commandes de détaillants auprès du distributeur, pas une demande de "
                                     "consommateurs",
                           "series": int(h["series_key"].nunique()), "stores": int(h["store_id"].nunique()),
                           "products": int(h["product_id"].nunique())}
    # complétude par magasin et par mois
    h["month"] = h["date"].dt.strftime("%Y-%m")
    comp = h.groupby(["store_id", "month"])["quantity"].apply(lambda s: float(s.notna().mean()))
    doc["completude"] = {"store_months": int(len(comp)), "min": float(comp.min()), "median": float(comp.median()),
                         "below_0_99": int((comp < 0.99).sum())}
    # validité des zéros
    k = h[h["quantity"].notna()]
    ordered = k[k["quantity"] > 0].groupby("store_id")["date"].apply(set)
    z = k[k["quantity"] == 0]
    store_active = np.array([d in ordered.get(s, set()) for s, d in zip(z["store_id"], z["date"])])
    doc["zeros"] = {"known_rows": int(len(k)), "zero_rows": int(len(z)), "zero_share": float(len(z) / len(k)),
                    "on_days_without_any_store_order": float(1 - store_active.mean()),
                    "on_days_store_ordered_other_products": float(store_active.mean()),
                    "lecture": "un zéro un jour sans aucune commande du magasin peut être un jour sans livraison "
                               "(calendrier de commande), pas une absence de besoin"}
    # fréquence naturelle de commande par magasin
    freq = {}
    for s, days in ordered.items():
        dd = pd.Series(sorted(days))
        span_weeks = max(1.0, (h["date"].max() - h["date"].min()).days / 7)
        wd = dd.dt.dayofweek.value_counts(normalize=True)
        freq[s] = {"order_days_per_week": float(len(dd) / span_weeks), "dominant_weekday": int(wd.index[0]),
                   "dominant_weekday_share": float(wd.iloc[0])}
    doc["frequence_commande"] = {"stores": freq,
                                 "median_order_days_per_week": float(np.median([v["order_days_per_week"]
                                                                                for v in freq.values()]))}
    # distribution des quantités positives
    pos = k.loc[k["quantity"] > 0, "quantity"].to_numpy(float)
    doc["quantites_positives"] = {"n": int(len(pos)),
                                  **{f"p{int(q * 100)}": float(np.quantile(pos, q))
                                     for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
                                  "max": float(pos.max()), "share_multiple_of_6": float(np.mean(pos % 6 == 0)),
                                  "share_multiple_of_12": float(np.mean(pos % 12 == 0))}
    # profils
    dem = pd.Series(R["demand"])
    doc["profils_demande"] = {str(c): int(n) for c, n in dem.value_counts().items()}
    # changements de niveau (trimestres)
    h["quarter"] = h["date"].dt.to_period("Q").astype(str)
    qt = h.groupby(["series_key", "quarter"])["quantity"].sum().unstack()
    full_q = [q for q in qt.columns if h[h["quarter"] == q]["date"].nunique() >= 80]
    if len(full_q) >= 2:
        last, prev = qt[full_q[-1]], qt[full_q[:-1]].mean(axis=1)
        ratio = (last / prev).where(prev > 0)
        doc["niveau"] = {"quarters": full_q, "total_by_quarter": {q: float(qt[q].sum()) for q in full_q},
                         "series_ratio_last_vs_previous": {"median": float(ratio.median()),
                                                           "above_2": int((ratio > 2).sum()),
                                                           "below_0_5": int((ratio < 0.5).sum()),
                                                           "undefined_previous_zero": int(ratio.isna().sum())}}
    # couverture Z1 et contribution au biais
    doc["z1"] = {}
    for part, df in (("validation", R["val"]), ("test_dev", R["test"])):
        d = df[(df["model"] == R["selected"]) & (df["h"] <= 7) & df["y_true"].notna() & df["y_pred"].notna()]
        on = d["fallback_method"].astype(str) == Z1
        err = float((d["y_pred"] - d["y_true"]).sum())
        doc["z1"][part] = {"rows": int(len(d)), "z1_rows_share": float(on.mean()),
                           "actual_volume_on_z1_rows": float(d.loc[on, "y_true"].sum()),
                           "actual_volume_total": float(d["y_true"].sum()),
                           "bias_contribution_share": (float((d.loc[on, "y_pred"] - d.loc[on, "y_true"]).sum()
                                                             / err) if err else None)}
    doc["contribution_biais"] = {}
    for part, df in (("validation", R["val"]), ("test_dev", R["test"])):
        d = df[(df["h"] <= 7) & df["y_true"].notna() & df["y_pred"].notna()].copy()
        d["classe"] = d["series_key"].map(R["demand"]).fillna("inconnue")
        out = {}
        for model, g in d.groupby("model"):
            tot = float(g["y_true"].sum())
            by = g.groupby("classe").apply(lambda x: float((x["y_pred"] - x["y_true"]).sum()), include_groups=False)
            out[str(model)] = {"bias_pct": float((g["y_pred"] - g["y_true"]).sum() / tot) if tot else None,
                               "by_class_points": {c: (v / tot if tot else None) for c, v in by.items()},
                               "by_class_volume_share": {c: float(x["y_true"].sum() / tot) if tot else None
                                                         for c, x in g.groupby("classe")}}
        sel = d[d["model"] == R["selected"]]
        tot = float(sel["y_true"].sum())
        out["selected_by_method"] = {str(mth): {"rows": int(len(g)), "bias_points": float((g["y_pred"]
                                                                                          - g["y_true"]).sum() / tot)}
                                     for mth, g in sel.groupby(sel["fallback_method"].astype(str))} if tot else {}
        doc["contribution_biais"][part] = out
    doc["selected"] = R["selected"]
    return doc


# ------------------------------------------------------------------------------------------------ mesures
def _daily(df: pd.DataFrame, table: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from src.forecasting.selection import _weekly_wape
    from src.models import uncertainty
    d = df[(df["h"] <= 7) & df["y_true"].notna()]
    abst = int(d["y_pred"].isna().sum())
    d = d[d["y_pred"].notna()]
    y, f = d["y_true"].to_numpy(float), d["y_pred"].to_numpy(float)
    out = {"rows": int(len(d)), "abstentions": abst, "MAE": float(np.mean(np.abs(f - y))) if len(d) else None,
           "bias_pct": float((f - y).sum() / y.sum()) if y.sum() > 0 else None,
           "weekly_WAPE_moteur": _weekly_wape(d) if len(d) else None}
    wk = uncertainty.weekly(d[["series_key", "origin", "h", "y_true", "y_pred"]])
    out["weekly_WAPE_strict"] = (float(np.abs(wk["y_pred"] - wk["y_true"]).sum() / wk["y_true"].sum())
                                 if len(wk) and wk["y_true"].sum() > 0 else None)
    out["weekly_WAPE_std_by_origin"] = _std_by_origin(wk)
    out.update(_quantile_scores(y, f, table))
    return out


def _std_by_origin(wk: pd.DataFrame) -> Optional[float]:
    vals = [float(np.abs(g["y_pred"] - g["y_true"]).sum() / g["y_true"].sum())
            for _, g in wk.groupby("origin") if g["y_true"].sum() > 0]
    return float(np.std(vals, ddof=1)) if len(vals) >= 2 else None


def _quantile_scores(y: np.ndarray, f: np.ndarray, table: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from src.models import uncertainty
    if not table or not len(y):
        return {"coverage_80": None, "pinball_10_50_90": None, "motif_quantiles": "table non étalonnée"}
    q = uncertainty.quantiles(table, f)
    if not all(a in q and np.isfinite(q[a]).any() for a in LEVELS):
        return {"coverage_80": None, "pinball_10_50_90": None, "motif_quantiles": "niveaux 10/50/90 indisponibles"}
    ok = np.isfinite(q[0.1]) & np.isfinite(q[0.9])
    cov = float(np.mean((y[ok] >= q[0.1][ok]) & (y[ok] <= q[0.9][ok]))) if ok.sum() else None
    pins = [rn._pinball(y, q[a], a) for a in LEVELS]
    return {"coverage_80": cov, "pinball_10_50_90": float(np.mean(pins)) if None not in pins else None}


def _weekly_frame(df: pd.DataFrame) -> pd.DataFrame:
    from src.models import uncertainty
    d = df[(df["h"] <= 7) & df["y_true"].notna() & df["y_pred"].notna()]
    return uncertainty.weekly(d[["series_key", "origin", "h", "y_true", "y_pred"]])


def _weekly_scores(wk: pd.DataFrame, table: Optional[Dict[str, Any]], abst: int) -> Dict[str, Any]:
    y, f = wk["y_true"].to_numpy(float), wk["y_pred"].to_numpy(float)
    out = {"weeks": int(len(wk)), "abstentions": abst, "MAE": None, "motif_MAE": "pas de restitution quotidienne",
           "bias_pct": float((f - y).sum() / y.sum()) if y.sum() > 0 else None,
           "weekly_WAPE_strict": float(np.abs(f - y).sum() / y.sum()) if y.sum() > 0 else None,
           "weekly_WAPE_std_by_origin": _std_by_origin(wk)}
    out["weekly_WAPE_moteur"] = out["weekly_WAPE_strict"]      # semaines complètes : les deux définitions coïncident
    out.update(_quantile_scores(y, f, table))
    return out


# ------------------------------------------------------------------------------------------------ hypothèses
def _h_b1(base: pd.DataFrame, mat: pd.DataFrame) -> pd.DataFrame:
    """Total hebdomadaire = moyenne des totaux des 8 dernières semaines entièrement connues avant l'origine."""
    wk = _weekly_frame(base)
    vals = []
    for (s, o), _ in wk.groupby(["series_key", "origin"]):
        col = mat[s] if s in mat.columns else None
        o_ts = pd.Timestamp(o)
        tot = []
        if col is not None:
            for kk in range(2 * WEEKS_BACK):
                blk = col.reindex(pd.date_range(o_ts - pd.Timedelta(days=7 * kk + 6), o_ts - pd.Timedelta(days=7 * kk)))
                if blk.notna().all():
                    tot.append(float(blk.sum()))
                if len(tot) == WEEKS_BACK:
                    break
        vals.append(float(np.mean(tot)) if tot else np.nan)
    wk = wk.copy()
    wk["y_pred_m04"] = wk["y_pred"]
    wk["hb1"] = vals
    wk["repli_m04"] = wk["hb1"].isna()
    wk["y_pred"] = wk["hb1"].fillna(wk["y_pred_m04"])
    return wk


def _r_factors(val: pd.DataFrame, demand: Dict[str, str]) -> Dict[str, Any]:
    d = val[(val["h"] <= 7) & val["y_true"].notna() & val["y_pred"].notna()].copy()
    d["classe"] = d["series_key"].map(demand).fillna("inconnue")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = {}
    for c, g in sorted(d.groupby("classe")):
        by_o = g.groupby("origin")[["y_true", "y_pred"]].sum()
        if by_o["y_pred"].sum() <= 0:
            out[c] = {"r": None, "applied": False, "motif": "prévision nulle sur la validation (rapport indéfini)"}
            continue
        r = float(by_o["y_true"].sum() / by_o["y_pred"].sum())
        idx = rng.integers(0, len(by_o), size=(BOOTSTRAP_N, len(by_o)))
        yt, yp = by_o["y_true"].to_numpy()[idx].sum(axis=1), by_o["y_pred"].to_numpy()[idx].sum(axis=1)
        rb = yt[yp > 0] / yp[yp > 0]
        lo, hi = (float(np.quantile(rb, 0.05)), float(np.quantile(rb, 0.95))) if len(rb) else (None, None)
        applied = lo is not None and (lo > 1 or hi < 1)
        out[c] = {"r": r, "ic90": [lo, hi], "origins": int(len(by_o)), "applied": bool(applied),
                  "factor": float(np.clip(r, *R_BOUNDS)) if applied else 1.0}
    return out


def _apply_r(df: pd.DataFrame, demand: Dict[str, str], factors: Dict[str, Any]) -> pd.DataFrame:
    d = df.copy()
    f = d["series_key"].map(demand).fillna("inconnue").map(lambda c: (factors.get(c) or {}).get("factor", 1.0))
    d["y_pred"] = d["y_pred"] * f.astype(float)
    return d


def _h_b3(df: pd.DataFrame, mat: pd.DataFrame, demand: Dict[str, str], blend: bool) -> pd.DataFrame:
    d = df.copy()
    rates: Dict[tuple, float] = {}
    for (s, o) in d[["series_key", "origin"]].drop_duplicates().itertuples(index=False):
        if demand.get(s) not in H_B3_CLASSES or s not in mat.columns:
            continue
        o_ts = pd.Timestamp(o)
        win = mat[s].reindex(pd.date_range(o_ts - pd.Timedelta(days=7 * WEEKS_BACK - 1), o_ts))
        if win.notna().sum() >= H_B3_MIN_KNOWN_DAYS:
            rates[(s, o)] = float(win.mean())
    rate = pd.Series([rates.get((s, o), np.nan) for s, o in zip(d["series_key"], d["origin"])], index=d.index)
    has = rate.notna() & d["y_pred"].notna()
    d.loc[has, "y_pred"] = ((rate[has] + d.loc[has, "y_pred"]) / 2) if blend else rate[has]
    d["hb3_applied"] = has
    return d


def _verdict(h: Dict[str, Any], m: Dict[str, Any], weekly_only: bool) -> Dict[str, Any]:
    def le(a, b, tol):
        return None if a is None or b is None else bool(a <= b * tol)
    r: Dict[str, Any] = {}
    r["B-a"] = (None if h["bias_pct"] is None or m["bias_pct"] is None
                else bool(abs(h["bias_pct"]) <= abs(m["bias_pct"]) - 0.10))
    r["B-b"] = le(h["weekly_WAPE_moteur"], m["weekly_WAPE_moteur"], 1.02)
    r["B-c"] = "non applicable (pas de restitution quotidienne : ne remplace pas le quotidien)" if weekly_only \
        else le(h["MAE"], m["MAE"], 1.05)
    cov_ok = (None if h["coverage_80"] is None or m["coverage_80"] is None
              else bool(abs(h["coverage_80"] - 0.8) <= abs(m["coverage_80"] - 0.8) + 0.05))
    pin_ok = le(h["pinball_10_50_90"], m["pinball_10_50_90"], 1.02)
    r["B-d"] = None if cov_ok is None or pin_ok is None else bool(cov_ok and pin_ok)
    r["B-e"] = le(h["weekly_WAPE_std_by_origin"], m["weekly_WAPE_std_by_origin"], 1.10)
    r["B-f"] = bool(h["abstentions"] <= m["abstentions"])
    flags = [v for k, v in r.items() if not isinstance(v, str)]
    r["all"] = None if any(v is None for v in flags) else all(flags)
    return r


def hypotheses(jeu: str, work: Path) -> Dict[str, Any]:
    R = _runs(jeu, work)
    hist = _history(jeu)
    mat = _matrix(hist)
    qd, qw = R["quantiles"].get("day"), R["quantiles"].get("week")
    parts = {"ajustement": R["val"][R["val"]["model"] == R["selected"]],
             "verification": R["test"][R["test"]["model"] == R["selected"]]}
    factors = _r_factors(parts["ajustement"], R["demand"])
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_METIER.md §2", "jeu": jeu,
                           "sha": k5._sha(), "label": "développement seulement ; vérification non aveugle (test du "
                           "développement déjà lu en K5)", "selected": R["selected"],
                           "nature": "commandes de détaillants, pas une demande de consommateurs",
                           "quantiles_note": "tables `day` et `week` du run M04 (étalonnées sur un bloc de la "
                                             "validation) appliquées à toutes les variantes : à l'ajustement, ce "
                                             "bloc est en partie commun, pour M04 comme pour les hypothèses",
                           "H-B2_factors": factors, "parts": {}}
    for part, base in parts.items():
        res: Dict[str, Any] = {"M04": _daily(base, qd)}
        res["M04_weekly"] = _weekly_scores(_weekly_frame(base), qw, res["M04"]["abstentions"])
        hb1 = _h_b1(base, mat)
        res["H-B1"] = _weekly_scores(hb1[["series_key", "origin", "y_true", "y_pred"]], qw, res["M04"]["abstentions"])
        res["H-B1"]["repli_m04_weeks"] = int(hb1["repli_m04"].sum())
        res["H-B2"] = _daily(_apply_r(base, R["demand"], factors), qd)
        for name, blend in (("H-B3a", False), ("H-B3b", True)):
            d3 = _h_b3(base, mat, R["demand"], blend)
            res[name] = _daily(d3, qd)
            res[name]["rows_changed"] = int(d3["hb3_applied"].sum())
        if part == "ajustement":
            for b in k5.BASELINES:
                res[b] = _daily(R["val"][R["val"]["model"] == b], None)
        else:
            for b in k5.BASELINES:
                res[b] = _daily(R["test"][R["test"]["model"] == b], None)
            if R["l00_test"] is not None:
                res["L00"] = _daily(R["l00_test"], None)
        res["verdicts"] = {"H-B1": _verdict(res["H-B1"], res["M04_weekly"], weekly_only=True),
                           "H-B2": _verdict(res["H-B2"], res["M04"], weekly_only=False),
                           "H-B3a": _verdict(res["H-B3a"], res["M04"], weekly_only=False),
                           "H-B3b": _verdict(res["H-B3b"], res["M04"], weekly_only=False)}
        doc["parts"][part] = res
    doc["adoptable"] = {h: bool(doc["parts"]["ajustement"]["verdicts"][h]["all"]
                                and doc["parts"]["verification"]["verdicts"][h]["all"])
                        for h in ("H-B1", "H-B2", "H-B3a", "H-B3b")}
    return doc


def _save(doc: Dict[str, Any], save: Optional[Path]) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        tmp = save.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(save)
    print(text[:6000])


def _clean(o: Any) -> Any:
    """JSON strict : NaN et infinis → None (jamais NaN dans un rapport)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("diagnostic", "hypotheses"))
    ap.add_argument("--jeu", choices=tuple(k5.JEUX), required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    doc = diagnostic(a.jeu, Path(a.work)) if a.phase == "diagnostic" else hypotheses(a.jeu, Path(a.work))
    _save(_clean(doc), Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
