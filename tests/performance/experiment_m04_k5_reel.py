"""K5 (protocole de la consolidation complémentaire §6.4) : moteurs sur les jeux commerciaux publics.

Lit UNIQUEMENT l'historique canonique de développement `dev/canonical.csv` produit par `realdata_m04_k5.py`
(module 03) ; la partie finale scellée n'est jamais lue ici. Séparation temporelle stricte par
`ingest.plan_splits` sur la période de développement. Moteurs l'un après l'autre (runner L11, garde-fou 2 Gio) :
M04 (dépôt courant), L00 (`git archive 3b1f1b7`), et pour Online Retail II la variante H-S1 de K4 (même export
que `experiment_m04_k4_yearly.py`). Résultat descriptif, publié tel quel.

Prix : observé seulement les jours de vente ; il n'est pas planifié. Il est donc déclaré `carried_forward`
(dernière valeur connue en test comme en production) : aucun prix futur observé n'entre dans une prévision.

    python -X utf8 tests/performance/experiment_m04_k5_reel.py produce --jeu iowa_liquor --work %TEMP%/horizon-qa-k5
    python -X utf8 tests/performance/experiment_m04_k5_reel.py analyse --jeu online_retail_ii --work ... --save f.json

Consolidation métier, lot A (`PROTOCOLE_CONSOLIDATION_METIER.md` §1.6) : `--calendrier` ajoute le run « m04_cal »
(Online Retail II seulement), identique à « m04 » avec une HYPOTHÈSE d'étude déclarée dans le calendrier
d'activité (fermeture le samedi), jamais présentée comme une fermeture établie ; `analyse-calendrier` compare les
deux runs (volume prévu le samedi, semaines mesurables, mesures quotidiennes hors samedi).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_m04_k4_yearly as k4  # noqa: E402
import runner_m04_l11 as rn  # noqa: E402

BASE = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Horizon-QA" / "datasets-publics"
# H-S1 rejetée sur l'ajustement K4 (règle r4, journal 311) : sa confirmation sur données réelles n'a plus d'objet et
# n'est pas mesurée (protocole §7 : expériences limitées aux pistes pertinentes).
JEUX = {"online_retail_ii": {"country": "GB", "hs1": False}, "iowa_liquor": {"country": "US", "hs1": False}}
SATURDAY = 5
CALENDAR_SOURCE = "hypothèse d'étude : aucune facture le samedi dans l'historique de développement"


def calendar_hypothesis(train_start: str) -> Dict[str, Any]:
    """Hypothèse d'étude (lot A §1.6) : fermeture le samedi, connue dès le début de l'historique de développement."""
    return {"version": 1, "entries": [{"kind": "weekly_closed", "weekdays": [SATURDAY], "known_since": train_start,
                                       "source": CALENDAR_SOURCE}]}
TRAIN_SEED = 42
BASELINES = ("naive", "seasonal_naive", "weekday_mean")
LEVELS = (0.025, 0.1, 0.9, 0.975)
THREADS = "4"
OWNER = '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}'


def _sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def canonical(jeu: str) -> pd.DataFrame:
    p = BASE / jeu / "dev" / "canonical.csv"
    df = pd.read_csv(p, dtype={"store_id": str, "product_id": str}, parse_dates=["date"])
    return df[["date", "store_id", "product_id", "quantity", "price"]]


def engine_data(jeu: str, data_dir: Path) -> Dict[str, Any]:
    from src.workspace.ingest import plan_splits
    view = canonical(jeu)
    sp = plan_splits(view["date"].min(), view["date"].max())
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        a, b = pd.Timestamp(sp[split][0]), pd.Timestamp(sp[split][1])
        part = view[(view["date"] >= a) & (view["date"] <= b)]
        part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / f"{split}.csv", index=False)
    over = rn._deep_merge(sp["overrides"], {"data": {"known_future": ["price"], "carried_forward": ["price"]},
                                            "features": {"holiday_country": JEUX[jeu]["country"]}})
    q = view["quantity"]
    return {"profile": sp["profile"], "days": sp["days"], "overrides": over,
            "splits": {k: sp[k] for k in ("train", "validation", "test")},
            "series": int(view.groupby(["store_id", "product_id"]).ngroups), "rows": int(len(view)),
            "unknown_share": float(q.isna().mean()), "zero_share_known": float((q[q.notna()] == 0).mean())}


def produce(jeu: str, work: Path, calendrier: bool = False) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(OWNER, encoding="utf-8")
    sha = _sha()
    base = work / jeu
    info = engine_data(jeu, base / "data")
    data_sha = hashlib.sha256(b"".join((base / "data" / f"{s}.csv").read_bytes()
                                       for s in ("train", "validation", "test"))).hexdigest()
    runs = [("m04", "m04", ROOT, ROOT / "configs" / "pipeline.yaml")]
    l00 = rn.extract_l00(work)
    runs.append(("l00", "l00", l00, l00 / "configs" / "pipeline.yaml"))
    if JEUX[jeu]["hs1"]:
        code = k4.hs1_code(work, sha)
        runs.append(("hs1", "m04", code, ROOT / "configs" / "pipeline.yaml"))
    if calendrier:
        runs.append(("m04_cal", "m04", ROOT, ROOT / "configs" / "pipeline.yaml"))
    t0 = time.perf_counter()
    for name, kind, code, template in runs:
        rd = base / name
        over = info["overrides"]
        if name == "m04_cal":
            over = rn._deep_merge(over, {"calendar": calendar_hypothesis(info["splits"]["train"][0])})
        key = hashlib.sha256(json.dumps([jeu, name, sha, data_sha, over], sort_keys=True)
                             .encode()).hexdigest()
        res_path = rd / "bench.json"
        if res_path.exists() and _load(res_path).get("key") == key:
            print(f"{jeu} {name} : en cache", flush=True)
            continue
        rn.write_config(template, base / "data", rd, TRAIN_SEED, over)
        r = rn.run_child(kind, rd, work, code)
        doc = {"key": key, "jeu": jeu, "run": name, "sha": sha, "data_sha256": data_sha, "info": info, "result": r}
        res_path.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"{jeu} {name} : {r.get('status')} ({r.get('wall_s')} s) cumul {time.perf_counter() - t0:.0f} s",
              flush=True)


# --------------------------------------------------------------------------------------------- analyse
def _metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Mesures du runner L11 (semaine stricte : 7 jours connus) et weekly_WAPE au sens du MOTEUR (jours connus
    de chaque semaine de 7 jours, `metrics.weekly_sums`, critère de sélection) : les deux sont publiés."""
    from src.forecasting.selection import _weekly_wape
    out = rn.unit_metrics(df)
    out["weekly_WAPE_moteur"] = _weekly_wape(df.dropna(subset=["y_true", "y_pred"])) if len(df) else None
    return out


def _closed_dates(jeu: str) -> set:
    """Dates où AUCUNE série d'un magasin n'a de valeur connue (fermeture du magasin), par magasin."""
    c = canonical(jeu)
    known = c[c["quantity"].notna()].groupby("store_id")["date"].apply(set)
    out = set()
    for st, g in c.groupby("store_id"):
        out |= {(st, d) for d in set(g["date"]) - known.get(st, set())}
    return out


def _restrict(df: pd.DataFrame, keys) -> pd.DataFrame:
    d = df[df["h"] <= 7]
    return d[pd.Series(rn._key(d), index=d.index).isin(keys)]


def _intervals(y: np.ndarray, q: Dict[float, np.ndarray], zero_class: np.ndarray) -> Dict[str, Any]:
    from src.models import uncertainty
    out: Dict[str, Any] = {"rows": int(len(y)), "levels_available": sorted(str(a) for a in q)}

    def cov(lo, hi):
        if lo not in q or hi not in q:
            return None
        a, b = q[lo], q[hi]
        ok = np.isfinite(a) & np.isfinite(b)
        return float(np.mean((y[ok] >= a[ok]) & (y[ok] <= b[ok]))) if ok.sum() >= rn.MIN_COVERAGE_ROWS else None
    out["coverage_80_inclusive"], out["coverage_95_inclusive"] = cov(0.1, 0.9), cov(0.025, 0.975)
    out["c5d"] = {"cumul": {str(a): uncertainty.discrete_check(y, q[a], a) for a in LEVELS if a in q}}
    for c in ("0", ">0,3"):
        m = zero_class == c
        out["c5d"][c] = {str(a): uncertainty.discrete_check(y[m], q[a][m], a) for a in LEVELS if a in q}
    if 0.1 in q and 0.9 in q:
        w = q[0.9] - q[0.1]
        out["width_80_relative"] = float(np.nanmean(w) / np.mean(y)) if np.mean(y) > 0 else None
    return out


def analyse(jeu: str, work: Path, save: Optional[Path]) -> Dict[str, Any]:
    from src.models import uncertainty
    base = work / jeu
    benches = {n: _load(base / n / "bench.json") for n in ("m04", "l00", "hs1") if (base / n / "bench.json").exists()}
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §6.4",
                           "jeu": jeu, "sha": _sha(), "label": "descriptif, développement seulement",
                           "data": benches["m04"]["info"],
                           "preparation": {k: v for k, v in _load(BASE / jeu / "dev" / "preparation.json").items()
                                           if k in ("audit", "m03", "sealed", "seed", "mapping")}}
    doc["preparation"].get("sealed", {}).pop("file", None)
    rk = ("status", "motif", "train_s", "test_s", "wall_s", "peak_rss_tree_mib")
    doc["resources"] = {n: {k: b["result"].get(k) for k in rk} for n, b in benches.items()}
    if any(b["result"].get("status") != "ok" for b in benches.values()):
        doc["motif"] = "un run a échoué : aucune mesure"
        return _save(doc, save)
    r = benches["m04"]["result"]
    run_dir, rep = Path(r["run_dir"]), Path(r["report_dir"])
    run = _load(run_dir / "run.json")
    tp = pd.read_csv(rep / "test_predictions.csv").assign(origin=lambda d: d["origin"].astype(str))
    frames = {"m04": tp[tp["model"] == run["selected"]]}
    for b in BASELINES:
        frames[b] = tp[tp["model"] == b]
    frames["l00"] = pd.read_csv(base / "l00" / "l00_test.csv").assign(origin=lambda d: d["origin"].astype(str))
    sel = {"m04": run["selected"], "l00": benches["l00"]["result"].get("selected")}
    if "hs1" in benches:
        rh = benches["hs1"]["result"]
        run_h = _load(Path(rh["run_dir"]) / "run.json")
        th = pd.read_csv(Path(rh["report_dir"]) / "test_predictions.csv").assign(
            origin=lambda d: d["origin"].astype(str))
        frames["hs1"] = th[th["model"] == run_h["selected"]]
        sel["hs1"] = run_h["selected"]
        doc["yearly"] = {"m04": k4._gbm_info(run_dir), "hs1": k4._gbm_info(Path(rh["run_dir"]))}
    doc["selected"] = sel
    keys = rn.common_rows(frames)
    doc["common_rows"] = len(keys)
    doc["abstentions"] = {k: int((v[v["h"] <= 7]["y_true"].notna() & v[v["h"] <= 7]["y_pred"].isna()).sum())
                          for k, v in frames.items()}
    doc["global"] = {k: _metrics(_restrict(v, keys)) for k, v in frames.items()}
    closed = _closed_dates(jeu)
    doc["closed_dates"] = len({d for _, d in closed})
    if closed:                         # ML-55 : volume prévu sur des jours où le magasin n'a rien vendu ni ouvert
        doc["forecast_on_closed_days"] = {}
        for k, v in frames.items():
            vv = v[v["h"] <= 7]
            on = pd.Series([(s, pd.Timestamp(d)) in closed for s, d in zip(vv["store_id"], vv["date"])],
                           index=vv.index)
            tot = float(vv["y_pred"].sum())
            doc["forecast_on_closed_days"][k] = {"rows": int(on.sum()), "share_of_forecast_volume":
                                                 float(vv.loc[on, "y_pred"].sum() / tot) if tot > 0 else None}
    prof = _load(run_dir / "series_profiles.json")["series"]
    demand = {k: v["classes"]["demande"] for k, v in prof.items()}
    doc["by_demand_class"] = {}
    for c in sorted(set(demand.values())):
        ks = {k for k in keys if demand.get(k[0]) == c}
        doc["by_demand_class"][c] = {"series": sum(1 for v in demand.values() if v == c),
                                     **{e: _metrics(_restrict(v, ks)) for e, v in frames.items()}}
    bk = ("band", "n", "weekly_WAPE", "WAPE", "bias_pct", "status", "motif")
    doc["horizons_validation_m04"] = {h: [{k: b.get(k) for k in bk} for b in v.get("bands", [])]
                                      for h, v in (run.get("horizons") or {}).items()}
    mm = _restrict(frames["m04"], keys).copy()
    day = (_load(run_dir / "quantiles.json") or {}).get("day")
    q = {a: np.asarray(v, float) for a, v in (uncertainty.quantiles(day, mm["y_pred"].to_numpy(float)).items()
                                              if day else []) if a in LEVELS
         and np.isfinite(np.asarray(v, float)).any()}
    y = mm["y_true"].to_numpy(float)
    known = canonical(jeu)
    known["series_key"] = known["store_id"] + " / " + known["product_id"]
    tr_end = pd.Timestamp(doc["data"]["splits"]["validation"][1])
    hist = known[(known["date"] <= tr_end) & known["quantity"].notna()]
    zshare = hist.groupby("series_key")["quantity"].apply(lambda s: float((s == 0).mean()))

    def zero_class(k: str) -> str:
        z = zshare.get(k)
        return "inconnue" if z is None else ("0" if z == 0 else (">0,3" if z > 0.3 else "autre"))
    zc = mm["series_key"].map(zero_class).to_numpy()
    doc["intervals_m04"] = _intervals(y, q, zc)
    ll = _restrict(frames["l00"], keys)
    ll = ll.set_index(pd.Index(rn._key(ll))).reindex(pd.Index(rn._key(mm)))
    lq = {a: ll[f"q{a}"].to_numpy(float) for a in (0.1, 0.9) if f"q{a}" in ll}
    doc["intervals_l00"] = _intervals(y, lq, zc)
    pin = {}
    for name, src in (("m04", q), ("l00", {a: ll[f"q{a}"].to_numpy(float) for a in (0.1, 0.5, 0.9)
                                           if f"q{a}" in ll})):
        qq = dict(src)
        if name == "m04" and day:
            qq[0.5] = np.asarray(uncertainty.quantile(day, mm["y_pred"].to_numpy(float), 0.5), float)
        vals = [rn._pinball(y, qq[a], a) for a in (0.1, 0.5, 0.9) if a in qq]
        pin[name] = float(np.mean(vals)) if len(vals) == 3 and None not in vals else None
    doc["pinball_10_50_90"] = pin
    g = doc["global"]
    doc["lecture"] = {}
    for metric in ("weekly_WAPE", "weekly_WAPE_moteur"):
        cand = [(g[b][metric], b) for b in BASELINES if g[b][metric] is not None]
        if not cand:
            doc["lecture"][metric] = {"motif": "indéfini pour toutes les baselines (aucune semaine mesurable)"}
            continue
        best = min(cand)
        doc["lecture"][metric] = {"best_baseline": best[1], "m04_vs_best_baseline": _ratio(g["m04"], best[0], metric),
                                  "m04_vs_l00": _ratio(g["m04"], g["l00"][metric], metric)}
    if "hs1" in frames:
        rel = _ratio(g["hs1"], g["m04"]["weekly_WAPE"])
        doc["hs1_confirmation"] = {"weekly_WAPE_rel_vs_actuel": rel,
                                   "confirmed": None if rel is None else bool(rel <= 1.02),
                                   "rule": "aucune dégradation du weekly_WAPE global de plus de 2 % (§5)"}
    return _save(doc, save)


def analyse_calendar(jeu: str, work: Path, save: Optional[Path]) -> Dict[str, Any]:
    """Lot A §1.6 : M04 sans calendrier (samedis INCONNUS) et M04 avec l'hypothèse de fermeture le samedi."""
    from src.evaluation.metrics import closed_days, summarize
    from src.models import uncertainty
    base = work / jeu
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_METIER.md §1.6", "jeu": jeu,
                           "sha": _sha(), "label": "descriptif, développement seulement",
                           "hypothesis": {"calendar": None, "statut": "hypothèse d'étude, pas une fermeture établie"}}
    out = {}
    for name in ("m04", "m04_cal"):
        b = _load(base / name / "bench.json")
        r = b["result"]
        if r.get("status") != "ok":
            out[name] = {"status": r.get("status"), "motif": r.get("motif")}
            continue
        run_dir, rep = Path(r["run_dir"]), Path(r["report_dir"])
        run = _load(run_dir / "run.json")
        tp = pd.read_csv(rep / "test_predictions.csv", parse_dates=["date"])
        tp = tp[(tp["model"] == run["selected"]) & (tp["h"] <= 7)]
        sat = tp["date"].dt.dayofweek == SATURDAY
        vol = float(tp["y_pred"].sum())
        open_days = tp[~sat]
        q = _load(run_dir / "quantiles.json") or {}
        wk_table = (q.get("week") or {})
        m = summarize(tp)
        out[name] = {
            "selected": run["selected"], "calendar": run.get("calendar"),
            "rows_h1_7": int(len(tp)), "saturday_rows": int(sat.sum()),
            "saturday_known_truth": int(tp.loc[sat, "y_true"].notna().sum()),
            "saturday_forecast_share": float(tp.loc[sat, "y_pred"].sum() / vol) if vol > 0 else None,
            "closed_days": closed_days(tp),
            "weeks_strict": int(len(uncertainty.weekly(tp))),
            "week_calibration_n": wk_table.get("n") if isinstance(wk_table, dict) else None,
            "week_calibration_motif": wk_table.get("motif") if isinstance(wk_table, dict) else None,
            "weekly_WAPE": m["weekly_WAPE"], "WAPE_daily": m["WAPE"], "MAE_daily": m["MAE"], "bias_pct": m["bias_pct"],
            "open_days": {k: summarize(open_days)[k] for k in ("n", "MAE", "WAPE", "bias_pct")},
            "resources": {k: r.get(k) for k in ("wall_s", "peak_rss_tree_mib")}}
        if name == "m04_cal":
            doc["hypothesis"]["calendar"] = (run.get("calendar") or {}).get("document")
    doc["runs"] = out
    a, c = out.get("m04", {}), out.get("m04_cal", {})
    if a.get("open_days") and c.get("open_days"):
        doc["open_days_identical_MAE"] = (a["open_days"]["MAE"] is not None and c["open_days"]["MAE"] is not None
                                          and abs(a["open_days"]["MAE"] - c["open_days"]["MAE"]) < 1e-9)
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, save)
    for n, v in out.items():
        print(n, {k: v.get(k) for k in ("selected", "saturday_forecast_share", "weeks_strict", "week_calibration_n",
                                         "weekly_WAPE", "MAE_daily", "bias_pct")}, flush=True)
    return doc


def _ratio(m: Dict[str, Any], ref: Optional[float], metric: str = "weekly_WAPE") -> Optional[float]:
    v = m.get(metric)
    return None if v is None or not ref else float(v / ref)


def _save(doc: Dict[str, Any], save: Optional[Path]) -> Dict[str, Any]:
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, save)
    print(json.dumps({k: doc.get(k) for k in ("selected", "common_rows", "lecture", "hs1_confirmation", "motif")},
                     ensure_ascii=False, default=str))
    for e, m in (doc.get("global") or {}).items():
        print(f"  {e:15s} weekly_WAPE {m.get('weekly_WAPE')} moteur {m.get('weekly_WAPE_moteur')} "
              f"WAPE {m.get('WAPE')} biais {m.get('bias_pct')}")
    print("prévu sur jours fermés :", doc.get("forecast_on_closed_days"))
    return doc


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse", "analyse-calendrier"))
    ap.add_argument("--calendrier", action="store_true", help="ajoute le run m04_cal (hypothèse d'étude, lot A)")
    ap.add_argument("--jeu", choices=tuple(JEUX), required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    if a.phase == "produce":
        produce(a.jeu, Path(a.work), calendrier=a.calendrier and a.jeu == "online_retail_ii")
    elif a.phase == "analyse-calendrier":
        analyse_calendar(a.jeu, Path(a.work), Path(a.save) if a.save else None)
    else:
        analyse(a.jeu, Path(a.work), Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
