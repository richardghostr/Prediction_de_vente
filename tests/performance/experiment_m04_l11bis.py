"""Banc M04-L11-BIS (protocole pré-enregistré `docs/module_04/PROTOCOLE_L11_BIS.md`).

Graines de DÉVELOPPEMENT nouvelles uniquement (A = ajustement, B = vérification). Le premier jeu final est consommé
et n'est jamais lu ici. Un sous-processus lourd à la fois (`runner_m04_l11.run_child` : garde-fou de 2 Gio, RSS de
l'arbre), threads bornés.

    python -X utf8 tests/performance/experiment_m04_l11bis.py produce --work %TEMP%/horizon-qa-l11bis
    python -X utf8 tests/performance/experiment_m04_l11bis.py analyse --work %TEMP%/horizon-qa-l11bis --save f.json

Cache : un run est réutilisé seulement si sa clé (historique, graine, variante, SHA du code, configuration) est
identique ; sinon il est refait (aucun artefact périmé).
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

import m04_synth  # noqa: E402
import runner_m04_l11 as rn  # noqa: E402

SEEDS = {"A": (30101, 30102, 30103), "B": (30201, 30202, 30203)}
REFUSED = (90, 120)
PLAN = [(160, ("partage", "anterieur"), ("A", "B")),
        (180, ("partage", "anterieur"), ("A", "B")),
        (365, ("bloc",), ("A",)),
        (730, ("bloc",), ("A", "B"))]
THREADS = "4"
OWNER = '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}'
# graines distinctes de la graine de développement historique et du premier jeu final (vérifié par
# tests/module04/test_m04_l11bis_calibration.py::test_bench_seeds_are_new_development_seeds)


def _sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def company(hist: int, seed: int):
    profiles = m04_synth.SHORT_PROFILES if hist < 365 else m04_synth.PROFILES
    return m04_synth.company(seed, days=hist, series_per_profile=4, profiles=profiles)


def prepare(hist: int, seed: int, data_dir: Path) -> Dict[str, Any]:
    raw, truth = company(hist, seed)
    sp = m04_synth.splits(raw)
    view = m04_synth.engine_view(raw)
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        a, b = sp[split]
        part = view[(view["date"] >= a) & (view["date"] <= b)]
        part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / f"{split}.csv", index=False)
    return {"overrides": sp["overrides"], "profile": sp["profile"],
            "splits": {k: [str(sp[k][0].date()), str(sp[k][1].date())] for k in ("train", "validation", "test")}}


def produce(work: Path, only: Optional[List[int]] = None) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = THREADS
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(OWNER, encoding="utf-8")
    sha = _sha()
    jobs = [(h, v, s) for h, vs, groups in PLAN for g in groups for s in SEEDS[g] for v in vs
            if not only or h in only]
    t0 = time.perf_counter()
    for hist, variant, seed in jobs:
        base = work / f"h{hist}_s{seed}"
        info = prepare(hist, seed, base / "data")
        rd = base / variant
        over = rn._deep_merge(info["overrides"], {"validation": {"calibration_strategy": variant}})
        key = hashlib.sha256(json.dumps([hist, seed, variant, sha, over], sort_keys=True).encode()).hexdigest()
        res_path = rd / "bench.json"
        if res_path.exists() and json.loads(res_path.read_text(encoding="utf-8")).get("key") == key:
            print(f"h{hist} s{seed} {variant} : en cache", flush=True)
            continue
        rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, 42, over)
        r = rn.run_child("m04", rd, work, ROOT)
        doc = {"key": key, "hist": hist, "seed": seed, "variant": variant, "sha": sha, "info": info, "result": r}
        res_path.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"h{hist} s{seed} {variant} : {r.get('status')} ({r.get('wall_s')} s) cumul "
              f"{time.perf_counter() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------- analyse ML-45
def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def interval_metrics(run_dir: Path, report_dir: Path) -> Dict[str, Any]:
    from src.models import uncertainty
    run, q = _load(run_dir / "run.json"), _load(run_dir / "quantiles.json")
    tp = pd.read_csv(report_dir / "test_predictions.csv")
    p = tp[(tp["model"] == run["selected"]) & (tp["h"] <= 7) & tp["y_true"].notna() & tp["y_pred"].notna()].copy()
    day = q.get("day")
    qq = uncertainty.quantiles(day, p["y_pred"].to_numpy(float)) if day else {}
    y = p["y_true"].to_numpy(float)
    out: Dict[str, Any] = {"status": q.get("status"), "selected": run["selected"], "rows": int(len(p)),
                           "origins_test": int(p["origin"].nunique()),
                           "protocol": {k: len(run["protocol"].get(k) or []) for k in
                                        ("selection_origins", "calibration_origins", "calibration_prior_origins",
                                         "purged_origins")},
                           "calibration_rows": (day or {}).get("n"), "calibration_origins": (day or {}).get("origins"),
                           "abstention_by_level": {}, "intervals": {}}
    for a in uncertainty.LEVELS:
        v = qq.get(a)
        out["abstention_by_level"][str(a)] = 1.0 if v is None else float(np.mean(~np.isfinite(v)))
    ybar = float(np.mean(y)) if len(y) else None
    for name, (lo, hi) in uncertainty.INTERVALS.items():
        a, b = qq.get(lo), qq.get(hi)
        if a is None or b is None or not (np.isfinite(a).all() and np.isfinite(b).all()) or not len(y):
            out["intervals"][name] = {"coverage": None, "motif": "niveau non étalonné (abstention)"}
            continue
        inside = (y >= a) & (y <= b)
        per = p.assign(_in=inside).groupby("origin")["_in"].mean()
        w = float(np.mean(b - a))
        out["intervals"][name] = {"coverage": float(inside.mean()), "width_mean": w,
                                  "relative_width": (w / ybar) if ybar else None,
                                  "coverage_by_origin": {"min": float(per.min()), "max": float(per.max()),
                                                         "std": float(per.std(ddof=0))}}
    core = [qq.get(a) for a in (0.1, 0.5, 0.9)]
    if all(v is not None and np.isfinite(v).all() for v in core) and len(y):
        out["pinball_10_50_90"] = float(np.mean([rn._pinball(y, v, a) for v, a in zip(core, (0.1, 0.5, 0.9))]))
    else:
        out["pinball_10_50_90"] = None
    out["selected_weekly_WAPE"] = rn.unit_metrics(p)["weekly_WAPE"]
    return out


# ------------------------------------------------------------------------------------------------- analyse ML-46
def _keyed(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(origin=df["origin"].astype(str))


def b1_forecast(view: pd.DataFrame, keys: pd.DataFrame, phi: float = 0.5, cap: float = 0.3) -> pd.DataFrame:
    """B1 (règle fixe, protocole §2) : moyenne par jour de semaine des 4 dernières semaines × (1 + φ·g), g =
    croissance des 4 dernières semaines sur les 4 précédentes, bornée à ±cap ; données ≤ origine seulement."""
    v = view.assign(series_key=view["store_id"] + " / " + view["product_id"])
    out = []
    for (o, k), g in keys.groupby(["origin", "series_key"]):
        o_ts = pd.Timestamp(o)
        s = v[(v["series_key"] == k) & (v["date"] <= o_ts)].set_index("date")["quantity"]
        last = s[s.index > o_ts - pd.Timedelta(days=28)]
        prev = s[(s.index <= o_ts - pd.Timedelta(days=28)) & (s.index > o_ts - pd.Timedelta(days=56))]
        if last.notna().sum() == 0:
            continue
        dm = last.groupby(last.index.dayofweek).mean()
        overall = float(last.mean())
        gr = (float(last.sum()) / float(prev.sum()) - 1.0) if prev.notna().sum() and prev.sum() > 0 else 0.0
        gr = float(np.clip(gr, -cap, cap))
        for _, r in g.iterrows():
            d = pd.Timestamp(r["date"])
            base = dm.get(d.dayofweek, overall)
            base = overall if pd.isna(base) else base
            out.append({**r.to_dict(), "y_pred": float(base) * (1 + phi * gr)})
    return pd.DataFrame(out)


def ml46_variants(rd: Path, report_dir: Path, hist: int, seed: int) -> Dict[str, Any]:
    from src.config import load_config
    from src.data.load import load_sales
    from src.forecasting import selection as sel
    from src.forecasting.profile import profile_panel
    run_dir = Path(_load(rd / "result.json")["run_dir"])
    run = _load(run_dir / "run.json")
    vp = _keyed(pd.read_csv(run_dir / "validation_predictions.csv"))
    tp = _keyed(pd.read_csv(report_dir / "test_predictions.csv"))
    tp = tp[tp["h"] <= 7]
    raw, truth = company(hist, seed)
    view = m04_synth.engine_view(raw)
    cfg = load_config(rd / "pipeline.yaml")
    policy = sel.policy_from_config(cfg)
    models = sorted(set(vp["model"]))
    # C1 : poids ∝ 1 / weekly_WAPE du bloc de SÉLECTION (membres de l'ensemble livré)
    members = ("weekday_mean", "ets", "lightgbm")
    sb = vp[vp["block"] == "selection"]
    common = None
    for m in members:
        k = set(rn._key(sb[(sb["model"] == m) & sb["y_true"].notna() & sb["y_pred"].notna()]))
        common = k if common is None else common & k
    w = {}
    for m in members:
        mm = sb[sb["model"] == m]
        mm = mm[[x in common for x in rn._key(mm)]]
        ww = rn.unit_metrics(mm)["weekly_WAPE"]
        w[m] = (1.0 / ww) if ww else 0.0
    tot = sum(w.values()) or 1.0
    w = {m: v / tot for m, v in w.items()}
    base = tp[tp["model"] == members[0]][["series_key", "origin", "h", "date", "y_true"]].copy()
    idx = pd.MultiIndex.from_frame(base[["series_key", "origin", "h"]])
    acc = np.zeros(len(base))
    for m in members:
        s = tp[tp["model"] == m].set_index(["series_key", "origin", "h"])["y_pred"].reindex(idx).to_numpy(float)
        acc = acc + w[m] * s
    c1 = base.assign(y_pred=acc)
    # C2 : routage par classe CALCULÉE PAR LE MOTEUR à chaque origine (jamais le profil du générateur)
    data = load_sales(cfg, splits=("train", "validation")).df
    full = load_sales(cfg).df

    def classes(df, origins):
        return pd.concat([sel.classes_at(profile_panel(df, cfg.data.date_col, cfg.data.series_cols, cfg.data.target,
                                                       o), o) for o in origins], ignore_index=True)
    v_or = sorted(pd.to_datetime(vp["origin"].unique()))
    cl_v = classes(data, v_or).assign(origin=lambda d: d["origin"].astype(str))
    s_pred = {m: sb[sb["model"] == m] for m in models}
    doc = sel.learn_routing(s_pred, cl_v[cl_v["origin"].isin(set(sb["origin"]))], policy, sel.PROFILE)
    cb = vp[vp["block"] == "etalonnage"]
    kept = {}
    for c, d in doc["profiles"].items():
        if d.get("model") == doc["global"]["model"] or d.get("level") != sel.PROFILE:
            continue
        ks = cl_v[(cl_v["classe"] == c) & cl_v["origin"].isin(set(cb["origin"]))]
        idx_c = set(zip(ks["origin"], ks["series_key"]))
        in_c = np.array([x in idx_c for x in zip(cb["origin"], cb["series_key"])], bool)
        sc = {m: rn.unit_metrics(cb[(cb["model"] == m) & in_c & cb["y_pred"].notna()
                                    & cb["y_true"].notna()])["weekly_WAPE"]
              for m in (d["model"], doc["global"]["model"])}
        if None not in sc.values() and sc[d["model"]] < sc[doc["global"]["model"]]:
            kept[c] = d["model"]
        else:
            doc["profiles"][c] = {**d, "model": doc["global"]["model"], "level": sel.GLOBAL,
                                  "reason": "exception non confirmée sur le bloc d'étalonnage : choix global"}
    t_or = sorted(pd.to_datetime(tp["origin"].unique()))
    cl_t = classes(full, t_or).assign(origin=lambda d: d["origin"].astype(str))
    c2 = sel.apply_routing(doc, {m: tp[tp["model"] == m] for m in models}, cl_t)
    b1 = b1_forecast(view, tp[tp["model"] == members[0]][["series_key", "origin", "h", "date", "y_true"]]
                     .assign(date=lambda d: pd.to_datetime(d["date"])))
    b1 = b1.assign(date=b1["date"].astype(str))
    variants = {"actuel": tp[tp["model"] == run["selected"]], "C1": c1, "C2": c2, "B1": b1,
                **{b: tp[tp["model"] == b] for b in ("weekday_mean", "seasonal_naive", "naive")}}
    keys = None
    for v in variants.values():
        k = set(rn._key(v[v["y_true"].notna() & v["y_pred"].notna()]))
        keys = k if keys is None else keys & k
    out: Dict[str, Any] = {"selected": run["selected"], "weights_C1": w, "routing_C2": kept,
                           "common_rows": len(keys), "global": {}, "profiles": {}}
    for n, v in variants.items():
        vv = v[[x in keys for x in rn._key(v)]]
        out["global"][n] = rn.unit_metrics(vv)
        for prof in sorted(set(truth.values())):          # ventilation des MESURES seulement
            pv = vv[vv["series_key"].map(truth) == prof]
            out["profiles"].setdefault(prof, {})[n] = rn.unit_metrics(pv)
    return out


def analyse(work: Path, save: Optional[Path]) -> None:
    from src.workspace.ingest import plan_splits
    doc: Dict[str, Any] = {"protocol": "docs/module_04/PROTOCOLE_L11_BIS.md", "sha": _sha(), "seeds": SEEDS,
                           "refused": {}, "ml45": [], "ml46": []}
    for h in REFUSED:
        end = pd.Timestamp("2026-06-30")
        try:
            plan_splits(end - pd.Timedelta(days=h - 1), end)
            doc["refused"][str(h)] = "accepté (inattendu)"
        except Exception as exc:                    # refus attendu : publié tel quel
            doc["refused"][str(h)] = str(exc)
    for b in sorted(work.glob("h*_s*/*/bench.json")):
        d = _load(b)
        r = d["result"]
        row = {"hist": d["hist"], "seed": d["seed"], "group": "A" if d["seed"] in SEEDS["A"] else "B",
               "variant": d["variant"], "status": r.get("status"), "wall_s": r.get("wall_s"),
               "train_s": r.get("train_s"), "test_s": r.get("test_s"), "peak_rss_tree_mib": r.get("peak_rss_tree_mib")}
        if r.get("status") == "ok":
            row.update(interval_metrics(Path(r["run_dir"]), Path(r["report_dir"])))
            if d["hist"] == 730:
                t = time.perf_counter()
                m46 = ml46_variants(b.parent, Path(r["report_dir"]), d["hist"], d["seed"])
                m46.update(seed=d["seed"], group=row["group"], analyse_s=round(time.perf_counter() - t, 1))
                doc["ml46"].append(m46)
        else:
            row["motif"] = r.get("motif")
        doc["ml45"].append(row)
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    if save:
        tmp = save.with_name(save.name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, save)
    print(f"{len(doc['ml45'])} runs, {len(doc['ml46'])} analyses ML-46")


BASELINES = ("weekday_mean", "seasonal_naive", "naive")
VARIANTS = ("C1", "C2", "B1")


def _mean_wape(rows: List[Dict[str, Any]], prof: Optional[str], name: str) -> Optional[float]:
    vals = []
    for m in rows:
        src = m["global"] if prof is None else m["profiles"].get(prof, {})
        v = (src.get(name) or {}).get("weekly_WAPE")
        if v is None:
            return None
        vals.append(v)
    return float(np.mean(vals)) if vals else None


def ml46_decision(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Règle pré-enregistrée (PROTOCOLE_L11_BIS §2) : graines A (moyenne), puis confirmation 1-3 sur B."""
    out: Dict[str, Any] = {}
    for grp in ("A", "B"):
        rows = [m for m in doc["ml46"] if m["group"] == grp]
        profs = sorted({p for m in rows for p in m["profiles"]})
        g_act = _mean_wape(rows, None, "actuel")
        best_b = min(x for x in (_mean_wape(rows, "saison_tendance", b) for b in BASELINES) if x is not None)
        res = {}
        for v in VARIANTS + ("actuel",):
            st = _mean_wape(rows, "saison_tendance", v)
            others = {p: (_mean_wape(rows, p, v) / _mean_wape(rows, p, "actuel") - 1)
                      for p in profs if p != "saison_tendance" and _mean_wape(rows, p, "actuel")}
            g = _mean_wape(rows, None, v)
            per_seed = [m["global"][v]["weekly_WAPE"] < m["global"]["actuel"]["weekly_WAPE"] for m in rows]
            r1 = st / best_b <= 1.05
            r2 = all(x <= 0.02 for x in others.values())
            r3 = g <= g_act
            gain = 1 - g / g_act
            r4_reject = gain < 0.01 and not all(per_seed)
            res[v] = {"saison_tendance_ratio": st / best_b, "other_profiles_rel": others,
                      "worst_other": max(others, key=others.get) if others else None,
                      "global": g, "global_gain": gain, "seeds_better": int(sum(per_seed)),
                      "r1": r1, "r2": r2, "r3": r3, "r4_reject": r4_reject,
                      "passes": bool(r1 and r2 and r3 and not r4_reject) if v != "actuel" else None}
        out[grp] = {"seeds": [m["seed"] for m in rows], "best_baseline_saison_tendance": best_b, "variants": res}
    adopted = [v for v in VARIANTS if out["A"]["variants"][v]["passes"]]
    confirmed = [v for v in adopted if all(out["B"]["variants"][v][k] for k in ("r1", "r2", "r3"))]
    out["adopted_on_A"], out["confirmed_on_B"] = adopted, confirmed
    return out


def decide(save: Path) -> None:
    doc = _load(save)
    doc["ml46_decision"] = ml46_decision(doc)
    txt = json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    tmp = save.with_name(save.name + ".tmp")
    tmp.write_text(txt, encoding="utf-8")
    os.replace(tmp, save)
    d = doc["ml46_decision"]
    for grp in ("A", "B"):
        for v, r in d[grp]["variants"].items():
            print(grp, v, f"ST {r['saison_tendance_ratio']:.3f} gain {r['global_gain']:+.4f} "
                  f"pire {r['worst_other']} {r['other_profiles_rel'].get(r['worst_other'], 0):+.3f} "
                  f"r1={r['r1']} r2={r['r2']} r3={r['r3']} rejet4={r['r4_reject']} -> {r['passes']}")
    print("adoptées A :", d["adopted_on_A"], "confirmées B :", d["confirmed_on_B"])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("produce", "analyse", "decide"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    ap.add_argument("--hist", help="historiques à produire, ex. 160,180 (défaut : tous)")
    a = ap.parse_args(argv)
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt")
    if a.phase == "decide":
        decide(Path(a.save))
    elif a.phase == "produce":
        produce(work, [int(x) for x in a.hist.split(",")] if a.hist else None)
    else:
        analyse(work, Path(a.save) if a.save else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
