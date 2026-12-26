"""M04-L14 — revue de performance : L00 (`3b1f1b7`), M04 L11 (`e898445`) et M04 consolidé (dépôt courant).

Graines de DÉVELOPPEMENT nouvelles (31401 « long », 31402 « court »), jamais celles des jeux finaux. Un moteur
à la fois, un sous-processus par mesure, garde-fou de mémoire libre (`runner_m04_l11.MIN_FREE_GIB`).

Étapes chronométrées dans le sous-processus, pour les trois moteurs, avec les mêmes fonctions publiques :
import des sources, apprentissage (`run_training`), évaluation du test (`evaluate_test`), prévision à 90 jours
(`predict.forecast`). Mémoire : pic de l'arbre de processus (`TreeSampler` du runner L11, mesure la plus
prudente). Taille des artefacts : run, rapports, et une émission du journal pour le moteur consolidé.

Ce banc ne modifie ni le critère 7 de L11 ni sa référence ; il n'est pas un critère d'acceptation.

    python -X utf8 tests/performance/benchmark_m04_l14.py --work %TEMP%\\horizon-qa-l14 [--save f.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))
SEEDS = {"long": 31401, "court": 31402}
ENGINES = ("l00", "m04_l11", "m04_consolide")
HORIZON = 90


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _size(p: Path) -> Dict[str, Any]:
    files = [f for f in p.rglob("*") if f.is_file()] if p.exists() else []
    by: Dict[str, int] = {}
    for f in files:
        by[f.suffix or "(sans)"] = by.get(f.suffix or "(sans)", 0) + f.stat().st_size
    return {"files": len(files), "bytes": sum(by.values()), "by_suffix": dict(sorted(by.items()))}


# --------------------------------------------------------------------------------------------- sous-processus
def child(run_dir: Path, code: Path, engine: str) -> int:
    sys.path.insert(0, str(code))
    rn = _load("runner_m04_l11", ROOT / "tests" / "validation" / "runner_m04_l11.py")
    from src.config import load_config
    from src.data.load import import_sources, load_sales
    from src.evaluation.report import evaluate_test
    from src.inference import predict
    from src.models.train import run_training
    cfg = load_config(run_dir / "pipeline.yaml")
    st: Dict[str, float] = {}
    t = time.perf_counter()
    import_sources(cfg)
    st["import_s"] = time.perf_counter() - t
    t = time.perf_counter()
    rd = run_training(cfg)
    st["train_s"] = time.perf_counter() - t
    t = time.perf_counter()
    evaluate_test(cfg, rd.name)
    st["test_s"] = time.perf_counter() - t
    hist = load_sales(cfg).df
    t = time.perf_counter()
    res = predict.forecast(hist, HORIZON, cfg=cfg)
    st["forecast_90_s"] = time.perf_counter() - t
    out: Dict[str, Any] = {"status": "ok", "stages": {k: round(v, 2) for k, v in st.items()},
                           "peak_rss_mib": rn._peak_rss_mib(), "run_dir": str(rd),
                           "forecast_rows": int(len(res.per_series))}
    if engine == "m04_consolide":
        from src.evaluation import journal
        d = cfg.data
        per = res.per_series.rename(columns={f"{d.target}_pred": "pred"})   # comme service.base_forecast
        date_col, series_cols = d.date_col, list(d.series_cols)
        origin = res.model_info.get("origin")
        if "h" not in per.columns:
            import pandas as pd
            per["h"] = (pd.to_datetime(per[date_col]) - pd.Timestamp(origin)).dt.days
        jd = run_dir / "journal_probe"
        t = time.perf_counter()
        r = journal.record(jd, per, run={"run_id": rd.name, "selected": res.model_info.get("model")},
                           info=res.model_info, date_col=date_col, series_cols=series_cols, horizon=HORIZON,
                           dataset_version_id=None, dataset_status="banc")
        out["journal_write_s"] = round(time.perf_counter() - t, 3)
        out["journal_issue"] = {**_size(jd / journal.DIRNAME), "written": r["written"], "rows": int(len(per))}
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------------- parent
def run_one(rn, l15, engine: str, code: Path, rd: Path, work: Path) -> Dict[str, Any]:
    import subprocess
    free = rn._free_gib()
    if free is not None and free < rn.MIN_FREE_GIB:
        return {"status": "non mesuré", "motif": f"{free:.1f} Gio libres (minimum {rn.MIN_FREE_GIB})"}
    cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--child", engine, "--dir", str(rd),
           "--code", str(code)]
    t = time.perf_counter()
    with open(rd / "child.out", "w", encoding="utf-8") as fo, open(rd / "child.err", "w", encoding="utf-8") as fe:
        proc = subprocess.Popen(cmd, cwd=code, env=rn.child_env(work), stdout=fo, stderr=fe, text=True)
        sampler = rn.TreeSampler(proc.pid).start()
        rc = proc.wait()
        tree = sampler.stop()
    if rc != 0:
        err = (rd / "child.err").read_text(encoding="utf-8")
        return {"status": "échec", "motif": (err.strip().splitlines() or ["?"])[-1][:400], "process_tree": tree}
    res = json.loads((rd / "result.json").read_text(encoding="utf-8"))
    res["wall_s"] = round(time.perf_counter() - t, 1)
    cands = [x for x in (res.get("peak_rss_mib"), tree["max_sum_mib"] or None, tree["sum_of_peaks_mib"] or None)
             if x is not None]
    res["peak_rss_tree_mib"] = max(cands) if cands and tree["samples"] else None
    res["process_tree"] = {k: tree[k] for k in ("processes", "samples", "max_sum_mib", "sum_of_peaks_mib")}
    res["artifacts"] = {"run": _size(Path(res.pop("run_dir"))), "reports": _size(rd / "reports"),
                        "sources": _size(rd / "sources")}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work")
    ap.add_argument("--save")
    ap.add_argument("--engines", default=",".join(ENGINES), help="sous-ensemble ; résultats fusionnés dans --save")
    ap.add_argument("--child")
    ap.add_argument("--dir")
    ap.add_argument("--code")
    a = ap.parse_args(argv)
    if a.child:
        return child(Path(a.dir), Path(a.code), a.child)
    rn = _load("runner_m04_l11", ROOT / "tests" / "validation" / "runner_m04_l11.py")
    l15 = _load("runner_m04_l15", ROOT / "tests" / "validation" / "runner_m04_l15.py")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(
        '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    codes = {"l00": rn.extract_l00(work), "m04_l11": l15.extract(l15.L11_COMMIT, work, "m04_l11_src"),
             "m04_consolide": ROOT}
    engines = [e for e in a.engines.split(",") if e]
    prev = json.loads(Path(a.save).read_text(encoding="utf-8")) if a.save and Path(a.save).exists() else None
    out: Dict[str, Any] = prev or {"protocol": __doc__.strip().split("\n\n")[0], "seeds": SEEDS, "horizon": HORIZON,
                                   "results": {}}
    out.setdefault("git_by_engine", {})
    for company, seed in SEEDS.items():
        base = work / company
        info = rn.prepare_data(company, seed, base / "data")
        out["results"].setdefault(company, {})["data"] = {k: info[k] for k in ("rows", "series", "splits")}
        for eng in engines:
            out["git_by_engine"][eng] = rn.git_state()
            rd = base / eng
            rd.mkdir(parents=True, exist_ok=True)
            rn.write_config(codes[eng] / "configs" / "pipeline.yaml", base / "data", rd, 42, info["overrides"])
            r = run_one(rn, l15, eng, codes[eng], rd, work)
            out["results"][company][eng] = r
            print(company, eng, r.get("status"), r.get("stages"), r.get("peak_rss_tree_mib"), flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
