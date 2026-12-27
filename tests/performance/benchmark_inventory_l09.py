"""Banc de performance de l'inventaire (M05-L09-C §18) : 100, 1 000 et 10 000 références.

Un palier par processus (`python benchmark_inventory_l09.py palier N [--reco]`), dans un dossier QA possédé
(`qa_owned`), données synthétiques (graine fixe, hors graines réservées). Mesure les fonctions servies par l'API
(`src/inventory/views.py`, `recommend.compute`) : chargement de la vue d'ensemble (index froid puis chaud), liste
paginée, recherche, filtre, page lointaine, fiche, export ; avec `--reco` (100 et 1 000 seulement) : calcul des
recommandations, simulation, export des recommandations. Aucun réentraînement à l'ouverture d'une page : le
modèle est entraîné une fois, avant les mesures, et son temps est publié à part.

    python -X utf8 tests/performance/benchmark_inventory_l09.py            # 100, 1 000 (avec reco), 10 000
    python -X utf8 tests/performance/benchmark_inventory_l09.py --save     # écrit benchmark/l09/performance.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
SEED = 20261228
DAYS = 196
MIN_FREE_GIB = 1.0
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l09" / "performance.json"


def peak_mib():
    from benchmark_assembly import peak_rss
    return round(peak_rss() / 2 ** 20, 1)


def free_gib():
    from src.utils.memory import available_bytes
    b = available_bytes()
    return None if b is None else b / 2 ** 30


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, round((time.perf_counter() - t) * 1000, 1)


def palier(n: int, reco: bool) -> dict:
    import qa_owned
    work = qa_owned.owned_dir(f"horizon-qa-m05-l09-perf-{n}-")
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "security.sqlite")
    # entraînement préparé dans ce processus, hors file : contrôle de contexte désactivé, admis seulement en
    # développement (même règle que la recette E2E, D-M05-87) ; aucun serveur n'est lancé par ce banc
    os.environ["HORIZON_ENV"] = "development"
    os.environ["HORIZON_ENFORCE_TRAINING_CONTEXT"] = "0"
    try:
        return _run(n, reco, work)
    finally:
        qa_owned.remove_owned(work)


def _refs(n):
    stores = max(1, n // 100)
    per = n // stores
    return [(f"M{s:03d}", f"P{p:05d}") for s in range(stores) for p in range(per)]


def _run(n: int, reco: bool, work: Path) -> dict:
    import numpy as np
    import pandas as pd
    from src.inventory import store as ST
    from src.inventory import views as V
    from src.security import auth
    from src.workspace.store import create_workspace
    auth.initialize_database()
    org = auth.create_organization("QA perf L09")
    ws = create_workspace(f"QA perf {n}")
    refs = _refs(n)
    rng = np.random.default_rng(SEED)
    out = {"references": len(refs), "avec_recommandations": reco, "mesures_ms": {}}
    end = pd.Timestamp("2024-01-01") + pd.Timedelta(days=DAYS - 1)
    if reco:
        out["entrainement_s"] = _train(ws, org, refs, rng)
    snap = pd.DataFrame([{"effective_date": str((end - pd.Timedelta(days=1)).date()), "store_id": s,
                          "product_id": p, "measure": "disponible", "quantity": str(int(rng.integers(0, 60))),
                          "unit": "piece", "source": "bench"} for s, p in refs])
    t = time.perf_counter()
    ST.import_table(ws.path, "stock_snapshot", snap, {c: c for c in snap.columns}, org, source="bench",
                    known_at=end - pd.Timedelta(hours=4))
    k = len(refs) // 3
    lines = pd.DataFrame([{"order_id": f"C{i}", "line_id": "1", "supplier_id": f"F{i % 7}", "store_id": s,
                           "product_id": p, "ordered_quantity": "24", "unit": "piece",
                           "order_date": str((end - pd.Timedelta(days=5)).date()),
                           "expected_receipt_date": str((end + pd.Timedelta(days=int(i % 5) - 1)).date()),
                           "status": "ouverte", "effective_date": str((end - pd.Timedelta(days=5)).date()),
                           "source": "bench"} for i, (s, p) in enumerate(refs[:k])])
    ST.import_table(ws.path, "purchase_order_line", lines, {c: c for c in lines.columns}, org, source="bench",
                    known_at=end - pd.Timedelta(days=5))
    out["import_s"] = round(time.perf_counter() - t, 2)
    m = out["mesures_ms"]
    if reco:
        from src.inventory import decision_settings as DS
        from src.inventory import recommend as R
        DS.write(ws.path, {"review": "periodique", "review_weekday": 0, "review_period_days": 7,
                           "stock_mode": "ventes_perdues", "service_level": DS.QUALIFIED_LEVEL,
                           "refit_every_days": 28}, "bench")
        head, m["calcul_recommandations"] = timed(R.compute, ws, organization_id=org, actor="bench")
        doc = R.load(ws.path, head["set_id"])
        out["niveaux"] = {lv: sum(r["level"] == lv for r in doc["recommendations"]) for lv in ("A", "B", "C")}
        s0, p0 = refs[0]
        try:
            _, m["simulation"] = timed(V.simulate, ws, org, {"store": s0, "product": p0, "quantity": 24,
                                                             "lead_days": 3})
        except V.ViewError as exc:
            out["simulation_refus"] = exc.code
        _, m["export_recommandations"] = timed(V.export, ws, org, "recommandations")
    V.invalidate(ws.slug)
    _, m["vue_ensemble_froide"] = timed(V.summary, ws, org)
    _, m["vue_ensemble_chaude"] = timed(V.summary, ws, org)
    _, m["liste_page_1"] = timed(V.items, ws, org)
    _, m["recherche"] = timed(V.items, ws, org, q=refs[len(refs) // 2][1])
    _, m["filtre_retard"] = timed(V.items, ws, org, flag="retard")
    _, m["tri_couverture"] = timed(V.items, ws, org, sort="couverture")
    last = max(1, -(-len(refs) // 50))
    _, m["page_lointaine"] = timed(V.items, ws, org, page=last)
    s0, p0 = refs[len(refs) // 2]
    _, m["fiche"] = timed(V.item, ws, org, s0, p0)
    _, m["fournisseurs"] = timed(V.suppliers, ws, org)
    _, m["export_inventaire"] = timed(V.export, ws, org, "inventaire")
    out["pic_memoire_mib"] = peak_mib()
    return out


def _train(ws, org, refs, rng) -> float:
    import pandas as pd
    import yaml
    from src.workspace import training_consent as TC
    from src.workspace import versions as Vv
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.jobs import job_status, jobs_dir, run_job
    t = time.perf_counter()
    dates = pd.date_range("2024-01-01", periods=DAYS)
    parts = []
    for s, p in refs:
        parts.append(pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p,
                                   "Quantite": rng.poisson(4, DAYS).astype(str), "Unite": "piece"}))
    raw = pd.concat(parts, ignore_index=True)
    mp = suggest_mapping(list(raw.columns))
    mp.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    ingest(ws, raw, mp, missing_days="unknown")
    vid = (Vv.read_current(ws.path) or {}).get("dataset_version_id")
    TC.grant(ws.path, dataset_version_id=vid, current_version=vid, organization_id=org, workspace=ws.slug,
             actor="bench")
    cp = Path(ws.config_path)
    doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
    keep = ("naive", "seasonal_naive", "weekday_mean")
    doc["models"] = {k: v for k, v in (doc.get("models") or {}).items() if k in keep}
    sel = doc.setdefault("selection", {})
    sel["complexity_order"] = [x for x in sel.get("complexity_order") or [] if x in keep]
    doc.setdefault("forecast", {})["horizon"] = 42
    doc.setdefault("features", {})["lags"] = [42, 49, 56, 63]
    cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (jobs_dir(cp) / "bench.json").write_text(json.dumps(
        {"id": "bench", "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat(),
         "dataset_version_id": vid}), encoding="utf-8")
    run_job(cp, "bench")
    st = job_status(cp)
    if st.get("state") != "done":
        raise SystemExit(f"Entraînement en échec : {st.get('error')}")
    return round(time.perf_counter() - t, 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("palier")
    p.add_argument("n", type=int)
    p.add_argument("--reco", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--paliers", default="100r,1000r,10000")
    a = ap.parse_args()
    if a.cmd == "palier":
        print(json.dumps(palier(a.n, a.reco), ensure_ascii=False))
        return
    results = []
    for spec in a.paliers.split(","):
        free = free_gib()
        if free is not None and free < MIN_FREE_GIB:
            results.append({"palier": spec, "refus": f"mémoire libre {free:.2f} Gio < {MIN_FREE_GIB} Gio"})
            break
        n, reco = int(spec.rstrip("r")), spec.endswith("r")
        cmd = [sys.executable, "-X", "utf8", __file__, "palier", str(n)] + (["--reco"] if reco else [])
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            results.append({"palier": spec, "erreur": r.stderr[-2000:]})
            continue
        d = json.loads(r.stdout.strip().splitlines()[-1])
        d["duree_processus_s"] = round(time.time() - t, 1)
        results.append(d)
        print(json.dumps(d, ensure_ascii=False))
    if a.save:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"banc": "benchmark_inventory_l09", "graine": SEED, "paliers": results},
                                  ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
