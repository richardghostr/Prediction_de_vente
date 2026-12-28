"""Banc représentatif du calcul des recommandations (M05-L10-D §12-§13).

Différences avec le banc L09 (1 100 recommandations toutes C) : 600 jours d'historique (année de contrôle M05
comprise), relevés de fin de journée et réservations, réglages au jour de décision, contraintes déclarées ou
explicitement inexistantes, calendriers, délais, commandes ouvertes : le jeu contient d'authentiques A, B et C. Les
déclarations varient par référence (graine fixe 20261229, hors graines réservées) :

- 70 % complètes (A possibles), 15 % sans contraintes déclarées (B), 15 % avec une commande en retard (B) ;
- 90 % de ventes régulières, 10 % intermittentes (Z1 / C).

Trois processus par palier : préparation (import M03 + entraînement M04 léger, modèles sans état), puis calcul
mesuré seul (durée, étapes, pic de mémoire du processus), puis nettoyage du dossier QA possédé. L'empreinte
fonctionnelle (niveaux, situations, quantités, motifs, avertissements, unités, exécutabilité, empreintes, versions)
permet de comparer deux versions du code : une optimisation ne doit rien changer.

    python -X utf8 tests/performance/benchmark_inventory_l10.py --paliers 100,1000 [--save f.json] [--keep-fp f]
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
SEED = 20261229
DAYS = 600
MIN_FREE_GIB = 1.5
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l10" / "performance.json"


def _env(work: Path) -> None:
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "security.sqlite")
    os.environ["HORIZON_ENV"] = "development"                 # entraînement préparé hors file (D-M05-87)
    os.environ["HORIZON_ENFORCE_TRAINING_CONTEXT"] = "0"


def _refs(n):
    stores = max(1, n // 100)
    per = n // stores
    return [(f"M{s:03d}", f"P{p:05d}") for s in range(stores) for p in range(per)]


def prepare(n: int, work: Path) -> dict:
    import numpy as np
    import pandas as pd
    from benchmark_inventory_l09 import _train as _unused  # noqa: F401  (même procédure, horizon 42)
    from src.inventory import decision_settings as DS
    from src.inventory import store as ST
    from src.security import auth
    from src.workspace.store import create_workspace
    _env(work)
    auth.initialize_database()
    org = auth.create_organization("QA perf L10")
    ws = create_workspace(f"QA perf L10 {n}")
    refs = _refs(n)
    rng = np.random.default_rng(SEED)
    start = pd.Timestamp("2024-01-01")
    end = start + pd.Timedelta(days=DAYS - 1)
    t = end + pd.Timedelta(days=1)
    kind = {r: ("intermittent" if i % 10 == 9 else "regulier") for i, r in enumerate(refs)}
    decl = {r: ("complete" if i % 20 < 14 else "sans_contraintes" if i % 20 < 17 else "retard")
            for i, r in enumerate(refs)}
    t0 = time.perf_counter()
    _train_600(ws, org, refs, kind, rng, start)
    out = {"entrainement_s": round(time.perf_counter() - t0, 1)}
    known = pd.Timestamp(f"{end.date()} 21:00:00")
    DS.write(ws.path, {"review": "periodique", "review_weekday": int(t.dayofweek), "review_period_days": 7,
                       "stock_mode": "ventes_perdues", "service_level": DS.QUALIFIED_LEVEL,
                       "refit_every_days": 28}, "bench")

    def imp(table, rows, at):
        df = pd.DataFrame(rows)
        ST.import_table(ws.path, table, df, {c: c for c in df.columns}, org, source="bench", known_at=at)
    snaps = []
    for s, p in refs:
        q = str(int(rng.integers(0, 40)))
        snaps.append({"effective_date": str(end.date()), "store_id": s, "product_id": p, "measure": "final",
                      "quantity": q, "unit": "piece", "source": "bench"})
        snaps.append({"effective_date": str(end.date()), "store_id": s, "product_id": p, "measure": "reserve",
                      "quantity": "0", "unit": "piece", "source": "bench"})
    products = sorted({p for _, p in refs})
    imp("stock_snapshot", snaps, known)
    imp("lead_time", [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "nominal_days": "3"}
                      for p in products], pd.Timestamp("2024-01-01 08:00"))
    with_cons = sorted({p for r, p in refs if decl[(r, p)] != "sans_contraintes"})
    imp("order_constraint", [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "unit": "piece",
                              "pack_size": "6", "min_order_quantity": "", "order_multiple": "",
                              "max_order_quantity": ""} for p in with_cons], pd.Timestamp("2024-01-01 08:00"))
    sets = []
    for p in products:
        sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": v}
                 for k, v in (("convention_delai", "jours_calendaires"), ("nature_unite", "denombrable"))]
        if p in with_cons:
            sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": "oui"}
                     for k in ("aucun_minimum", "aucun_multiple", "aucun_plafond")]
    imp("item_setting", sets, pd.Timestamp("2024-01-01 08:00"))
    # capacité de stockage déclarée pour les séries « complètes » : sans elle, la faisabilité logistique n'est
    # jamais démontrée et aucune A ne serait exécutable (banc non représentatif, mission L10 §12)
    caps = [{"effective_date": "2024-01-01", "store_id": s, "product_id": p, "setting": "capacite_stockage",
             "value": "400", "unit": "piece"} for s, p in refs if decl[(s, p)] == "complete"]
    imp("item_setting", caps, pd.Timestamp("2024-01-01 08:30"))
    stores = sorted({s for s, _ in refs})
    cal = []
    for d in pd.date_range(end - pd.Timedelta(days=14), end + pd.Timedelta(days=70)):
        for s in stores:
            cal.append({"effective_date": str(d.date()), "kind": "ouverture", "store_id": s, "supplier_id": "",
                        "day_status": "ouvert"})
            cal.append({"effective_date": str(d.date()), "kind": "livraison", "store_id": s, "supplier_id": "F1",
                        "day_status": "ouvert" if d.dayofweek < 5 else "ferme"})
    imp("calendar", cal, pd.Timestamp("2024-01-01 08:00"))
    od = str((end - pd.Timedelta(days=10)).date())
    lines = [{"order_id": f"C{i}", "line_id": "1", "supplier_id": "F1", "store_id": s, "product_id": p,
              "ordered_quantity": "24", "cancelled_quantity": "0", "unit": "piece", "order_date": od,
              "expected_receipt_date": str((end - pd.Timedelta(days=3)).date()), "status": "ouverte",
              "effective_date": od, "source": "bench"}
             for i, (s, p) in enumerate(refs) if decl[(s, p)] == "retard"]
    if lines:
        imp("purchase_order_line", lines, pd.Timestamp(f"{od} 10:00"))
    nolines = [{"effective_date": "2024-01-01", "store_id": s, "product_id": p, "setting": "commandes_ouvertes",
                "value": "aucune"} for s, p in refs if decl[(s, p)] != "retard"]
    imp("item_setting", nolines, pd.Timestamp("2024-01-01 09:00"))
    out.update(slug=ws.slug, org=org, references=len(refs))
    return out


def _train_600(ws, org, refs, kind, rng, start) -> None:
    import pandas as pd
    import yaml
    from src.workspace import training_consent as TC
    from src.workspace import versions as Vv
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.jobs import job_status, jobs_dir, run_job
    dates = pd.date_range(start, periods=DAYS)
    parts = []
    for s, p in refs:
        if kind[(s, p)] == "intermittent":
            q = (rng.random(DAYS) < 0.05) * rng.integers(1, 4, DAYS)
        else:
            lam = float(rng.uniform(2, 12))
            q = rng.poisson(lam * (1 + 0.3 * (dates.dayofweek >= 5)), DAYS)
        parts.append(pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p,
                                   "Quantite": q.astype(int).astype(str), "Unite": "piece"}))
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


FP_KEYS = ("series_key", "level", "situation", "executable", "executable_quantity", "unit", "supplier_id", "digest")


def fingerprint(doc: dict) -> dict:
    """Empreinte fonctionnelle : tout ce qui fait la décision, sans les horodatages ni les durées."""
    recs = []
    for r in doc["recommendations"]:
        recs.append({**{k: r.get(k) for k in FP_KEYS},
                     "quantities": r.get("quantities"), "reasons": [x["code"] for x in r.get("reasons") or []],
                     "warnings": sorted(str(w.get("code") if isinstance(w, dict) else w) for w in r.get("warnings")
                                        or []),
                     "lead": {k: (r.get("protection") or {}).get(k) for k in ("lead_days", "lead_days_values")},
                     "first_risk": (r.get("projection") or {}).get("first_risk_date"),
                     "days": r.get("projection_days")})
    head = {k: doc.get(k) for k in ("fingerprint", "dataset_version_id", "run_id", "inventory_version",
                                    "settings_revision", "active_model", "engine_version", "schema")}
    blob = json.dumps({"head": head, "recs": recs}, sort_keys=True, ensure_ascii=False)
    # Empreinte de décision : sans les identifiants propres à une exécution (run, version d'inventaire horodatée,
    # empreintes qui les incluent), pour comparer deux préparations identiques avant / après une optimisation.
    run_bound = {"digest"}
    dec = [{k: v for k, v in r.items() if k not in run_bound} for r in recs]
    dhead = {k: v for k, v in head.items() if k not in ("fingerprint", "run_id", "inventory_version")}
    dblob = json.dumps({"head": dhead, "recs": dec}, sort_keys=True, ensure_ascii=False)
    return {"sha256": hashlib.sha256(blob.encode()).hexdigest(), "head": head,
            "decision_sha256": hashlib.sha256(dblob.encode()).hexdigest(),
            "levels": {lv: sum(r["level"] == lv for r in recs) for lv in ("A", "B", "C")},
            "executable_positive": sum(bool(r["executable"]) and (r["executable_quantity"] or 0) > 0 for r in recs),
            "recs": recs}


def compute(work: Path, slug: str, org: str) -> dict:
    from benchmark_inventory_l09 import peak_mib
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    _env(work)
    ws = get_workspace(slug)
    prof_out = os.environ.get("HORIZON_BENCH_PROFILE")      # profil cProfile facultatif (diagnostic, hors mesure)
    prof = None
    if prof_out:
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    t = time.perf_counter()
    head = R.compute(ws, organization_id=org, actor="bench")
    dur = round(time.perf_counter() - t, 2)
    if prof is not None:
        prof.disable()
        prof.dump_stats(prof_out)
    doc = R.load(ws.path, head["set_id"])
    fp = fingerprint(doc)
    from src.inventory import journal as J                     # taille MESURÉE d'une décision journalisée
    J.snapshot(ws.path, doc)
    snap = Path(ws.path) / J.DIR / "decisions" / f"{doc['set_id']}.json"
    per = snap.stat().st_size / max(1, len(doc["recommendations"]))
    return {"calcul_s": dur, "octets_par_decision": round(per, 1),
            "volume_annuel": {n: J.volume_estimate(per, n) for n in (100, 1000)},
            "etapes_s": head.get("etapes_s"), "pic_memoire_mib": peak_mib(),
            "niveaux": fp["levels"], "a_positives_executables": fp["executable_positive"],
            "empreinte_fonctionnelle": fp["sha256"], "_fp": fp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("arg", nargs="*")
    ap.add_argument("--paliers", default="100,1000")
    ap.add_argument("--save")
    ap.add_argument("--keep-fp")
    a = ap.parse_args()
    if a.cmd == "prepare":
        print(json.dumps(prepare(int(a.arg[0]), Path(a.arg[1])), ensure_ascii=False))
        return
    if a.cmd == "compute":
        print(json.dumps(compute(Path(a.arg[0]), a.arg[1], a.arg[2]), ensure_ascii=False))
        return
    import qa_owned
    from src.utils.memory import available_bytes
    results, fps = [], {}
    for spec in a.paliers.split(","):
        n = int(spec)
        free = (available_bytes() or 0) / 2 ** 30
        if free < MIN_FREE_GIB:
            results.append({"palier": n, "refus": f"mémoire libre {free:.2f} Gio < {MIN_FREE_GIB} Gio"})
            continue
        work = qa_owned.owned_dir(f"horizon-qa-m05-l10-perf-{n}-")
        try:
            cmd = [sys.executable, "-X", "utf8", __file__]
            p = subprocess.run(cmd + ["prepare", str(n), str(work)], cwd=ROOT, capture_output=True, text=True,
                               encoding="utf-8")
            if p.returncode:
                results.append({"palier": n, "erreur_preparation": p.stderr[-1500:]})
                continue
            prep = json.loads(p.stdout.strip().splitlines()[-1])
            c = subprocess.run(cmd + ["compute", str(work), prep["slug"], prep["org"]], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8")
            if c.returncode:
                results.append({"palier": n, "erreur_calcul": c.stderr[-1500:]})
                continue
            res = json.loads(c.stdout.strip().splitlines()[-1])
            fps[n] = res.pop("_fp")
            r = {"palier": n, "references": prep["references"], "entrainement_s": prep["entrainement_s"], **res}
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
        finally:
            qa_owned.remove_owned(work)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps({"banc": "benchmark_inventory_l10", "graine": SEED, "jours": DAYS,
                                            "paliers": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.keep_fp:
        Path(a.keep_fp).write_text(json.dumps(fps, ensure_ascii=False, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
