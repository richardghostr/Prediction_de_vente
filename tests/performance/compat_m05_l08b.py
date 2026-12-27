"""M05-L08-B §2 : matrice de compatibilité effective des modèles M04 avec l'étalonnage M05 (STK-19).

Panel de développement : historique connu au jour 0 de « supermarché » (graine 50593, 3 ans, 8 séries ; jours en
rupture, fermés ou sans information = cible inconnue). Configuration : `configs/pipeline.yaml` avec horizon 42 et
décalages ≥ 42 (réglage déclaré de l'espace, comme la recette L08-A-BIS), aucun réglage M04.

Pour chaque modèle, reconstitution `backcast.build` seul candidat jusqu'au dernier jour connu :
- sans état : origines hebdomadaires, données ≤ origine ;
- avec état (lightgbm, ensemble) : seulement avec une cadence de réentraînement DÉCLARÉE (`--refit`, 91 jours par
  défaut) ; un refus d'entraînement est publié, jamais remplacé par un autre modèle.
Publié : statut, temps, réentraînements, origines prévues, part des prévisions de repli M04, abstentions.

    python -X utf8 tests/performance/compat_m05_l08b.py [--models a,b] [--refit 91] [--save]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "performance"), str(ROOT / "tests" / "e2e"), str(ROOT)]
os.environ.setdefault("HORIZON_ENV", "development")
os.environ.setdefault("HORIZON_WARMUP", "0")

import m05_sim_companies as CO  # noqa: E402
from src.forecasting import backcast as BC  # noqa: E402
import qa_owned  # noqa: E402

SEED = 50593
MODELS = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "ensemble")
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08b" / "compatibilite_modeles.json"


def prepare():
    """Import M03 réel du fichier de caisse (jours observés seulement) puis `load_sales` de l'espace, comme la
    recette L08-A-BIS ; réglages déclarés de l'espace : horizon 42, décalages ≥ 42."""
    import yaml
    from recette_m05_l08a_bis import export
    from src.data.load import load_sales
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import create_workspace
    env = CO.build("supermarche", SEED)
    raw = export(env, True)
    ws = create_workspace("QA compat L08-B")
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    ingest(ws, raw, m, missing_days="unknown")
    cp = Path(ws.config_path)
    doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
    doc.setdefault("forecast", {})["horizon"] = 42
    doc.setdefault("features", {})["lags"] = [42, 49, 56, 63]
    cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cfg = ws.config()
    return cfg, load_sales(cfg).df


def one(cfg, pnl, name: str, refit: int) -> dict:
    from src.models.registry import make_model
    sl = BC.stateless(make_model(name, cfg))
    proc = BC.Procedure(candidates=(name,), horizon=42, refit_every_days=None if sl else refit)
    t0 = time.time()
    try:
        rows, cache, info = BC.build(cfg, pnl, through=pnl["date"].max(), proc=proc)
    except Exception as exc:
        return {"sans_etat": sl, "statut": "refus", "motif": f"{type(exc).__name__}: {exc}"[:300],
                "secondes": round(time.time() - t0, 1)}
    from src.forecasting import fallback as FB
    fb = rows["fallback_method"].astype("string").fillna(FB.UNDECLARED)
    repli = ~fb.isin(FB.NOT_FALLBACK)
    return {"sans_etat": sl, "statut": "reconstitue" if len(rows) else "vide",
            "cadence_declaree_jours": None if sl else refit, "secondes": round(time.time() - t0, 1),
            "origines": int(rows["origin"].nunique()) if len(rows) else 0, "lignes": int(len(rows)),
            "prevues": int(rows["y_pred"].notna().sum()), "abstentions": int(rows["y_pred"].isna().sum()),
            "methodes": {str(k): int(v) for k, v in fb.value_counts().items()},
            "part_repli_m04": round(float(repli.mean()), 4) if len(rows) else None,
            "reentrainements": info.get("reentrainements"), "refus_entrainement": info.get("refus_entrainement"),
            "duree_entrainements_s": round(sum(f.get("seconds", 0) for f in cache.fits), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--refit", type=int, default=91)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    work = qa_owned.owned_dir("horizon-qa-m05-l08b-compat-")
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "workspaces" / ".horizon-security.sqlite")
    try:
        cfg, pnl = prepare()
        out = run(cfg, pnl, a)
    finally:
        qa_owned.remove_owned(work)
    if a.save:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        tmp.replace(OUT)


def run(cfg, pnl, a):
    out = {"protocole": "docs/module_05/PROTOCOLE_L08_B.md §2", "graine": SEED, "series": int(pnl[["store_id",
           "product_id"]].drop_duplicates().shape[0]), "jours": int(pnl["date"].nunique()), "modeles": {}}
    for m in a.models.split(","):
        out["modeles"][m] = one(cfg, pnl, m, a.refit)
        print(m, json.dumps(out["modeles"][m], ensure_ascii=False)[:300], flush=True)
    return out


if __name__ == "__main__":
    main()
