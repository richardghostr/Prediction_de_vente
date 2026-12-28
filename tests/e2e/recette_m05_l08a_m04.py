"""Recette M05-L08-A (A7) : moteur M04 RÉEL → chaîne de décision M05, sur données synthétiques de développement.

Protocole : `docs/module_05/PROTOCOLE_L08_A.md` §9 (graine 50587, aucune graine de sélection ni finale).

Pour chaque entreprise (supermarché, e-commerce, historique court, pièces : intermittent et Z1) :

1. historique CONNU à l'origine t (jour 0 de la simulation, 2027-02-01) exporté dans la vue moteur M04 : jours en
   rupture, fermés ou sans information = quantité inconnue (jamais 0 inventé), jours antérieurs à la série retirés ;
2. moteur M04 réel : `import_sources` → `run_training` (candidats peu coûteux) → `evaluate_test` → `fit_production`
   → `predict.forecast` (horizon 42, origine = t − 1). Toutes les données lues sont ≤ t − 1 : aucun modèle n'est
   entraîné sur le futur de l'origine évaluée (contrôlé) ;
3. chaîne M05 (projection, protection, qualification A/B/C, politique, contraintes fournisseur) avec la prévision
   centrale M04 et l'étalonnage L03 sur les prévisions hors échantillon publiées par le run
   (`validation_predictions.csv`, modèle retenu seulement) ;
4. traçabilité publiée : run, empreintes, horizon qualifié, unités, calendrier, quantiles, replis, niveaux, motifs.

Réserves (publiées) : la couche autorisation d'entraînement / version de données (`training_consent`, `versions`)
n'est pas exercée au niveau pipeline ; une fermeture déclarée connue à t met la prévision du jour à 0 (même règle
que la prévision de développement), M04 n'ayant pas le calendrier de l'espace dans ce mode.

Les résultats sont séparés de ceux du moteur simplifié (`benchmark/l08a/50587/recette_m04.json`). Aucun modèle ni
verdict M04 n'est modifié. Usage : python -X utf8 tests/e2e/recette_m05_l08a_m04.py [--out f.json] [--keep]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "performance", ROOT / "tests" / "validation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import os  # noqa: E402

os.environ.setdefault("HORIZON_ENV", "development")
os.environ.setdefault("HORIZON_ENFORCE_TRAINING_CONTEXT", "0")
os.environ.setdefault("HORIZON_WARMUP", "0")

import experiment_m05_l07 as X7  # noqa: E402
import runner_m04_l11 as RN  # noqa: E402
from src.inventory import protection as PR  # noqa: E402
from src.inventory import sim_deciders as D  # noqa: E402
from src.inventory import simulate as S  # noqa: E402
from src.inventory.policies import rules as RU  # noqa: E402

PROTOCOL = "docs/module_05/PROTOCOLE_L08_A.md §9"
SEED = 50587
COMPANIES = ("supermarche", "ecommerce", "historique_court", "pieces")
MODELS = ["naive", "seasonal_naive", "weekday_mean"]
H = D.H_PROJ                                   # 42 jours : horizon de la projection M05
LEVEL = 0.90
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a" / str(SEED) / "recette_m04.json"
OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class M04Decider(D.HorizonDecider):
    """Chaîne M05 inchangée ; seules la prévision centrale et les prévisions d'étalonnage viennent du run M04."""

    forecast_version = "m04"

    def __init__(self, *a, work: Path, **kw):
        super().__init__(*a, **kw)
        self.work = work
        self.m04: Optional[Dict[str, Any]] = None
        self.trace: Dict[str, Any] = {}

    def _m04(self, view: S.InfoView) -> Dict[str, Any]:
        if self.m04 is not None:
            return self.m04
        from src.config import load_config
        from src.data.load import import_sources, load_sales
        from src.evaluation.report import evaluate_test
        from src.inference import predict
        from src.models.train import fit_production, run_training
        from src.workspace.ingest import plan_splits
        t0 = time.time()
        origin = view.date - pd.Timedelta(days=1)
        rows, status = [], {}
        for key in view.keys:
            store, prod, _ = view.series_ids[key]
            dates, y, st = view.history(key)
            keep = st != "absent"
            q = np.where(np.isin(st, D.OBSERVED), y, np.nan).astype(float)
            rows.append(pd.DataFrame({"date": dates[keep], "store_id": store, "product_id": prod,
                                      "quantity": q[keep]}))
            status[(store, prod)] = pd.Series(st, index=dates)
        panel = pd.concat(rows, ignore_index=True)
        assert panel["date"].max() <= origin, "historique postérieur à l'origine"
        from src.data.load import DataValidationError
        try:
            sp = plan_splits(panel["date"].min(), panel["date"].max())
        except DataValidationError as exc:          # refus M04 publié : aucune prévision, la chaîne doit s'abstenir
            self.trace = {"refus_m04": str(exc), "series_prevues": 0, "series": len(view.keys),
                          "duree_m04_s": round(time.time() - t0, 1)}
            self.m04 = {"fc": {}, "preds": pd.DataFrame(columns=["series_key", "origin", "h", "y_true", "y_pred",
                                                                 "censored", "closed"])}
            return self.m04
        data_dir = self.work / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "validation", "test"):
            a, b = pd.Timestamp(sp[split][0]), pd.Timestamp(sp[split][1])
            part = panel[(panel["date"] >= a) & (panel["date"] <= b)]
            part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / f"{split}.csv", index=False)
        over = RN._deep_merge(sp["overrides"] or {}, {
            "forecast": {"horizon": H}, "data": {"known_future": [], "carried_forward": []},
            "features": {"calendar_events": False, "lags": [H, H + 7, H + 14, H + 21]}})
        cfgp = RN.write_config(ROOT / "configs" / "pipeline.yaml", data_dir, self.work, 42, over)
        cfg = load_config(cfgp)
        import_sources(cfg)
        rd = run_training(cfg, models=MODELS)
        evaluate_test(cfg, rd.name)
        fit_production(cfg, rd.name)
        run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
        hist = load_sales(cfg).df
        trained_through = pd.Timestamp(run.get("production_trained_through") or run["periods"]["test"][1])
        assert trained_through <= origin, "modèle entraîné sur le futur de l'origine"
        res = predict.forecast(hist, H, cfg=cfg, run_id=rd.name)
        info = res.model_info
        assert pd.Timestamp(info["origin"]) == origin, (info["origin"], origin)
        per = res.per_series
        tcol = f"{cfg.data.target}_pred"
        fc: Dict[str, np.ndarray] = {}
        inv = {v[:2]: k for k, v in view.series_ids.items()}
        days = pd.date_range(view.date, periods=H)
        for (store, prod), g in per.groupby(["store_id", "product_id"]):
            g = g.set_index(pd.to_datetime(g["date"]))[tcol].reindex(days)
            if g.notna().all():
                fc[inv[(str(store), str(prod))]] = g.to_numpy(float)
        vp = pd.read_csv(rd / "validation_predictions.csv", dtype={"store_id": str, "product_id": str})
        vp = vp[vp["model"] == run["selected"]].copy()
        vp["origin"] = pd.to_datetime(vp["origin"])
        vp["date"] = vp["origin"] + pd.to_timedelta(vp["h"], unit="D")
        vp["series_key"] = [inv.get((s, p)) for s, p in zip(vp["store_id"], vp["product_id"])]
        trip = zip(vp["store_id"], vp["product_id"], vp["date"])
        stt = np.array([status[(s, p)].get(d, "absent") for s, p, d in trip], dtype=object)
        vp["censored"] = stt == "stockout"
        vp["closed"] = stt == "closed"
        vp = vp[vp["h"] <= D.H_CAL]
        qcols = sorted(c for c in per.columns if any(x in c for x in ("lower", "upper", "_q", "quantile")))
        self.trace = {
            "run_id": rd.name, "modele_retenu": run["selected"], "candidats": MODELS,
            "decoupage": {k: [str(pd.Timestamp(sp[k][0]).date()), str(pd.Timestamp(sp[k][1]).date())]
                          for k in ("train", "validation", "test")}, "profil_decoupage": sp["profile"],
            "origine_prevision": info["origin"], "entraine_jusqu_au": str(trained_through.date()),
            "aucun_entrainement_sur_le_futur": bool(trained_through <= origin),
            "horizon_entraine": info["evaluated_horizon"], "horizon_demande": H,
            "qualification_horizon": info["horizon_qualification"], "strategie": info["strategy"],
            "horizons_du_run": {str(k): (v or {}).get("status") for k, v in (run.get("horizons") or {}).items()},
            "qualification_lue_par_m05": False,
            "unites": info["units"], "calendrier": info["calendar"], "replis": info["fallback"],
            "series_en_abstention": info["abstained_series"], "totaux": info["totals"],
            "quantiles_publies": qcols, "incertitude_run": "uncertainty" in run,
            "version_donnees": run.get("dataset_version_id"),
            "empreintes_donnees": run.get("data_checksums"),
            "empreinte_predictions_validation": _sha(rd / "validation_predictions.csv"),
            "predictions_etalonnage": {"lignes": int(len(vp)),
                                       "origines": int(vp["origin"].nunique()) if len(vp) else 0,
                                       "premiere_origine": str(vp["origin"].min().date()) if len(vp) else None,
                                       "derniere_origine": str(vp["origin"].max().date()) if len(vp) else None},
            "series_prevues": len(fc), "series": len(view.keys), "duree_m04_s": round(time.time() - t0, 1)}
        self.m04 = {"fc": fc, "preds": vp[["series_key", "origin", "h", "y_true", "y_pred", "censored", "closed"]]
                    .dropna(subset=["series_key"]).reset_index(drop=True)}
        return self.m04

    def _calibration_preds(self, hist):
        return self.m04["preds"] if self.m04 is not None else super()._calibration_preds(hist)

    def _calibrate(self, t, view, durations):
        self._m04(view)
        super()._calibrate(t, view, durations)

    def _central(self, view, key, y, st, dow, closed):
        f = self._m04(view)["fc"].get(key)
        if f is None:
            return None
        n = int(closed[:len(f)].sum())
        self.trace["jours_fermes_mis_a_zero"] = self.trace.get("jours_fermes_mis_a_zero", 0) + n
        return np.where(closed[:len(f)], 0.0, f)


def recipe(company: str, work: Path, seed: int = SEED) -> Dict[str, Any]:
    env = X7.env_for(company, seed, 1)                 # un seul jour : la décision à l'origine t
    review = env.labels["revision"]
    kw = dict(review=PR.PERIODIC if review == "periodique" else PR.CONTINUOUS, work=work / company,
              fallback=D.Fallback())
    if review == "periodique":
        dec = M04Decider(RU.PERIODIC, {"service_level": LEVEL, "review_days": 7,
                                       "review_anchor": str(env.start.date())}, **kw)
    else:
        dec = M04Decider(RU.MIN_MAX, {"service_level": LEVEL, "unit": env.unit}, **kw)
    t0 = time.time()
    res = S.run(env, dec, eval_start=0)
    chain = X7.chain_log(dec)
    lv = chain["d_chain_level"].value_counts().to_dict() if len(chain) else {}
    series = []
    specs = {s.key: s for s in env.series}
    for r in chain.to_dict("records"):
        series.append({"serie": r["key"], "profil": specs[r["key"]].labels.get("profil"),
                       "niveau": r["d_chain_level"], "motif": r.get("d_primary"),
                       "statut_propose": r.get("d_proposed_status"), "logistique": r.get("d_logistics"),
                       "executable": bool(r["executable"]), "portee_quantile": r.get("d_scope"),
                       "durees": r.get("d_durations"), "z1": bool(r.get("d_z1")),
                       "inactivite_indeterminee": bool(r.get("d_inactivite_indeterminee"))})
    acts = res.decisions
    return {"entreprise": company, "revision": review, "mode": env.mode, "unite_m05": env.unit,
            "contraintes_declarees": {k: v for k, v in env.constraints.items() if v is not None},
            "m04": dec.trace, "niveaux": {str(k): int(v) for k, v in lv.items()},
            "actions": {str(k): int(v) for k, v in acts["source"].value_counts().items()} if len(acts) else {},
            "series": series, "duree_s": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--keep", action="store_true", help="conserver le dossier QA (inspection)")
    ap.add_argument("--companies", default=",".join(COMPANIES))
    ap.add_argument("--mise-au-point", action="store_true",
                    help="graine de banc 50584, sortie obligatoire hors dépôt (--out), jamais publiée")
    a = ap.parse_args(argv)
    seed = 50584 if a.mise_au_point else SEED
    if a.mise_au_point and not a.out:
        raise SystemExit("Mise au point : --out hors dépôt obligatoire.")
    X7.ram_guard()
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Horizon-QA"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="horizon-qa-m05-l08a-m04-", dir=base))
    (work / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "workspaces" / ".horizon-security.sqlite")
    out = {"protocole": PROTOCOL, "graine": seed, "moteur": "M04 réel (pipeline interne)",
           "separe_du_moteur_simplifie": True, "entreprises": {}}
    try:
        for c in a.companies.split(","):
            out["entreprises"][c] = recipe(c, work, seed)
            print(f"{c}: {out['entreprises'][c]['niveaux']} ({out['entreprises'][c]['duree_s']} s)", flush=True)
    finally:
        if not a.keep:
            import qa_owned  # marqueur supprimé en dernier, fichiers en lecture seule compris (L08-B §9)
            qa_owned.remove_owned(work)
    X7.save(Path(a.out) if a.out else OUT, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
