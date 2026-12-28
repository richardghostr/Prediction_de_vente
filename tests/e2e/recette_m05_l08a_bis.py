"""Recette M05-L08-A-BIS (§9) : chaîne RÉELLE M03 → M04 → M05 sur données synthétiques de développement (graine 50592).

Par entreprise (cas A à H, `PROTOCOLE_L08_A_BIS.md` §9) :

1. **M03** : l'historique connu au jour 0 (2027-02-01) est exporté en fichier de caisse (jours en rupture, fermés ou
   sans information ABSENTS du fichier : quantité inconnue, jamais 0 inventé ; colonne d'unité sauf cas « unité
   absente ») → `create_workspace` → `ingest` (version immuable) → l'entraînement est REFUSÉ sans autorisation
   (`training_consent.check`) → autorisation de la version active (`grant`) → contrôle accepté ;
2. **M04** : `jobs.run_job` (tâche réelle de l'espace ; candidats sans état appris, horizon 42 déclarés dans le
   `pipeline.yaml` de l'espace) → run, version de données, unités, horizons mesurés ;
3. **reconstitution glissante** (`src/forecasting/backcast.py`, provenance `historique_simule`) jusqu'à t − 1, puis
   **prévision émise** à l'origine t − 1 (`emise`) par la même procédure ; cache incrémental ;
4. **contrat M04 → M05** (`src/inventory/forecast_contract.py`) par série et par décision ; un motif B ou C du
   contrat n'est jamais transformé en A (le niveau de la chaîne est plafonné) ;
5. **chaîne M05 + simulateur** sur `DAYS` jours : étalonnage L03 sur les prévisions reconstituées, décisions A/B/C,
   quantités exécutables (règle unique `constraints.executable`), exécution par le simulateur.

Cas H : deux organisations (supermarché, e-commerce) aux identifiants de magasin et de produit propres, plus un
contrôle croisé : la prévision d'un espace présentée à l'autre est refusée (C `prevision_autre_organisation`) et
l'autorisation d'un espace n'autorise pas l'autre.

Réserves publiées : les observations des jours simulés (t > 0) ne sont pas réimportées dans M03 (la version reste
celle du jour 0) ; une preuve d'exécutabilité technique n'est pas une validation scientifique.

    python -X utf8 tests/e2e/recette_m05_l08a_bis.py [--companies a,b] [--days 28] [--out f.json] [--keep]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "performance"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("HORIZON_ENV", "development")
os.environ.setdefault("HORIZON_ENFORCE_TRAINING_CONTEXT", "0")
os.environ.setdefault("HORIZON_WARMUP", "0")

import experiment_m05_l07 as X7  # noqa: E402
import m05_sim_companies as CO  # noqa: E402
from src.forecasting import backcast as BC  # noqa: E402
from src.inventory import eligibility as E  # noqa: E402
from src.inventory import forecast_contract as FC  # noqa: E402
from src.inventory import protection as PR  # noqa: E402
from src.inventory import sim_deciders as D  # noqa: E402
from src.inventory import simulate as S  # noqa: E402
from src.inventory.policies import rules as RU  # noqa: E402

PROTOCOL = "docs/module_05/PROTOCOLE_L08_A_BIS.md §9"
SEED = 50592
DAYS = 28
LEVEL = 0.90
H = D.H_PROJ
CASES = {"A": "supermarche", "B": "ecommerce", "C": "pieces", "D": "pieces", "E": "historique_court",
         "F": "fournisseur_variable", "G": "perissables"}
COMPANIES = ("supermarche", "ecommerce", "pieces", "historique_court", "fournisseur_variable", "perissables")
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a_bis" / str(SEED) / "recette.json"
OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}


# ------------------------------------------------------------------------------------------------ M03 et M04
def export(env, with_unit: bool) -> pd.DataFrame:
    """Fichier de caisse : jours observés seulement (rupture, fermeture, absence = lignes absentes)."""
    dates = pd.date_range(env.start - pd.Timedelta(days=CO.N_HIST), periods=CO.N_HIST)
    rows = []
    for s in env.series:
        ok = np.isin(s.history_status, D.OBSERVED)
        for d, y in zip(dates[ok], s.history_y[ok]):
            r = {"Date": d.strftime("%Y-%m-%d"), "Magasin": s.store_id, "Produit": s.product_id,
                 "Quantite": str(int(y))}
            if with_unit:
                r["Unite"] = env.unit
            rows.append(r)
    return pd.DataFrame(rows)


def m03_m04(env, company: str, *, with_unit: bool = True, label: str = "", models=None) -> Dict[str, Any]:
    """`models` : modèles déclarés dans la configuration de l'espace (défaut : candidats sans état de `backcast`).
    L09-A : le diagnostic par modèle déclare aussi `ets`, `lightgbm` ou `ensemble` (jamais imposé au run)."""
    from src.workspace import training_consent as TC
    from src.workspace import versions as V
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.jobs import job_status, jobs_dir, run_job
    from src.workspace.store import create_workspace
    from src.data.load import DataValidationError
    t0 = time.time()
    raw = export(env, with_unit)
    ws = create_workspace(f"QA {company}{label}")
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    # la colonne d'unité est détectée par M03 parmi les colonnes non associées (jamais une clé du mapping)
    try:
        summary = ingest(ws, raw, m, missing_days="unknown")
    except DataValidationError as exc:              # refus M03 publié : aucune version, aucun entraînement
        return {"workspace": ws, "slug": ws.slug, "refus_m03": str(exc), "job": None,
                "duree_s": round(time.time() - t0, 1)}
    vid = (V.read_current(ws.path) or {}).get("dataset_version_id")
    org, slug = env.organization_id, ws.slug
    refus = None
    try:
        TC.check(ws.path, dataset_version_id=vid, organization_id=org, workspace=slug)
    except TC.ConsentError as exc:
        refus = getattr(exc, "code", None) or str(exc)
    TC.grant(ws.path, dataset_version_id=vid, current_version=vid, organization_id=org, workspace=slug,
             actor="recette-qa")
    accord = TC.check(ws.path, dataset_version_id=vid, organization_id=org, workspace=slug)
    # candidats sans état appris et horizon 42 : réglages déclarés de l'espace (pas de réglage M04)
    import yaml
    cp = Path(ws.config_path)
    cfg_doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
    keep = tuple(models) if models else BC.DEFAULT_CANDIDATES
    if "ensemble" in keep:                       # membres de l'ensemble déclarés avec lui
        members = ((cfg_doc.get("models") or {}).get("ensemble") or {}).get("members", [])
        keep = tuple(dict.fromkeys([*keep, *members]))
    cfg_doc["models"] = {k: v for k, v in (cfg_doc.get("models") or {}).items() if k in keep}
    sel = cfg_doc.setdefault("selection", {})
    sel["complexity_order"] = [m for m in sel.get("complexity_order") or [] if m in keep]
    cfg_doc.setdefault("forecast", {})["horizon"] = H
    cfg_doc.setdefault("features", {})["lags"] = [H, H + 7, H + 14, H + 21]    # cohérence imposée par la config
    cp.write_text(yaml.safe_dump(cfg_doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    jid = "qa-l08a-bis"
    (jobs_dir(cp) / f"{jid}.json").write_text(json.dumps(
        {"id": jid, "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat(),
         "dataset_version_id": vid}), encoding="utf-8")
    run_job(cp, jid)
    st = job_status(cp)
    out = {"workspace": ws, "slug": slug, "dataset_version_id": vid, "refus_sans_autorisation": refus,
           "autorisation": accord, "job": st.get("state"), "job_error": st.get("error"), "run_id": st.get("run_id"),
           "import": {"series": (summary.get("stats") or {}).get("n_series"), "plan": summary.get("plan", {}).get(
               "profile")}, "duree_s": None}
    if st.get("state") == "done":
        rd = ws.path / "runs" / st["run_id"]
        run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
        from src.forecasting import units as U
        cfg = ws.config()
        out.update(run=run, run_dir=rd, cfg=cfg,
                   units=U.key_map(U.for_run(rd), cfg.data.series_cols) or {},
                   horizons={int(k): (v or {}).get("status") for k, v in (run.get("horizons") or {}).items()
                             if str(k).isdigit()},
                   selected=run.get("selected"), run_version=run.get("dataset_version_id"))
    out["duree_s"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------------------------------------ décideur
class BisDecider(D.HorizonDecider):
    """Chaîne M05 inchangée ; prévision centrale = prévision émise par la procédure glissante rattachée au run actif,
    étalonnage = prévisions reconstituées (`historique_simule`), contrat M04 → M05 appliqué par série."""

    forecast_version = "m04-l08a-bis"

    def __init__(self, *a, m4: Dict[str, Any], **kw):
        super().__init__(*a, **kw)
        self.m4, self.cache, self.panel0 = m4, None, None
        self.bundles: Dict[str, Any] = {}
        self.contract: Dict[str, Dict[str, Any]] = {}
        self.trace: Dict[str, Any] = {"cache": [], "emissions": 0, "contrat": {}, "plafonnes": 0}
        self.proc = BC.Procedure(horizon=H)

    def _panel(self, view: S.InfoView) -> pd.DataFrame:
        """Version M03 (jour 0) + observations des jours simulés connues au début de t (réserve publiée)."""
        from src.data.load import load_sales
        cfg = self.m4["cfg"]
        if self.panel0 is None:
            self.panel0 = load_sales(cfg).df
        rows = []
        for key in view.keys:
            store, prod, _ = view.series_ids[key]
            dates, y, st = view.history(key)
            m = (dates >= view.start) & np.isin(st, D.OBSERVED)
            if m.any():
                rows.append(pd.DataFrame({cfg.data.date_col: dates[m], "store_id": store, "product_id": prod,
                                          cfg.data.target: y[m].astype(float)}))
        p = pd.concat([self.panel0, *rows], ignore_index=True) if rows else self.panel0
        return p.sort_values([cfg.data.date_col, "store_id", "product_id"]).reset_index(drop=True)

    def _refresh(self, view: S.InfoView) -> None:
        if self.bundles.get("t") == view.t:
            return
        cfg = self.m4["cfg"]
        panel = self._panel(view)
        origin = view.date - pd.Timedelta(days=1)
        rows, self.cache, info = BC.build(cfg, panel, through=origin, proc=self.proc, cache=self.cache,
                                          known_through=origin)
        self.trace["cache"].append({"t": view.t, "cache": info["cache"], "invalidation": info["invalidation"],
                                    "origines_calculees": info["origines_calculees"]})
        em, sel = BC.emit(cfg, panel, origin, proc=self.proc, cache=self.cache, known_through=origin)
        self.trace["emissions"] += 1
        self.trace["derniere_selection"] = {k: v for k, v in sel.items() if k in ("model", "selection", "origin")}
        inv = {view.series_ids[k][:2]: k for k in view.keys}

        def sim_key(sk):
            s, p = str(sk).split(" / ", 1)
            return inv.get((s, p))
        em = em.assign(series_key=em["series_key"].map(sim_key)).dropna(subset=["series_key"])
        methods = {}
        for k, g in em.groupby("series_key"):
            fb = g["fallback_method"].dropna()
            fb = fb[fb.astype(str) != ""]
            methods[k] = FC.MODEL_METHOD if fb.empty else str(fb.iloc[0])
        b = FC.ForecastBundle(
            organization_id=view.organization_id, workspace=self.m4["slug"], run_id=self.m4["run_id"],
            dataset_version_id=self.m4["run_version"], issued_at=origin + pd.Timedelta(hours=23, minutes=59),
            origin=origin, evaluated_horizon=max([h for h, s in self.m4["horizons"].items() if s == FC.EVALUATED],
                                                 default=0),
            horizon_status=self.m4["horizons"],
            units={k: self.m4["units"].get(f"{view.series_ids[k][0]} / {view.series_ids[k][1]}") for k in view.keys},
            currency=None, calendar_digest=None, target="ventes_observees", provenance=FC.EMITTED,
            methods=methods, intervals="uncertainty" in self.m4["run"],
            forecasts=em.assign(date=pd.to_datetime(em["date"]))[["series_key", "date", "h", "y_pred"]])
        # étalonnage : prévisions reconstituées + vérité et statut connus à t (jamais la vérité future)
        truth = {}
        for key in view.keys:
            dates, y, st = view.history(key)
            truth[key] = pd.DataFrame({"date": dates, "y_true": y, "status": st})
        rr = rows.assign(series_key=rows["series_key"].map(sim_key)).dropna(subset=["series_key"])
        parts = []
        for k, g in rr.groupby("series_key"):
            g = g.merge(truth[k], on="date", how="inner")
            g = g[g["status"] != "absent"]
            closed = (g["status"] == "closed").to_numpy()
            # même règle que la prévision centrale : un jour fermé connu vaut 0 prévu (prévision de dév. identique)
            parts.append(pd.DataFrame({"series_key": k, "origin": g["origin"].to_numpy(), "h": g["h"].to_numpy(),
                                       "y_true": g["y_true"].to_numpy(float),
                                       "y_pred": np.where(closed, 0.0, g["y_pred"].to_numpy(float)),
                                       "censored": (g["status"] == "stockout").to_numpy(),
                                       "closed": (g["status"] == "closed").to_numpy()}))
        preds = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
            columns=["series_key", "origin", "h", "y_true", "y_pred", "censored", "closed"])
        self.bundles = {"t": view.t, "bundle": b, "preds": preds[preds["h"] <= D.H_CAL].reset_index(drop=True)}

    def _calibration_preds(self, hist):
        return self.bundles["preds"]

    def _calibrate(self, t, view, durations):
        self._refresh(view)
        super()._calibrate(t, view, durations)

    def _dctx(self, view, key, protection_days):
        store, prod, _ = view.series_ids[key]
        return FC.DecisionContext(organization_id=view.organization_id, workspace=self.m4["slug"], series_key=key,
                                  t=view.date, protection_days=protection_days,
                                  series_unit=view.unit, dataset_version_id=self.m4["dataset_version_id"],
                                  calendar_digest=None, active_run_id=self.m4["run_id"])

    def _central(self, view, key, y, st, dow, closed):
        self._refresh(view)
        f = FC.frame_for(self.bundles["bundle"], self._dctx(view, key, 0), H)
        if f is None:
            return None
        return np.where(closed[:H], 0.0, f.to_numpy(float))

    def _series(self, t, view, key, pr, row, f):
        out = super()._series(t, view, key, pr, row, f)
        d = out["detail"]
        need = max(d.get("duration_days") or [0])
        chk = FC.check(self.bundles["bundle"], self._dctx(view, key, need))
        self.contract[key] = chk
        rank = {E.A: 0, E.B: 1, E.C: 2}
        lvl = out["level"]
        if rank[chk["level"]] > rank.get(lvl, 2):           # plafonnement : B/C du contrat jamais transformé en A
            self.trace["plafonnes"] += int(lvl == E.A)
            out = dict(out, level=chk["level"], executable=False, quantity=0)
        out["detail"] = dict(d, contrat_niveau=chk["level"], contrat_motifs=chk["reasons"],
                             contrat_horizon=chk["horizon"], chain_level=out["level"],
                             executable=out["executable"])
        return out


# ------------------------------------------------------------------------------------------------ recette
def recipe(company: str, seed: int, days: int, censure: str = "reference") -> Dict[str, Any]:
    env = X7.env_for(company, seed, days)
    t0 = time.time()
    m4 = m03_m04(env, company)
    res_m = {k: v for k, v in m4.items() if k in ("slug", "refus_m03", "dataset_version_id", "refus_sans_autorisation",
                                                  "autorisation", "job", "job_error", "run_id", "import",
                                                  "selected", "run_version", "duree_s")}
    res_m["horizons_mesures"] = {str(k): v for k, v in sorted((m4.get("horizons") or {}).items())}
    res_m["unites_par_serie"] = sorted(set((m4.get("units") or {}).values())) if m4.get("units") else None
    out = {"entreprise": company, "revision": env.labels["revision"], "mode": env.mode, "m03_m04": res_m}
    if m4.get("job") != "done":
        out["chaine"] = ("non exécutée : import refusé par M03" if m4.get("refus_m03") else
                         "non exécutée : tâche M04 non terminée")
        return out, m4
    review = env.labels["revision"]
    kw = dict(review=PR.PERIODIC if review == "periodique" else PR.CONTINUOUS, m4=m4, fallback=D.Fallback())
    if censure == "R15":                    # L08-B §11 : vérification de transfert de la configuration R15
        kw["thresholds"] = PR.Thresholds(censure_rule="qualite_fenetres")
    out["configuration"] = {"secours": "F0", "censure": censure}
    if review == "periodique":
        dec = BisDecider(RU.PERIODIC, {"service_level": LEVEL, "review_days": 7,
                                       "review_anchor": str(env.start.date())}, **kw)
    else:
        dec = BisDecider(RU.MIN_MAX, {"service_level": LEVEL, "unit": env.unit}, **kw)
    res = S.run(env, dec, eval_start=0)
    chain = X7.chain_log(dec)
    acts = res.decisions
    pos = acts[(acts["quantity"] > 0)] if len(acts) else acts
    a_pos = pos[pos["source"] == S.HORIZON_A] if len(pos) else pos
    specs = {s.key: s for s in env.series}
    series = {}
    for k in env.series:
        g = chain[chain["key"] == k.key] if len(chain) else chain
        series[k.key] = {"profil": specs[k.key].labels.get("profil"),
                         "niveaux": g["d_chain_level"].value_counts().to_dict() if len(g) else {},
                         "motifs": g["d_primary"].value_counts().head(3).to_dict() if len(g) else {},
                         "contrat": dec.contract.get(k.key, {}).get("reasons"),
                         "A_executees_positives": int(len(a_pos[a_pos["key"] == k.key])) if len(a_pos) else 0}
    cons = res.conservation
    out.update(
        chaine={"jours": days, "decisions_chaine": int(len(chain)),
                "niveaux": chain["d_chain_level"].value_counts().to_dict() if len(chain) else {},
                "A": int((chain["d_chain_level"] == E.A).sum()) if len(chain) else 0,
                "A_executables": int(chain["executable"].astype(bool).sum()) if len(chain) else 0,
                "A_positives_executees": int(len(a_pos)),
                "actions": acts["source"].value_counts().to_dict() if len(acts) else {},
                "plafonnes_par_contrat": dec.trace["plafonnes"],
                "motifs_contrat": pd.Series([m for v in dec.contract.values() for m in v["reasons"]]
                                            ).value_counts().to_dict() if dec.contract else {},
                "conservation_erreurs": len(cons),
                "double_commande": _double_orders(res),
                "reconstitution": {"cache": pd.Series([c["cache"] for c in dec.trace["cache"]]).value_counts()
                                   .to_dict(), "emissions": dec.trace["emissions"],
                                   "derniere_selection": dec.trace.get("derniere_selection")}},
        series=series)
    out["duree_s"] = round(time.time() - t0, 1)
    return out, m4


def _double_orders(res) -> int:
    """Plus d'une commande passée le même jour pour la même série (le simulateur n'en accepte qu'une)."""
    d = res.decisions
    if not len(d):
        return 0
    p = d[d["quantity"] > 0]
    return int(p.duplicated(["day", "key"]).sum()) if {"day", "key"} <= set(p.columns) else 0


def isolation(m_a: Dict[str, Any], m_b: Dict[str, Any], env_a, env_b) -> Dict[str, Any]:
    """Cas H : deux organisations. Prévision d'un espace refusée dans l'autre ; autorisation non transférable."""
    from src.workspace import training_consent as TC
    out = {"organisations": [env_a.organization_id, env_b.organization_id]}
    try:
        TC.check(m_a["workspace"].path, dataset_version_id=m_b["dataset_version_id"],
                 organization_id=env_b.organization_id, workspace=m_b["slug"])
        out["autorisation_transferable"] = True
    except TC.ConsentError:
        out["autorisation_transferable"] = False
    b = FC.ForecastBundle(organization_id=env_b.organization_id, workspace=m_b["slug"], run_id=m_b["run_id"],
                          dataset_version_id=m_b["dataset_version_id"], issued_at=env_a.start - pd.Timedelta(days=2),
                          origin=env_a.start - pd.Timedelta(days=1), evaluated_horizon=42,
                          horizon_status={42: FC.EVALUATED}, units={"k": env_a.unit}, currency=None,
                          calendar_digest=None, target="ventes_observees", provenance=FC.EMITTED,
                          methods={"k": FC.MODEL_METHOD}, intervals=False)
    c = FC.DecisionContext(organization_id=env_a.organization_id, workspace=m_a["slug"], series_key="k",
                           t=env_a.start, protection_days=7, series_unit=env_a.unit,
                           dataset_version_id=m_a["dataset_version_id"], calendar_digest=None,
                           active_run_id=m_a["run_id"])
    chk = FC.check(b, c)
    out["prevision_croisee"] = {"niveau": chk["level"], "motifs": chk["reasons"]}
    out["versions_distinctes"] = m_a["dataset_version_id"] != m_b["dataset_version_id"]
    return out


def unit_absent(env, m_ref: Dict[str, Any]) -> Dict[str, Any]:
    """Même historique sans colonne d'unité : la version, puis le run, ne portent aucune unité ; le contrat refuse
    (C `unite_prevision_inconnue`), jamais d'unité supposée."""
    m = m03_m04(env, "supermarche", with_unit=False, label=" sans unite")
    if m.get("job") != "done":
        return {"job": m.get("job"), "refus_m03": m.get("refus_m03")}
    key = f"{env.series[0].store_id} / {env.series[0].product_id}"
    b = FC.ForecastBundle(organization_id=env.organization_id, workspace=m["slug"], run_id=m["run_id"],
                          dataset_version_id=m["run_version"], issued_at=env.start - pd.Timedelta(days=2),
                          origin=env.start - pd.Timedelta(days=1), evaluated_horizon=28,
                          horizon_status=m["horizons"], units={"k": (m["units"] or {}).get(key)}, currency=None,
                          calendar_digest=None, target="ventes_observees", provenance=FC.EMITTED,
                          methods={"k": FC.MODEL_METHOD}, intervals=False)
    c = FC.DecisionContext(organization_id=env.organization_id, workspace=m["slug"], series_key="k", t=env.start,
                           protection_days=7, series_unit=env.unit, dataset_version_id=m["dataset_version_id"],
                           calendar_digest=None, active_run_id=m["run_id"])
    chk = FC.check(b, c)
    return {"unites_du_run": m["units"] or None, "unite_reference_avec_colonne": sorted(set(m_ref["units"].values()))
            if m_ref.get("units") else None, "contrat": {"niveau": chk["level"], "motifs": chk["reasons"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--companies", default=",".join(COMPANIES))
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--mise-au-point", action="store_true", help="graine 50588, sortie hors dépôt obligatoire")
    ap.add_argument("--censure", choices=("reference", "R15"), default="reference",
                    help="L08-B §11 : règle de censure de la configuration à vérifier avec le M04 réel")
    ap.add_argument("--graine", type=int, help="L08-B : graine de développement 50501-50599, --out obligatoire")
    a = ap.parse_args(argv)
    seed = 50588 if a.mise_au_point else SEED
    if a.graine is not None:
        if not 50501 <= a.graine <= 50599 or not a.out:
            raise SystemExit("--graine : plage de développement 50501-50599 seulement, avec --out.")
        seed = a.graine
    if a.mise_au_point and not a.out:
        raise SystemExit("Mise au point : --out hors dépôt obligatoire.")
    X7.ram_guard()
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Horizon-QA"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="horizon-qa-m05-l08a-bis-", dir=base))
    (work / ".horizon-owner.json").write_text(json.dumps(OWNER), encoding="utf-8")
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "workspaces" / ".horizon-security.sqlite")
    out: Dict[str, Any] = {"protocole": PROTOCOL, "graine": seed, "jours": a.days,
                           "moteur": "M03 (import, version, autorisation) → M04 (run_job, procédure glissante) → M05",
                           "cas": {k: v for k, v in CASES.items()}, "entreprises": {},
                           "avertissement": "preuve d'exécutabilité technique, pas une validation scientifique"}
    keep: Dict[str, Any] = {}
    try:
        for c in a.companies.split(","):
            r, m4 = recipe(c, seed, a.days, a.censure)
            out["entreprises"][c] = r
            keep[c] = (m4, X7.env_for(c, seed, 1))
            ch = r.get("chaine")
            lv = ch if isinstance(ch, str) else ch["niveaux"]
            ap_ = None if isinstance(ch, str) else ch["A_positives_executees"]
            print(f"{c}: {lv} A+ exécutées={ap_} ({r.get('duree_s')} s)", flush=True)
        if "supermarche" in keep and "ecommerce" in keep and all(keep[c][0].get("run_id") for c in
                                                                 ("supermarche", "ecommerce")):
            out["cas_H_isolation"] = isolation(keep["supermarche"][0], keep["ecommerce"][0],
                                               keep["supermarche"][1], keep["ecommerce"][1])
        if "supermarche" in keep:
            out["unite_absente"] = unit_absent(keep["supermarche"][1], keep["supermarche"][0])
    finally:
        if not a.keep:
            import qa_owned  # marqueur supprimé en dernier, fichiers en lecture seule compris (L08-B §9)
            qa_owned.remove_owned(work)
    X7.save(Path(a.out) if a.out else OUT, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
