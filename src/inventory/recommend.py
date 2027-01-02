"""Recommandations de réapprovisionnement versionnées (M05-L09-B ; contrat `CONTRAT_RECOMMANDATIONS.md`).

Production de la **même chaîne** que celle vérifiée en simulation et en transfert (L08-B, L09-A) :
`sim_deciders.HorizonDecider._chain/_series` (projection L02, protection L03, qualification A/B/C, politique L04,
contraintes L05, exécutabilité unique) alimentée par les données RÉELLES de l'espace au début du jour de décision t :

- ventes : version active M03 (`load_sales`), statut de chaque jour (`day_status`) ; un jour inconnu reste inconnu ;
- prévision : modèle ACTIF du run M04, reconstitué sans futur par `src.forecasting.backcast` (sans état, ou à état
  sous cadence de réentraînement DÉCLARÉE) ; émission à l'origine t − 1 (`emise`) ; étalonnage sur les prévisions
  reconstituées (`historique_simule`), jamais sur la prévision émise ; contrat M04 → M05 appliqué par série, un motif
  B/C du contrat n'est jamais transformé en A ;
- inventaire : tables `horizon.inventory` connues à t (`store`), déclarations par article (`item_setting`) ;
- réglages : `decision_settings` (aucun réglage supposé).

Aucune règle métier n'est réécrite ici : ce module adapte seulement les sources (points d'extension de
`HorizonDecider`). Chaque jeu de recommandations est **immuable** : identifiant = empreinte de ses entrées ; une
nouvelle version de ventes, de stock, de modèle ou de réglages ne modifie jamais un jeu passé, elle le rend
**périmé** (`staleness`). Aucun bon de commande n'est produit ; aucune commande n'est transmise.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.inventory import contract as C
from src.inventory import decision_settings as DS
from src.inventory import effective_config as EC
from src.inventory import recon_cache as RC
from src.inventory import eligibility as E
from src.inventory import forecast_contract as FC
from src.inventory import protection as PR
from src.inventory import sim_deciders as D
from src.inventory import store as ST
from src.inventory import temporal as T
from src.inventory.policies import base as BS
from src.inventory.policies import rules as RU
from src.workspace.publish import _retry, publication_lock, recover

SCHEMA = "horizon.inventory.recommendations/2"   # /2 (L10) : quantités et délai publiés à plat, jamais un objet
ENGINE_VERSION = 2
DIR = "inventory/recommendations"
CURRENT = f"{DIR}/current.json"
H = D.H_PROJ
MAX_SERIES = 20000                      # budget : au-delà, calcul refusé (413) plutôt que dégradé
STATUS_MAP = {"observed": "observed", "explicit_zero": "explicit_zero", "stockout": "stockout",
              "closed": "closed"}       # inconnu, imputé, invalide : absent (jamais une vente inventée)
SITUATIONS = {
    "proposition_calculee": "Proposition calculée (niveau A)",
    "aucune_commande": "Aucune commande nécessaire",
    "hors_revision": "Hors jour de commande",
    "quantite_conditionnelle": "Quantité conditionnelle (simulation sous hypothèses)",
    "action_a_examiner": "Action à examiner",
    "contrainte_incompatible": "Contraintes incompatibles",
    "calcul_impossible": "Calcul impossible",
}
LEVEL_TEXT = {E.A: "Proposition calculée, sous réserve de la qualification applicable",
              E.B: "Simulation sous hypothèses", E.C: "Décision humaine nécessaire"}
QUALIFICATION = {
    "supermarche_experimental": "H_F0 conservée au niveau expérimental pour un profil de type supermarché (L08-B, "
                                "confirmée en population simplifiée L11-BIS) ; transfert M04 observé sur graines de "
                                "développement (L09-A), non démontré sur graines finales (L11-TRANSFERT)",
    "aucune": "Aucune politique qualifiée pour ce profil : simulation et décision humaine",
}


QUALIFICATION_SIMPLE = ("Aide à la décision : Horizon ne passe aucune commande. Les propositions sont expérimentales : "
                        "elles n'ont été vérifiées que sur des données d'essai de type supermarché, et la validation "
                        "indépendante n'a pas démontré qu'elles font toujours au moins aussi bien que la méthode de "
                        "référence. Pour un autre type de commerce, aucune méthode n'est validée : Horizon propose "
                        "au mieux une simulation, et la décision vous revient.")


class RecommendationError(ValueError):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code, self.status = code, status


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        _retry(os.replace, tmp, path)          # Windows : refusé tant qu'une page lit `current.json`
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _clean(v: Any) -> Any:
    """JSON strict : jamais NaN ni infini ; dates en ISO ; fractions en décimaux."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(v, (pd.Timestamp, dt.date, dt.datetime)):
        return None if pd.isna(v) else str(pd.Timestamp(v).date()) if pd.Timestamp(v) == pd.Timestamp(v).normalize() \
            else pd.Timestamp(v).isoformat()
    if v is pd.NaT:
        return None
    if hasattr(v, "numerator") and hasattr(v, "denominator") and not isinstance(v, (int, bool)):
        return float(v)
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    if hasattr(v, "__dict__") and hasattr(v, "level"):          # Decision (qualification)
        return _clean({k: getattr(v, k) for k in ("series_key", "level", "reasons", "primary", "digest")
                       if hasattr(v, k)})
    return str(v)


# ------------------------------------------------------------------------------------------------ entrées
def inventory_digest(workspace: Path, table: Optional[str] = None, exclude: Optional[str] = None) -> str:
    """Version de l'inventaire : empreinte de la liste des lots publiés (ordre compris) ; `table` : une seule table ;
    `exclude` : toutes sauf une."""
    m = ST.manifest(workspace)
    return _digest([(b.get("id"), b.get("table")) for b in m.get("batches", [])
                    if (table is None or b.get("table") == table) and (exclude is None or b.get("table") != exclude)
                    ])[:16]


def _active_run(ws) -> Tuple[str, Path, Dict[str, Any]]:
    """Modèle en service : même règle que les prévisions affichées (C00, TRV-02)."""
    from src.models.published import PublishedRunUnreadable, missing_text, published_run
    runs = Path(ws.path) / "runs"
    try:
        found = published_run(runs)
    except PublishedRunUnreadable as exc:
        raise RecommendationError("modele_illisible", str(exc)) from exc
    if not found:
        raise RecommendationError("aucun_modele", missing_text(runs) + " Sans prévision, aucune recommandation.")
    return found[0].name, found[0], found[1]


# ---- état des entrées (C00, TRV-01) : lu avant le calcul, contrôlé avant publication, comparé à l'affichage
CHANGE_TEXT = {"dataset_version_id": "nouvelle version des ventes", "run_id": "nouveau modèle de prévision",
               "promotion_version": "plan promotionnel modifié",
               "inventory_version_excluding_promotions": "nouvelles données de stock",
               "settings_revision": "réglages de stock modifiés"}


def _input_state(ws) -> Dict[str, Any]:
    """Versions courantes de toutes les entrées du calcul. Une entrée illisible vaut None (jamais « inchangée »)."""
    from src.workspace import versions as V
    try:
        rid = _active_run(ws)[0]
    except RecommendationError:
        rid = None
    try:
        revision = (DS.read(ws.path) or {}).get("revision")
    except DS.SettingsError:
        revision = None
    try:
        conf, unapplied = EC.current(ws.path)
    except EC.ConfigurationUnreadable:
        conf, unapplied = None, False
    return {"dataset_version_id": (V.read_current(ws.path) or {}).get("dataset_version_id"), "run_id": rid,
            "promotion_version": inventory_digest(ws.path, "promotion"),
            "inventory_version_excluding_promotions": inventory_digest(ws.path, exclude="promotion"),
            "settings_revision": revision, "configuration": conf, "unapplied": unapplied}


def _input_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> List[str]:
    """Ce qui a changé entre l'état d'un jeu (ou du début du calcul) et l'état courant, en clair."""
    out = [text for k, text in CHANGE_TEXT.items() if old.get(k) != new[k]]
    was, now = old.get("configuration"), new["configuration"]
    if now is None:
        out.append("réglages de prévision illisibles")
    elif not was or was.get("version") != now["version"]:
        out.append("réglages de prévision non enregistrés avec ce jeu (cohérence non vérifiable)")
    elif was.get("digest") != now["digest"]:
        out += [f"{label} : réglage modifié" for label in EC.differences(was, now)]
    if new["unapplied"]:
        out.append("réglages enregistrés mais pas encore appliqués aux prévisions")
    return out


def _require_unchanged(ws, state: Mapping[str, Any]) -> None:
    changes = _input_changes(state, _input_state(ws))
    if changes:
        raise RecommendationError("entrees_modifiees", "Des informations ont changé pendant le calcul ("
                                  + ", ".join(changes) + ") : aucun jeu n'a été publié, le jeu précédent reste "
                                  "consultable. Relancez le calcul.", 409)


def _apply_saved_settings(ws) -> None:
    """Un arrêt entre `settings.yaml` et `pipeline.yaml` laisserait le calcul lire d'anciens réglages."""
    from src.workspace import settings as US
    from src.workspace.jobs import WorkspaceOperationBusy, workspace_operation_lock
    try:
        if US.pending(ws) is not None:
            with workspace_operation_lock(ws.config_path, blocking=False):
                US.reconcile(ws)
    except WorkspaceOperationBusy as exc:
        raise RecommendationError("reglages_en_cours", "Des réglages sont en cours d'application dans cet espace : "
                                                       "réessayez dans un instant.") from exc
    except US.SettingsUnreadable as exc:
        raise RecommendationError("configuration_illisible", str(exc)) from exc


Hist = Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]


def _history(panel: pd.DataFrame, cfg, key_cols) -> Dict[Tuple[str, str], Hist]:
    date_col, y_col = cfg.data.date_col, cfg.data.target
    status = panel["day_status"].map(STATUS_MAP).fillna("absent") if "day_status" in panel else \
        np.where(panel[y_col].isna(), "absent", np.where(panel[y_col] == 0, "explicit_zero", "observed"))
    p = panel.assign(_st=status)
    out = {}
    for (s, pr), g in p.groupby(key_cols, sort=True):
        g = g.sort_values(date_col)
        full = pd.date_range(g[date_col].min(), g[date_col].max(), freq="D")
        g = g.set_index(date_col).reindex(full)
        st_ = g["_st"].fillna("absent").to_numpy(dtype=object)
        y = g[y_col].to_numpy(float)
        y = np.where(np.isin(st_, ("observed", "explicit_zero")), y, np.nan)
        out[(str(s), str(pr))] = (full, y, st_)
    return out


def _cut(h, t: pd.Timestamp):
    dates, y, st = h
    m = dates < t
    return dates[m], y[m], st[m]


class _View:
    """Interface de `simulate.InfoView` lue dans les données réelles (connues au début du jour t)."""

    def __init__(self, *, organization_id: str, date: pd.Timestamp, keys: List[str],
                 series_ids: Dict[str, Tuple[str, str, Optional[str]]], unit: Optional[str], mode: str,
                 review_days: int, review_weekday: Optional[int], history: Dict[str, Any],
                 calendar_rows: List[Tuple]):
        self.organization_id, self.date, self.start, self.t = organization_id, date, date, 0
        self.keys, self.series_ids, self.unit, self.mode = keys, series_ids, unit, mode
        self.review_days, self.review_weekday = review_days, review_weekday
        self.planned_lead, self.stock_known, self.constraints = None, True, {}
        self.capacity_declared, self.shelf_life_declared, self.lots_known = None, None, False
        self.declared: Dict[str, Dict[str, Any]] = {}
        self._hist, self._cal = history, calendar_rows

    def history(self, key: str):
        return self._hist[key]

    def calendar_rows(self):
        return self._cal

    def lines(self, key: str):
        return []


class ProductionDecider(D.HorizonDecider):
    """Chaîne `HorizonDecider` inchangée ; sources = données réelles de l'espace (points d'extension)."""

    forecast_version = "m04-production"

    def __init__(self, policy: str, params: Mapping[str, Any], *, review: str, src: Dict[str, Any]):
        super().__init__(policy, params, review=review, level=DS.QUALIFIED_LEVEL, fallback=D.Fallback())
        self.src = src
        self.records: Dict[str, Dict[str, Any]] = {}
        self.contract: Dict[str, Dict[str, Any]] = {}

    # ---- cadres contractuels lus dans l'inventaire de l'espace
    def _static_frames(self, view) -> None:
        if self._org == view.organization_id:
            return
        self._org = view.organization_id
        self._frames["calendars"] = self.src["frames"].get("calendar")
        self._frames["constraints"] = self.src["frames"].get("order_constraint")
        self._frames["none_declared"] = frozenset()

    def _dynamic_frames(self, t, view):
        f = self.src["frames"]
        return {"snapshots": f.get("stock_snapshot"), "order_lines": f.get("purchase_order_line"),
                "receipts": f.get("receipt")}

    # ---- prévision M04 et étalonnage
    def _central(self, view, key, y, st, dow, closed):
        fc = FC.frame_for(self.src["bundle"], self._ctx_for(view, key, 0), H)
        return None if fc is None else np.where(closed[:H], 0.0, fc.to_numpy(float))

    def _calibration_preds(self, hist):
        return self.src["calibration"]

    def _ctx_for(self, view, key, protection_days):
        return FC.DecisionContext(organization_id=view.organization_id, workspace=self.src["slug"], series_key=key,
                                  t=view.date, protection_days=protection_days, series_unit=self._unit(view, key),
                                  dataset_version_id=self.src["dataset_version_id"], calendar_digest=None,
                                  active_run_id=self.src["run_id"])

    def _series(self, t, view, key, pr, row, f):
        out = super()._series(t, view, key, pr, row, f)
        d = out["detail"]
        need = max(d.get("duration_days") or [0])
        chk = FC.check(self.src["bundle"], self._ctx_for(view, key, need))
        self.contract[key] = chk
        rank = {E.A: 0, E.B: 1, E.C: 2}
        if rank[chk["level"]] > rank.get(out["level"], 2):     # B/C du contrat jamais transformé en A
            out = dict(out, level=chk["level"], executable=False, quantity=0)
        out["detail"] = dict(d, contrat_niveau=chk["level"], contrat_motifs=chk["reasons"])
        return out

    # ---- points d'extension (données réelles)
    def _unit(self, view, key):
        return self.src["units"].get(key)

    def _lead_rows(self, view, key):
        return self.src["lead_rows"].get(key, [])

    def _history_leads(self, view, key):
        return []

    def _lead_unit(self, view, key):
        return self.src["lead_unit"].get(key)

    def _planned_lead(self, view, key):
        return self.src["planned_lead"].get(key)

    def _open_orders_known(self, view, key):
        return bool(self.src["open_orders_known"].get(key))

    def _horizon_evaluated(self, view, key):
        return self.src["bundle"].evaluated_horizon

    def _declared(self, view, key):
        return dict(self.src["declared"].get(key) or {})

    def _none_declared(self, view, key):
        return self.src["none_declared"].get(key, frozenset())

    def _unit_kind(self, view, key):
        return self.src["unit_kind"].get(key)

    def _record(self, key, payload):
        self.records[key] = payload


# ------------------------------------------------------------------------------------------------ déclarations
def _known(frame: Optional[pd.DataFrame], kind: str, t: pd.Timestamp) -> Optional[pd.DataFrame]:
    if frame is None or frame.empty:
        return None
    k = T.as_known_at(frame, t, C.TABLES[kind]["key"])
    return k if not k.empty else None


def _settings_by_item(frame: Optional[pd.DataFrame]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Déclarations par article (dernière valeur connue par réglage) ; magasin vide = tous les magasins."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if frame is None:
        return out
    for r in frame.sort_values("known_at").to_dict("records"):
        if r.get("validation_status") == C.REJECTED:
            continue
        store = None if C.is_missing(r.get("store_id")) else str(r["store_id"])
        out.setdefault((store, str(r["product_id"])), {})[str(r["setting"])] = {
            "value": None if C.is_missing(r.get("value")) else str(r["value"]),
            "unit": None if C.is_missing(r.get("unit")) else str(r["unit"]),
            "status": r.get("value_status"), "supplier_id": None if C.is_missing(r.get("supplier_id"))
            else str(r["supplier_id"]), "known_at": str(r.get("known_at")), "source": r.get("source")}
    return out


def _item(settings, store: str, product: str) -> Dict[str, Any]:
    return {**settings.get((None, product), {}), **settings.get((store, product), {})}


def _supplier(product: str, store: str, item: Dict[str, Any], frames) -> Tuple[Optional[str], List[str]]:
    """Fournisseur de la série : déclaré, sinon unique connu ; plusieurs sans déclaration : non déterminé."""
    if "fournisseur" in item and item["fournisseur"]["value"]:
        return item["fournisseur"]["value"], []
    cands = set()
    for kind in ("order_constraint", "lead_time", "purchase_order_line"):
        f = frames.get(kind)
        if f is None:
            continue
        g = f[f["product_id"].astype(str) == product] if kind != "lead_time" else \
            f[(f["product_id"].isna()) | (f["product_id"].astype(str) == product)]
        if kind == "purchase_order_line":
            g = g[g["store_id"].astype(str) == store]
        cands |= {str(v) for v in g["supplier_id"].dropna()}
    cands = sorted(cands)
    return (cands[0] if len(cands) == 1 else None), cands


def _lead(sup: Optional[str], product: str, frames) -> Optional[float]:
    f = frames.get("lead_time")
    if f is None or sup is None:
        return None
    g = f[f["supplier_id"].astype(str) == sup]
    exact = g[g["product_id"].astype(str) == product]
    g = exact if not exact.empty else g[g["product_id"].isna()]
    if g.empty:
        return None
    v = C.quantity_or_none(g.sort_values("known_at").iloc[-1]["nominal_days"])
    return v


def _lead_rows(store: str, product: str, sup: Optional[str], frames, t) -> List[Dict[str, Any]]:
    lines, recs = frames.get("purchase_order_line"), frames.get("receipt")
    if lines is None:
        return []
    g = lines[(lines["store_id"].astype(str) == store) & (lines["product_id"].astype(str) == product)]
    out = []
    for r in g.to_dict("records"):
        got = None
        if recs is not None:
            rr = recs[(recs["order_id"].astype(str) == str(r["order_id"])) &
                      (recs["effective_date"] < t)]
            got = rr["effective_date"].max() if not rr.empty else None
        done = r["status"] == "recue" and (C.quantity_or_none(r.get("cancelled_quantity")) or 0) == 0
        out.append({"placed": pd.Timestamp(r["order_date"]), "receipt": got,
                    "status": "recue" if done and got is not None else "non_recue",
                    "supplier_id": str(r["supplier_id"])})
    return out


# ------------------------------------------------------------------------------------------------ calcul
# Étapes du calcul et part mesurée de chacune (banc L10-D, 1 000 références) : la progression publiée ne compte que
# les étapes TERMINÉES (jamais une estimation du temps restant).
STEPS = (("lecture_ventes", "Lecture des ventes", 1), ("historiques", "Historiques par produit", 1),
         ("lecture_inventaire", "Lecture de l'inventaire", 1), ("reconstitution_m04", "Prévisions passées", 40),
         ("emission_m04", "Prévision du jour", 1), ("donnees_etalonnage", "Données d'étalonnage", 5),
         ("declarations", "Déclarations", 4), ("etalonnage", "Étalonnage", 3),
         ("chaine_decision", "Chaîne de décision", 38), ("publication_entrees", "Mise en forme", 4),
         ("entete", "Publication", 2))
CANCELLED = "calcul_annule"


CALIB_COLUMNS = ["series_key", "origin", "h", "y_true", "y_pred", "censored", "closed"]


def _calibration_rows(rows: pd.DataFrame, hist_all) -> pd.DataFrame:
    """Prévisions reconstituées (h ≤ H_CAL) jointes à la vérité connue à t, série par série (jour absent écarté,
    jour fermé prévu 0). M05-L10-BIS (STK-23) : une seule jointure au lieu d'une par série ; mêmes lignes, même
    ordre (séries triées, ordre d'origine des lignes dans chaque série), mêmes valeurs que la version L10."""
    if not len(rows):
        return pd.DataFrame(columns=CALIB_COLUMNS)
    rows = rows.loc[(rows["h"] <= D.H_CAL).to_numpy(), ["series_key", "origin", "h", "date", "y_pred"]]
    # filtre ligne à ligne (identique s'il est fait à la fin) ; tri stable par série AVANT la jointure, qui garde
    # l'ordre de la gauche : même ordre que l'ancien regroupement par série, sans recopier le résultat
    rows = rows.iloc[np.argsort(rows["series_key"].to_numpy(str), kind="stable")]
    truths = []
    for k in pd.unique(rows["series_key"]):
        s, p = str(k).split(" / ", 1)
        if (s, p) not in hist_all:
            continue
        dates, y, st = hist_all[(s, p)]
        truths.append(pd.DataFrame({"series_key": k, "date": dates, "y_true": y, "status": st}))
    if not truths:
        return pd.DataFrame(columns=CALIB_COLUMNS)
    g = rows.merge(pd.concat(truths, ignore_index=True), on=["series_key", "date"], how="inner")
    del rows
    g = g[(g["status"] != "absent").to_numpy()]
    closed = (g["status"] == "closed").to_numpy()
    return pd.DataFrame({"series_key": g["series_key"].to_numpy(object), "origin": g["origin"].to_numpy(),
                         "h": g["h"].to_numpy(), "y_true": g["y_true"].to_numpy(float),
                         "y_pred": np.where(closed, 0.0, g["y_pred"].to_numpy(float)),
                         "censored": (g["status"] == "stockout").to_numpy(), "closed": closed})


def compute(ws, *, organization_id: str, actor: str, decision_date: Optional[str] = None,
            limit_series: Optional[int] = None, progress=None, cancel=None) -> Dict[str, Any]:
    """Calcule un jeu de recommandations immuable pour l'espace, le publie et renvoie son résumé.

    Lourd (reconstitution M04) : jamais appelé à l'affichage d'une page ; route POST dédiée, verrou par espace.
    `progress(étape, part terminée)` est appelé à la fin de chaque étape ; `cancel()` est consulté entre deux étapes :
    une annulation lève `calcul_annule` AVANT toute écriture (aucune publication partielle, le jeu courant reste)."""
    from src.data.load import load_sales
    from src.forecasting import backcast as BC
    from src.forecasting import units as U
    from src.workspace import versions as V
    t0 = time.time()
    steps: Dict[str, float] = {}
    mark = [time.perf_counter()]

    def lap(name: str) -> None:
        """Coût mesuré de chaque étape (L10-D), publié dans le jeu (`etapes_s`)."""
        now = time.perf_counter()
        steps[name] = round(steps.get(name, 0.0) + now - mark[0], 3)
        mark[0] = now
        if progress is not None:
            total = sum(w for _, _, w in STEPS)
            progress(name, round(sum(w for k, _, w in STEPS if k in steps) / total, 3))
        if cancel is not None and cancel():
            raise RecommendationError(CANCELLED, "Calcul annulé : aucun jeu n'a été publié ; le jeu précédent reste "
                                                 "consultable.", 409)
    settings = DS.read(ws.path)
    if not settings:
        raise RecommendationError("reglages_absents", "Déclarez d'abord comment vous passez vos commandes "
                                                      "(réglages de stock) : aucun réglage n'est supposé.")
    _apply_saved_settings(ws)
    raw_files = (Path(ws.config_path), Path(ws.path) / "settings.yaml")
    raw_digests = [RC._file_digest(p) for p in raw_files]
    try:
        cfg = ws.config()
        # empreinte de la configuration CHARGÉE, jamais d'une relecture du fichier
        conf = EC.fingerprint(cfg)
    except (FileNotFoundError, OSError) as exc:          # espace sans ventes publiées : aucune configuration
        raise RecommendationError("aucune_vente", "Aucune vente publiée dans cet espace : importez d'abord vos "
                                                  "ventes, puis entraînez un modèle.") from exc
    except (ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
        raise RecommendationError("configuration_illisible", "La configuration de l'espace est illisible : aucun "
                                                             "calcul, le jeu précédent reste consultable.") from exc
    if list(cfg.data.series_cols) != ["store_id", "product_id"]:
        raise RecommendationError("series_non_prises_en_charge", "Les recommandations exigent des séries magasin × "
                                                                 "produit.")
    run_id, rd, run = _active_run(ws)
    # aucune publication ne déplace les ventes ou l'inventaire pendant leur lecture : une activation défaite
    # remettrait le même identifiant de version et échapperait au contrôle avant/après
    with publication_lock(ws.path):
        recover(ws.path)
        dsv = (V.read_current(ws.path) or {}).get("dataset_version_id")
        state = {**_input_state(ws), "dataset_version_id": dsv, "run_id": run_id, "configuration": conf,
                 "settings_revision": settings["revision"]}
        inventory_version = inventory_digest(ws.path)
        panel = load_sales(cfg).df
        frames_all = {k: ST.read(ws.path, k) for k in C.TABLES}
    lap("lecture_ventes")
    date_col = cfg.data.date_col
    t = pd.Timestamp(decision_date).normalize() if decision_date else \
        (panel[date_col].max() + pd.Timedelta(days=1)).normalize()
    if t > panel[date_col].max() + pd.Timedelta(days=1):
        raise RecommendationError("date_sans_donnees", "La date de décision dépasse le lendemain des dernières ventes "
                                                       "connues : les jours manquants seraient inventés.", 422)
    hist_all = _history(panel[panel[date_col] < t], cfg, ["store_id", "product_id"])
    lap("historiques")
    series = sorted(hist_all)
    if limit_series:
        series = series[:limit_series]
    if len(series) > MAX_SERIES:
        raise RecommendationError("trop_de_series", f"Plus de {MAX_SERIES} séries : calcul refusé.", 413)
    units = {k: v for k, v in (U.key_map(U.for_run(rd), cfg.data.series_cols) or {}).items()
             if v and v != U.UNKNOWN}                        # unité inconnue : absente, jamais supposée
    frames = {k: _known(v if v is not None and not v.empty else None, k, t) for k, v in frames_all.items()}
    item_settings = _settings_by_item(frames.get("item_setting"))
    late_promos = _announced_after(frames_all.get("promotion"), t)
    after_t = {k: int((v["known_at"] > t).sum()) for k, v in frames_all.items()
               if v is not None and not v.empty and "known_at" in v and bool((v["known_at"] > t).any())}

    # L10-BIS (§6) : quoi, combien, connu quand — pour dire en clair pourquoi une donnée du jour n'est pas utilisée
    def _utc(x) -> str:                          # `known_at` est enregistré en UTC (horodatage du serveur)
        x = pd.Timestamp(x)
        return (x.tz_localize("UTC") if x.tzinfo is None else x.tz_convert("UTC")).isoformat()
    after_detail = [{"table": k, "label": C.TABLES[k]["label"], "rows": n,
                     "latest_known_at": _utc(frames_all[k].loc[frames_all[k]["known_at"] > t, "known_at"].max())}
                    for k, n in sorted(after_t.items())]
    _require_unchanged(ws, state)                # ventes, réglages et inventaire lus dans un même état
    lap("lecture_inventaire")
    keyfmt = lambda s, p: f"{s} / {p}"                                       # noqa: E731
    selected = run.get("selected")
    refit = settings.get("refit_every_days")
    proc = BC.Procedure(candidates=(selected,), horizon=H,
                        refit_every_days=refit if selected in ("lightgbm", "ensemble", "xgboost") else None)
    origin = t - pd.Timedelta(days=1)
    sub = panel[panel[date_col] <= origin]
    sub = sub[pd.MultiIndex.from_frame(sub[["store_id", "product_id"]].astype(str)).isin(series)]
    refusal = None
    # L10-BIS (STK-23) : reconstitution réutilisée à l'identique si rien de ce qu'elle lit n'a changé
    rkey = RC.key(organization_id=organization_id, workspace=ws.slug, dataset_version_id=dsv, run_id=run_id,
                  run=run, config_path=Path(ws.config_path), settings_path=Path(ws.path) / "settings.yaml",
                  procedure=proc.as_dict(), origin=origin, h_cal=D.H_CAL, engine_version=ENGINE_VERSION,
                  backcast_version=BC.VERSION, panel=sub)
    # fichiers réécrits depuis leur lecture : la clé ne décrirait pas la configuration chargée, cache inutilisé
    keyed = raw_digests == [rkey["config_sha256"], rkey["settings_sha256"]]
    hit, why = RC.load(ws.path, rkey) if keyed else (None, "configuration_reecrite")
    disk = {"statut": "reutilise" if hit else "calcule", "motif": None if hit else why,
            "composantes_modifiees": RC.changed_components(ws.path, rkey) if why == "cle_differente" else []}
    if hit:
        rows, em, sel, binfo = hit
        lap("reconstitution_m04")
        lap("emission_m04")
    else:
        try:
            rows, cache, binfo = BC.build(cfg, sub, through=origin, proc=proc, known_through=origin)
            lap("reconstitution_m04")
            em, sel = BC.emit(cfg, sub, origin, proc=proc, cache=cache, known_through=origin)
            del cache                                   # L10-BIS : plus lu après l'émission (mémoire libérée)
            lap("emission_m04")
            rows = rows.loc[(rows["h"] <= D.H_CAL).to_numpy(), ["series_key", "origin", "h", "date", "y_pred"]]
            sel = {k: v for k, v in (sel or {}).items() if k in ("model", "selection", "origin")}
            binfo = {k: v for k, v in (binfo or {}).items()
                     if k in ("cache", "origines_calculees", "reentrainements", "refus_entrainement")}
            _require_unchanged(ws, state)        # jamais une reconstitution sous la clé d'un autre état
            disk["enregistre"] = keyed and RC.save(ws.path, rkey, rows, em, sel, binfo)
        except BC.ModeleAvecEtat as exc:
            refusal = {"code": "etalonnage_historique_indisponible", "detail": str(exc)}
            rows, em, binfo, sel = pd.DataFrame(), pd.DataFrame(), {}, {}
    methods = {}
    if len(em):
        for k, g in em.groupby("series_key"):
            fb = g["fallback_method"].dropna()
            fb = fb[fb.astype(str) != ""]
            methods[k] = FC.MODEL_METHOD if fb.empty else str(fb.iloc[0])
    horizons = {int(k): (v or {}).get("status") for k, v in (run.get("horizons") or {}).items() if str(k).isdigit()}
    bundle = FC.ForecastBundle(
        organization_id=organization_id, workspace=ws.slug, run_id=run_id, dataset_version_id=run.get(
            "dataset_version_id"), issued_at=origin + pd.Timedelta(hours=23, minutes=59), origin=origin,
        evaluated_horizon=max([h for h, s in horizons.items() if s == FC.EVALUATED], default=0),
        horizon_status=horizons, units={keyfmt(*k): units.get(keyfmt(*k)) for k in series}, currency=None,
        calendar_digest=None, target="ventes_observees", provenance=FC.EMITTED, methods=methods,
        intervals="uncertainty" in run,
        forecasts=(em.assign(date=pd.to_datetime(em["date"]))[["series_key", "date", "h", "y_pred"]]
                   if len(em) else pd.DataFrame(columns=["series_key", "date", "h", "y_pred"])))
    # étalonnage : prévisions reconstituées + vérité connue à t (jamais la vérité future)
    calib = _calibration_rows(rows, hist_all)
    del rows
    lap("donnees_etalonnage")
    # déclarations et sources par série
    src = {"slug": ws.slug, "run_id": run_id, "dataset_version_id": dsv, "bundle": bundle, "calibration": calib,
           "frames": frames, "units": {}, "lead_rows": {}, "lead_unit": {}, "planned_lead": {},
           "open_orders_known": {}, "declared": {}, "none_declared": {}, "unit_kind": {}}
    lines_known = frames.get("purchase_order_line") is not None
    ids, suppliers_info = {}, {}
    for s, p in series:
        key = keyfmt(s, p)
        item = _item(item_settings, s, p)
        sup, cands = _supplier(p, s, item, frames)
        ids[key] = (s, p, sup)
        suppliers_info[key] = cands
        src["units"][key] = units.get(key)
        src["lead_rows"][key] = _lead_rows(s, p, sup, frames, t)
        conv = (item.get("convention_delai") or {}).get("value")
        src["lead_unit"][key] = {"jours_calendaires": PR.CALENDAR_DAYS, "jours_de_livraison": PR.DELIVERY_DAYS}.get(
            conv)
        src["planned_lead"][key] = _lead(sup, p, frames)
        src["open_orders_known"][key] = lines_known or (item.get("commandes_ouvertes") or {}).get("value") == "aucune"
        dec = {}
        for name, field_ in (("capacite_stockage", "capacity"), ("stock_minimal", "minimum_stock")):
            v = item.get(name)
            if v and v["value"] is not None:
                dec[field_] = float(v["value"])
                dec[field_ + "_unit"] = v["unit"]
                if name == "stock_minimal":
                    dec["minimum_stock_by"] = v.get("source") or "utilisateur"
                    dec["minimum_stock_at"] = v["known_at"]
        src["declared"][key] = dec
        src["none_declared"][key] = frozenset(
            v2 for k2, v2 in (("aucun_minimum", "min_order_quantity"), ("aucun_multiple", "order_multiple"),
                              ("aucun_conditionnement", "pack_size"), ("aucun_plafond", "max_order_quantity"))
            if (item.get(k2) or {}).get("value") == "oui")
        src["unit_kind"][key] = (item.get("nature_unite") or {}).get("value")
    # calendrier déclaré → lignes du format InfoView (jours relatifs à t)
    cal = frames.get("calendar")
    cal_rows = []
    if cal is not None:
        for r in cal.to_dict("records"):
            cal_rows.append((r["kind"], str(r["store_id"]), None if C.is_missing(r.get("supplier_id")) else
                             str(r["supplier_id"]), int((pd.Timestamp(r["effective_date"]).normalize() - t).days),
                             r["day_status"], int((pd.Timestamp(r["known_at"]).normalize() - t).days)))
    lap("declarations")
    review = PR.PERIODIC if settings["review"] == DS.PERIODIC else PR.CONTINUOUS
    mode = "commandes_en_attente" if settings["stock_mode"] == DS.BACKORDER else "ventes_perdues"
    policy, params = ((RU.PERIODIC, {"service_level": DS.QUALIFIED_LEVEL, "review_days": 7,
                                     "review_anchor": str((t - pd.Timedelta(days=(t.weekday() - settings[
                                         "review_weekday"]) % 7)).date())})
                      if review == PR.PERIODIC else (RU.MIN_MAX, {"service_level": DS.QUALIFIED_LEVEL}))
    results: Dict[str, Dict[str, Any]] = {}
    by_unit: Dict[Optional[str], List[str]] = {}
    for key in ids:
        by_unit.setdefault(src["units"][key], []).append(key)
    for unit, keys in by_unit.items():
        if refusal is not None:
            for key in keys:
                results[key] = _refused(key, ids[key], refusal, unit)
            continue
        if "unit" in params or policy == RU.MIN_MAX:
            params = dict(params, unit=unit)
        view = _View(organization_id=organization_id, date=t, keys=keys, series_ids={k: ids[k] for k in keys},
                     unit=unit, mode=mode, review_days=7 if review == PR.PERIODIC else 0,
                     review_weekday=settings.get("review_weekday"),
                     history={k: _cut(hist_all[ids[k][:2]], t) for k in keys}, calendar_rows=cal_rows)
        dec = ProductionDecider(policy, params, review=review, src=src)
        dec._static_frames(view)
        dec._calibrate(0, view, [])
        lap("etalonnage")
        chain = dec._chain(0, view)
        lap("chaine_decision")
        for key in keys:
            rec = dec.records.get(key) or {}
            results[key] = _with_promotions(_undetermined_supplier(
                _entry(key, ids[key], chain[key], rec, dec.contract.get(key), suppliers_info[key], unit, src, t)),
                frames.get("promotion"), frames.get("calendar"), t, selected, late=late_promos)
        lap("publication_entrees")
    meta = {
        "schema": SCHEMA, "engine_version": ENGINE_VERSION, "organization_id": organization_id, "workspace": ws.slug,
        "decision_date": str(t.date()), "computed_at": _now(), "computed_by": actor,
        "last_sales_date": str(pd.Timestamp(panel.loc[panel[date_col] < t, date_col].max()).date()),
        "latest_stock_date": _latest_stock_date(frames.get("stock_snapshot"), t),
        "dataset_version_id": dsv, "run_id": run_id, "run_dataset_version_id": run.get("dataset_version_id"),
        "active_model": selected, "procedure": proc.as_dict(), "procedure_refusal": refusal,
        "inventory_version": inventory_version, "settings_revision": settings["revision"],
        "promotion_version": state["promotion_version"],
        "inventory_version_excluding_promotions": state["inventory_version_excluding_promotions"],
        "configuration": conf,
        "forecast_scenario": FORECAST_SCENARIO,
        "settings": DS.describe(settings), "policy": policy, "service_level": DS.QUALIFIED_LEVEL,
        "series": len(results), "reconstitution": {k: v for k, v in (binfo or {}).items()
                                                   if k in ("cache", "origines_calculees", "reentrainements",
                                                            "refus_entrainement")},
        "cache_reconstitution": disk,
        "selection": {k: v for k, v in (sel or {}).items() if k in ("model", "selection", "origin")},
        "qualification_scientifique": QUALIFICATION["supermarche_experimental"],
        "qualification_simple": QUALIFICATION_SIMPLE,
        "avertissement": "Aide à la décision : aucune commande n'est passée ni transmise. Une proposition A n'est "
                         "pas une recommandation commerciale validée (validation scientifique indépendante non "
                         "concluante : transfert non démontré, docs/module_05/RAPPORT_CLOTURE_MODULE_05.md). "
                         "Le profil de l'espace n'est jamais déduit : la qualification expérimentale "
                         "ne vaut que pour un profil de type supermarché ; pour les autres profils, aucune politique "
                         "n'est "
                         "qualifiée (docs/module_05/MATRICE_PROFILS_L09.md)."}
    meta["known_after_decision"] = {
        "rows": after_t, "total": sum(after_t.values()), "tables": after_detail,
        "decision_moment": DECISION_MOMENT, "note": (KNOWN_AFTER_NOTE if after_t else None)}
    inputs = {k: meta[k] for k in ("organization_id", "workspace", "decision_date", "dataset_version_id", "run_id",
                                   "procedure", "inventory_version", "settings_revision", "engine_version",
                                   "configuration")}
    if limit_series:
        inputs["limit_series"] = limit_series
    meta["fingerprint"] = _digest(inputs)
    meta["set_id"] = f"rec-{str(t.date()).replace('-', '')}-{meta['fingerprint'][:12]}"
    lap("entete")
    meta["etapes_s"] = steps
    meta["duration_s"] = round(time.time() - t0, 1)
    doc = _clean({**meta, "recommendations": [results[k] for k in sorted(results)]})
    path = Path(ws.path) / DIR / f"{doc['set_id']}.json"
    # contrôle et bascule indivisibles pour les ventes, l'inventaire et les réglages de stock (même verrou) ; un
    # calendrier ou un modèle publié dans cet intervalle rend le jeu périmé dès sa première lecture
    with publication_lock(ws.path):
        _require_unchanged(ws, state)
        if path.exists():                              # immuable : même empreinte = même jeu, jamais réécrit
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored.get("recommendations") == json.loads(json.dumps(doc["recommendations"])):
                doc = stored
            else:                                      # une entrée non suivie a changé le résultat : jamais confondus
                other = _digest([doc["fingerprint"], doc["recommendations"]])[:12]
                doc["set_id"] = doc["set_id"].rpartition("-")[0] + f"-{other}"
                path = path.with_name(f"{doc['set_id']}.json")
                if path.exists():
                    doc = json.loads(path.read_text(encoding="utf-8"))
        if not path.exists():
            _atomic_write(path, json.dumps(doc, ensure_ascii=False, sort_keys=True))
        _atomic_write(Path(ws.path) / CURRENT, json.dumps({"set_id": doc["set_id"], "at": _now()}))
    return {k: v for k, v in doc.items() if k != "recommendations"}


# M05-L10-B : la prévision M05 est émise SANS plan promotionnel (scénario M04 `sans_plan`), le même que celui de
# l'étalonnage : transmettre un plan au seul modèle de production rendrait la prévision incompatible avec son
# étalonnage. Une promotion annoncée n'est donc jamais « prise en compte » ; elle est publiée, et une décision A
# touchée par elle est déclassée en B. Aucun coefficient promotionnel ; aucune promotion déduite d'un pic.
FORECAST_SCENARIO = "sans_plan"
READS_PLANNED = {"naive": False, "seasonal_naive": False, "weekday_mean": False, "ets": False,
                 "lightgbm": True, "xgboost": True, "global_gbm": True}      # ensemble : selon ses membres (None)
PROMO_REASON = "promotion_non_prise_en_compte"


def _promotion_versions(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Dernière version CONNUE de chaque promotion (modification et annulation = nouvelles lignes)."""
    if frame is None or frame.empty:
        return None
    key = [c for c in C.TABLES["promotion"]["key"] if c in frame.columns]
    f = frame.copy()
    for c in key:
        f[c] = f[c].astype(object).where(f[c].notna(), "")
    order = ["known_at", "effective_date"] + (["_seq"] if "_seq" in f.columns else [])
    return f.sort_values(order, kind="stable").drop_duplicates(subset=key, keep="last")


def _closed_days(cal: Optional[pd.DataFrame], store: str) -> set:
    if cal is None or cal.empty:
        return set()
    g = cal[(cal["kind"] == "ouverture") & (cal["store_id"].astype(str) == store) & (cal["day_status"] == "ferme")]
    return {pd.Timestamp(d).normalize() for d in g["effective_date"]}


def _announced_after(frame: Optional[pd.DataFrame], t: pd.Timestamp) -> Optional[pd.DataFrame]:
    """Promotions connues APRÈS le début du jour de décision (L10-F) : jamais lues par le calcul (information non
    connue à `t`), mais publiées pour qu'une annonce du jour ne disparaisse pas en silence."""
    if frame is None or frame.empty:
        return None
    f = frame[frame["known_at"] > t]
    if "validation_status" in f.columns:
        f = f[f["validation_status"] != C.REJECTED]
    return _promotion_versions(f) if not f.empty else None


KNOWN_AFTER_NOTE = ("Ce calcul décide comme au début de la journée : il ne lit que ce qui était connu avant ce moment "
                    "(même règle que toutes les comparaisons historiques). Une information arrivée depuis, par exemple "
                    "un relevé de ce matin, n'est pas encore utilisée ; elle le sera au calcul de la prochaine date "
                    "de décision. Une décision en cours de journée n'est pas encore proposée.")
# L10-BIS (§6) : moment de décision de référence, publié ; le début de journée est évalué en UTC (aucun fuseau
# horaire n'est déclaré par l'espace) — limite publiée, contrat intrajournalier spécifié (CONTRAT_SUIVI_DECISIONS §11)
DECISION_MOMENT = {"mode": "debut_de_journee", "fuseau": "UTC",
                   "texte": "début de la journée de décision (00:00 UTC ; aucun fuseau horaire déclaré pour l'espace)"}
AFTER_DECISION_NOTE = ("Promotion annoncée après le début du jour de décision : ce calcul ne la lit pas (seules les "
                       "informations connues à la date de décision le sont). Elle sera lue par le calcul de la "
                       "prochaine date de décision ; d'ici là, jugez vous-même de son effet.")


def _with_promotions(entry: Dict[str, Any], promos: Optional[pd.DataFrame], cal: Optional[pd.DataFrame],
                     t: pd.Timestamp, model: Optional[str], late: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """P0-P9 (L10-B) : seules les promotions connues à t (`known_at` ≤ t) et visant ce produit dans ce magasin (ou
    tous les magasins) sont lues ; dernière version connue ; annulée = sans effet ; chevauchement de la période de
    protection [t, t + durée max] ; A touché → B `promotion_non_prise_en_compte` ; B/C : motif ajouté, niveau
    inchangé."""
    store, product = entry["store_id"], entry["product_id"]
    durations = (entry.get("protection") or {}).get("durations") or []
    end = t + pd.Timedelta(days=int(max(durations)) if durations else H)
    versions = _promotion_versions(promos)
    declared = []
    if versions is not None:
        v = versions[(versions["product_id"].astype(str) == product) &
                     ((versions["store_id"] == "") | (versions["store_id"].astype(str) == store))]
        closed = _closed_days(cal, store)
        for r in v.sort_values(["start_date", "promotion_id"]).to_dict("records"):
            s, e = pd.Timestamp(r["start_date"]).normalize(), pd.Timestamp(r["end_date"]).normalize()
            if e < t or s > end:
                continue                                                   # hors de la période de protection
            days = set(pd.date_range(max(s, t), min(e, end)))
            declared.append({
                "promotion_id": str(r["promotion_id"]), "start_date": str(s.date()), "end_date": str(e.date()),
                "known_at": pd.Timestamp(r["known_at"]).isoformat(), "status": r["status"],
                "scope": "tous les magasins" if r["store_id"] == "" else "ce magasin",
                "description": None if C.is_missing(r.get("description")) else str(r["description"]),
                "active": r["status"] == "prevue",
                "overlaps_closure": bool(days & closed),
                "stockout_at_decision": bool((entry.get("projection") or {}).get("status") == "stockout")})
    after = []
    if late is not None:
        g = late[(late["product_id"].astype(str) == product) &
                 ((late["store_id"] == "") | (late["store_id"].astype(str) == store))]
        for r in g.sort_values(["start_date", "promotion_id"]).to_dict("records"):
            s, e = pd.Timestamp(r["start_date"]).normalize(), pd.Timestamp(r["end_date"]).normalize()
            if e < t or s > end:
                continue
            after.append({"promotion_id": str(r["promotion_id"]), "start_date": str(s.date()),
                          "end_date": str(e.date()), "known_at": pd.Timestamp(r["known_at"]).isoformat(),
                          "status": r["status"], "active": r["status"] == "prevue",
                          "description": None if C.is_missing(r.get("description")) else str(r["description"])})
    active = [p for p in declared if p["active"]]
    entry = {**entry, "promotions": {
        "declared": declared, "forecast_scenario": FORECAST_SCENARIO, "model": model,
        "model_reads_promotions": READS_PLANNED.get(model or ""), "plan_used": False,
        "taken_into_account": False if active else None,
        "simulated_effect": None,
        "announced_after_decision": after,
        "after_decision_note": AFTER_DECISION_NOTE if after else None,
        "effect_note": "Aucun effet de promotion n'est estimé ni ajouté : la prévision suppose des ventes sans "
                       "promotion. Une quantité supplémentaire reste votre décision (simulateur : vos hypothèses).",
        "limit": "Les promotions annoncées sont publiées mais jamais intégrées à la prévision de stock (étalonnage "
                 "sans plan) ; une promotion non annoncée n'est jamais déduite d'un pic de ventes."}}
    if not active:
        return entry
    r = _reason(PROMO_REASON)
    reasons = [x for x in entry.get("reasons") or [] if x["code"] != PROMO_REASON]
    if entry["level"] == E.A:
        q = entry.get("quantities") or {}
        sit = "quantite_conditionnelle" if q.get("proposal") is not None else "action_a_examiner"
        return {**entry, "level": E.B, "level_text": LEVEL_TEXT[E.B], "situation": sit,
                "situation_text": SITUATIONS[sit], "executable": False, "executable_quantity": None,
                "reasons": [r] + reasons, "primary_reason": r, "downgraded_from": E.A}
    return {**entry, "reasons": reasons + [r]}


def _undetermined_supplier(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Plusieurs fournisseurs possibles sans déclaration : aucun choix arbitraire. Motif C publié en tête ; le niveau
    ne peut que devenir plus prudent (jamais une A ni une quantité exécutable)."""
    if entry.get("supplier_id") is not None or len(entry.get("supplier_candidates") or []) < 2:
        return entry
    r = _reason("fournisseur_non_determine")
    reasons = [r] + [x for x in entry.get("reasons") or [] if x["code"] != r["code"]]
    return {**entry, "level": E.C, "level_text": LEVEL_TEXT[E.C], "situation": "action_a_examiner",
            "situation_text": SITUATIONS["action_a_examiner"], "executable": False, "executable_quantity": None,
            "reasons": reasons, "primary_reason": r}


def _situation(level: str, prop: Mapping[str, Any], codes: List[str]) -> str:
    st = (prop.get("proposed") or {}).get("status")
    if set(codes) & {"contraintes_incompatibles", "aucune_quantite_admissible", "quantite_fixe_incompatible"}:
        return "contrainte_incompatible"
    if st == BS.NOT_REVIEW_DAY:
        return "hors_revision"
    if level == E.A and st == BS.NO_ORDER:
        return "aucune_commande"
    if level == E.A and prop.get("orderable"):
        return "proposition_calculee"
    if level == E.B and (prop.get("proposed") or {}).get("quantity") is not None:
        return "quantite_conditionnelle"
    if level == E.C and (prop.get("theoretical") or {}).get("quantity") is None:
        return "calcul_impossible"
    return "action_a_examiner"


def _days(pr, store: str, product: str) -> Optional[List[Dict[str, Any]]]:
    """Trajectoire projetée (jamais une observation) : stock vendable, réceptions, consommation, manque."""
    if pr is None or pr.days is None or pr.days.empty:
        return None
    cols = ["date", "sellable_start", "sellable_end", "receipts_confirmed", "receipts_planned", "consumption",
            "shortfall", "stockout"]
    # L10-BIS (STK-23) : positions de chaque série indexées une fois par projection (même filtre d'égalité, mêmes
    # lignes dans le même ordre) au lieu d'un filtrage de toute la table par série
    idx = getattr(pr, "_days_index", None)
    if idx is None or idx[0] is not pr.days:
        dd = pr.days
        pos = {}
        for i, (s, p) in enumerate(zip(dd["store_id"].tolist(), dd["product_id"].tolist())):
            pos.setdefault((s, p), []).append(i)
        idx = (dd, pos, dd[cols])
        pr._days_index = idx
    hit = [i for k, v in idx[1].items() if k[0] == store and k[1] == product for i in v] \
        if (store, product) not in idx[1] else idx[1][(store, product)]
    d = idx[2].iloc[sorted(hit)] if hit else idx[2].iloc[:0]
    return [{k: r.get(k) for k in cols} for r in d.to_dict("records")]


def _reason(code: str) -> Dict[str, Any]:
    cat = E.CATALOG.get(code)
    if not cat:
        # L10-C : jamais un code interne comme texte (le code reste publié pour le mode expert)
        return {"code": code, "level": None, "text": "Point d'attention sans description détaillée : consultez le "
                "mode expert ou votre référent.", "missing": None, "action": None}
    return {"code": code, "level": cat[0], "text": cat[1], "missing": cat[2] if len(cat) > 2 else None,
            "action": cat[3] if len(cat) > 3 else None}


def _refused(key, ids, refusal, unit) -> Dict[str, Any]:
    r = _reason(refusal["code"])
    return {"series_key": key, "store_id": ids[0], "product_id": ids[1], "supplier_id": ids[2], "unit": unit,
            "level": E.C, "level_text": LEVEL_TEXT[E.C], "situation": "calcul_impossible",
            "situation_text": SITUATIONS["calcul_impossible"], "executable": False, "reasons": [r],
            "primary_reason": r, "quantities": None, "detail": {"refus_procedure": refusal}}


QTY_FIELDS = ("theoretical_need", "step", "admissible_down", "admissible_up", "minimum", "maximum", "proposal",
              "excess", "deficit")
UNKNOWN_STEP = "Pas de commande inconnu : renseignez le conditionnement, le multiple de commande ou la nature de " \
               "l'unité (à l'unité ou au poids)."
UNKNOWN_ANY = "Les informations disponibles ne permettent pas de proposer une quantité fiable."


def _number(v: Any) -> Optional[float]:
    """Nombre fini ou None : un objet, un texte ou un non-fini ne passe jamais pour un nombre."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float, np.integer, np.floating)) or (hasattr(v, "numerator") and hasattr(v, "denominator")):
        f = float(v)
        return f if np.isfinite(f) else None
    return None


def publish_quantities(q: Mapping[str, Any], level: str, reasons: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """Quantités publiées à plat (schéma /2) : chaque champ numérique est un nombre fini ou None ; chaque None
    porte un motif lisible dans `unknown` (jamais 0, jamais un objet). Défaut L10-A : `step` et `admissible`
    étaient des objets, affichés « NaN » par l'interface."""
    step = q.get("step")
    step_value, step_source = (step.get("value"), step.get("source")) if isinstance(step, Mapping) else (step, None)
    adm = q.get("admissible") if isinstance(q.get("admissible"), Mapping) else {}
    out = {"theoretical_need": _number(q.get("theoretical_need")), "step": _number(step_value),
           "step_source": step_source, "admissible_down": _number(adm.get("down")),
           "admissible_up": _number(adm.get("up")), "minimum": _number(adm.get("min")),
           "maximum": _number(adm.get("max")), "proposal": _number(q.get("proposal")),
           "excess": _number(q.get("excess")), "deficit": _number(q.get("deficit")),
           "rule": q.get("rule") if isinstance(q.get("rule"), str) else None,
           "orderable": bool(q.get("orderable"))}
    qu = q.get("question")
    out["question"] = qu.get("question") if isinstance(qu, Mapping) else (qu if isinstance(qu, str) else None)
    out["question_answers"] = list(qu.get("answers") or []) if isinstance(qu, Mapping) else []
    primary = next((x.get("text") for x in reasons if x.get("level") == E.C), None) or \
        (reasons[0].get("text") if reasons else None)
    unknown = {}
    for f in QTY_FIELDS:
        if out[f] is not None:
            continue
        if f == "step":
            unknown[f] = UNKNOWN_STEP
        elif f in ("excess", "deficit"):
            unknown[f] = "Sans objet : aucune quantité arrondie au conditionnement."
        elif f == "maximum":
            unknown[f] = "Aucun plafond connu (ni déclaré, ni explicitement inexistant)." \
                if out["theoretical_need"] is not None else UNKNOWN_ANY
        elif f == "minimum":
            unknown[f] = "Aucun minimum de commande connu."
        else:
            unknown[f] = UNKNOWN_ANY + (f" Motif : {primary}" if primary and level != E.A else "")
    out["unknown"] = unknown
    return out


def publish_lead(period: Mapping[str, Any]) -> Dict[str, Any]:
    """Délai retenu, à plat : valeurs possibles (jours), délai unique s'il n'y en a qu'un, source et unité.
    Défaut L10-A : la clé `lead` n'existait pas dans la période, la fiche affichait toujours « délai inconnu »."""
    leads = period.get("leads") or {}
    vals = sorted(float(k) for k in leads)
    return {"lead_days": vals[0] if len(vals) == 1 else None, "lead_days_values": vals,
            "lead_source": period.get("lead_source"), "lead_unit": period.get("lead_unit"),
            "lead_unknown": None if vals else "Délai de livraison inconnu : déclarez-le ou importez des commandes "
                                              "et réceptions datées."}


def _entry(key, ids, ch, rec, contract, supplier_cands, unit, src, t) -> Dict[str, Any]:
    prop = rec.get("proposal") or {}
    codes = [r["code"] for r in prop.get("reasons") or []]
    for c in (contract or {}).get("reasons") or []:
        if c not in codes:
            codes.append(c)
    level = ch["level"]
    reasons = [_reason(c) for c in codes]
    reasons.sort(key=lambda r: {E.C: 0, E.B: 1}.get(r["level"], 2))
    sit = _situation(level, prop, codes)
    period = rec.get("period") or {}
    row = rec.get("projection_row") or {}
    q = prop.get("quantity_contract") or {}
    pol = prop.get("theoretical") or {}
    risk = (rec.get("policy_result") or {}).get("risk_before_receipt")
    return {
        "series_key": key, "store_id": ids[0], "product_id": ids[1], "supplier_id": ids[2],
        "supplier_candidates": supplier_cands, "unit": unit, "level": level, "level_text": LEVEL_TEXT[level],
        "situation": sit, "situation_text": SITUATIONS[sit], "executable": bool(ch["executable"]),
        "executable_quantity": ch["quantity"] if ch["executable"] else None,
        "quantities": publish_quantities(q, level, reasons) if prop else None,
        "expected_arrival": (rec.get("policy_result") or {}).get("expected_receipt_dates"),
        "risk_before_receipt": risk,
        "protection": {"durations": sorted(int(d) for d in (period.get("durations") or {})),
                       **publish_lead(period), "target_stock": (rec.get("protection") or {}).get("target_stock"),
                       "scope": (rec.get("protection") or {}).get("scope")},
        "projection": {k: row.get(k) for k in ("status", "base_measure", "base_date", "age_days", "sellable_at_t",
                                               "on_order_known", "on_order_uncertain_max", "inventory_position",
                                               "projected_shortfall", "first_risk_date", "reasons")
                       if k in row},
        "projection_days": _days(rec.get("projection"), ids[0], ids[1]),
        "constraints": prop.get("constraints"), "feasibility": prop.get("feasibility"),
        "policy": pol.get("policy") or ch["detail"].get("policy"),
        "reasons": reasons, "primary_reason": reasons[0] if reasons else None,
        "warnings": prop.get("warnings") or [], "explanation": prop.get("explanation") or [],
        "contract_m04": contract, "chain": {k: ch["detail"].get(k) for k in (
            "qualification", "z1", "reprise", "regime", "scope", "durations", "duration_days", "target",
            "control_n", "control_coverage", "censure_ref_B", "inactivite_indeterminee", "profile_classes")},
        "digest": (prop.get("digests") or {}).get("proposal"),
    }


# ------------------------------------------------------------------------------------------------ lecture
def current_id(workspace: Path) -> Optional[str]:
    p = Path(workspace) / CURRENT
    return json.loads(_retry(p.read_text, "utf-8")).get("set_id") if p.exists() else None


def load(workspace: Path, set_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    sid = set_id or current_id(workspace)
    if not sid:
        return None
    if not sid.replace("-", "").isalnum():
        raise RecommendationError("identifiant_invalide", "Identifiant de jeu invalide.", 404)
    p = Path(workspace) / DIR / f"{sid}.json"
    if not p.exists():
        raise RecommendationError("jeu_inconnu", "Jeu de recommandations introuvable.", 404)
    return json.loads(p.read_text(encoding="utf-8"))


ACTION_LAG_DAYS = 1      # D-M05-89 : décision exploitable si sa date est aujourd'hui ou hier, jamais plus ancienne
STATUS_TEXT = {"actuelle": "Décision actuelle", "historique": "Consultation historique",
               "perimee": "Recommandations périmées"}


def _today() -> dt.date:
    """Date du serveur. Recette sur données synthétiques datées : `HORIZON_TODAY` (AAAA-MM-JJ) n'est lu qu'en
    développement ou en test, jamais en production (D-M05-89)."""
    import os
    forced = os.environ.get("HORIZON_TODAY")
    if forced and os.environ.get("HORIZON_ENV", "production").strip().lower() in ("development", "test"):
        return dt.date.fromisoformat(forced)
    return dt.date.today()


def _latest_stock_date(snap: Optional[pd.DataFrame], t: pd.Timestamp) -> Optional[str]:
    if snap is None or snap.empty:
        return None
    d = pd.to_datetime(snap["effective_date"], errors="coerce")
    d = d[d < t]
    return str(d.max().date()) if len(d) and pd.notna(d.max()) else None


def staleness(ws, doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Un jeu est périmé dès qu'une de ses entrées a changé : il reste consultable, jamais réutilisable comme
    décision actuelle. L10-A : la fraîcheur est publiée séparément (`freshness`) : cohérence des versions, date des
    dernières ventes, date du dernier relevé, date de décision, date du calcul, écart à aujourd'hui. Un jeu cohérent
    dont la date de décision est ancienne est une **consultation historique**, jamais une décision actuelle."""
    changes = ["format de recommandation antérieur"] if doc.get("schema") != SCHEMA else []
    previous = doc.get("inventory_version_excluding_promotions", doc.get("inventory_version"))
    changes += _input_changes({**doc, "inventory_version_excluding_promotions": previous}, _input_state(ws))
    today = _today()
    decision = pd.Timestamp(doc["decision_date"]).date() if doc.get("decision_date") else None
    lag = (today - decision).days if decision else None
    status = "perimee" if changes else ("historique" if lag is None or lag > ACTION_LAG_DAYS else "actuelle")
    latest_stock = doc.get("latest_stock_date")
    fresh = {"status": status, "status_text": STATUS_TEXT[status], "actionable": status == "actuelle",
             "today": str(today), "decision_date": doc.get("decision_date"), "computed_at": doc.get("computed_at"),
             "last_sales_date": doc.get("last_sales_date"), "latest_stock_date": latest_stock,
             "decision_lag_days": lag,
             "stock_age_days": (today - pd.Timestamp(latest_stock).date()).days if latest_stock else None,
             "versions_coherent": not changes, "action_lag_days": ACTION_LAG_DAYS}
    if status == "historique":
        fresh["message"] = (f"Décision datée du {doc.get('decision_date')} ({lag} jours avant aujourd'hui) : "
                            "consultation historique, jamais une décision actuelle. Importez les ventes et le stock "
                            "récents puis recalculez." if lag is not None else "Date de décision inconnue.")
    elif status == "perimee":
        fresh["message"] = "Changements depuis le calcul : " + ", ".join(changes) + \
            ". Le jeu reste consultable mais ne peut plus servir de décision actuelle."
    else:
        fresh["message"] = "Versions cohérentes ; décision du jour."
    return {"stale": bool(changes), "changes": changes, "freshness": fresh}
