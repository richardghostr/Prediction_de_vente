"""Couche de services de l'application web : résolution des espaces, caches,
calculs du tableau de bord, des tableaux de prévision et des fourchettes.

Toutes les prévisions passent par `src.inference.predict.forecast` (chemin
unique). Rien n'est réentraîné ici ; aucune métrique n'est recalculée : elles
sont lues dans les runs et rapports produits par le pipeline.

Fourchette de prévision (80 %) et quantile 90 % des ventes sur 7 jours (`stock_90`, nom conservé pour la compatibilité) : quantiles étalonnés sur le bloc d'étalonnage de la
VALIDATION (src/models/uncertainty.py, au jour et à la semaine) et vérifiés sur le test (couverture affichée
dans Fiabilité). Run sans table étalonnée, ou horizon au-delà de la fenêtre d'étalonnage : aucune fourchette
(« non étalonnée »), jamais de bande tirée des erreurs du test (M04-L09, ML-37). Total de l'entreprise :
quantiles étalonnés directement sur les totaux (jamais de somme de quantiles), sinon abstention.
Fiche explicative d'un modèle : `src/serve/explain.py` (M04-L10).
"""
from __future__ import annotations

import csv
import datetime
import io
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import src.workspace.resources

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.load import load_sales
from src.inference.predict import MAX_HORIZON as MAX_FILL_DAYS, forecast, horizon_warning
from src.data.demand import DAILY_OK
from src.evaluation import tracking as trk
from src.features.build import FeatureSpec
from src.forecasting.availability import carried_columns, planned_columns
from src.models import uncertainty
from src.serve import bands as band_state
from src.models.published import PublishedRunUnreadable, published_run
from src.models.registry import list_runs, load_json, load_model, save_json, uses_known_future
from src.workspace import plan as plans
from src.workspace.jobs import latest_job_status
from src.workspace.store import Workspace, get_workspace, list_workspaces
from src.data.keys import join_key
from src.utils.clock import server_today
from src.utils.logging import get_logger

logger = get_logger("serve.service")

DEMO = "demo"
_lock = threading.RLock()
_cache: Dict[Any, Any] = {}


# ---------------------------------------------------------------------------
# Espaces
# ---------------------------------------------------------------------------
@dataclass
class Ctx:
    id: str
    name: str
    kind: str                      # "demo" | "workspace"
    cfg: Optional[Config]
    ws: Optional[Workspace]
    run: Optional[Tuple[Path, Dict[str, Any]]] = None      # modèle en service, fixé à sa première lecture (`get_run`)

    @property
    def config_path(self) -> Optional[Path]:
        return self.cfg.source_file if self.cfg else None


def get_ctx(space_id: str) -> Ctx:
    if space_id == DEMO:
        return Ctx(DEMO, "Démo — données de référence", "demo", load_config(), None)
    ws = get_workspace(space_id)
    return Ctx(ws.slug, ws.name, "workspace", ws.config() if ws.has_data else None, ws)


def list_spaces() -> List[Dict[str, Any]]:
    out = [{"id": DEMO, "name": "Démo — données de référence", "kind": "demo"}]
    out += [{"id": w.slug, "name": w.name, "kind": "workspace", "has_data": w.has_data} for w in list_workspaces()]
    return out


def _stamp(ctx: Ctx) -> Tuple:
    """Empreinte de l'état des données/config : change si l'import ou la config change."""
    cfg = ctx.cfg
    files = [cfg.source_file] + [cfg.data.source_path(s) for s in ("train", "validation", "test")]
    # M03-L06 : génération de l'espace (journal de publication, pointeur de version, métadonnées). Un calcul
    # lancé pendant une publication porte une clé qui ne sera plus jamais celle de l'état final.
    root = Path(cfg.source_file).parent
    files += [root / "datasets" / "current.json", root / "workspace.json"]
    return (tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in files),
            (root / ".import-journal.json").exists())


def invalidate(space_id: Optional[str] = None) -> None:
    with _lock:
        for k in list(_cache):
            if space_id is None or (isinstance(k, tuple) and space_id in k):
                _cache.pop(k, None)
    _wake.set()                          # la préparation en arrière-plan recalcule tout de suite


_CACHE_MAX = 256


_inflight: Dict[Any, threading.Lock] = {}
# une seule version en mémoire pour ces entrées volumineuses (l'ancienne est libérée)
_SINGLE_VERSION = ("hist",)


def _cached(key, fn):
    """Cache mémoire (LRU). Un même calcul demandé en parallèle (préparation en arrière-plan
    et visite de l'utilisateur) n'est fait qu'une fois : le second attend le résultat du premier."""
    with _lock:
        if key in _cache:
            val = _cache.pop(key)
            _cache[key] = val            # LRU : l'entrée consultée passe en fin de file
            return val
        flight = _inflight.setdefault(key, threading.Lock())
    with flight:
        with _lock:
            if key in _cache:
                return _cache[key]
        try:
            val = fn()
        finally:
            with _lock:
                _inflight.pop(key, None)
        with _lock:
            if isinstance(key, tuple) and key and key[0] in _SINGLE_VERSION:
                for k in [k for k in _cache if isinstance(k, tuple) and k[:2] == key[:2]]:
                    _cache.pop(k, None)
            _cache[key] = val
            # garde-fou mémoire : on évince les entrées les moins récemment consultées
            while len(_cache) > _CACHE_MAX:
                _cache.pop(next(iter(_cache)))
    return val


def _mt(p: Path) -> int:
    try:
        return p.stat().st_mtime_ns
    except OSError:
        return 0


def _json(p: Path) -> Dict[str, Any]:
    """JSON lu une fois par version du fichier (ne pas modifier l'objet renvoyé)."""
    return _cached(("json", str(p), _mt(p)), lambda: load_json(p))


def _job_stamp(ctx: Ctx) -> Tuple:
    """Cache key for the latest job without invalidating on every heartbeat write."""
    if ctx.config_path is None:
        return ()
    status = latest_job_status(ctx.config_path)
    if not status:
        return ()
    live = status.get("state") in ("queued", "claimed", "running", "cancelling")
    return (status.get("id"), status.get("state"), status.get("run_id"),
            int(time.time() // 300) if live else 0)


def _state(ctx: Ctx) -> Tuple:
    """Empreinte complète de ce qu'affichent les pages : données, plan, modèle en service et
    ses rapports, suivi, tâche en cours, date du jour. Toute modification la change."""
    r, error = _run_or_error(ctx)
    run_part: Tuple = (error,)
    if r:
        d, run = r
        run_part = (run["run_id"],) + tuple(_mt(x) for x in (
            d / "run.json", d / "model_production.pkl", d / "tracking.json", d / "quantiles.json",
            d / "demand.json", ctx.cfg.reports_dir / run["run_id"] / "metrics_test.json"))
    meta = (_mt(ctx.ws.meta_path), _mt(ctx.ws.path / "quality.json")) if ctx.ws is not None else 0
    return (_stamp(ctx), _plan_stamp(ctx), meta, run_part, _job_stamp(ctx), server_today().isoformat())


# ---------------------------------------------------------------------------
# Données, runs, modèles
# ---------------------------------------------------------------------------
def history(ctx: Ctx) -> pd.DataFrame:
    cfg = ctx.cfg
    D = cfg.data

    return _cached(("hist", ctx.id, _stamp(ctx)), lambda: plans.history_frame(cfg))


def runs(ctx: Ctx) -> List[Path]:
    return list_runs(ctx.cfg) if ctx.cfg else []


def get_run(ctx: Ctx, run_id: Optional[str] = None) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """Modèle en service (règle unique `published_run`) ; `run_id` : consultation historique explicite.
    Fixé pour toute l'opération (`Ctx` = une requête) : un modèle publié entre-temps ne s'y mélange jamais."""
    if not run_id:
        if ctx.run is None and ctx.cfg:
            ctx.run = published_run(ctx.cfg.runs_dir)
        return ctx.run
    rs = [r for r in runs(ctx) if r.name == run_id]
    return (rs[0], _json(rs[0] / "run.json")) if rs else None


def _run_or_error(ctx: Ctx) -> Tuple[Optional[Tuple[Path, Dict[str, Any]]], Optional[str]]:
    """Pour le résumé : un modèle illisible n'empêche ni de lire l'espace ni d'en préparer un autre."""
    try:
        return get_run(ctx), None
    except PublishedRunUnreadable as exc:
        return None, str(exc)


def latest_run(ctx: Ctx) -> Optional[Dict[str, Any]]:
    """Dernier entraînement, publié ou non (information seulement) ; étape None si son document est illisible."""
    rs = runs(ctx)
    if not rs:
        return None
    try:
        stage = _json(rs[-1] / "run.json").get("stage")
    except (OSError, ValueError):
        stage = None
    return {"id": rs[-1].name, "stage": stage}


def _model(run_dir: Path, run: Dict[str, Any]):
    path = run_dir / "model_production.pkl"
    if not path.exists():
        path = run_dir / "candidates" / f"{run['selected']}.pkl"

    def load():
        try:
            return load_model(path)
        except MemoryError:
            raise
        except Exception as exc:                        # fichier altéré : refus motivé, jamais un autre modèle
            raise PublishedRunUnreadable(run_dir.name) from exc
    return _cached(("model", str(path), _mt(path)), load)


def run_dir_id(ctx: Ctx) -> str:
    return get_run(ctx)[1]["run_id"]


def extras(ctx: Ctx) -> Dict[str, Any]:
    """Quantiles et profils de demande du run en service (absents pour un run ancien)."""
    run_dir, run = get_run(ctx)

    def load():
        q, d = run_dir / "quantiles.json", run_dir / "demand.json"
        return {"quantiles": load_json(q) if q.exists() else None,
                "profiles": load_json(d) if d.exists() else None}
    return _cached(("extras", ctx.id, run["run_id"], _stamp(ctx)), load)


def profile_of(ctx: Ctx, key: str) -> Optional[str]:
    p = extras(ctx)["profiles"]
    return (p["series"].get(key) or "new") if p else None


def _calibrated_horizon(ctx: Ctx, table: Dict[str, Any]) -> Optional[int]:
    h = table.get("horizon")
    if h:
        return int(h)
    try:                                    # table antérieure à L09 : étalonnée sur la fenêtre d'entraînement
        return int(get_run(ctx)[1]["spec"]["horizon"])
    except Exception:                       # noqa: BLE001 — sans run lisible, aucune borne supplémentaire
        return None


def closed_of(per: pd.DataFrame) -> Optional[np.ndarray]:
    """ML-55 : lignes prévues à 0 parce que le magasin est fermé selon le calendrier (méthode « fermeture »)."""
    from src.forecasting import calendar as cal_mod
    if "fallback_method" not in per.columns:
        return None
    m = (per["fallback_method"] == cal_mod.METHOD).to_numpy(bool)
    return m if m.any() else None


def day_quantiles(ctx: Ctx, pred, h=None, closed=None) -> Dict[float, np.ndarray]:
    """Quantiles au jour du run (réarrangés, jamais croisés) ; NaN si non étalonnés ou au-delà de la fenêtre
    d'étalonnage (« horizon non évalué »). M04-L09 (ML-37) : jamais de fourchette tirée des erreurs du test.
    ML-55 : un jour fermé déclaré (`closed`) a tous ses quantiles nuls (vente certaine : aucune)."""
    p = np.atleast_1d(np.asarray(pred, float))
    t = (extras(ctx)["quantiles"] or {}).get("day")
    if not t:
        return {}
    q = uncertainty.quantiles(t, p)
    hz = _calibrated_horizon(ctx, t) if h is not None else None
    if hz:
        beyond = np.asarray(h, float) > hz
        q = {a: np.where(beyond, np.nan, v) for a, v in q.items()}
    if closed is not None:
        c = np.asarray(closed, bool)
        q = {a: np.where(c, 0.0, v) for a, v in q.items()}
    return q


def day_band(ctx: Ctx, key: str, pred, h=None, closed=None) -> Tuple[np.ndarray, np.ndarray]:
    """Fourchette 80 % au jour [q10, q90] ; NaN (affiché « non étalonnée ») si l'étalonnage s'est abstenu."""
    p = np.atleast_1d(np.asarray(pred, float))
    q = day_quantiles(ctx, p, h, closed)
    nan = np.full_like(p, np.nan)
    return q.get(0.1, nan), q.get(0.9, nan)


# M05-L01 (confinement STK-05, STK-06) : signification publiée avec `stock_90` et les quantiles de la semaine.
STOCK_90_MEANING = {
    "kind": "quantile_nominal_ventes_7j", "level": 0.9, "horizon_days": 7, "basis": "ventes enregistrées",
    "calibration": "commune à toutes les séries de l'espace (bloc d'étalonnage de la validation)",
    "per_product_service_level": False, "order_quantity": False,
    "not_considered": ["stock présent", "commandes en cours", "délai de livraison", "contraintes de commande"],
    # M05-L10 : champ conservé pour la compatibilité de l'API ; affiché seulement en mode expert, sous ce libellé ;
    # les décisions de réapprovisionnement passent par /api/spaces/{space}/inventory (module Stocks)
    "label": "quantile 90 % des ventes sur 7 jours", "display": "expert_seulement",
    "replaced_by": "/api/spaces/{space}/inventory/recommendations",
}


def week_quantiles(ctx: Ctx, total) -> Optional[Dict[str, float]]:
    """Demande des 7 prochains jours d'une série : médiane et quantile 90 % des ventes (jamais une quantité à commander ; ancien libellé « 9 fois sur
    10 »), et le plus haut quantile étalonné (97,5 % depuis L09, 95 % avant) ; None si non étalonnée."""
    q = extras(ctx)["quantiles"]
    if not q or not q.get("week") or total is None or not np.isfinite(total):
        return None
    t = q["week"]
    got = uncertainty.quantiles(t, np.asarray([total], float))
    out = {f"q{str(round(a * 100, 1)).replace('.0', '').replace('.', '')}": float(v[0])
           for a, v in got.items() if a in (0.5, 0.9, 0.95, 0.975) and np.isfinite(v[0])}
    return out or None


def test_report(ctx: Ctx, run_id: str) -> Optional[Dict[str, Any]]:
    p = ctx.cfg.reports_dir / run_id / "metrics_test.json"
    return _json(p) if p.exists() else None


def _key(df: pd.DataFrame, cfg: Config) -> pd.Series:
    return join_key(df, cfg.data.series_cols)


# ---------------------------------------------------------------------------
# Plan futur (promotions et prix décidés à l'avance) — src/workspace/plan.py
# ---------------------------------------------------------------------------
def _plan_stamp(ctx: Ctx) -> str:
    return plans.stamp(ctx.ws.path) if ctx.ws is not None else "0"


def plan_frame(ctx: Ctx) -> Optional[pd.DataFrame]:
    """Plan appliqué aux prévisions (None si aucun). L'espace Démo n'en a pas."""
    if ctx.ws is None:
        return None
    return _cached(("plan", ctx.id, _plan_stamp(ctx)), lambda: plans.effective(ctx.ws.path))


def plannable(ctx: Ctx) -> List[str]:
    if ctx.cfg is None:
        return _plannable(ctx)
    return _cached(("plannable", ctx.id, _state(ctx)), lambda: _plannable(ctx))


def _plannable(ctx: Ctx) -> List[str]:
    """Variables que l'entreprise peut décider à l'avance ET dont le modèle a pu apprendre l'effet :
    connues à l'avance, non reconstituées des tickets, et présentes (non nulles) dans l'historique."""
    return plans.plannable_columns(ctx.cfg, history(ctx))


def plan_uses(ctx: Ctx) -> bool:
    """Le modèle en service s'appuie-t-il sur prix et promotions ? (LightGBM, XGBoost, ou un ensemble
    qui en contient.) Sinon un plan n'a aucun effet."""
    r = get_run(ctx)
    return bool(r) and uses_known_future(_model(*r))


def plan_summary(ctx: Ctx) -> Dict[str, Any]:
    if ctx.cfg is None:
        return _plan_summary(ctx)
    return _cached(("plan_summary", ctx.id, _state(ctx)), lambda: _plan_summary(ctx))


def _plan_summary(ctx: Ctx) -> Dict[str, Any]:
    meta = plans.load_meta(ctx.ws.path) if ctx.ws is not None else {"sources": []}
    eff = plan_frame(ctx)
    r = get_run(ctx) if ctx.cfg else None
    data_end = summary(ctx).get("data_end") if ctx.cfg else None
    future = eff[eff["date"] > pd.Timestamp(data_end)] if eff is not None and data_end else None
    test = test_report(ctx, r[1]["run_id"]) if r else None
    wp = (test or {}).get("analysis", {}).get("without_plan")
    measured = None
    if wp:
        measured = {k: {m: wp[k].get(m) for m in ("WAPE", "weekly_WAPE", "bias_pct")}
                    for k in ("with_plan", "without_plan")}
        if wp.get("promo_days"):
            measured["promo_days"] = {"share_volume": wp["promo_days"]["share_volume"],
                                      **{k: {m: wp["promo_days"][k].get(m) for m in ("WAPE", "bias_pct")}
                                         for k in ("with_plan", "without_plan")}}
    return clean({
        "measured": measured,
        "editable": ctx.ws is not None and ctx.cfg is not None,
        "plannable": plannable(ctx) if ctx.cfg else [],
        "model": r[1]["selected"] if r else None, "model_uses_plan": plan_uses(ctx) if r else None,
        "data_end": data_end, "max_days": plans.MAX_DAYS,
        "sources": meta["sources"][::-1],
        "applied": plans.summarize(future) if future is not None and len(future) else None,
    })


# ---------------------------------------------------------------------------
# Prévision de référence (plan futur de l'entreprise s'il existe) + fourchettes
# ---------------------------------------------------------------------------
def cached_page(name: str, ctx: Ctx, fn):
    """Résultat d'une page gardé tant que l'empreinte de l'espace (_state) ne change pas."""
    return _cached((name, ctx.id, _state(ctx)), fn)


STORES_MAX = 2000        # M06-L02 : codes de magasin publiés dans le résumé (périmètre de l’interface)
LONGEST = 28            # plus long horizon proposé par l'interface


CURRENCY_UNKNOWN = "devise non précisée à l'import : montant affiché sans symbole monétaire"


def currency_code(value: Any) -> Optional[str]:
    """Code de devise publiable, ou None (M04-L10, ML-42) : la sentinelle `units.UNKNOWN` (devise inconnue ou mêlée
    dans l'historique de la série) n'est jamais publiée comme un code."""
    from src.forecasting.units import UNKNOWN
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return None
    text = str(value).strip()
    return None if not text or text == UNKNOWN else text


def _revenue_kpi(per: pd.DataFrame) -> Dict[str, Any]:
    if "revenue_pred" not in per:
        return {"revenue": None}
    from src.forecasting.hierarchy import revenue_sum
    if "currency" in per and per["currency"].nunique(dropna=False) > 1:
        # M04-L09 (ML-32) : jamais de somme de devises différentes ; un total par devise
        by = {str(c): revenue_sum(g["revenue_pred"]) for c, g in per.groupby(per["currency"].fillna("inconnue"))}
        return {"revenue": None, "revenue_known": None, "revenue_rows_without_price": None,
                "revenue_by_currency": {c: r["total"] for c, r in by.items()},
                "revenue_motif": "plusieurs devises : chiffre d'affaires donné par devise, jamais additionné"}
    r = revenue_sum(per["revenue_pred"])
    # M04-L10 (ML-38) : la devise accompagne le montant ; inconnue → déclarée, jamais supposée en euros
    cur = None
    if "currency" in per and per["currency"].notna().all():
        vals = per["currency"].astype(str).unique()
        cur = currency_code(vals[0]) if len(vals) == 1 else None
    return {"revenue": r["total"], "revenue_known": r["known"], "revenue_rows_without_price": r["rows_without_price"],
            "revenue_currency": cur,
            "revenue_currency_motif": None if cur else CURRENCY_UNKNOWN}


def _units_split(per: pd.DataFrame, info: Dict[str, Any]) -> bool:
    """Vrai si les quantités prévues sont dans plusieurs unités (aucun total commun publiable)."""
    return (info.get("units") or {}).get("status") == "plusieurs" and "unit" in per


def base_forecast(ctx: Ctx, horizon: int = 7) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    run_dir, run = get_run(ctx)
    cfg = ctx.cfg
    H = int(horizon)
    inputs = (_stamp(ctx), _plan_stamp(ctx))
    key = ("base", ctx.id, *inputs, run["run_id"])
    if H < LONGEST:
        # La prévision avance par blocs de l'horizon évalué : les H premiers jours d'une prévision à
        # 28 jours sont exactement la prévision à H jours (vérifié à l'identique sur les espaces réels,
        # test test_short_horizon_is_prefix). Si elle est déjà calculée, on la découpe.
        with _lock:
            longer = _cache.get(key + (LONGEST,))
        if longer is not None:
            per, info, warns = longer
            Hev = int(run["spec"]["horizon"])
            from src.inference.predict import _qualification_info, strategy_of
            strat = strategy_of(_model(run_dir, run), H, Hev)
            w_long = horizon_warning(LONGEST, Hev, run, info.get("strategy"))
            warns = [w for w in warns if w != w_long] if H <= Hev else \
                [horizon_warning(H, Hev, run, strat) if w == w_long else w for w in warns]
            info = {**info, "horizon_qualification": _qualification_info(run, H, Hev), "strategy": strat}
            cut = per[per["h"] <= H].reset_index(drop=True)
            if "fallback" in info:          # M04-L05 : décomptes de repli recalculés sur l'horizon découpé
                from src.inference.predict import fallback_report
                old = set(info.get("fallback_warnings") or [])
                ab = info.get("abstained_series") or []
                counts, fw = fallback_report(cut["fallback_method"], len(ab) * H, ab)
                warns = [w for w in warns if w not in old] + fw
                info = {**info, "fallback": counts, "fallback_warnings": fw}
            if "hierarchy" in info:         # M04-L08 : résumé hiérarchique recalculé sur l'horizon découpé
                from src.inference.predict import hierarchy_info
                info = {**info, "hierarchy": hierarchy_info(cut, "pred", cfg, info["origin"], H,
                                                            info.get("abstained_series") or [])}
            return cut, info, warns

    def compute():
        from src.forecasting import units as units_mod
        hist = units_mod.attach(history(ctx), units_mod.for_run(run_dir), cfg.data.series_cols)   # ML-32
        res = forecast(hist, horizon, plan_frame(ctx), cfg=cfg, model=_model(run_dir, run), run=run)
        per = res.per_series.rename(columns={f"{cfg.data.target}_pred": "pred"})
        for c in cfg.data.series_cols:
            per[c] = per[c].astype(str)
        per["series_key"] = _key(per, cfg)
        info = {**res.model_info, "journal": _journal_record(ctx, run_dir, run, per, res.model_info, H, inputs)}
        return per, info, res.warnings
    return _cached(key + (H,), compute)


def _journal_record(ctx: Ctx, run_dir: Path, run: Dict[str, Any], per: pd.DataFrame, info: Dict[str, Any],
                    H: int, inputs: Tuple) -> Dict[str, Any]:
    """M04-L13 (ML-50) : conserve la prévision ÉMISE (jamais réécrite). L'espace Démo de référence n'est pas
    journalisé (ses runs sont des artefacts du dépôt). Un échec d'écriture ne bloque jamais la prévision : il
    est journalisé dans le log et publié avec son motif."""
    from src.evaluation import journal
    if ctx.id == DEMO:
        return {"status": "non journalisé", "motif": "espace de démonstration de référence"}
    try:
        version, vstatus = dataset_pointer(ctx)
        if (_stamp(ctx), _plan_stamp(ctx)) != inputs:       # une émission fausse ne pourrait plus être corrigée
            return {"status": "non journalisé", "motif": "ventes, réglages ou plan modifiés pendant le calcul"}
        pl = plan_frame(ctx)
        scenario = journal.SANS_PLAN if pl is None or not len(pl) else f"plan:{_plan_stamp(ctx)}"
        q = day_quantiles(ctx, per["pred"].to_numpy(float), per["h"].to_numpy(float), closed_of(per))
        r = journal.record(run_dir, per, run=run, info=info, date_col=ctx.cfg.data.date_col,
                           series_cols=ctx.cfg.data.series_cols, horizon=H, dataset_version_id=version,
                           dataset_status=vstatus, scenario=scenario, quantiles=q)
        return {"status": "journalisé", **r}
    except Exception as e:                                  # jamais bloquant, jamais silencieux
        logger.warning("journal des prévisions : écriture impossible (%s)", e)
        return {"status": "non journalisé", "motif": f"écriture impossible : {e}"}


def bands(ctx: Ctx) -> Dict[str, Any]:
    run_dir, run = get_run(ctx)
    cfg = ctx.cfg

    def compute():
        p = cfg.reports_dir / run["run_id"] / "test_predictions.csv"
        source = "test"
        if not p.exists():
            p, source = run_dir / "validation_predictions.csv", "validation"
        if not p.exists():
            return {"series": {}, "total": (1.0, 1.0), "source": None}
        df = pd.read_csv(p, usecols=["date", "series_key", "origin", "y_true", "y_pred", "model"])
        df = df[(df["model"] == run["selected"]) & df["y_true"].notna() & df["y_pred"].notna()]
        res = df["y_true"] - df["y_pred"]
        q = res.groupby(df["series_key"]).quantile([0.1, 0.9]).unstack()
        tot = df.groupby(["origin", "date"])[["y_true", "y_pred"]].sum()
        ratio = (tot["y_true"] / tot["y_pred"].replace(0, np.nan)).dropna()
        return {"series": {k: (float(r[0.1]), float(r[0.9])) for k, r in q.iterrows()},
                "total": (float(ratio.quantile(0.1)), float(ratio.quantile(0.9))) if len(ratio) else (1.0, 1.0),
                "source": source}
    return _cached(("bands", ctx.id, run["run_id"]), compute)


# ---------------------------------------------------------------------------
# Résumé de l'espace
# ---------------------------------------------------------------------------
def _overall(d: Optional[Dict]) -> Optional[Dict[str, float]]:
    if not d:
        return None
    o = d.get("overall", d)
    return {k: o.get(k) for k in ("WAPE", "weekly_WAPE", "MAE", "bias_pct", "MASE")}


def summary(ctx: Ctx) -> Dict[str, Any]:
    out = dict(_summary_static(ctx))
    if ctx.cfg is not None:
        js = latest_job_status(ctx.config_path)
        keys = ("id", "state", "step", "error", "run_id", "submitted_at", "claimed_at",
                "started_at", "finished_at", "resumed_from", "created_at", "position",
                "cancelable", "dispatcher_available", "steps", "log_tail")
        out["job"] = clean({k: js.get(k) for k in keys}) if js else None
    out["freshness"] = freshness(out)
    return out


# M06-L03 (UX-18) : fraîcheur calculée par le serveur, à la date de référence du serveur (jamais celle du
# navigateur). Seuils d'affichage (conventions d'interface, aucun effet sur les calculs) : à jour ≤ 2 jours,
# à compléter ≤ 7 jours (même seuil que l'alerte « Vos ventes s'arrêtent »), ancienne au-delà.
FRESH_DAYS, STALE_DAYS = 2, 7


def freshness(s: Dict[str, Any]) -> Dict[str, Any]:
    today = server_today()
    end = s.get("data_end")
    run = s.get("run") or {}
    out: Dict[str, Any] = {"reference_date": today.isoformat(), "reference": "serveur", "data_end": end,
                           "age_days": None, "status": "sans_donnees", "model_trained_through": run.get("trained_through"),
                           "model_lag_days": None, "forecast_start": None}
    if not end:
        return out
    last = datetime.date.fromisoformat(str(end)[:10])
    age = (today - last).days
    out.update(age_days=age, forecast_start=(last + datetime.timedelta(days=1)).isoformat(),
               status="a_jour" if age <= FRESH_DAYS else "a_completer" if age <= STALE_DAYS else "ancienne")
    if run.get("trained_through"):
        out["model_lag_days"] = (last - datetime.date.fromisoformat(str(run["trained_through"])[:10])).days
    return out


def _store_codes(ctx: Ctx) -> List[str]:
    cfg = ctx.cfg
    if cfg is None or len(cfg.data.series_cols) < 2:
        return []
    return _cached(("stores", ctx.id, _state(ctx)),
                   lambda: sorted(history(ctx)[cfg.data.series_cols[0]].astype(str).unique().tolist()))


def store_search(ctx: Ctx, q: str = "", limit: int = 50) -> Dict[str, Any]:
    """M06-L03 : recherche dans TOUS les codes de magasin de l'espace (le résumé n'en publie que 2 000)."""
    codes = _store_codes(ctx)
    needle = (q or "").strip().casefold()
    hits = [c for c in codes if needle in c.casefold()] if needle else codes
    return {"query": q or "", "n_stores": len(codes), "n_matches": len(hits), "stores": hits[:limit],
            "partial": len(hits) > limit, "exact": bool(q) and q in set(codes)}


def _summary_static(ctx: Ctx) -> Dict[str, Any]:
    if ctx.cfg is None:
        return _summary_compute(ctx)
    return _cached(("summary", ctx.id, _state(ctx)), lambda: _summary_compute(ctx))


def _summary_compute(ctx: Ctx) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": ctx.id, "name": ctx.name, "kind": ctx.kind, "has_data": ctx.cfg is not None}
    if ctx.ws is not None:
        m = ctx.ws.meta
        out.update({k: m.get(k) for k in ("stats", "plan", "notes", "upload", "missing_days", "holidays", "sources")})
    if ctx.cfg is None:
        return out
    cfg = ctx.cfg
    out["known_future"] = cfg.data.known_future
    out["has_stock"] = bool(cfg.data.stock_col)
    out["excluded"] = [" / ".join(k) for k in cfg.data.excluded_keys()]
    out["unreliable_applied"] = len(cfg.data.unreliable_periods)
    sources = [cfg.data.source_path(split) for split in ("train", "validation", "test")]
    if ctx.kind == "demo" and not any(path.is_file() for path in sources):
        out.update(has_data=False, n_series=0, data_end=None, data_start=None, run=None)
        return clean(out)
    h = history(ctx)
    out["data_end"] = str(h[cfg.data.date_col].max().date())
    out["data_start"] = str(h[cfg.data.date_col].min().date())
    out["n_series"] = int(h.groupby(cfg.data.series_cols).ngroups)
    # M06-L02 : codes des magasins de l'historique, pour le périmètre partagé de l'interface (lecture seule,
    # bornée ; aucun calcul). Un espace sans colonne magasin n'a pas cette dimension.
    if len(cfg.data.series_cols) > 1:
        codes = sorted(h[cfg.data.series_cols[0]].astype(str).unique().tolist())
        out["n_stores"], out["stores"] = len(codes), codes[:STORES_MAX]
    else:
        out["n_stores"], out["stores"] = 0, []
    r, out["model_error"] = _run_or_error(ctx)
    if r:
        run_dir, run = r
        val = _json(run_dir / "validation_metrics.json").get(run["selected"])
        test = test_report(ctx, run["run_id"])
        out["run"] = {
            "id": run["run_id"], "selected": run["selected"], "stage": run.get("stage"),
            "created_at": run.get("created_at"), "trained_through": run.get("production_trained_through"),
            "horizon": run["spec"]["horizon"], "candidates": run["candidates"],
            "validation": _overall(val), "test": _overall(test["results"][run["selected"]]) if test else None,
        }
    else:
        out["run"] = None
    return clean(out)


# ---------------------------------------------------------------------------
# Tableau de bord
# ---------------------------------------------------------------------------
def _window_sum(h: pd.DataFrame, cfg: Config, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    D = cfg.data
    w = h[(h[D.date_col] >= start) & (h[D.date_col] <= end)]
    return w.groupby(_key(w, cfg))[D.target].sum(min_count=1)


def dashboard(ctx: Ctx, horizon: int = 7) -> Dict[str, Any]:
    return _cached(("dashboard", ctx.id, _state(ctx), int(horizon)), lambda: _dashboard(ctx, horizon))


def _dashboard(ctx: Ctx, horizon: int = 7) -> Dict[str, Any]:
    cfg = ctx.cfg
    D = cfg.data
    h = history(ctx)
    per, info, warns = base_forecast(ctx, horizon)
    last = h[D.date_col].max()
    first = last + pd.Timedelta(days=1)
    H = int(horizon)
    span = pd.Timedelta(days=H - 1)

    # KPIs — M04-L09 (ML-32) : jamais de total qui additionne des unités différentes
    mixed = _units_split(per, info)
    fut_units = None if mixed else float(per["pred"].sum())
    prev = _window_sum(h, cfg, last - span, last)
    ly = _window_sum(h, cfg, first - pd.Timedelta(days=364), first - pd.Timedelta(days=364) + span)
    kpi = {"horizon": H, "start": str(first.date()), "end": str((first + span).date()),
           "units": fut_units, "units_prev": float(prev.sum()) if len(prev) and not mixed else None,
           "units_ly": float(ly.sum()) if len(ly) and not mixed else None,
           "units_info": info.get("units"),
           # M04-L08 (ML-30) : un prix inconnu ne compte jamais pour 0 : total inconnu, somme connue publiée
           **_revenue_kpi(per),
           # M04-L06 : totaux partiels si des séries sont en abstention (jamais présentés comme complets)
           "totals": info.get("totals") or {"partial": False, "series_excluded": 0, "detail": None}}
    if "price" in h:
        wprev = h[(h[D.date_col] >= last - span) & (h[D.date_col] <= last)]
        sold = wprev[wprev[D.target].fillna(0) > 0]
        kpi["revenue_prev"] = (None if sold["price"].isna().any()
                               else float((sold[D.target] * sold["price"]).sum()))

    if mixed:
        kpi["units_by_unit"] = {
            str(u): {"forecast": _f(g["pred"].sum()),
                     "previous": _f(prev[prev.index.isin(set(g["series_key"]))].sum()) if len(prev) else None,
                     "last_year": _f(ly[ly.index.isin(set(g["series_key"]))].sum()) if len(ly) else None}
            for u, g in per.groupby("unit")}
        kpi["units_motif"] = (info.get("units") or {}).get("motif")

    # Série totale : 8 semaines de réel + prévision avec fourchette étalonnée DIRECTEMENT sur l'agrégat
    # (M04-L09, ML-37 : jamais tirée des erreurs du test ; jamais une somme de quantiles de séries)
    total = _total_chart(ctx, h, per, info, last) if not mixed else {
        "history": [], "forecast": [], "units_mixed": True, "band_source": None,
        "band_motif": "plusieurs unités : aucun total commun (voir les totaux par unité)",
        "evaluated_horizon": info.get("evaluated_horizon"),
        "partial": bool((info.get("totals") or {}).get("partial"))}
    if mixed:
        # M06-L03 : un total PAR UNITÉ (jamais additionné entre unités), pour un graphique consulté unité par unité ;
        # même calcul que le total unique, restreint aux séries prévues de l'unité (fourchette étalonnée de l'unité).
        total["by_unit"] = _total_by_unit(ctx, h, per, info, last)

    # Répartition par produit et par magasin. M06-L01 (UX-04) : avec plusieurs unités, une ligne par (élément, unité),
    # classée À L'INTÉRIEUR de chaque unité ; jamais de classement ni d'axe communs à des quantités incompatibles.
    single_unit = (str(per["unit"].dropna().iloc[0]) if "unit" in per and per["unit"].notna().any()
                   and per["unit"].dropna().nunique() == 1 else None)
    hwin = h[(h[D.date_col] >= last - span) & (h[D.date_col] <= last)]

    def breakdown(col: str, n: int = 12):
        if mixed:
            umap = per.drop_duplicates("series_key").set_index("series_key")["unit"]
            hw = hwin.assign(unit=_key(hwin, cfg).map(umap).fillna("inconnue"))
            f = per.assign(unit=per["unit"].fillna("inconnue")).groupby([col, "unit"])["pred"].sum()
            p = hw.groupby([col, "unit"])[D.target].sum()
            df = pd.DataFrame({"forecast": f, "previous": p}).fillna(0)
            rows, others = [], {}
            for u, g in df.groupby(level=1, sort=True):
                g = g.sort_values("forecast", ascending=False)
                rows += [{"name": str(k[0]), "unit": str(u), "forecast": _f(r.forecast), "previous": _f(r.previous),
                          "delta_pct": _f((r.forecast - r.previous) / r.previous) if r.previous > 0 else None}
                         for k, r in g.head(n).iterrows()]
                if len(g) > n:
                    others[str(u)] = _f(g["forecast"].iloc[n:].sum())
            return {"rows": rows, "others": None, "others_by_unit": others or None, "n": int(len(df)), "by_unit": True}
        f = per.groupby(col)["pred"].sum()
        p = hwin.groupby(col)[D.target].sum()
        df = pd.DataFrame({"forecast": f, "previous": p}).fillna(0).sort_values("forecast", ascending=False)
        rows = [{"name": str(k), "unit": single_unit, "forecast": _f(r.forecast), "previous": _f(r.previous),
                 "delta_pct": _f((r.forecast - r.previous) / r.previous) if r.previous > 0 else None}
                for k, r in df.head(n).iterrows()]
        return {"rows": rows, "others": _f(df["forecast"].iloc[n:].sum()), "n": int(len(df)), "by_unit": False}

    # Plus fortes variations attendues (séries d'un volume significatif). M06-L01 (UX-04) : avec plusieurs unités,
    # le seuil de volume est calculé par unité et le classement se fait sur la variation RELATIVE (sans dimension),
    # jamais sur un écart en quantités d'unités différentes ; l'unité de chaque ligne est publiée.
    f7 = per.groupby("series_key")["pred"].sum()
    mv = pd.DataFrame({"forecast": f7, "previous": prev}).dropna()
    if "unit" in per:
        mv["unit"] = per.drop_duplicates("series_key").set_index("series_key")["unit"].reindex(mv.index)
    else:
        mv["unit"] = None
    if mixed:
        q25 = mv.groupby(mv["unit"].fillna("inconnue"))["previous"].transform(lambda x: x.quantile(0.25))
        mv = mv[mv["previous"] >= q25]
    else:
        mv = mv[mv["previous"] >= mv["previous"].quantile(0.25)]
    mv["delta"] = mv["forecast"] - mv["previous"]
    mv["delta_pct"] = mv["delta"] / mv["previous"].replace(0, np.nan)
    rank = "delta_pct" if mixed else "delta"

    def movers(df):
        return [{"series": k, "unit": (None if pd.isna(r.unit) else str(r.unit)), "forecast": _f(r.forecast),
                 "previous": _f(r.previous), "delta": _f(r.delta), "delta_pct": _f(r.delta_pct)}
                for k, r in df.iterrows()]

    prof = extras(ctx)["profiles"]
    test = test_report(ctx, run_dir_id(ctx))
    an = (test or {}).get("analysis", {})
    return {"kpi": kpi, "total": total,
            "profiles": prof["summary"] if prof else None,
            "store_total": clean(an.get("store_total")), "by_profile": clean(an.get("by_profile")),
            "by_product": breakdown(D.series_cols[-1]), "by_store": breakdown(D.series_cols[0]),
            "movers_up": movers(mv.sort_values(rank, ascending=False).head(6)),
            "movers_down": movers(mv.sort_values(rank).head(6)), "movers_rank": rank,
            "alerts": _with_partial_alert(alerts(ctx, warns), info), "data_end": str(last.date())}


def _total_chart(ctx: Ctx, h: pd.DataFrame, per: pd.DataFrame, info: Dict[str, Any], last) -> Dict[str, Any]:
    cfg = ctx.cfg
    D = cfg.data
    past = h[h[D.date_col] > last - pd.Timedelta(days=56)].groupby(D.date_col)[D.target].sum(min_count=1)
    day = per.groupby(D.date_col).agg(pred=("pred", "sum"), hmax=("h", "max"))
    cm = closed_of(per)                    # ML-55 : jour où tous les magasins prévus sont fermés → total certain 0
    day_closed = (per.assign(_c=cm).groupby(D.date_col)["_c"].all().reindex(day.index).to_numpy(bool)
                  if cm is not None else np.zeros(len(day), bool))
    q = extras(ctx)["quantiles"] or {}
    agg = (q.get("aggregates") or {}).get("entreprise_jour") or {}
    unit = str(per["unit"].iloc[0]) if "unit" in per and len(per) else "inconnue"
    table = agg.get(unit) or (agg.get("inconnue") if len(agg) == 1 else None)
    lo = hi = np.full(len(day), np.nan)
    motif = None
    if not q:
        motif = "fourchette non étalonnée pour ce modèle"
    elif q.get("method") not in uncertainty.CALIBRATED or "aggregates" not in q:
        motif = "fourchette du total non étalonnée pour ce modèle (entraîné avant M04-L09)"
    elif not table:
        motif = "fourchette du total non étalonnée (étalonnage du total en abstention)"
    else:
        qq = uncertainty.quantiles(table, day["pred"].to_numpy(float))
        lo, hi = qq.get(0.1, lo), qq.get(0.9, hi)
        hz = _calibrated_horizon(ctx, (q.get("day") or {}))
        if hz:
            beyond = day["hmax"].to_numpy(float) > hz
            lo, hi = np.where(beyond, np.nan, lo), np.where(beyond, np.nan, hi)
        lo, hi = np.where(day_closed, 0.0, lo), np.where(day_closed, 0.0, hi)
        if np.isnan(lo).all():
            motif = "fourchette du total non étalonnée (effectif d'étalonnage insuffisant au niveau entreprise)"
    return {"history": [[str(d.date()), _f(v)] for d, v in past.items()],
            "forecast": [[str(d.date()), _f(r.pred), _f(lo[i]), _f(hi[i])]
                         for i, (d, r) in enumerate(day.iterrows())],
            "band_source": "validation (bloc d'étalonnage), erreurs du total" if motif is None else None,
            "band_motif": motif, "evaluated_horizon": info.get("evaluated_horizon"),
            "partial": bool((info.get("totals") or {}).get("partial"))}


def _total_by_unit(ctx: Ctx, h: pd.DataFrame, per: pd.DataFrame, info: Dict[str, Any], last) -> Dict[str, Any]:
    cfg = ctx.cfg
    u_of = per.assign(unit=per["unit"].fillna("inconnue")).drop_duplicates("series_key").set_index("series_key")["unit"]
    hk = _key(h, cfg).map(u_of)          # NaN pour une série sans prévision (abstention) : jamais rangée dans une unité
    out: Dict[str, Any] = {}
    for u, g in per.assign(unit=per["unit"].fillna("inconnue")).groupby("unit", sort=True):
        out[str(u)] = _total_chart(ctx, h[(hk == u).to_numpy()], g, info, last)
    return out


def _with_partial_alert(out: List[Dict[str, str]], info: Dict[str, Any]) -> List[Dict[str, str]]:
    """M04-L06 : des séries sans prévision (abstention) rendent les totaux partiels ; on le dit."""
    t = info.get("totals") or {}
    if not t.get("partial"):
        return out
    n = int(t.get("series_excluded") or 0)
    extra = {"level": "warning", "category": 3, "title": "Totaux partiels",
             "detail": f"{_int_fr(n)} produit(s) ou magasin(s) n'ont pas assez d'historique, ni de référence "
                       "comparable, pour être prévus : ils ne sont pas comptés dans les totaux affichés.",
             "expert": "Séries en abstention : " + ", ".join(map(str, (info.get("abstained_series") or [])[:20]))}
    rank = {"critical": 0, "serious": 1, "warning": 2, "info": 3}
    return sorted([extra, *out], key=lambda a: (a.get("category", 5), rank.get(a["level"], 4)))


def _plan_alerts(ctx: Ctx, warns: List[str]) -> List[Dict[str, str]]:
    can = plannable(ctx)
    if not can:
        return []
    what = " et ".join(x for x in ("vos promotions" if "on_promo" in can else "",
                                   "vos prix" if "price" in can else "") if x)
    ps = plan_summary(ctx)
    a = ps.get("applied")
    if a:
        end = pd.Timestamp(a["period"][1]).strftime("%d/%m/%Y")
        if not ps["model_uses_plan"]:
            return [{"level": "warning", "title": "Votre plan n'est pas pris en compte",
                     "detail": "La méthode de prévision en service a été retenue parce qu'elle était la plus juste "
                               "lors de nos vérifications, mais elle ne tient pas compte des promotions ni des prix. "
                               "Votre plan est conservé : il servira dès qu'une mise à jour retiendra une méthode "
                               "qui sait l'utiliser.",
                     "expert": f"Modèle en service : {ps['model']} (n'utilise pas les variables connues à "
                               "l'avance)."}]
        bits = []
        if a["promo_days"]:
            bits.append(f"{_int_fr(a['promo_products'])} produit(s) en promotion")
        if a["price_days"]:
            bits.append(f"des prix fixés pour {_int_fr(a['price_products'])} produit(s)")
        return [{"level": "info", "title": "Votre plan est appliqué",
                 "detail": "Les prévisions tiennent compte de votre plan (" + " ; ".join(bits) + f") jusqu'au {end}. "
                           "Pour les autres produits et au-delà : prix actuels, sans promotion."}]
    if not any("plan futur" in w.lower() for w in warns):
        return []
    m = ps.get("measured")
    if m and m["without_plan"]["weekly_WAPE"] is not None and m["with_plan"]["weekly_WAPE"] is not None \
            and m["without_plan"]["weekly_WAPE"] > 1.1 * m["with_plan"]["weekly_WAPE"]:
        return [{"level": "warning", "title": "Sans vos promotions à venir, les prévisions sont moins justes",
                 "detail": f"Vérifié sur vos derniers mois : l'écart sur une semaine est de ± "
                           f"{_pct_fr(m['with_plan']['weekly_WAPE'], 0)} au mieux quand vos promotions sont connues à l'avance, mais de ± "
                           f"{_pct_fr(m['without_plan']['weekly_WAPE'], 0)} sans elles (prévisions trop basses). "
                           + (f"Déposez {what} à venir (menu Données, « Promotions et prix à venir »)."
                              if ps["editable"] else "Créez un espace pour déposer vos promotions à venir."),
                 "expert": f"WAPE test avec valeurs réelles {m['with_plan']['WAPE']:.4f}, avec valeurs par défaut "
                           f"de la production {m['without_plan']['WAPE']:.4f} ; biais "
                           f"{m['with_plan']['bias_pct']:+.1%} → {m['without_plan']['bias_pct']:+.1%}."}]
    return [{"level": "info", "title": "Prix actuels, sans promotion",
             "detail": "Nous supposons que vos prix restent les mêmes et qu'il n'y a pas de promotion. "
                       + (f"Déposez {what} à venir (menu Données, « Promotions et prix à venir ») : les prévisions des "
                          "jours concernés seront plus justes. " if ps["editable"] else "")
                       + "Pour tester une promotion ou un prix sur un produit, ouvrez-le."}]


def alerts(ctx: Ctx, warns: List[str]) -> List[Dict[str, str]]:
    """Points d'attention rédigés pour un responsable de magasin (sans jargon)."""
    out: List[Dict[str, str]] = []
    s = summary(ctx)
    end = pd.Timestamp(s["data_end"])
    age = (pd.Timestamp(server_today()) - end).days
    stale = age > STALE_DAYS
    if stale:
        start = end + pd.Timedelta(days=1)
        out.append({"level": "serious" if age > 28 else "warning", "category": 1,
                    "title": f"Vos ventes s'arrêtent au {end:%d/%m/%Y}",
                    "detail": f"La dernière vente connue date d'il y a {_int_fr(age)} jours : les prévisions affichées "
                              f"commencent le {start:%d/%m/%Y}, une période "
                              + ("déjà entièrement passée" if age > 28 else "déjà en partie passée")
                              + ". Importez vos ventes récentes pour que les prévisions portent sur les jours à venir."})
    run = s.get("run")
    if run and run.get("trained_through") and run["trained_through"] < s["data_end"]:
        seen = pd.Timestamp(run["trained_through"])
        lag = (end - seen).days
        out.append({"level": "warning", "category": 2, "title": "De nouvelles ventes n'ont pas encore été prises en compte",
                    "detail": f"Le modèle a appris jusqu'au {seen:%d/%m/%Y} : {_int_fr(lag)} jour{'s' if lag > 1 else ''} "
                              "de ventes publiées ne sont pas encore vus. Mettez à jour les prévisions (menu Fiabilité) "
                              "pour qu'elles en tiennent compte."})
    elif run:
        # M04-L10 : correction ou retour à une autre version à date égale — le modèle n'a pas vu les données publiées
        cur, st = dataset_pointer(ctx)
        rv = (get_run(ctx) or (None, {}))[1].get("dataset_version_id")
        if st == "illisible" or (cur and rv and cur != rv):
            out.append({"level": "warning", "category": 2, "title": "Vos données ont changé depuis la préparation des prévisions",
                        "detail": "Une correction ou un retour à une autre version des données a été publié : les "
                                  "prévisions affichées viennent d'un modèle appris sur l'ancienne version. Mettez-les "
                                  "à jour (menu Fiabilité).",
                        "expert": f"Version du modèle : {rv or 'inconnue'} ; version publiée : "
                                  f"{cur or 'pointeur illisible'}."})
    if run and run.get("test"):
        w = run["test"]["WAPE"]
        wk = run["test"].get("weekly_WAPE")
        if w is not None and w >= 1:
            b = run["test"].get("bias_pct")
            totals = (f"Sur la semaine, l'écart moyen est de {_pct_fr(wk, 0)} : raisonnez sur les totaux. "
                      if wk is not None else "Raisonnez sur les totaux de la semaine. ")
            if stale:
                totals = "Importez d'abord vos ventes récentes : la période prévue est déjà passée. "
            tech = f"WAPE test jour × série = {w:.2f} ≥ 1,00 (prévision nulle)"
            tech += f" ; WAPE hebdomadaire = {wk:.2f}" if wk is not None else ""
            tech += f" ; biais = {b:+.1%}" if b is not None else ""
            out.append({"level": "critical", "category": 4,
                        "title": "Produit par produit et jour par jour, vos ventes sont trop irrégulières",
                        "detail": "À ce niveau de détail, prévoir « aucune vente » se tromperait autant que nos "
                                  "prévisions. " + totals + "C'est fréquent pour des ventes rares et par grosses "
                                  "quantités (grossiste, commandes).",
                        "expert": tech + ". Lire les totaux hebdomadaires et leurs quantiles (90 % nominal, "
                                  "étalonnage commun sur la validation)."})
        elif w is not None and w > 0.3:
            fl = (test_report(ctx, run_dir_id(ctx)) or {}).get("analysis", {}).get("noise_floor")
            advice = (" Importez d'abord vos ventes récentes : la période prévue est déjà passée." if stale else
                      " Raisonnez plutôt sur le total de la semaine (et sur sa fourchette lorsqu'elle est affichée).")
            item = {"level": "serious", "category": 4, "title": "Prévisions au jour le jour peu précises",
                    "detail": f"Jour par jour, nos prévisions s'écartent en moyenne de {_pct_fr(w, 0)} du réel." + advice}
            if fl and fl.get("WAPE") is not None and fl["WAPE"] >= 0.8 * w:
                # l'écart vient surtout du hasard des achats, pas d'un défaut du modèle
                per_day = f"{fl['mean_per_day']:.1f}".replace(".", ",")
                item.update(level="info", title="Écart au jour le jour : surtout dû au hasard des achats",
                            detail=(f"Jour par jour, nos prévisions s'écartent en moyenne de {_pct_fr(w, 0)} du réel. "
                                    f"Avec environ {per_day} ventes par jour et par produit, "
                                    f"même une prévision parfaite de la demande s'écarterait d'environ "
                                    f"{_pct_fr(fl['WAPE'], 0)} : le hasard des achats d'un jour ne se prévoit pas. "
                                    "Sur la semaine, ces hasards se compensent en partie." + advice),
                            expert=(f"WAPE test {w:.3f} ; plancher Poisson (prévision = demande moyenne) "
                                    f"{fl['WAPE']:.3f} au jour, {fl['weekly_WAPE']:.3f} sur 7 jours. "
                                    "Borne basse : une demande plus dispersée que Poisson relève le plancher."))
            out.append(item)
        st = (test_report(ctx, run_dir_id(ctx)) or {}).get("analysis", {}).get("store_total")
        if w is not None and w > 0.3 and st and st.get("WAPE") is not None and st["WAPE"] < 0.5 * w:
            out.append({"level": "info", "title": "Le total du magasin est bien plus fiable",
                        "detail": f"Tous produits confondus, l'écart n'est que de {_pct_fr(st['WAPE'], 0)} par jour"
                                  + (f" et {_pct_fr(st['weekly_WAPE'], 0)} sur la semaine"
                                     if st.get("weekly_WAPE") is not None else "") + ".",
                        "expert": f"WAPE du total magasin (somme des produits) : jour {st['WAPE']:.3f}, "
                                  f"semaine {st.get('weekly_WAPE') or float('nan'):.3f}."})
        b = run["test"].get("bias_pct")
        if b is not None and abs(b) > 0.05:
            if b < 0:
                out.append({"level": "warning", "category": 3, "title": "Nos prévisions sont un peu basses",
                            "detail": f"Elles ont été en moyenne {_pct_fr(-b)} sous les ventes réelles : "
                                      "tenez-en compte avant de décider de vos commandes (stock présent, commandes en "
                                      "cours et délais ne sont pas connus d'Horizon)."})
            else:
                out.append({"level": "warning", "category": 3, "title": "Nos prévisions sont un peu hautes",
                            "detail": f"Elles ont été en moyenne {_pct_fr(b)} au-dessus des ventes réelles : "
                                      "tenez-en compte avant de décider de vos commandes."})
    if s.get("excluded"):
        n = len(s["excluded"])
        out.append({"level": "info", "title": f"{n} produit(s) mis de côté" if n > 1 else "1 produit mis de côté",
                    "detail": "Leurs chiffres semblaient anormaux : nous ne les prévoyons pas de façon fiable. "
                              "Vous pouvez revoir ce choix dans Données."})
    if s.get("unreliable_applied"):
        n = s["unreliable_applied"]
        if n > 1:
            detail = f"{_int_fr(n)} périodes où les ventes n'avaient visiblement pas été enregistrées sont écartées"
        else:
            detail = "Une période où les ventes n'avaient visiblement pas été enregistrées est écartée"
        out.append({"level": "info", "title": "Des périodes sans enregistrement sont ignorées",
                    "detail": detail + " des calculs."})
    out += _plan_alerts(ctx, warns)
    tr = tracking(ctx)
    n = len(tr.get("weeks") or [])
    if tr.get("status") == "degraded":
        out.append({"level": "critical", "category": 3, "title": "Les prévisions se dégradent",
                    "detail": f"Sur les {n} semaine(s) vendue(s) depuis la mise en service, nos prévisions se "
                              "trompent nettement plus que lors de nos vérifications : "
                              + " ; ".join(tr.get("reasons", [])) + ". Mettez à jour les prévisions (menu Fiabilité).",
                    "expert": f"WAPE hebdo récente {tr.get('recent_weekly_WAPE', float('nan')):.3f} ; test : moyenne "
                              f"{tr['reference']['weekly_WAPE_mean']:.3f}, pire semaine "
                              f"{tr['reference']['weekly_WAPE_max']:.3f}." if tr.get("reference") else None})
    elif tr.get("status") == "watch":
        out.append({"level": "warning", "category": 4, "title": "Prévisions à surveiller",
                    "detail": "Depuis la mise en service : " + " ; ".join(tr.get("reasons", [])) + ". "
                              "Rien d'alarmant sur une seule semaine, mais une mise à jour peut aider."})
    elif tr.get("status") == "stable" and n >= trk.REFRESH_WEEKS:
        out.append({"level": "info", "title": "Prévisions stables, mise à jour conseillée",
                    "detail": f"{n} semaines de ventes depuis la mise en service, toujours conformes à nos "
                              "vérifications. Les intégrer garderait les prévisions à jour."})
    job = s.get("job")
    if job and job["state"] in ("running", "queued"):
        out.append({"level": "info", "title": "Mise à jour des prévisions en cours",
                    "detail": "Les prévisions affichées seront remplacées dès qu'elle sera terminée."})
    if job and job["state"] in ("failed", "stale"):
        out.append({"level": "critical", "category": 2, "title": "La dernière mise à jour des prévisions a échoué",
                    "detail": "Les prévisions affichées restent celles d'avant. Détail dans le menu Fiabilité."})
    # M06-L04 : ordre de lecture par nature (1 données inutilisables ou obsolètes, 2 action pour retrouver une situation
    # exploitable, 3 risques opérationnels, 4 limites de fiabilité, 5 informations), puis par gravité (tri stable)
    rank = {"critical": 0, "serious": 1, "warning": 2, "info": 3}
    for a in out:
        a.setdefault("category", 5 if a["level"] in ("info", "good") else 3)
    return sorted(out, key=lambda a: (a["category"], rank.get(a["level"], 4)))


def _int_fr(n) -> str:
    """Entier au format français : 3 406 (espace fine insécable)."""
    return f"{int(n):,}".replace(",", "\u202f")


def _pct_fr(x: float, digits: int = 1, signed: bool = False) -> str:
    """Pourcentage au format français : « −5,8 % »."""
    txt = f"{abs(x) * 100:.{digits}f}".replace(".", ",")
    sign = ("+" if x > 0 else "−" if x < 0 else "") if signed else ("−" if x < 0 else "")
    return f"{sign}{txt}\u202f%"


def clean(obj):
    """Remplace récursivement NaN / inf par None (JSON valide)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def _f(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) or np.isinf(x) else round(x, 3)


# ---------------------------------------------------------------------------
# Tableau des prévisions par série
# ---------------------------------------------------------------------------
def reliability(wape: Optional[float]) -> str:
    if wape is None:
        return "inconnue"
    # WAPE >= 1 : prévoir « zéro » partout ferait aussi bien (WAPE d'une prévision nulle = 1)
    return "bonne" if wape < 0.15 else "moyenne" if wape < 0.30 else "faible" if wape < 1 else "insuffisante"


def forecast_table(ctx: Ctx, horizon: int = 7) -> Dict[str, Any]:
    return _cached(("forecast_table", ctx.id, _state(ctx), int(horizon)), lambda: _forecast_table(ctx, horizon))


def _forecast_table(ctx: Ctx, horizon: int = 7) -> Dict[str, Any]:
    cfg = ctx.cfg
    D = cfg.data
    h = history(ctx)
    per, info, warns = base_forecast(ctx, horizon)
    _, run = get_run(ctx)
    last = h[D.date_col].max()
    H = int(horizon)
    prev = _window_sum(h, cfg, last - pd.Timedelta(days=H - 1), last)
    # M06-L08 (D-M06-81) : jours connus de la période précédente ; variation publiée seulement si elle est complète
    _w = h[(h[D.date_col] >= last - pd.Timedelta(days=H - 1)) & (h[D.date_col] <= last)]
    prev_obs = _w.groupby(_key(_w, cfg))[D.target].count()
    test = test_report(ctx, run["run_id"])
    by_series = {r["series_key"]: r for r in (test["analysis"]["by_series"] if test else [])}

    recent = h[h[D.date_col] > last - pd.Timedelta(days=28)]
    spark_hist = recent.pivot_table(index=_key(recent, cfg), columns=D.date_col, values=D.target, aggfunc="sum")
    spark_fc = per.pivot_table(index="series_key", columns=D.date_col, values="pred", aggfunc="sum")
    fsum = per.groupby("series_key")["pred"].sum()
    # M04-L08 (ML-30) : chiffre d'affaires d'une série inconnu (None) si un de ses jours n'a pas de prix
    rev = (per.groupby("series_key")["revenue_pred"].agg(lambda r: r.sum() if r.notna().all() else np.nan)
           if "revenue_pred" in per else None)
    first = per.drop_duplicates("series_key").set_index("series_key")

    # M06-L07 : méthodes de prévision de chaque série (modèle, repli, Z1, fermeture), pour filtrer et expliquer
    meth = per.groupby("series_key")["fallback_method"].agg(lambda m: sorted(set(map(str, m)))) \
        if "fallback_method" in per else None
    first7 = per[per["h"] <= 7].groupby("series_key")["pred"].sum()
    # profils et quantile 90 % des ventes sur 7 jours calculés une fois pour toutes les séries (et non ligne par ligne)
    ex = extras(ctx)
    prof_map = ex["profiles"]["series"] if ex["profiles"] else None
    qw = (ex["quantiles"] or {}).get("week")
    stock90 = {}
    if qw:
        keys = list(fsum.index)
        # M04-L09 (ML-33) : une série sans prévision sur les 7 premiers jours n'a pas de quantile 90 %
        w7 = first7.reindex(keys).to_numpy(float)
        try:
            stock90 = dict(zip(keys, uncertainty.quantile(qw, w7, 0.9)))
        except KeyError:
            stock90 = dict.fromkeys(keys, np.nan)
    pl = plan_frame(ctx)
    planned = {}
    if pl is not None:
        w = pl[(pl["date"] > last) & (pl["date"] <= last + pd.Timedelta(days=H))]
        w = w.assign(series_key=_key(w, cfg))
        planned = {"promo": w[w["on_promo"].fillna(0) > 0].groupby("series_key").size().to_dict(),
                   "price": w[w["price"].notna()].groupby("series_key").size().to_dict()}
    rows = []
    for k, f in fsum.items():
        p = prev.get(k)
        t = by_series.get(k, {})
        w = t.get("WAPE")
        ww = t.get("weekly_WAPE")
        prof = (prof_map.get(k) or "new") if prof_map is not None else None
        rows.append({
            "key": k, "store": first.at[k, D.series_cols[0]], "product": first.at[k, D.series_cols[-1]],
            "forecast": _f(f), "previous": _f(p), "revenue": _f(rev[k]) if rev is not None else None,
            "delta_pct": (_f((f - p) / p) if p and p > 0 else None) if int(prev_obs.get(k, 0)) == H else None,
            "previous_days": int(prev_obs.get(k, 0)),
            "delta_pct_available": (_f((f - p) / p) if p and p > 0 else None) if int(prev_obs.get(k, 0)) < H else None,
            "wape": _f(w), "bias": _f(t.get("bias_pct")), "reliability": reliability(_f(w)),
            "weekly_wape": _f(ww), "reliability_week": reliability(_f(ww)) if ww is not None else None,
            "profile": prof, "read_weekly": bool(prof and prof not in DAILY_OK),
            "stock_90": _f(float(stock90[k])) if qw else None,
            "unit": (str(first.at[k, "unit"]) if "unit" in first.columns else None),       # M04-L09 (ML-32)
            "currency": (currency_code(first.at[k, "currency"]) if "currency" in first.columns
                         else None),                                          # M04-L10 (ML-38, ML-42)
            "plan_promo_days": int(planned.get("promo", {}).get(k, 0)) if planned else 0,
            "plan_price_days": int(planned.get("price", {}).get(k, 0)) if planned else 0,
            "spark": [_f(v) for v in (spark_hist.loc[k].tolist() if k in spark_hist.index else [])],
            "spark_fc": [_f(v) for v in spark_fc.loc[k].tolist()],
            "methods": meth[k] if meth is not None else None,
        })
    return {"horizon": H, "start": str((last + pd.Timedelta(days=1)).date()),
            "rows": rows, "warnings": warns, "evaluated_horizon": info.get("evaluated_horizon"),
            # M06-L07 : séries en abstention (aucune prévision, jamais un zéro), publiées à part du tableau
            "abstained": list(info.get("abstained_series") or []),
            "stock_90_meaning": STOCK_90_MEANING}


def export_csv(ctx: Ctx, horizon: int = 7, keep=None) -> str:
    """`keep` (M06-L10-F) : filtre descriptif par classification sur le code produit ; aucune prévision modifiée."""
    per, info, _ = base_forecast(ctx, horizon)
    D = ctx.cfg.data
    out = per.copy()
    if keep is not None:
        out = out[keep(out[D.series_cols[-1]].to_numpy())]
    # M04-L09 : intervalles étalonnés (vides si non étalonnés : jamais 0, jamais tirés du test) ; médiane à côté
    # de la prévision ponctuelle ; unité de la série
    q = day_quantiles(ctx, out["pred"].to_numpy(float), out["h"].to_numpy(float), closed_of(out))
    nan = np.full(len(out), np.nan)
    for name, a in (("bas_95", 0.025), ("bas_80", 0.1), ("mediane", 0.5), ("haut_80", 0.9), ("haut_95", 0.975)):
        out[name] = q.get(a, nan)
    out["fourchette"] = np.where(np.isnan(out["bas_80"].to_numpy(float)) | np.isnan(out["haut_80"].to_numpy(float)),
                                 "non étalonnée", "étalonnée (validation)")
    cols = [D.date_col, *D.series_cols, "h", "pred", "mediane", "bas_80", "haut_80", "bas_95", "haut_95",
            "fourchette"] + [c for c in ("unit", "price", "on_promo", "revenue_pred", "currency") if c in out]
    out = out[cols].rename(columns={"pred": "quantite_prevue", "revenue_pred": "ca_prevu", "unit": "unite",
                                    "currency": "devise"})
    out[D.date_col] = pd.to_datetime(out[D.date_col]).dt.strftime("%Y-%m-%d")
    Hev = info.get("evaluated_horizon")             # M04-L01 : au-delà, « non évalué » (prévision conservée)
    out["evaluation"] = np.where(out["h"] <= Hev, "évalué", "non évalué") if Hev else "non évalué"
    buf = io.StringIO()
    out.round(3).to_csv(buf, index=False, sep=";", decimal=",", quoting=csv.QUOTE_MINIMAL)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fichier de l'entreprise complété avec nos prévisions — src/workspace/fill.py
# ---------------------------------------------------------------------------
def fill_context(ctx: Ctx) -> Dict[str, Any]:
    """Ce dont le remplissage a besoin : séries connues, fin des ventes, unités entières ou non,
    et la prévision (plan des promotions compris) pour les H prochains jours."""
    D = ctx.cfg.data
    h = history(ctx)
    sc, pc = D.series_cols[0], D.series_cols[-1]
    one = len(D.series_cols) == 1
    y = pd.to_numeric(h[D.target], errors="coerce").dropna()

    def forecast(H: int) -> pd.DataFrame:
        Hc = LONGEST if H <= LONGEST else min(MAX_FILL_DAYS, 7 * math.ceil(H / 7))   # même cache que l'interface
        per, _, _ = base_forecast(ctx, Hc)
        return pd.DataFrame({"store": "" if one else per[sc].astype(str), "product": per[pc].astype(str),
                             "h": per["h"].astype(int), "pred": per["pred"].astype(float)})

    series = h[[sc, pc]].drop_duplicates().astype(str).rename(columns={sc: "store", pc: "product"})
    if one:
        series["store"] = ""
    return {"forecast": forecast, "data_end": h[D.date_col].max(),
            "stores": [] if one else sorted(series["store"].unique()), "products": sorted(series["product"].unique()),
            "integer": bool(len(y) and np.allclose(y % 1, 0)), "series": series.sort_values(["store", "product"])}


# ---------------------------------------------------------------------------
# Détail d'une série et simulation (plan prix / promo)
# ---------------------------------------------------------------------------
def _series_history(ctx: Ctx, store: str, product: str) -> pd.DataFrame:
    D = ctx.cfg.data
    h = history(ctx)
    s = h[(h[D.series_cols[0]] == str(store)) & (h[D.series_cols[-1]] == str(product))]
    if s.empty:
        raise KeyError(f"Série inconnue : {store} / {product}")
    return s


def _plan_days(ctx: Ctx, store: str, product: str, last) -> int:
    pl = plan_frame(ctx)
    if pl is None:
        return 0
    m = (pl["store_id"] == store) & (pl["product_id"] == product) & (pl["date"] > last)
    return int(m.sum())


def series_detail(ctx: Ctx, store: str, product: str, horizon: int = 7,
                  plan: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    cfg = ctx.cfg
    D = cfg.data
    s = _series_history(ctx, store, product)
    run_dir, run = get_run(ctx)
    key = f"{store} / {product}"
    if plan:
        fut = pd.DataFrame(plan)
        fut[D.date_col] = pd.to_datetime(fut.pop("date"))
        fut[D.series_cols[0]], fut[D.series_cols[-1]] = str(store), str(product)
        model = _model(run_dir, run)
        res = forecast(s, int(horizon), fut, cfg=cfg, model=model, run=run)
        per = res.per_series.rename(columns={f"{D.target}_pred": "pred"})
        warns = list(res.warnings)
        # M04-L07 : aucun modèle n'est privilégié ; si le modèle retenu ignore les variables planifiées, le plan
        # simulé est sans effet — dit explicitement, jamais un « effet nul » présenté comme une mesure.
        plan_used = bool(getattr(model, "uses_planned_variables", False))
        if not plan_used:
            warns.append(f"Le modèle retenu ({run['selected']}) n'utilise pas les promotions ni les autres variables "
                         "planifiées : le plan simulé ne change pas cette prévision. Ce n'est pas une mesure de "
                         "l'effet de la promotion.")
    else:
        plan_used = None
        allp, _, warns = base_forecast(ctx, horizon)
        per = allp[allp["series_key"] == key]
    per = per.sort_values(D.date_col)
    lo, hi = day_band(ctx, key, per["pred"], per["h"], closed_of(per))
    w7 = per.loc[per["h"] <= 7, "pred"]
    # M06-L01 (UX-01) : état réel de la fourchette (niveau nominal, étalonnage, couverture observée, motif)
    qt = extras(ctx)["quantiles"]
    qday = (qt or {}).get("day") or {}
    test = test_report(ctx, run["run_id"])
    band = band_state.summarize(lo, hi, per["h"].to_numpy(float), tables=qt,
                           calibrated=bool(qt) and qt.get("method") in uncertainty.CALIBRATED,
                           horizon=_calibrated_horizon(ctx, qday) if qday else None,
                           test_qc=((test or {}).get("analysis") or {}).get("quantile_coverage"),
                           run_id=run["run_id"])
    wq = week_quantiles(ctx, float(w7.sum()) if len(w7) == 7 and w7.notna().all() else None)
    prof = profile_of(ctx, key)
    last = s[D.date_col].max()
    past = s[s[D.date_col] > last - pd.Timedelta(days=120)]
    t = next((r for r in (test["analysis"]["by_series"] if test else []) if r["series_key"] == key), {})
    promo_pos = s.loc[s["on_promo"] > 0, "on_promo"] if "on_promo" in s else pd.Series(dtype=float)
    return {
        "key": key, "store": str(store), "product": str(product), "horizon": int(horizon),
        # M04-L10 (ML-38) : devise de la série (None = non précisée, affichée sans symbole)
        "currency": (currency_code(per["currency"].dropna().iloc[0])
                     if "currency" in per and per["currency"].notna().any() else None),
        # simulateur : seulement les variables planifiables ; le prix est toujours reporté (M04-L02, D-M04-21)
        "known_future": planned_columns(D), "carried_forward": carried_columns(D),
        "evaluated_horizon": run["spec"]["horizon"],
        # M06-L01 (UX-03) : unité de la série (None = non déclarée, jamais devinée)
        "unit": (str(per["unit"].dropna().iloc[0]) if "unit" in per and per["unit"].notna().any() else None),
        "band": band,
        "promo_level": 1.0 if promo_pos.empty or promo_pos.max() <= 1 else _f(promo_pos.median()),
        "history": [{"date": str(r[D.date_col].date()), "y": _f(r[D.target]),
                     "price": _f(r.get("price")), "promo": _f(r.get("on_promo"))} for _, r in past.iterrows()],
        "forecast": [{"date": str(pd.Timestamp(r[D.date_col]).date()), "h": int(r["h"]), "y": _f(r["pred"]),
                      "lo": _f(lo[i]), "hi": _f(hi[i]),
                      "price": _f(r.get("price")), "promo": _f(r.get("on_promo")),
                      "revenue": _f(r.get("revenue_pred")),
                      # ML-55 : jour fermé déclaré (prévision nulle, motif « fermeture »)
                      "closed": r.get("fallback_method") == "fermeture"} for i, (_, r) in enumerate(per.iterrows())],
        "week": {"pred": _f(per.loc[per["h"] <= 7, "pred"].sum()), **({k: _f(v) for k, v in wq.items()} if wq else {}),
                 "meaning": STOCK_90_MEANING},
        "profile": prof, "read_weekly": bool(prof and prof not in DAILY_OK),
        "plan_days": _plan_days(ctx, str(store), str(product), last),
        "test": {"wape": _f(t.get("WAPE")), "bias": _f(t.get("bias_pct")), "mae": _f(t.get("MAE")),
                 "weekly_wape": _f(t.get("weekly_WAPE")),
                 "reliability": reliability(_f(t.get("WAPE"))),
                 "reliability_week": reliability(_f(t.get("weekly_WAPE"))) if t.get("weekly_WAPE") is not None
                 else None},
        "warnings": warns,
        "plan_used": plan_used,
    }


# ---------------------------------------------------------------------------
# Suivi dans le temps (modèle en service rejoué sur les ventes arrivées après son entraînement)
# ---------------------------------------------------------------------------
_tracking_jobs: Dict[str, threading.Thread] = {}


def _data_key(ctx: Ctx, data_end: str, run_dir: Optional[Path] = None) -> str:
    files = [ctx.cfg.data.source_path(s) for s in ("train", "validation", "test")]
    key = f"{data_end}|" + "|".join(str(p.stat().st_mtime_ns) if p.exists() else "0" for p in files)
    if run_dir is not None:                 # M04-L13 : une nouvelle émission journalisée relance le suivi
        from src.evaluation import journal
        key += f"|j{len(journal.issues(run_dir))}"
    return key


def _compute_tracking(ctx: Ctx, run_dir: Path, run: Dict[str, Any], key: str, base: Dict[str, Any]) -> None:
    try:
        spec = FeatureSpec(**run["spec"])
        q = run_dir / "quantiles.json"
        tables = load_json(q) if q.exists() else None
        panel = load_sales(ctx.cfg).df
        from src.forecasting import calendar as cal_mod     # ML-55 : calendrier courant, comme en production
        res = trk.track(_model(run_dir, run), panel, spec, base["trained_through"], base["data_end"], tables,
                        calendar=cal_mod.from_config(ctx.cfg))
        # M04-L13 (ML-50) : une semaine dont la prévision a été ÉMISE est lue dans le journal (réels initiaux),
        # jamais reconstruite sur des données corrigées depuis ; les autres restent des rejeux, marqués
        version, _ = dataset_pointer(ctx)
        issued = trk.journal_weeks(run_dir, panel, ctx.cfg.data.target, base["data_end"], version, tables)
        weeks = trk.merge_weeks(res["weeks"], issued["weeks"])
        sources = {s: sum(1 for w in weeks if w.get("source") == s) for s in ("journal", "rejeu")}
        out = {**base, "weeks": weeks, **trk.status(weeks, base["reference"]), "key": key,
               "sources": sources, "issued": issued["weeks"], "journal_unreadable": issued["unreadable"],
               "computed_at": datetime.datetime.now().isoformat(timespec="seconds")}
    except Exception as e:                      # le suivi ne doit jamais casser l'application
        out = {**base, "status": "error", "error": str(e), "weeks": [], "key": key}
    save_json(run_dir / "tracking.json", out)
    invalidate(ctx.id)


def tracking(ctx: Ctx, wait: bool = False) -> Dict[str, Any]:
    """État du suivi. Le calcul (un backtest par semaine nouvelle) tourne en arrière-plan ;
    tant qu'il n'est pas fini, le statut vaut « computing ». Résultat enregistré dans le run."""
    r = get_run(ctx)
    if not r:
        return {"status": "none", "weeks": []}
    run_dir, run = r
    T = run.get("production_trained_through")
    data_end = summary(ctx).get("data_end")
    test = test_report(ctx, run["run_id"]) or {}
    ref = trk.reference(test.get("analysis", {}).get("by_origin", []),
                        test.get("results", {}).get(run["selected"], {}).get("overall", {}))
    base = {"trained_through": T, "data_end": data_end, "reference": ref, "horizon": run["spec"]["horizon"],
            "refresh_weeks": trk.REFRESH_WEEKS}
    if not T or not data_end:
        return {**base, "status": "none", "weeks": []}
    if not trk.origins_after(T, data_end, run["spec"]["horizon"]):
        nxt = pd.Timestamp(T) + pd.Timedelta(days=run["spec"]["horizon"])
        return {**base, "status": "none", "weeks": [], "first_week_complete_on": str(nxt.date())}
    key = _data_key(ctx, data_end, run_dir)
    path = run_dir / "tracking.json"
    if path.exists():
        saved = load_json(path)
        if saved.get("key") == key:
            return clean(saved)
    tid = f"{ctx.id}|{run['run_id']}|{key}"
    with _lock:
        th = _tracking_jobs.get(tid)
        if th is None:
            th = threading.Thread(target=_compute_tracking, args=(ctx, run_dir, run, key, base), daemon=True)
            _tracking_jobs[tid] = th
            th.start()
    if wait:
        th.join()
        return tracking(ctx)
    return {**base, "status": "computing", "weeks": []}


# ---------------------------------------------------------------------------
# Performance des modèles
# ---------------------------------------------------------------------------
def dataset_pointer(ctx: Ctx) -> Tuple[Optional[str], str]:
    """Version de données publiée de l'espace : (identifiant ou None, "ok" | "non_versionne" | "illisible")."""
    if ctx.ws is None:
        return None, "non_versionne"
    from src.workspace import versions
    try:
        doc = versions.read_current(ctx.ws.path)
    except versions.VersionError:
        return None, "illisible"
    return (doc or {}).get("dataset_version_id"), ("ok" if doc else "non_versionne")


def explain(ctx: Ctx, run_id: Optional[str] = None) -> Dict[str, Any]:
    return _cached(("explain", ctx.id, _state(ctx), run_id), lambda: _explain(ctx, run_id))


def _explain(ctx: Ctx, run_id: Optional[str] = None) -> Dict[str, Any]:
    """M04-L10 : fiche explicative d'un run, lue dans ses artefacts (rien n'est recalculé)."""
    from src.serve import explain as ex
    r = get_run(ctx, run_id)
    if not r:
        raise KeyError("Aucun run")
    run_dir, run = r
    active = get_run(ctx)
    active_id = active[1].get("run_id") if active else None
    latest = latest_run(ctx)
    cur, status = dataset_pointer(ctx)
    try:
        ukf = uses_known_future(_model(run_dir, run))
    except Exception:                       # noqa: BLE001 — modèle illisible : usage des promotions inconnu, dit tel quel
        ukf = None
    info = None
    if active_id and run.get("run_id") == active_id:
        try:
            info = base_forecast(ctx, int(run["spec"]["horizon"]))[1]
        except Exception:                   # noqa: BLE001 — prévision indisponible : replis de production non publiés
            info = None
    plan = None
    try:
        ps = plan_summary(ctx)
        plan = {"applied": bool(ps.get("applied")), "model_uses_plan": ps.get("model_uses_plan")}
    except Exception:                       # noqa: BLE001 — pas de plan lisible : non publié
        plan = None
    return clean(ex.build(run_dir, run, test=test_report(ctx, run["run_id"]), active_id=active_id, latest=latest,
                          current_version=cur, current_status=status, data_end=summary(ctx).get("data_end"),
                          uses_known_future=ukf, plan=plan, forecast_info=info))


def performance(ctx: Ctx, run_id: Optional[str] = None) -> Dict[str, Any]:
    return _cached(("performance", ctx.id, _state(ctx), run_id), lambda: _performance(ctx, run_id))


def _performance(ctx: Ctx, run_id: Optional[str] = None) -> Dict[str, Any]:
    r = get_run(ctx, run_id)
    if not r:
        raise KeyError("Aucun run")
    run_dir, run = r
    val = _json(run_dir / "validation_metrics.json")
    sel = _json(run_dir / "selection.json")
    test = test_report(ctx, run["run_id"])
    periods = dict(run["periods"])
    to = run.get("test_origins") or []
    if "test" not in periods and to:
        # une origine est le dernier jour connu : la prévision couvre origine+1 … origine+H, bornée aux données
        # disponibles LORS de l'entraînement (des ventes importées depuis ne font pas partie du test)
        end = pd.Timestamp(max(to)) + pd.Timedelta(days=run["spec"]["horizon"])
        data_end = run.get("production_trained_through") or summary(ctx).get("data_end")
        if data_end:
            end = min(end, pd.Timestamp(data_end))
        periods["test"] = [str((pd.Timestamp(min(to)) + pd.Timedelta(days=1)).date()), str(end.date())]
    board = []
    for m in run["candidates"]:
        board.append({"model": m, "validation": _overall(val.get(m)),
                      "test": _overall(test["results"].get(m)) if test else None,
                      "seconds": val.get(m, {}).get("seconds"), "selected": m == run["selected"]})
    return clean({
        "run": {"id": run["run_id"], "created_at": run.get("created_at"), "stage": run.get("stage"),
                "periods": periods, "n_validation_origins": len(run.get("validation_origins", [])),
                "n_test_origins": len(run.get("test_origins", [])), "horizon": run["spec"]["horizon"],
                "selected": run["selected"]},
        "selection": sel, "leaderboard": board,
        "by_horizon": {m: val[m]["by_horizon"] for m in run["candidates"] if m in val},
        "test_analysis": test["analysis"] if test else None,
        "model_params": val.get(run["selected"], {}).get("model"),
        "quantiles": {k: v for k, v in (load_json(run_dir / "quantiles.json") if (run_dir / "quantiles.json").exists()
                                        else {}).items() if k in ("levels", "source", "method")} or None,
        "runs": [p.name for p in runs(ctx)][::-1],
    })


# ---------------------------------------------------------------------------
# Préparation en arrière-plan : les pages sont calculées avant qu'on les ouvre
# ---------------------------------------------------------------------------
_wake = threading.Event()
_keeper: Optional[threading.Thread] = None
KEEP_EVERY_S = 20


def warm(space_id: str, horizon: int = 7) -> None:
    """Calcule (ou vérifie, si rien n'a changé : quelques millisecondes) tout ce qu'affichent
    les pages d'un espace. Une erreur ne casse rien : la page l'affichera à sa visite."""
    ctx = get_ctx(space_id)
    if ctx.ws is not None and (ctx.ws.path / ".import-journal.json").exists():
        return                           # publication en cours : on préparera l'état final au tour suivant
    summary(ctx)
    if ctx.cfg is None or not _run_or_error(ctx)[0]:
        return
    steps = [lambda: dashboard(ctx, horizon), lambda: forecast_table(ctx, horizon),
             lambda: plan_summary(ctx), lambda: performance(ctx), lambda: tracking(ctx),
             # puis les autres horizons de l'interface (14 et 28 j découpés dans la prévision à 28 j)
             lambda: base_forecast(ctx, LONGEST)]
    for h in (14, LONGEST):
        steps += [lambda h=h: dashboard(ctx, h), lambda h=h: forecast_table(ctx, h)]
    for fn in steps:
        try:
            fn()
        except Exception as e:           # la visite affichera l'erreur
            logger.warning("préparation de %s : %s", space_id, e)


def _keep_loop() -> None:
    while True:
        for s in list_spaces():
            if s["kind"] == "workspace" and not s.get("has_data"):
                continue
            try:
                warm(s["id"])
            except Exception as e:       # un espace en erreur ne bloque pas les autres
                logger.warning("préparation de %s : %s", s["id"], e)
        _wake.wait(KEEP_EVERY_S)
        _wake.clear()


def start_keeper() -> None:
    """Lance (une fois) la préparation en arrière-plan de tous les espaces."""
    global _keeper
    with _lock:
        if _keeper is None or not _keeper.is_alive():
            _keeper = threading.Thread(target=_keep_loop, name="horizon-warm", daemon=True)
            _keeper.start()
