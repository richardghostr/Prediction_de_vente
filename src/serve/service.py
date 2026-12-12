"""Couche de services de l'application web : résolution des espaces, caches,
calculs du tableau de bord, des tableaux de prévision et des fourchettes.

Toutes les prévisions passent par `src.inference.predict.forecast` (chemin
unique). Rien n'est réentraîné ici ; aucune métrique n'est recalculée : elles
sont lues dans les runs et rapports produits par le pipeline.

Fourchette de prévision (80 %) : empirique. Pour le modèle retenu, on prend ses
erreurs réellement observées sur la période de test (à défaut : validation) :
- par série : quantiles 10 % / 90 % de l'erreur (réel − prévu), en unités ;
- pour le total : quantiles du rapport réel / prévu des totaux journaliers.
Au-delà de l'horizon évalué (prévision récursive), la fourchette est indicative.
"""
from __future__ import annotations

import csv
import datetime
import io
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.load import load_sales
from src.inference.predict import forecast
from src.models.registry import list_runs, load_json, load_model
from src.workspace.jobs import job_status
from src.workspace.store import Workspace, get_workspace, list_workspaces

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
    return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in files)


def invalidate(space_id: Optional[str] = None) -> None:
    with _lock:
        for k in list(_cache):
            if space_id is None or (isinstance(k, tuple) and space_id in k):
                _cache.pop(k, None)


def _cached(key, fn):
    with _lock:
        if key in _cache:
            return _cache[key]
    val = fn()
    with _lock:
        _cache[key] = val
        # garde-fou mémoire : on ne conserve que les 64 dernières entrées
        while len(_cache) > 64:
            _cache.pop(next(iter(_cache)))
    return val


# ---------------------------------------------------------------------------
# Données, runs, modèles
# ---------------------------------------------------------------------------
def history(ctx: Ctx) -> pd.DataFrame:
    cfg = ctx.cfg
    D = cfg.data

    def load():
        df = load_sales(cfg).df
        cols = [D.date_col, *D.series_cols, D.target, *D.known_future] + ([D.stock_col] if D.stock_col else [])
        df = df[[c for c in cols if c in df.columns]].copy()
        for c in D.series_cols:
            df[c] = df[c].astype(str)
        return df.reset_index(drop=True)
    return _cached(("hist", ctx.id, _stamp(ctx)), load)


def runs(ctx: Ctx) -> List[Path]:
    return list_runs(ctx.cfg) if ctx.cfg else []


def get_run(ctx: Ctx, run_id: Optional[str] = None) -> Optional[Tuple[Path, Dict[str, Any]]]:
    rs = runs(ctx)
    if run_id:
        rs = [r for r in rs if r.name == run_id]
    else:
        # modèle en service = dernier run passé en production (un run en cours ou
        # interrompu, seulement validé, ne remplace pas le modèle en service)
        rs = [r for r in rs if (r / "model_production.pkl").exists()] or rs
    if not rs:
        return None
    return rs[-1], load_json(rs[-1] / "run.json")


def _model(run_dir: Path, run: Dict[str, Any]):
    path = run_dir / "model_production.pkl"
    if not path.exists():
        path = run_dir / "candidates" / f"{run['selected']}.pkl"
    return _cached(("model", str(path), path.stat().st_mtime_ns), lambda: load_model(path))


def test_report(ctx: Ctx, run_id: str) -> Optional[Dict[str, Any]]:
    p = ctx.cfg.reports_dir / run_id / "metrics_test.json"
    return load_json(p) if p.exists() else None


def _key(df: pd.DataFrame, cfg: Config) -> pd.Series:
    return df[cfg.data.series_cols].astype(str).agg(" / ".join, axis=1)


# ---------------------------------------------------------------------------
# Prévision de référence (sans plan) + fourchettes
# ---------------------------------------------------------------------------
def base_forecast(ctx: Ctx, horizon: int = 7) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    run_dir, run = get_run(ctx)
    cfg = ctx.cfg

    def compute():
        res = forecast(history(ctx), horizon, cfg=cfg, model=_model(run_dir, run), run=run)
        per = res.per_series.rename(columns={f"{cfg.data.target}_pred": "pred"})
        for c in cfg.data.series_cols:
            per[c] = per[c].astype(str)
        per["series_key"] = _key(per, cfg)
        return per, res.model_info, res.warnings
    return _cached(("base", ctx.id, _stamp(ctx), run["run_id"], int(horizon)), compute)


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
        df = df[(df["model"] == run["selected"]) & df["y_true"].notna()]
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
    h = history(ctx)
    out["data_end"] = str(h[cfg.data.date_col].max().date())
    out["data_start"] = str(h[cfg.data.date_col].min().date())
    out["n_series"] = int(h.groupby(cfg.data.series_cols).ngroups)
    js = job_status(ctx.config_path)
    keys = ("id", "state", "step", "error", "run_id", "started_at", "finished_at", "resumed_from")
    out["job"] = {k: js.get(k) for k in keys} if js else None
    r = get_run(ctx)
    if r:
        run_dir, run = r
        val = load_json(run_dir / "validation_metrics.json").get(run["selected"])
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
    cfg = ctx.cfg
    D = cfg.data
    h = history(ctx)
    per, info, warns = base_forecast(ctx, horizon)
    b = bands(ctx)
    last = h[D.date_col].max()
    first = last + pd.Timedelta(days=1)
    H = int(horizon)
    span = pd.Timedelta(days=H - 1)

    # KPIs
    fut_units = float(per["pred"].sum())
    prev = _window_sum(h, cfg, last - span, last)
    ly = _window_sum(h, cfg, first - pd.Timedelta(days=364), first - pd.Timedelta(days=364) + span)
    kpi = {"horizon": H, "start": str(first.date()), "end": str((first + span).date()),
           "units": fut_units, "units_prev": float(prev.sum()) if len(prev) else None,
           "units_ly": float(ly.sum()) if len(ly) else None,
           "revenue": float(per["revenue_pred"].sum()) if "revenue_pred" in per else None}
    if "price" in h:
        wprev = h[(h[D.date_col] >= last - span) & (h[D.date_col] <= last)]
        kpi["revenue_prev"] = float((wprev[D.target] * wprev["price"]).sum())

    # Série totale : 8 semaines de réel + prévision avec fourchette
    past = h[h[D.date_col] > last - pd.Timedelta(days=56)].groupby(D.date_col)[D.target].sum(min_count=1)
    tot = per.groupby(D.date_col)["pred"].sum()
    lo_r, hi_r = b["total"]
    total = {"history": [[str(d.date()), _f(v)] for d, v in past.items()],
             "forecast": [[str(d.date()), _f(v), _f(v * lo_r), _f(v * hi_r)] for d, v in tot.items()],
             "band_source": b["source"], "evaluated_horizon": info.get("evaluated_horizon")}

    # Répartition par produit et par magasin
    def breakdown(col: str, n: int = 12):
        f = per.groupby(col)["pred"].sum()
        p = h[(h[D.date_col] >= last - span) & (h[D.date_col] <= last)].groupby(col)[D.target].sum()
        df = pd.DataFrame({"forecast": f, "previous": p}).fillna(0).sort_values("forecast", ascending=False)
        rows = [{"name": str(k), "forecast": _f(r.forecast), "previous": _f(r.previous),
                 "delta_pct": _f((r.forecast - r.previous) / r.previous) if r.previous > 0 else None}
                for k, r in df.head(n).iterrows()]
        return {"rows": rows, "others": _f(df["forecast"].iloc[n:].sum()), "n": int(len(df))}

    # Plus fortes variations attendues (séries d'un volume significatif)
    f7 = per.groupby("series_key")["pred"].sum()
    mv = pd.DataFrame({"forecast": f7, "previous": prev}).dropna()
    mv = mv[mv["previous"] >= mv["previous"].quantile(0.25)]
    mv["delta"] = mv["forecast"] - mv["previous"]
    mv["delta_pct"] = mv["delta"] / mv["previous"].replace(0, np.nan)

    def movers(df):
        return [{"series": k, "forecast": _f(r.forecast), "previous": _f(r.previous), "delta": _f(r.delta),
                 "delta_pct": _f(r.delta_pct)} for k, r in df.iterrows()]

    return {"kpi": kpi, "total": total,
            "by_product": breakdown(D.series_cols[-1]), "by_store": breakdown(D.series_cols[0]),
            "movers_up": movers(mv.sort_values("delta", ascending=False).head(6)),
            "movers_down": movers(mv.sort_values("delta").head(6)),
            "alerts": alerts(ctx, warns), "data_end": str(last.date())}


def alerts(ctx: Ctx, warns: List[str]) -> List[Dict[str, str]]:
    """Points d'attention rédigés pour un responsable de magasin (sans jargon)."""
    out: List[Dict[str, str]] = []
    s = summary(ctx)
    end = pd.Timestamp(s["data_end"])
    age = (pd.Timestamp(datetime.date.today()) - end).days
    if age > 7:
        out.append({"level": "warning", "title": f"Vos ventes s'arrêtent au {end:%d/%m/%Y}",
                    "detail": f"La dernière vente connue date d'il y a {_int_fr(age)} jours. "
                              "Importez vos ventes récentes pour que les prévisions portent sur les jours à venir."})
    run = s.get("run")
    if run and run.get("trained_through") and run["trained_through"] < s["data_end"]:
        out.append({"level": "warning", "title": "De nouvelles ventes n'ont pas encore été prises en compte",
                    "detail": "Mettez à jour les prévisions (menu Fiabilité) pour qu'elles en tiennent compte."})
    if run and run.get("test"):
        w = run["test"]["WAPE"]
        wk = run["test"].get("weekly_WAPE")
        if w is not None and w >= 1:
            b = run["test"].get("bias_pct")
            totals = (f"Fiez-vous aux totaux : sur la semaine, l'écart moyen est de {_pct_fr(wk, 0)}. "
                      if wk is not None else "Fiez-vous aux totaux de la semaine. ")
            tech = f"WAPE test jour × série = {w:.2f} ≥ 1,00 (prévision nulle)"
            tech += f" ; WAPE hebdomadaire = {wk:.2f}" if wk is not None else ""
            tech += f" ; biais = {b:+.1%}" if b is not None else ""
            out.append({"level": "critical",
                        "title": "Produit par produit et jour par jour, vos ventes sont trop irrégulières",
                        "detail": "À ce niveau de détail, prévoir « aucune vente » se tromperait autant que nos "
                                  "prévisions. " + totals + "C'est fréquent pour des ventes rares et par grosses "
                                  "quantités (grossiste, commandes).",
                        "expert": tech + ". Agréger (semaine, famille) ou prévoir des quantiles serait plus adapté."})
        elif w is not None and w > 0.3:
            out.append({"level": "serious", "title": "Prévisions au jour le jour peu précises",
                        "detail": f"Jour par jour, nos prévisions s'écartent en moyenne de {_pct_fr(w, 0)} du réel. "
                                  "Fiez-vous plutôt au total de la semaine."})
        b = run["test"].get("bias_pct")
        if b is not None and abs(b) > 0.05:
            if b < 0:
                out.append({"level": "warning", "title": "Nos prévisions sont un peu basses",
                            "detail": f"Elles ont été en moyenne {_pct_fr(-b)} sous les ventes réelles : "
                                      "prévoyez un peu plus de stock que la prévision."})
            else:
                out.append({"level": "warning", "title": "Nos prévisions sont un peu hautes",
                            "detail": f"Elles ont été en moyenne {_pct_fr(b)} au-dessus des ventes réelles : "
                                      "attention au surstock."})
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
    for w in warns:
        if "plan futur" in w.lower():
            out.append({"level": "info", "title": "Prix actuels, sans promotion",
                        "detail": "Nous supposons que vos prix restent les mêmes et qu'il n'y a pas de promotion. "
                                  "Pour tester une promotion ou un prix, ouvrez un produit."})
    job = s.get("job")
    if job and job["state"] in ("running", "queued"):
        out.append({"level": "info", "title": "Mise à jour des prévisions en cours",
                    "detail": "Les prévisions affichées seront remplacées dès qu'elle sera terminée."})
    if job and job["state"] in ("failed", "stale"):
        out.append({"level": "critical", "title": "La dernière mise à jour des prévisions a échoué",
                    "detail": "Les prévisions affichées restent celles d'avant. Détail dans le menu Fiabilité."})
    return out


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
    cfg = ctx.cfg
    D = cfg.data
    h = history(ctx)
    per, info, warns = base_forecast(ctx, horizon)
    _, run = get_run(ctx)
    last = h[D.date_col].max()
    H = int(horizon)
    prev = _window_sum(h, cfg, last - pd.Timedelta(days=H - 1), last)
    test = test_report(ctx, run["run_id"])
    by_series = {r["series_key"]: r for r in (test["analysis"]["by_series"] if test else [])}

    recent = h[h[D.date_col] > last - pd.Timedelta(days=28)]
    spark_hist = recent.pivot_table(index=_key(recent, cfg), columns=D.date_col, values=D.target, aggfunc="sum")
    spark_fc = per.pivot_table(index="series_key", columns=D.date_col, values="pred", aggfunc="sum")
    fsum = per.groupby("series_key")["pred"].sum()
    rev = per.groupby("series_key")["revenue_pred"].sum() if "revenue_pred" in per else None
    first = per.drop_duplicates("series_key").set_index("series_key")

    rows = []
    for k, f in fsum.items():
        p = prev.get(k)
        t = by_series.get(k, {})
        w = t.get("WAPE")
        rows.append({
            "key": k, "store": first.at[k, D.series_cols[0]], "product": first.at[k, D.series_cols[-1]],
            "forecast": _f(f), "previous": _f(p), "revenue": _f(rev[k]) if rev is not None else None,
            "delta_pct": _f((f - p) / p) if p and p > 0 else None,
            "wape": _f(w), "bias": _f(t.get("bias_pct")), "reliability": reliability(_f(w)),
            "spark": [_f(v) for v in (spark_hist.loc[k].tolist() if k in spark_hist.index else [])],
            "spark_fc": [_f(v) for v in spark_fc.loc[k].tolist()],
        })
    return {"horizon": H, "start": str((last + pd.Timedelta(days=1)).date()),
            "rows": rows, "warnings": warns, "evaluated_horizon": info.get("evaluated_horizon")}


def export_csv(ctx: Ctx, horizon: int = 7) -> str:
    per, _, _ = base_forecast(ctx, horizon)
    b = bands(ctx)["series"]
    D = ctx.cfg.data
    out = per.copy()
    out["bas_80"] = [max(0.0, p + b.get(k, (0, 0))[0]) for k, p in zip(out["series_key"], out["pred"])]
    out["haut_80"] = [max(0.0, p + b.get(k, (0, 0))[1]) for k, p in zip(out["series_key"], out["pred"])]
    cols = [D.date_col, *D.series_cols, "h", "pred", "bas_80", "haut_80"] + \
        [c for c in ("price", "on_promo", "revenue_pred") if c in out]
    out = out[cols].rename(columns={"pred": "quantite_prevue", "revenue_pred": "ca_prevu"})
    out[D.date_col] = pd.to_datetime(out[D.date_col]).dt.strftime("%Y-%m-%d")
    buf = io.StringIO()
    out.round(3).to_csv(buf, index=False, sep=";", decimal=",", quoting=csv.QUOTE_MINIMAL)
    return buf.getvalue()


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
        res = forecast(s, int(horizon), fut, cfg=cfg, model=_model(run_dir, run), run=run)
        per = res.per_series.rename(columns={f"{D.target}_pred": "pred"})
        warns = res.warnings
    else:
        allp, _, warns = base_forecast(ctx, horizon)
        per = allp[allp["series_key"] == key]
    lo, hi = bands(ctx)["series"].get(key, (0.0, 0.0))
    last = s[D.date_col].max()
    past = s[s[D.date_col] > last - pd.Timedelta(days=120)]
    test = test_report(ctx, run["run_id"])
    t = next((r for r in (test["analysis"]["by_series"] if test else []) if r["series_key"] == key), {})
    promo_pos = s.loc[s["on_promo"] > 0, "on_promo"] if "on_promo" in s else pd.Series(dtype=float)
    return {
        "key": key, "store": str(store), "product": str(product), "horizon": int(horizon),
        # simulateur : seulement les variables planifiables (un prix tiré des tickets ne l'est pas)
        "known_future": [c for c in D.known_future if c not in D.carried_forward],
        "carried_forward": D.carried_forward, "evaluated_horizon": run["spec"]["horizon"],
        "promo_level": 1.0 if promo_pos.empty or promo_pos.max() <= 1 else _f(promo_pos.median()),
        "history": [{"date": str(r[D.date_col].date()), "y": _f(r[D.target]),
                     "price": _f(r.get("price")), "promo": _f(r.get("on_promo"))} for _, r in past.iterrows()],
        "forecast": [{"date": str(pd.Timestamp(r[D.date_col]).date()), "h": int(r["h"]), "y": _f(r["pred"]),
                      "lo": _f(max(0.0, r["pred"] + lo)), "hi": _f(max(0.0, r["pred"] + hi)),
                      "price": _f(r.get("price")), "promo": _f(r.get("on_promo")),
                      "revenue": _f(r.get("revenue_pred"))} for _, r in per.sort_values(D.date_col).iterrows()],
        "test": {"wape": _f(t.get("WAPE")), "bias": _f(t.get("bias_pct")), "mae": _f(t.get("MAE")),
                 "reliability": reliability(_f(t.get("WAPE")))},
        "warnings": warns,
    }


# ---------------------------------------------------------------------------
# Performance des modèles
# ---------------------------------------------------------------------------
def performance(ctx: Ctx, run_id: Optional[str] = None) -> Dict[str, Any]:
    r = get_run(ctx, run_id)
    if not r:
        raise KeyError("Aucun run")
    run_dir, run = r
    val = load_json(run_dir / "validation_metrics.json")
    sel = load_json(run_dir / "selection.json")
    test = test_report(ctx, run["run_id"])
    periods = dict(run["periods"])
    to = run.get("test_origins") or []
    if "test" not in periods and to:
        # une origine est le dernier jour connu : la prévision couvre origine+1 … origine+H, bornée aux données
        end = pd.Timestamp(max(to)) + pd.Timedelta(days=run["spec"]["horizon"])
        data_end = summary(ctx).get("data_end")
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
        "runs": [p.name for p in runs(ctx)][::-1],
    })
