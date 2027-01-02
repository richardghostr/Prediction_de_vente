"""M06-L07 : lectures de PRÉSENTATION de l'univers Prévoir (contrat d'interface `docs/module_06/CONTRAT_INTERFACE_PREVISIONS.md`).

Aucun calcul scientifique nouveau : tout est lu dans les sorties existantes de M04 (prévision de service
`service.base_forecast`, détail `service.series_detail`, artefacts du run, quantiles publiés, journal des émissions).
Règles :

- aucun entraînement, aucun calcul de recommandation de stock ;
- une valeur absente reste absente (`None` + motif), jamais 0 ;
- aucun total entre unités ni entre devises ; un total qui omet des séries en abstention est déclaré partiel ;
- seuls les intervalles PUBLIÉS par M04 sont repris (jamais de somme de quantiles de jours ou de produits) ;
- un horizon calculé n'est pas un horizon évalué : le statut vient du run actif (`run.json` → `horizons`) ;
- l'usage d'une variable planifiée vient des capacités déclarées du modèle (`uses_planned_variables`) et de la
  répartition « planifiable / reportée » du contrat d'information M04 (un prix saisi dans un plan est ignoré).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import re
import numpy as np
import pandas as pd

from src.serve import service as S
from src.workspace.display_labels import display_labels

CONTRACT = "previsions-interface/1"
# Accès rapides de l'interface ; le service accepte 1 à 56 jours (route `H`). 90 jours : non servi (motif publié).
QUICK_HORIZONS = (7, 14, 28, 56)
SERVER_MAX_HORIZON = 56
# Seuil d'AFFICHAGE d'une forte évolution (rubrique « à examiner ») : ce n'est pas un niveau de risque
CHANGE_DISPLAY = 0.5
REVIEW_CAP = 50
METHOD_LABELS = {
    "modele": "prévision du modèle",
    "historique_serie": "repli : niveau récent de la série",
    "meme_produit_autres_magasins": "repli : même produit dans d'autres magasins",
    "zero_observe": "prévision nulle : 56 derniers jours observés sans vente (règle Z1)",
    "fermeture": "prévision nulle : jour fermé selon votre calendrier",
    "non_declare": "méthode non déclarée par le modèle (pas un repli constaté)",
    "abstention": "aucune prévision (abstention)",
}
FALLBACK = ("historique_serie", "meme_produit_autres_magasins")
ABSTENTION_MOTIF = ("aucun historique observé ni référence comparable (même produit dans un autre magasin) : "
                    "aucune prévision, jamais un zéro")


def _f(x) -> Optional[float]:
    return S._f(x)


def _date(ts) -> str:
    return str(pd.Timestamp(ts).date())


# ----------------------------------------------------------------------------------------------- contexte
_PLURAL_RUN = re.compile(r"(\d[\d\u202f\u00a0 ]*)((?:\s+[\wÀ-ÿ'’-]+\(s\))+)")


def agree(text: Optional[str]) -> Optional[str]:
    """M06-L08 (D-M06-80) : accorde les « mot(s) » d'un motif publié par le moteur selon le nombre qui les précède
    (« 1 origine(s) » → « 1 origine », « 84 ligne(s) prévue(s) » → « 84 lignes prévues »). Présentation seulement :
    le motif enregistré dans le run n'est jamais réécrit."""
    if not text:
        return text

    def fix(m: "re.Match[str]") -> str:
        n = float(re.sub(r"[\u202f\u00a0 ]", "", m.group(1)) or 0)
        return m.group(1) + m.group(2).replace("(s)", "s" if abs(n) >= 2 else "")
    return _PLURAL_RUN.sub(fix, text)


_ROWS_RE = re.compile(r"(\d+) ligne\(s\) prévue\(s\) admissible\(s\) \(minimum (\d+)\)")
_ORIG_RE = re.compile(r"(\d+) origine\(s\) de validation dont la fenêtre de (\d+) jours est complète \(minimum (\d+)\)")


def _plain_insufficient(motif: Optional[str]) -> str:
    """Explication métier courte d'une mesure insuffisante (mode simple) ; le détail reste dans `motif`."""
    m = _ROWS_RE.findall(motif or "")
    if m:
        n, mn = min(int(a) for a, _ in m), int(m[0][1])
        word = "prévision comparable" if n < 2 else "prévisions comparables"
        return (f"trop peu de prévisions comparables aux ventes réelles pour mesurer l'erreur ({n} {word}, "
                f"il en faut au moins {mn})")
    o = _ORIG_RE.search(motif or "")
    if o:
        n, h, mn = int(o.group(1)), o.group(2), int(o.group(3))
        per = "période" if n < 2 else "périodes"
        return (f"historique de test trop court : {n} {per} de {h} jours entièrement observée{'s' if n >= 2 else ''}, "
                f"il en faut au moins {mn}")
    return "mesure insuffisante sur vos données"


def horizon_states(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Statut MESURÉ de chaque accès rapide, lu dans le run (jamais étendu d'un horizon à un autre).

    M06-L08 (D-M06-80) : `kind` distingue les situations que le seul statut « non évalué » confondait :
    `evalue` (mesuré), `mesure_insuffisante` (dans l'horizon d'entraînement, mais pas assez de données pour mesurer),
    `au_dela` (au-delà de l'horizon d'entraînement, sans mesure propre), `non_servi` (90 jours). `training_horizon`
    est l'horizon d'entraînement du run : ce n'est PAS un horizon évalué. `plain` : phrase métier (mode simple) ;
    `motif` : détail du moteur, accordé."""
    from src.inference.predict import horizon_qualification
    Hev = int(run["spec"]["horizon"])
    out = []
    for hz in QUICK_HORIZONS:
        q = horizon_qualification(run, hz)
        if q is not None and int(q.get("horizon", -1)) == hz:
            status, motif = q.get("status"), agree(q.get("motif"))
            if status == "évalué":
                kind, plain = "evalue", "erreur mesurée sur des mois jamais vus par le modèle"
            elif hz <= Hev:
                kind, plain = "mesure_insuffisante", _plain_insufficient(q.get("motif"))
            else:
                kind, plain = "au_dela", (f"au-delà des {Hev} jours pour lesquels le modèle a été entraîné : "
                                          + _plain_insufficient(q.get("motif")))
        elif hz <= Hev:
            status, motif = "évalué", None
            kind, plain = "evalue", "mesuré dans le test à l'horizon d'entraînement"
        else:
            # aucune mesure propre à cet horizon : la qualification couvrante (plus longue) est citée comme telle
            motif = f"au-delà de l'horizon d'entraînement ({Hev} jours)"
            if q and q.get("motif"):
                motif += f" ; mesure à {q.get('horizon')} jours : {agree(q['motif'])}"
            status, kind = "non évalué", "au_dela"
            plain = f"au-delà des {Hev} jours pour lesquels le modèle a été entraîné : erreur non mesurée"
        out.append({"days": hz, "status": status, "kind": kind, "motif": motif, "plain": plain,
                    "training_horizon": Hev, "served": hz <= SERVER_MAX_HORIZON})
    out.append({"days": 90, "status": "non servi", "kind": "non_servi", "served": False, "training_horizon": Hev,
                "motif": f"le service de prévision de l'interface accepte au plus {SERVER_MAX_HORIZON} jours",
                "plain": f"non proposé : l'interface prévoit au plus {SERVER_MAX_HORIZON} jours"})
    return out


def _model_state(ctx: S.Ctx, run_dir: Path, run: Dict[str, Any]) -> Dict[str, Any]:
    from src.serve import explain as ex
    rs = S.runs(ctx)
    latest = rs[-1].name if rs else None
    latest_stage = S._json(rs[-1] / "run.json").get("stage") if rs else None
    active = (run_dir / "model_production.pkl").exists()
    return {"selected": run.get("selected"), "label": ex.label(run.get("selected")), "run_id": run.get("run_id"),
            "created_at": run.get("created_at"), "stage": run.get("stage"), "active": active,
            "trained_through": run.get("production_trained_through"),
            "evaluated_horizon": int(run["spec"]["horizon"]),
            "latest_run": latest, "latest_stage": latest_stage,
            "latest_differs": bool(latest and latest != run.get("run_id"))}


def plan_capabilities(ctx: S.Ctx, run_dir: Path, run: Dict[str, Any]) -> Dict[str, Any]:
    """Ce que le modèle ACTIF lit réellement d'un plan (capacités déclarées + contrat d'information M04)."""
    from src.features.build import FeatureSpec
    from src.forecasting.availability import carried_columns, planned_columns
    from src.models.registry import uses_known_future
    spec = FeatureSpec(**run["spec"])
    planned, carried = planned_columns(spec), carried_columns(spec)
    try:
        reads = bool(uses_known_future(S._model(run_dir, run)))
    except Exception:                       # noqa: BLE001 — modèle illisible : usage inconnu, dit tel quel
        reads = None
    # une promotion n'est « prise en compte » que si le modèle la lit ET si l'historique en contient (sinon aucun
    # effet n'a pu être appris et le plan n'est pas déposable : `plannable`, M03/M04)
    learnable = "on_promo" in (S.plannable(ctx) or [])
    return {"model": run.get("selected"), "model_reads_plan": reads,
            "planned_columns": planned, "carried_columns": carried, "promotions_learnable": learnable,
            "promotions_used": bool(reads) and "on_promo" in planned and learnable,
            "price_in_plan_used": False, "catalog": model_catalog(),
            "price_note": ("Un prix saisi dans un plan n'est pas lu par la prévision : le dernier prix connu est "
                           "prolongé (contrat d'information M04, D-M04-21).") if "price" in carried else None}


def model_catalog() -> List[Dict[str, Any]]:
    """Capacités DÉCLARÉES par le registre des modèles (source unique : `registry.COVARIATE_MODELS`) : quels modèles
    lisent les variables planifiées (promotions). Le prix n'est jamais lu d'un plan (D-M04-21)."""
    from src.models.registry import COVARIATE_MODELS, MODEL_CLASSES
    from src.serve import explain as ex
    out = []
    for name in MODEL_CLASSES:
        reads = "si_membre" if name == "ensemble" else (name in COVARIATE_MODELS)
        out.append({"model": name, "label": ex.label(name), "reads_promotions": reads,
                    "reads_plan_price": False})
    return out


def context(ctx: S.Ctx, H: int, info: Dict[str, Any], last) -> Dict[str, Any]:
    run_dir, run = S.get_run(ctx)
    summ = S.summary(ctx)
    Hev = info.get("evaluated_horizon") or int(run["spec"]["horizon"])
    cur, vstatus = S.dataset_pointer(ctx)
    rv = run.get("dataset_version_id")
    start = last + pd.Timedelta(days=1)
    return {
        "horizon": H, "start": _date(start), "end": _date(last + pd.Timedelta(days=H)),
        "evaluated_horizon": Hev, "evaluated_end": _date(last + pd.Timedelta(days=min(H, Hev))),
        "qualification": info.get("horizon_qualification"), "strategy": info.get("strategy"),
        "horizons": horizon_states(run),
        "data_end": _date(last), "data_start": summ.get("data_start"), "freshness": summ.get("freshness"),
        "model": _model_state(ctx, run_dir, run),
        "dataset": {"run_version": rv, "current_version": cur, "current_status": vstatus,
                    "aligned": (rv == cur) if (rv and cur) else None},
        "plan": {**plan_capabilities(ctx, run_dir, run), "applied": bool((S.plan_summary(ctx) or {}).get("applied"))},
        "units": info.get("units"),
        "n_stores": summ.get("n_stores"), "n_series_history": summ.get("n_series"),
    }


# ----------------------------------------------------------------------------------------------- vue d'ensemble
def overview(ctx: S.Ctx, horizon: int = 7, store: Optional[str] = None, classes=None) -> Dict[str, Any]:
    """`classes` (M06-L10-F) : (filtres, description, keep) du référentiel ACTIF ; la clé de cache porte l'empreinte
    de la version du référentiel (un changement de version ne ressert jamais un ancien filtre)."""
    ck = ()
    if classes:
        f, info, _ = classes
        ck = (tuple(sorted(f.items())), info.get("catalog_fingerprint"))
    return S._cached(("fc_overview", ctx.id, S._state(ctx), S._plan_stamp(ctx), int(horizon), store or "", ck),
                     lambda: _overview(ctx, int(horizon), store or None, classes))


def _unit_col(per: pd.DataFrame) -> pd.Series:
    return per["unit"].fillna("inconnue").astype(str) if "unit" in per else pd.Series("inconnue", index=per.index)


def _overview(ctx: S.Ctx, H: int, store: Optional[str] = None, classes=None) -> Dict[str, Any]:
    cfg = ctx.cfg
    D = cfg.data
    h = S.history(ctx)
    per, info, warns = S.base_forecast(ctx, H)
    run_dir, run = S.get_run(ctx)
    last = h[D.date_col].max()
    span = pd.Timedelta(days=H - 1)
    ctxt = context(ctx, H, info, last)
    sc = D.series_cols[0]
    ab_all = list(info.get("abstained_series") or [])
    if store is not None and len(D.series_cols) > 1:
        # périmètre « un magasin » : séries de ce magasin seulement ; les fourchettes d'agrégat publiées par M04 sont
        # étalonnées au niveau ENTREPRISE : jamais reprises pour un magasin (motif publié)
        if str(store) not in set(h[sc].astype(str)):
            raise KeyError(f"Magasin inconnu : {store}")
        per = per[per[sc].astype(str) == str(store)]
        h = h[h[sc].astype(str) == str(store)]
        ab_all = [k for k in ab_all if str(k).split(" / ", 1)[0] == str(store)]
        info = {**info, "abstained_series": ab_all,
                "totals": {"partial": bool(ab_all), "series_excluded": len(ab_all)}}
    ctxt["store"] = str(store) if store is not None else None
    keep_product = None
    if classes:
        # M06-L10-F : filtre descriptif par classification (produits de la version active du référentiel). Même
        # règle que le magasin : séries restreintes, total bottom-up des prévisions ponctuelles, AUCUNE fourchette
        # d'agrégat (elles ne sont étalonnées qu'au niveau de l'entreprise ; les quantiles ne s'additionnent pas).
        f, cinfo, keep = classes
        pc = D.series_cols[-1]
        population = int(per["series_key"].nunique())
        per = per[keep(per[pc].to_numpy())]
        h = h[keep(h[pc].to_numpy())]
        kept_keys = set(per["series_key"])
        ab_all = [k for k in ab_all if k in kept_keys or
                  bool(keep([str(k).split(" / ", 1)[-1]])[0])]
        info = {**info, "abstained_series": ab_all,
                "totals": {"partial": bool(ab_all), "series_excluded": len(ab_all)}}
        keep_product = keep
        ctxt["classification"] = {**cinfo, "population_series": population, "kept_series": len(kept_keys)}

    per = per.assign(_unit=_unit_col(per))
    hk = S._key(h, cfg)
    u_of = per.drop_duplicates("series_key").set_index("series_key")["_unit"]
    prev = S._window_sum(h, cfg, last - span, last)
    # M06-L08 (D-M06-81) : jours CONNUS de la période précédente, par série (un jour sans ligne ou à valeur inconnue
    # manque à l'effectif, il n'est jamais compté pour 0)
    _w = h[(h[D.date_col] >= last - span) & (h[D.date_col] <= last)]
    prev_obs = _w.groupby(S._key(_w, cfg))[D.target].count()
    first = last + pd.Timedelta(days=1)
    ly = S._window_sum(h, cfg, first - pd.Timedelta(days=364), first - pd.Timedelta(days=364) + span)
    ly_ok = pd.Timestamp(h[D.date_col].min()) <= first - pd.Timedelta(days=364)
    by_unit = []
    for u, g in per.groupby("_unit", sort=True):
        keys = set(g["series_key"])
        p = prev[prev.index.isin(keys)]
        y = ly[ly.index.isin(keys)] if ly_ok else None
        f = float(g["pred"].sum())
        pv = float(p.sum()) if len(p) else None
        n_obs = int(prev_obs[prev_obs.index.isin(keys)].sum())
        n_exp = int(len(keys) * H)
        complete = n_obs == n_exp
        arith = _f((f - pv) / pv) if pv and pv > 0 else None
        by_unit.append({"unit": None if u == "inconnue" else u, "forecast": _f(f), "previous": _f(pv),
                        # évolution comparable seulement sur une période précédente complète ; sinon l'écart
                        # arithmétique sur les valeurs disponibles est publié à part, jamais comme une évolution
                        "delta_pct": arith if complete else None,
                        "previous_days": {"observed": n_obs, "expected": n_exp, "complete": complete},
                        "delta_pct_available": None if complete else arith,
                        "last_year": _f(float(y.sum())) if y is not None and len(y) else None,
                        "series": int(len(keys))})
    rev = None
    if "revenue_pred" in per:
        cur_col = per["currency"].map(S.currency_code) if "currency" in per else pd.Series(None, index=per.index)
        known = per.groupby("series_key")["revenue_pred"].agg(lambda r: bool(r.notna().all()))
        rows = []
        for c_, g in per.assign(_cur=cur_col.fillna("__aucune__")).groupby("_cur", sort=True):
            ok = g[g["series_key"].map(known)]
            rows.append({"currency": None if c_ == "__aucune__" else c_, "known": _f(ok["revenue_pred"].sum()),
                         "series_unpriced": int((~known[known.index.isin(set(g["series_key"]))]).sum())})
        rev = {"by_currency": rows, "partial": any(r["series_unpriced"] for r in rows)}
    methods = per.groupby("series_key")["fallback_method"].agg(lambda m: sorted(set(map(str, m))))
    ab = list(info.get("abstained_series") or [])
    n_fallback = int(methods.map(lambda m: any(x in FALLBACK for x in m)).sum())
    n_zero = int(methods.map(lambda m: "zero_observe" in m).sum())
    test = (S.summary(ctx).get("run") or {}).get("test")
    kpis = {"by_unit": by_unit, "revenue": rev, "last_year_available": bool(ly_ok),
            "series": {"forecast": int(per["series_key"].nunique()), "abstained": len(ab), "fallback": n_fallback,
                       "zero_rule": n_zero},
            "totals": info.get("totals") or {"partial": False, "series_excluded": 0},
            "error": ({"scope": "test", "horizon": ctxt["evaluated_horizon"], "weekly_WAPE": _f(test.get("weekly_WAPE")),
                       "WAPE": _f(test.get("WAPE")), "bias_pct": _f(test.get("bias_pct")),
                       "MAE": _f(test.get("MAE")), "MASE": _f(test.get("MASE")),
                       "meaning": "erreur mesurée sur la période de test (mois jamais vus), de J+1 à J+"
                                  f"{ctxt['evaluated_horizon']}, toutes séries, scénario sans plan"}
                      if test else None)}
    # graphique : total publié par M04 (fourchette étalonnée DIRECTEMENT sur l'agrégat, sinon motif) par unité
    charts = {}
    for u, g in per.groupby("_unit", sort=True):
        keys = set(g["series_key"])
        hu = h[hk.isin(keys).to_numpy()]
        ch = S._total_chart(ctx, hu, g.drop(columns="_unit"), info, last)
        ch["unit"] = None if u == "inconnue" else u
        if store is not None or classes:
            ch["forecast"] = [[d, y, None, None] for d, y, *_ in ch["forecast"]]
            ch["band_source"] = None
            ch["band_motif"] = ("fourchette publiée au niveau de l'entreprise seulement : aucune fourchette pour "
                                + ("un magasin" if store is not None and not classes else
                                   "une sélection de produits" if store is None else
                                   "un magasin et une sélection de produits")
                                + " (les fourchettes de produits ne s'additionnent pas)")
        if ly_ok:
            hd = hu.assign(_d=pd.to_datetime(hu[D.date_col]))
            s = hd.groupby("_d")[D.target].sum(min_count=1)
            ch["last_year"] = [[d, _f(s.get(pd.Timestamp(d) - pd.Timedelta(days=364)))] for d, *_ in ch["forecast"]]
        charts[ch["unit"] or "inconnue"] = ch
    # événements déclarés dans la fenêtre (promotions d'un plan) et jours fermés
    pl = S.plan_frame(ctx)
    events = []
    if pl is not None and len(pl):
        w = pl[(pl["date"] > last) & (pl["date"] <= last + pd.Timedelta(days=H))]
        if "on_promo" in w:
            p = w[w["on_promo"].fillna(0) > 0].groupby("date").size()
            events = [{"date": _date(d), "promo_series": int(n)} for d, n in p.items()]
    closed = per[per["fallback_method"] == "fermeture"].groupby(D.date_col)["series_key"].nunique()
    review = _review(ctx, per, methods, ab, H, store, keep_product)
    return S.clean({
        "contract": CONTRACT, "context": ctxt, "kpis": kpis, "charts": charts,
        "events": events, "closed_days": [{"date": _date(d), "series": int(n)} for d, n in closed.items()],
        "review": review, "warnings": warns,
        "abstained": [{"key": k, "motif": ABSTENTION_MOTIF} for k in ab],
        "method_labels": METHOD_LABELS,
    })


def _review(ctx: S.Ctx, per: pd.DataFrame, methods: pd.Series, ab: List[str], H: int,
            store: Optional[str] = None, keep=None) -> Dict[str, Any]:
    """Produits à examiner : groupes NOMMÉS par motif, chacun dans un ordre déclaré ; aucun score de risque."""
    tab = S.forecast_table(ctx, H)
    trows = [r for r in tab["rows"] if store is None or str(r["store"]) == str(store)]
    if keep is not None:
        m = keep([r["product"] for r in trows])
        trows = [r for r, k in zip(trows, m) if k]
    rows = {r["key"]: r for r in trows}

    def item(k, **extra):
        r = rows.get(k) or {}
        st, pr = (k.split(" / ", 1) + [""])[:2] if " / " in k else ("", k)
        return {"key": k, "store": r.get("store", st), "product": r.get("product", pr), "unit": r.get("unit"),
                **extra}
    groups = []
    if ab:
        groups.append({"id": "abstention", "order": "code", "items": [item(k, motif=ABSTENTION_MOTIF) for k in sorted(ab)]})
    fb = sorted(k for k, m in methods.items() if any(x in FALLBACK for x in m))
    if fb:
        groups.append({"id": "repli", "order": "code", "items": [
            item(k, methods=[x for x in methods[k] if x in FALLBACK]) for k in fb]})
    z = sorted(k for k, m in methods.items() if "zero_observe" in m)
    if z:
        groups.append({"id": "z1", "order": "code", "items": [item(k) for k in z]})
    ch = [r for r in trows if r.get("delta_pct") is not None and abs(r["delta_pct"]) >= CHANGE_DISPLAY]
    ch.sort(key=lambda r: (-abs(r["delta_pct"]), r["key"]))
    if ch:
        groups.append({"id": "evolution", "order": "variation_relative", "threshold": CHANGE_DISPLAY, "items": [
            item(r["key"], forecast=r["forecast"], previous=r["previous"], delta_pct=r["delta_pct"]) for r in ch]})
    promo = sorted(r["key"] for r in trows if r.get("plan_promo_days"))
    if promo:
        groups.append({"id": "promotion", "order": "code", "items": [
            item(k, promo_days=rows[k]["plan_promo_days"]) for k in promo]})
    for g in groups:
        g["count"] = len(g["items"])
        g["items"] = g["items"][:REVIEW_CAP]
    return {"groups": groups, "cap": REVIEW_CAP}


# ----------------------------------------------------------------------------------------------- fiche produit
def series_card(ctx: S.Ctx, store: str, product: str, horizon: int = 7) -> Dict[str, Any]:
    """Fiche prévisionnelle d'une série : le détail existant (`series_detail`) + méthode jour par jour, qualité des
    observations récentes, dernière vente, Z1, capacités du modèle, période comparable, lien stock. Ne lance aucun
    entraînement ni calcul de recommandation ; une série en abstention a une fiche avec son motif."""
    return S._cached(("fc_card", ctx.id, S._state(ctx), S._plan_stamp(ctx), str(store), str(product), int(horizon)),
                     lambda: _series_card(ctx, str(store), str(product), int(horizon)))


def _series_card(ctx: S.Ctx, store: str, product: str, H: int) -> Dict[str, Any]:
    cfg = ctx.cfg
    D = cfg.data
    s = S._series_history(ctx, store, product)            # KeyError si la série est inconnue (404)
    run_dir, run = S.get_run(ctx)
    key = f"{store} / {product}"
    per, info, _ = S.base_forecast(ctx, H)
    mine = per[per["series_key"] == key].sort_values(D.date_col)
    abstained = key in set(info.get("abstained_series") or [])
    detail = None
    if len(mine):
        detail = S.series_detail(ctx, store, product, H)
        by_date = dict(zip(mine[D.date_col].dt.strftime("%Y-%m-%d"), mine["fallback_method"].astype(str)))
        for r in detail["forecast"]:
            r["method"] = by_date.get(r["date"])
    last = pd.Timestamp(s[D.date_col].max())
    end_all = pd.Timestamp(S.history(ctx)[D.date_col].max())
    st = s["day_status"].astype(str) if "day_status" in s else pd.Series("observed", index=s.index)
    y = pd.to_numeric(s[D.target], errors="coerce")
    recent = s[s[D.date_col] > end_all - pd.Timedelta(days=56)]
    rst = st.loc[recent.index]
    sold = s[(y > 0).to_numpy()]
    quality = {"window_days": 56, "rows": int(len(recent)),
               "observed": int(rst.isin(["observed", "explicit_zero", "stockout"]).sum()),
               "stockout": int((rst == "stockout").sum()), "closed": int((rst == "closed").sum()),
               "unknown": int((~rst.isin(["observed", "explicit_zero", "stockout", "closed"])).sum()),
               "missing_days": int(56 - len(recent))}
    methods = sorted(set(map(str, mine["fallback_method"]))) if len(mine) else ["abstention"]
    hist_days = int((last - pd.Timestamp(s[D.date_col].min())).days) + 1
    out = {
        "contract": CONTRACT, "key": key, "store": store, "product": product, "horizon": H,
        "labels": display_labels(ctx.ws.path, store, product) if ctx.ws is not None else None,   # M06-L11
        "detail": detail,
        "abstained": abstained,
        "absence_motif": (ABSTENTION_MOTIF if abstained else
                          None if len(mine) else "aucune prévision publiée pour cette série par le modèle actif"),
        "methods": [{"method": m, "label": METHOD_LABELS.get(m, m),
                     "days": int((mine["fallback_method"].astype(str) == m).sum()) if len(mine) else None}
                    for m in methods],
        "zero_rule": {"applied": "zero_observe" in methods, "enabled": bool(run.get("zero_rule")),
                      "note": "Une longue période sans vente ne prouve pas l'arrêt du produit."},
        "history": {"first_date": _date(s[D.date_col].min()), "last_date": _date(last), "days": hist_days,
                    "last_sale": _date(sold[D.date_col].max()) if len(sold) else None,
                    "ends_before_data_end": bool(last < end_all), "data_end": _date(end_all)},
        "quality": quality,
        "plan": plan_capabilities(ctx, run_dir, run),
        "model": _model_state(ctx, run_dir, run),
        "horizons": horizon_states(run),
        "links": {"inventory": bool(ctx.ws is not None and (Path(ctx.ws.path) / "inventory").exists())},
        "not_an_order": "Une quantité prévue n'est pas une quantité à commander : le stock, les commandes en cours et "
                        "les délais sont traités dans Approvisionner.",
    }
    # période comparable : mêmes dates 52 semaines plus tôt (jours de semaine alignés), seulement si observée
    if detail:
        hd = dict(zip(s[D.date_col].dt.strftime("%Y-%m-%d"), y))
        out["comparable"] = {"kind": "52_semaines", "label": "mêmes jours, 52 semaines plus tôt",
                             "days": [[r["date"], _f(hd.get(_date(pd.Timestamp(r["date"]) - pd.Timedelta(days=364))))]
                                      for r in detail["forecast"]]}
        if all(v is None for _, v in out["comparable"]["days"]):
            out["comparable"] = None
    return S.clean(out)


# ----------------------------------------------------------------------------------------------- émissions
def issued(ctx: S.Ctx, limit: int = 20) -> Dict[str, Any]:
    """Liste des prévisions RÉELLEMENT émises (journal M04-L13) du run actif : métadonnées seulement, jamais une
    prévision recalculée. La comparaison aux ventes (réels initiaux / corrigés) est publiée par `/tracking`."""
    from src.evaluation import journal
    r = S.get_run(ctx)
    if not r:
        return {"issues": [], "unreadable": 0}
    run_dir, run = r
    metas, unreadable = journal.scan(run_dir)
    metas = sorted(metas, key=lambda m: m.get("issued_at") or "", reverse=True)
    keep = ("issue_id", "issued_at", "origin", "horizon", "scenario", "dataset_version_id", "model")
    return S.clean({"run_id": run.get("run_id"), "total": len(metas), "unreadable": unreadable,
                    "issues": [{k: m.get(k) for k in keep} for m in metas[:max(1, min(int(limit), 100))]]})


def safe_float_list(a) -> List[Optional[float]]:
    return [_f(x) for x in np.asarray(a, dtype=float)]
