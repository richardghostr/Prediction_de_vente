"""Analyses commerciales des ventes (M06-L06) : lecture SEULE de la version de données publiée.

Contrat : `docs/module_06/CONTRAT_ANALYSES_COMMERCIALES.md` (définitions, populations, formules, inconnus).

Principes (non négociables) :
- source unique : `datasets/<dsv>/sales_daily.csv.gz` de la version pointée (empreinte vérifiée), unités et devises de
  `metadata/labels.json`, nature de la quantité (`stats.target`) de `metadata/workspace_meta.json` ; aucun fichier de
  l'espace n'est écrit, aucune exclusion M04 n'est appliquée, aucune prévision ni imputation n'est comptée comme vente ;
- une vente observée = jour au statut `observed`, `explicit_zero` ou `stockout` dont la quantité est connue ; un jour
  `closed` sort des dénominateurs ; `unknown`, `imputed`, `invalid` (ou quantité absente) = INCONNU, jamais 0 ;
- aucune somme entre unités ni entre devises, aucune conversion ; prix inconnu ≠ 0 ; aucun epsilon : une variation
  relative n'existe que si la référence est strictement positive ;
- tout total partiel est déclaré partiel (jours inconnus, période hors historique, prix inconnus).
"""
from __future__ import annotations

import datetime as dt
import io
import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CONTRACT_VERSION = "1.0"
OBS_STATUSES = ("observed", "explicit_zero", "stockout")
UNKNOWN_STATUSES = ("unknown", "imputed", "invalid")
PERIODS = ("last7", "last28", "last30", "mtd", "prev_month", "qtd", "ytd", "custom")
COMPARES = ("previous", "yoy", "shift364", "custom", "none")
GRAINS = ("day", "week", "month")
MEASURES = ("quantity", "revenue")
DIMENSIONS = ("store", "product", "series")
SORTS = ("ventes", "hausse", "baisse", "contribution", "nouvelles", "ventes_nulles", "code")
MAX_PERIOD_DAYS = 1100                   # ≈ 3 ans : borne de calcul d'une période personnalisée
MAX_LIST = 200                           # magasins ou produits sélectionnés explicitement
NO_UNIT = "__aucune__"                   # unité non déclarée : groupe à part, jamais additionné à une autre
NO_CURRENCY = "__aucune__"
_CACHE_MAX = 2
_cache: "OrderedDict[Tuple[str, str, str], Data]" = OrderedDict()
_agg_cache: "OrderedDict[Tuple, Dict[str, np.ndarray]]" = OrderedDict()
_lock = threading.Lock()
_load_lock = threading.Lock()


class AnalyticsError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status


# ------------------------------------------------------------------------------------------------ données
@dataclass
class Data:
    key: Tuple[str, str, str]
    version_id: str
    start: dt.date
    end: dt.date
    target: str
    has_returns: bool
    has_price: bool
    series: pd.DataFrame                 # code, store_id, product_id, unit, currency, store_label, product_label
    sid: np.ndarray                      # code de série par ligne (int32)
    day: np.ndarray                      # jour (ordinal) par ligne (int32)
    q: np.ndarray                        # quantité d'une vente observée, 0 ailleurs
    obs: np.ndarray                      # vente observée (quantité connue)
    unknown: np.ndarray                  # jour actif inconnu (jamais 0)
    closed: np.ndarray                   # jour fermé (hors dénominateur)
    rev: np.ndarray                      # CA connu d'une vente observée (q × prix), 0 ailleurs
    rev_unknown: np.ndarray              # vente > 0 dont le prix est inconnu
    rev_est: np.ndarray                  # vente > 0 valorisée à un prix reporté (estimé)
    priced_obs: np.ndarray               # vente > 0 valorisée à un prix observé ce jour-là
    ret: np.ndarray                      # retours observés (0 si colonne absente)
    zero: np.ndarray                     # vente observée nulle
    stockout: np.ndarray                 # jour de rupture déclaré (vente comptée si connue)
    promo: np.ndarray                    # jour en promotion déclarée (information seulement)
    labels: Dict[str, Dict[str, Optional[str]]] = field(default_factory=dict)
    stores: List[str] = field(default_factory=list)
    units: List[str] = field(default_factory=list)
    currencies: List[str] = field(default_factory=list)


def _ordinal(d: dt.date) -> int:
    return d.toordinal()


def _date(o: int) -> dt.date:
    return dt.date.fromordinal(int(o))


def load(ws) -> Data:
    """Version active de l'espace, préparée une fois par (espace, version, empreinte du manifeste)."""
    from src.ingestion import delta
    from src.workspace import versions
    try:
        cur = versions.read_current(ws.path)
    except versions.VersionError as exc:
        raise AnalyticsError("version_illisible", str(exc), 409)
    if cur is None:
        raise AnalyticsError("aucune_version", "Aucune version de données publiée dans cet espace : importez vos "
                                               "ventes pour obtenir des analyses.", 409)
    vid = cur["dataset_version_id"]
    key = (str(Path(ws.path).resolve()), vid, cur["manifest_sha256"])
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    with _load_lock:
        with _lock:
            hit = _cache.get(key)
        if hit is not None:
            return hit
        try:
            manifest = versions.load_manifest(ws.path, vid)
            df = delta.read_sales_csv(versions.read_version_file(ws.path, vid, "sales_daily.csv.gz", manifest))
            files = manifest.get("files") or {}
            labels = json.loads(versions.read_version_file(ws.path, vid, "metadata/labels.json", manifest)) \
                if "metadata/labels.json" in files else {}
            meta = json.loads(versions.read_version_file(ws.path, vid, "metadata/workspace_meta.json", manifest)) \
                if "metadata/workspace_meta.json" in files else {}
        except versions.VersionError as exc:
            raise AnalyticsError("version_illisible", str(exc), 409)
        data = _prepare(key, vid, df, labels or {}, meta or {})
        with _lock:
            _cache[key] = data
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
            for k in [k for k in _agg_cache if k[0] not in _cache]:
                _agg_cache.pop(k, None)
        return data


def invalidate() -> None:
    with _lock:
        _cache.clear()
        _agg_cache.clear()


def _prepare(key, vid: str, df: pd.DataFrame, labels: Dict[str, Any], meta: Dict[str, Any]) -> Data:
    if df.empty:
        raise AnalyticsError("aucune_vente", "La version publiée ne contient aucune ligne de vente.", 409)
    store = df["store_id"].astype(str).to_numpy()
    prod = df["product_id"].astype(str).to_numpy()
    codes, uniq = pd.factorize(pd.Series(store, dtype=object) + "\x1f" + pd.Series(prod, dtype=object), sort=True)
    pairs = [u.split("\x1f", 1) for u in uniq]
    units_doc = (labels.get("units") or {}).get("series") or []
    umap = {(str(x.get("store_id")), str(x.get("product_id"))): (x.get("unit"), x.get("currency")) for x in units_doc}
    plab = labels.get("products") or {}
    slab = labels.get("stores") or {}

    def _txt(v) -> Optional[str]:
        return None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "" else str(v)
    rows = []
    for i, (s, p) in enumerate(pairs):
        u, c = umap.get((s, p), (None, None))
        rows.append({"code": i, "store_id": s, "product_id": p, "unit": _txt(u) or NO_UNIT,
                     "currency": _txt(c) or NO_CURRENCY,
                     "store_label": _txt(slab.get(s)) if isinstance(slab, dict) else None,
                     "product_label": _txt(plab.get(p)) if isinstance(plab, dict) else None})
    series = pd.DataFrame(rows)
    st = df["day_status"].astype(object).fillna("unknown").to_numpy() if "day_status" in df \
        else np.full(len(df), "observed", dtype=object)
    qv = df["quantity"].to_numpy(dtype="float64")
    known_q = ~np.isnan(qv)
    obs = np.isin(st, OBS_STATUSES) & known_q
    closed = st == "closed"
    unknown = ~obs & ~closed
    q = np.where(obs, qv, 0.0)
    has_price = "price" in df
    if has_price:
        price = df["price"].to_numpy(dtype="float64")
        src = df["price_source"].astype(object).fillna("unknown").to_numpy() if "price_source" in df \
            else np.full(len(df), "observed", dtype=object)
        known_p = ~np.isnan(price) & np.isin(src, ("observed", "carried_forward"))
    else:
        price = np.full(len(df), np.nan)
        src = np.full(len(df), "unknown", dtype=object)
        known_p = np.zeros(len(df), dtype=bool)
    sale = obs & (q != 0)
    rev = np.where(sale & known_p, q * np.where(known_p, price, 0.0), 0.0)
    rev_unknown = sale & ~known_p
    rev_est = sale & known_p & (src == "carried_forward")
    priced_obs = sale & known_p & (src == "observed")
    has_returns = "quantity_returned" in df
    ret = np.where(obs, np.nan_to_num(df["quantity_returned"].to_numpy(dtype="float64")), 0.0) if has_returns \
        else np.zeros(len(df))
    days = (df["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
            + dt.date(1970, 1, 1).toordinal()).astype(np.int32)
    promo = (df["on_promo"].to_numpy(dtype="float64") > 0) if "on_promo" in df else np.zeros(len(df), dtype=bool)
    target = str(((meta.get("stats") or {}).get("target")) or "inconnue")
    return Data(key=key, version_id=vid, start=_date(days.min()), end=_date(days.max()), target=target,
                has_returns=has_returns, has_price=has_price, series=series, sid=codes.astype(np.int32), day=days,
                q=q, obs=obs, unknown=unknown, closed=closed, rev=rev, rev_unknown=rev_unknown, rev_est=rev_est,
                priced_obs=priced_obs, ret=ret, zero=obs & (q == 0), stockout=st == "stockout", promo=promo,
                labels={"store": {s: lab for s, lab in zip(series["store_id"], series["store_label"]) if lab},
                        "product": {p: lab for p, lab in zip(series["product_id"], series["product_label"]) if lab}},
                stores=sorted(series["store_id"].unique().tolist()),
                units=sorted(series["unit"].unique().tolist()),
                currencies=sorted(series["currency"].unique().tolist()))


# ------------------------------------------------------------------------------------------------ périodes
def _month_end(d: dt.date) -> dt.date:
    nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return nxt - dt.timedelta(days=1)


def minus_year(d: dt.date) -> dt.date:
    """Même date l'année précédente ; le 29 février devient le 28 février (signalé par l'appelant)."""
    try:
        return d.replace(year=d.year - 1)
    except ValueError:
        return d.replace(year=d.year - 1, day=28)


def _parse(s: Optional[str], name: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(s))
    except (TypeError, ValueError):
        raise AnalyticsError("date_invalide", f"Date « {name} » invalide : format AAAA-MM-JJ attendu.")


def resolve_period(anchor: dt.date, period: str, start: Optional[str] = None,
                   end: Optional[str] = None) -> Dict[str, Any]:
    """Période résolue sur la DERNIÈRE DATE DE DONNÉES (`anchor`), jamais sur l'horloge."""
    if period not in PERIODS:
        raise AnalyticsError("periode_inconnue", f"Période inconnue : {period}.")
    notes = []
    if period in ("last7", "last28", "last30"):
        n = int(period[4:])
        s, e = anchor - dt.timedelta(days=n - 1), anchor
    elif period == "mtd":
        s, e = anchor.replace(day=1), anchor
        if anchor != _month_end(anchor):
            notes.append("mois_incomplet")
    elif period == "prev_month":
        e = anchor.replace(day=1) - dt.timedelta(days=1)
        s = e.replace(day=1)
    elif period == "qtd":
        s, e = dt.date(anchor.year, 3 * ((anchor.month - 1) // 3) + 1, 1), anchor
        notes.append("trimestre_en_cours")
    elif period == "ytd":
        s, e = dt.date(anchor.year, 1, 1), anchor
        notes.append("annee_en_cours")
    else:
        s, e = _parse(start, "début"), _parse(end, "fin")
    if e < s:
        raise AnalyticsError("periode_inversee", "La fin de la période précède son début.")
    if (e - s).days + 1 > MAX_PERIOD_DAYS:
        raise AnalyticsError("periode_trop_longue", f"Période limitée à {MAX_PERIOD_DAYS} jours.")
    return {"start": s, "end": e, "days": (e - s).days + 1, "notes": notes}


def resolve_compare(cur: Dict[str, Any], mode: str, start: Optional[str] = None,
                    end: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if mode not in COMPARES:
        raise AnalyticsError("comparaison_inconnue", f"Comparaison inconnue : {mode}.")
    s, e, n = cur["start"], cur["end"], cur["days"]
    notes = []
    if mode == "none":
        return None
    if mode == "previous":
        rs, re_ = s - dt.timedelta(days=n), s - dt.timedelta(days=1)
    elif mode == "shift364":
        rs, re_ = s - dt.timedelta(days=364), e - dt.timedelta(days=364)
        notes.append("decalage_364_jours")
    elif mode == "yoy":
        rs, re_ = minus_year(s), minus_year(e)
        if any(d.month == 2 and d.day == 29 for d in (s, e)):
            notes.append("29_fevrier_ramene_au_28")
    else:
        rs, re_ = _parse(start, "début de la référence"), _parse(end, "fin de la référence")
        if re_ < rs:
            raise AnalyticsError("periode_inversee", "La fin de la période de référence précède son début.")
        if (re_ - rs).days + 1 > MAX_PERIOD_DAYS:
            raise AnalyticsError("periode_trop_longue", f"Période limitée à {MAX_PERIOD_DAYS} jours.")
        if rs <= e and s <= re_:
            notes.append("periodes_qui_se_chevauchent")
    days = (re_ - rs).days + 1
    if days != n:
        notes.append("durees_differentes")
    return {"start": rs, "end": re_, "days": days, "notes": notes, "mode": mode}


# ------------------------------------------------------------------------------------------------ agrégats
def per_series(D: Data, s: dt.date, e: dt.date) -> Dict[str, np.ndarray]:
    """Vecteurs par série sur [s, e] (une lecture des lignes, `bincount`) ; indépendants des filtres (mis en cache)."""
    key = (D.key, _ordinal(s), _ordinal(e))
    with _lock:
        hit = _agg_cache.get(key)
        if hit is not None:
            _agg_cache.move_to_end(key)
            return hit
    m = (D.day >= _ordinal(s)) & (D.day <= _ordinal(e))
    idx = D.sid[m]
    n = len(D.series)

    def bc(w: Optional[np.ndarray]) -> np.ndarray:
        return np.bincount(idx, weights=None if w is None else w[m].astype("float64"), minlength=n).astype("float64")
    out = {"q": bc(D.q), "obs": bc(D.obs), "unknown": bc(D.unknown), "closed": bc(D.closed), "rows": bc(None),
           "rev": bc(D.rev), "rev_unknown": bc(D.rev_unknown), "rev_est": bc(D.rev_est),
           "priced_obs": bc(D.priced_obs), "sales": bc(D.obs & (D.q != 0)), "ret": bc(D.ret), "zero": bc(D.zero),
           "stockout": bc(D.stockout), "promo": bc(D.promo)}
    with _lock:
        _agg_cache[key] = out
        while len(_agg_cache) > 32:
            _agg_cache.popitem(last=False)
    return out


def _out_days(D: Data, s: dt.date, e: dt.date) -> int:
    """Jours de la période hors de l'historique publié (avant le premier ou après le dernier jour)."""
    before = max(0, (min(e, D.start - dt.timedelta(days=1)) - s).days + 1) if s < D.start else 0
    after = max(0, (e - max(s, D.end + dt.timedelta(days=1))).days + 1) if e > D.end else 0
    return before + after


def variation(cur: Optional[float], ref: Optional[float]) -> Dict[str, Any]:
    """100 → 120 : +20 et +20 % ; 0 → 50 : +50, % indisponible ; 0 → 0 : 0, % indisponible ; inconnu : rien."""
    if cur is None or ref is None:
        return {"abs": None, "pct": None, "pct_reason": "valeur_inconnue", "status": "non_calculable"}
    d = float(cur) - float(ref)
    if ref > 0:
        return {"abs": d, "pct": d / float(ref) * 100.0, "pct_reason": None, "status": "calculee"}
    return {"abs": d, "pct": None, "pct_reason": "reference_nulle" if ref == 0 else "reference_negative",
            "status": "calculee"}


@dataclass
class Selection:
    mask: np.ndarray
    unit: Optional[str]
    currency: Optional[str]
    units_present: List[str]
    currencies_present: List[str]
    filters: Dict[str, Any]


def select(D: Data, stores: Optional[List[str]] = None, products: Optional[List[str]] = None,
           q: Optional[str] = None, unit: Optional[str] = None, currency: Optional[str] = None) -> Selection:
    """Population : séries des magasins / produits choisis (et de la recherche), sur TOUTE la population."""
    S = D.series
    m = np.ones(len(S), dtype=bool)
    unknown_filters = []
    if stores:
        if len(stores) > MAX_LIST:
            raise AnalyticsError("filtre_trop_long", f"{MAX_LIST} magasins au plus.")
        known = set(D.stores)
        unknown_filters += [x for x in stores if x not in known]
        m &= S["store_id"].isin(stores).to_numpy()
    if products:
        if len(products) > MAX_LIST:
            raise AnalyticsError("filtre_trop_long", f"{MAX_LIST} produits au plus.")
        m &= S["product_id"].isin(products).to_numpy()
    if q:
        needle = str(q).strip().casefold()
        hay = (S["product_id"].astype(str) + "\x1f" + S["product_label"].fillna("").astype(str) + "\x1f"
               + S["store_id"].astype(str) + "\x1f" + S["store_label"].fillna("").astype(str)).str.casefold()
        m &= hay.str.contains(needle, regex=False).to_numpy()
    units_present = sorted(S.loc[m, "unit"].unique().tolist())
    cur_present = sorted(S.loc[m, "currency"].unique().tolist())
    if unit is not None and unit not in D.units:
        raise AnalyticsError("unite_inconnue", "Unité absente de cet espace.")
    if currency is not None and currency not in D.currencies:
        raise AnalyticsError("devise_inconnue", "Devise absente de cet espace.")
    # unité / devise par défaut : la seule présente, sinon la plus représentée (les autres sont nommées, jamais
    # additionnées) ; NO_UNIT / NO_CURRENCY ne sont jamais choisies d'office s'il existe une valeur déclarée
    def pick(col: str, present: List[str], none: str) -> Optional[str]:
        if not present:
            return None
        counts = S.loc[m, col].value_counts()
        declared = [x for x in counts.index if x != none]
        return (declared or list(counts.index))[0]
    u = unit if unit is not None else pick("unit", units_present, NO_UNIT)
    c = currency if currency is not None else pick("currency", cur_present, NO_CURRENCY)
    return Selection(mask=m, unit=u, currency=c, units_present=units_present, currencies_present=cur_present,
                     filters={"stores": stores or [], "products": products or [], "q": q or "",
                              "unknown_stores": unknown_filters})


def _measure_mask(D: Data, sel: Selection, measure: str) -> np.ndarray:
    S = D.series
    if measure == "quantity":
        return sel.mask & (S["unit"] == sel.unit).to_numpy() if sel.unit is not None else np.zeros(len(S), bool)
    return sel.mask & (S["currency"] == sel.currency).to_numpy() if sel.currency is not None \
        else np.zeros(len(S), bool)


def _total(D: Data, agg: Dict[str, np.ndarray], mask: np.ndarray, measure: str, s: dt.date,
           e: dt.date) -> Dict[str, Any]:
    """Total d'une mesure sur une population ; statut explicite, jamais un 0 pour une absence."""
    n_days = (e - s).days + 1
    out_days = _out_days(D, s, e)
    vals = agg["q"] if measure == "quantity" else agg["rev"]
    unk = int(agg["unknown"][mask].sum())
    obs = int(agg["obs"][mask].sum())
    rev_unk = int(agg["rev_unknown"][mask].sum()) if measure == "revenue" else 0
    rev_est = int(agg["rev_est"][mask].sum()) if measure == "revenue" else 0
    sales = int(agg["sales"][mask].sum())
    if out_days >= n_days:
        return {"value": None, "status": "hors_historique", "unknown_days": 0, "observed_days": 0,
                "out_of_history_days": out_days, "estimated_days": 0, "unpriced_sale_days": 0}
    if obs == 0 and unk > 0:
        value, status = None, "inconnu"
    else:
        value = float(vals[mask].sum())
        status = "partiel" if (unk > 0 or out_days > 0 or rev_unk > 0) else "complet"
    return {"value": value, "status": status, "unknown_days": unk, "observed_days": obs,
            "out_of_history_days": out_days, "estimated_days": rev_est, "unpriced_sale_days": rev_unk,
            "sale_days": sales, "priced_share": (None if measure != "revenue" or sales == 0
                                                 else (sales - rev_unk) / sales)}


def _series_class(ac: Dict[str, np.ndarray], ar: Optional[Dict[str, np.ndarray]]) -> np.ndarray:
    """comparable (observée dans les deux périodes), nouvelle, absente, inconnue (aucune observation), hors."""
    oc = ac["obs"] > 0
    if ar is None:
        return np.where(oc, "courante", np.where(ac["unknown"] > 0, "inconnue", "hors"))
    orf = ar["obs"] > 0
    unk = (ac["unknown"] > 0) | (ar["unknown"] > 0)
    return np.where(oc & orf, "comparable", np.where(oc, "nouvelle", np.where(orf, "absente",
                                                                               np.where(unk, "inconnue", "hors"))))


# ------------------------------------------------------------------------------------------------ analyse
def analyze(ws, *, period: str = "last28", start: Optional[str] = None, end: Optional[str] = None,
            compare: str = "previous", cstart: Optional[str] = None, cend: Optional[str] = None,
            stores: Optional[List[str]] = None, products: Optional[List[str]] = None, q: Optional[str] = None,
            unit: Optional[str] = None, currency: Optional[str] = None, measure: str = "quantity",
            grain: str = "day", dimension: str = "product", sort: str = "contribution", page: int = 1,
            size: int = 50, table_q: Optional[str] = None) -> Dict[str, Any]:
    if measure not in MEASURES:
        raise AnalyticsError("mesure_inconnue", f"Mesure inconnue : {measure}.")
    if grain not in GRAINS:
        raise AnalyticsError("granularite_inconnue", f"Granularité inconnue : {grain}.")
    if dimension not in DIMENSIONS:
        raise AnalyticsError("dimension_inconnue", f"Dimension inconnue : {dimension}.")
    if sort not in SORTS:
        raise AnalyticsError("tri_inconnu", f"Tri inconnu : {sort}.")
    D = load(ws)
    P = resolve_period(D.end, period, start, end)
    R = resolve_compare(P, compare, cstart, cend)
    sel = select(D, stores, products, q, unit, currency)
    if measure == "revenue" and not D.has_price:
        raise AnalyticsError("ca_indisponible", "Chiffre d'affaires indisponible : aucun prix dans vos données.", 409)
    ac = per_series(D, P["start"], P["end"])
    ar = per_series(D, R["start"], R["end"]) if R else None
    mq = _measure_mask(D, sel, "quantity")
    mr = _measure_mask(D, sel, "revenue")
    mm = mq if measure == "quantity" else mr
    cls = _series_class(ac, ar)

    def tot(agg, mask, meas, per):
        return _total(D, agg, mask, meas, per["start"], per["end"]) if agg is not None else None

    kpis = []
    for kid, meas, mask in (("quantity", "quantity", mq), ("revenue", "revenue", mr)):
        if meas == "revenue" and not D.has_price:
            kpis.append({"id": "revenue", "available": False, "reason": "Aucun prix dans vos données : chiffre "
                                                                         "d'affaires non calculable."})
            continue
        c = tot(ac, mask, meas, P)
        r = tot(ar, mask, meas, R) if R else None
        kpis.append({"id": kid, "available": True, "unit": sel.unit if meas == "quantity" else None,
                     "currency": sel.currency if meas == "revenue" else None, "current": c, "reference": r,
                     "variation": variation(c["value"], r["value"]) if r else None})
    # références vendues (au moins une vente > 0) : décompte, sans unité
    sold_c = int(((ac["sales"] > 0) & sel.mask).sum())
    sold_r = int(((ar["sales"] > 0) & sel.mask).sum()) if ar is not None else None
    kpis.append({"id": "references_sold", "available": True, "current": {"value": float(sold_c), "status": "complet"},
                 "reference": {"value": float(sold_r), "status": "complet"} if ar is not None else None,
                 "variation": variation(sold_c, sold_r) if ar is not None else None})
    # moyenne par jour calendaire : seulement si le total de quantité est complet (dénominateur défini)
    qk = kpis[0]

    def per_day(t, per):
        if t is None or t["status"] != "complet":
            return {"value": None, "status": "non_calculable",
                    "reason": "total incomplet (jours inconnus, hors historique)" if t else None}
        return {"value": t["value"] / per["days"], "status": "complet", "days": per["days"]}
    pdc = per_day(qk["current"], P)
    pdr = per_day(qk["reference"], R) if R else None
    kpis.append({"id": "per_day", "available": True, "unit": sel.unit, "current": pdc, "reference": pdr,
                 "variation": variation(pdc["value"], pdr["value"]) if pdr else None})
    if D.has_returns and D.target == "quantity_sold":
        rc = float(ac["ret"][mq].sum())
        rr = float(ar["ret"][mq].sum()) if ar is not None else None
        kpis.append({"id": "returns", "available": True, "unit": sel.unit,
                     "current": {"value": rc, "status": "complet" if not int(ac["unknown"][mq].sum()) else "partiel"},
                     "reference": None if rr is None else {"value": rr, "status": "complet"
                                                           if not int(ar["unknown"][mq].sum()) else "partiel"},
                     "variation": variation(rc, rr) if rr is not None else None})
    else:
        kpis.append({"id": "returns", "available": False,
                     "reason": "Ventes nettes : les retours sont déjà soustraits et ne peuvent pas être isolés."
                     if D.target == "quantity_net" else "Aucun retour dans vos données."})
    perim = _perimeter(D, ac, ar, mm, cls, measure)
    contrib = _contributions(D, ac, ar, mm, cls, measure, dimension) if ar is not None else None
    pv = _price_volume(D, ac, ar, mr, cls) if (ar is not None and D.has_price) else None
    series_ts = timeseries(D, P, R, mm, measure, grain)
    table = breakdown(D, ac, ar, mm, cls, measure, dimension, sort, page, size, table_q)
    return {
        "contract": CONTRACT_VERSION, "dataset_version_id": D.version_id,
        "data": {"start": D.start.isoformat(), "end": D.end.isoformat(), "target": D.target,
                 "has_returns": D.has_returns, "has_price": D.has_price, "categories": None,
                 "categories_reason": "Aucune catégorie ni rayon n'est publié par l'import : analyse par catégorie "
                                      "indisponible."},
        "period": _per_json(P, period), "reference": _per_json(R, compare) if R else None,
        "measure": measure, "grain": grain, "dimension": dimension,
        "filters": {**sel.filters, "unit": sel.unit, "currency": sel.currency, "units_present": sel.units_present,
                    "currencies_present": sel.currencies_present,
                    "series_selected": int(sel.mask.sum()), "series_total": int(len(D.series)),
                    "series_measured": int(mm.sum())},
        "kpis": kpis, "perimeter": perim, "contributions": contrib, "price_volume": pv,
        "timeseries": series_ts, "table": table,
        "facets": {"stores": [{"id": s, "label": _label(D, "store", s)} for s in D.stores[:2000]],
                   "stores_total": len(D.stores), "units": D.units, "currencies": D.currencies},
    }


def _label(D: Data, kind: str, key: str) -> Optional[str]:
    return (D.labels.get(kind) or {}).get(key)


def _per_json(p: Dict[str, Any], kind: str) -> Dict[str, Any]:
    return {"kind": kind, "start": p["start"].isoformat(), "end": p["end"].isoformat(), "days": p["days"],
            "notes": list(p["notes"])}


def _perimeter(D, ac, ar, mask, cls, measure) -> Dict[str, Any]:
    vals_c = ac["q"] if measure == "quantity" else ac["rev"]
    out: Dict[str, Any] = {"total_series": int(mask.sum())}
    for k in ("comparable", "nouvelle", "absente", "inconnue", "hors", "courante"):
        out[k] = int((mask & (cls == k)).sum())
    if ar is None:
        return out
    vals_r = ar["q"] if measure == "quantity" else ar["rev"]
    common = mask & (cls == "comparable")
    unk = int(ac["unknown"][common].sum() + ar["unknown"][common].sum())
    c, r = float(vals_c[common].sum()), float(vals_r[common].sum())
    out["common"] = {"current": c if common.any() else None, "reference": r if common.any() else None,
                     "variation": variation(c, r) if common.any() else variation(None, None),
                     "status": "partiel" if unk else "complet", "unknown_days": unk}
    out["explanation"] = ("Périmètre commun : références avec au moins une vente observée (quantité connue) dans les "
                          "deux périodes. Exclues : nouvelles (observées seulement sur la période), absentes "
                          "(seulement sur la référence), inconnues (aucune observation, jours inconnus).")
    return out


def _group_keys(D: Data, dimension: str) -> np.ndarray:
    S = D.series
    if dimension == "store":
        return S["store_id"].to_numpy(dtype=object)
    if dimension == "product":
        return S["product_id"].to_numpy(dtype=object)
    return (S["store_id"] + " / " + S["product_id"]).to_numpy(dtype=object)


def _contributions(D, ac, ar, mask, cls, measure, dimension) -> Dict[str, Any]:
    vc = ac["q"] if measure == "quantity" else ac["rev"]
    vr = ar["q"] if measure == "quantity" else ar["rev"]
    delta = vc - vr
    part = {k: float(delta[mask & (cls == k)].sum()) for k in ("comparable", "nouvelle", "absente")}
    total = float(vc[mask].sum() - vr[mask].sum())
    recon = part["comparable"] + part["nouvelle"] + part["absente"]
    ref_total = float(vr[mask].sum())
    # contribution en points : Δ_i / total de référence × 100 ; la somme des points = variation totale en %.
    # (Une « part de la variation » Δ_i / Δ devient négative ou > 100 % dès que les signes se mélangent.)
    points_ok = ref_total > 0
    g = pd.DataFrame({"key": _group_keys(D, dimension)[mask], "delta": delta[mask], "cls": cls[mask]})
    if g.empty:
        groups = pd.DataFrame(columns=["key", "delta"])
    else:
        groups = g.groupby("key", sort=True)["delta"].sum().reset_index()
    pos = groups[groups["delta"] > 0].sort_values(["delta", "key"], ascending=[False, True]).head(5)
    neg = groups[groups["delta"] < 0].sort_values(["delta", "key"], ascending=[True, True]).head(5)
    shown = float(pos["delta"].sum() + neg["delta"].sum())

    def item(r):
        return {"key": r["key"], "label": _label(D, dimension, r["key"]) if dimension != "series" else None,
                "delta": float(r["delta"]), "points": (float(r["delta"]) / ref_total * 100.0) if points_ok else None}
    return {"total_delta": total, "by_class": part, "reconciled": abs(recon - total) <= 1e-9 * max(1.0, abs(total)),
            "positive": [item(r) for _, r in pos.iterrows()], "negative": [item(r) for _, r in neg.iterrows()],
            "others": total - shown, "others_count": int(len(groups) - len(pos) - len(neg)),
            "others_points": ((total - shown) / ref_total * 100.0) if points_ok else None,
            "total_points": (total / ref_total * 100.0) if points_ok else None,
            "points_available": points_ok,
            "points_reason": None if points_ok else "référence nulle ou négative : aucun pourcentage",
            "dimension": dimension, "note": "Contributions arithmétiques à la variation : aucune cause n'est "
                                            "établie."}


def _price_volume(D, ac, ar, mask, cls) -> Dict[str, Any]:
    """Décomposition exacte du CA par série comparable : R1 − R0 = (Q1−Q0)P0 + (P1−P0)Q0 + (Q1−Q0)(P1−P0), avec
    P = CA / quantité de la période. Seulement si chaque jour de vente des deux périodes a un prix OBSERVÉ."""
    comp = mask & (cls == "comparable")
    q0, q1, r0, r1 = ar["q"], ac["q"], ar["rev"], ac["rev"]
    full = (ac["sales"] == ac["priced_obs"]) & (ar["sales"] == ar["priced_obs"])
    dec = comp & full & (q0 > 0) & (q1 > 0)
    known = (ac["rev_unknown"] == 0) & (ar["rev_unknown"] == 0)
    p0 = np.divide(r0, q0, out=np.zeros_like(r0), where=dec)
    p1 = np.divide(r1, q1, out=np.zeros_like(r1), where=dec)
    vol = float(((q1 - q0) * p0)[dec].sum())
    price = float(((p1 - p0) * q0)[dec].sum())
    inter = float(((q1 - q0) * (p1 - p0))[dec].sum())
    nd = comp & ~dec & known
    unk = mask & ~known
    new = mask & (cls == "nouvelle") & known
    gone = mask & (cls == "absente") & known
    parts = {"volume": vol, "price": price, "interaction": inter,
             "non_decomposable": float((r1 - r0)[nd].sum()), "new": float(r1[new].sum()),
             "absent": float(-r0[gone].sum())}
    total_known = float((r1 - r0)[mask & known].sum())
    s = sum(parts.values())
    return {"currency": None, **parts, "total_known": total_known,
            "reconciled": abs(s - total_known) <= 1e-9 * max(1.0, abs(total_known)),
            "series": {"decomposable": int(dec.sum()), "non_decomposable": int(nd.sum()),
                       "unknown_price": int(unk.sum()), "new": int(new.sum()), "absent": int(gone.sum())},
            "complete": int(unk.sum()) == 0,
            "formula": "Par référence comparable : volume = (Q1 − Q0) × P0 ; prix = (P1 − P0) × Q0 ; interaction = "
                       "(Q1 − Q0) × (P1 − P0) ; P = CA ÷ quantité de la période. Références sans prix observé sur "
                       "tous leurs jours de vente : « non décomposable ». Aucune cause n'est établie."}


# ------------------------------------------------------------------------------------------------ séries temporelles
def _bucket_starts(s: dt.date, e: dt.date, grain: str) -> List[Tuple[dt.date, dt.date]]:
    out = []
    d = s
    while d <= e:
        if grain == "day":
            b0, b1 = d, d
        elif grain == "week":
            b0 = d - dt.timedelta(days=d.weekday())
            b1 = b0 + dt.timedelta(days=6)
        else:
            b0, b1 = d.replace(day=1), _month_end(d)
        out.append((b0, b1))
        d = b1 + dt.timedelta(days=1)
    return out


def _bucket_values(D: Data, mask: np.ndarray, measure: str, s: dt.date, e: dt.date, grain: str,
                   rowmask_cache: Dict[str, Any]) -> List[Dict[str, Any]]:
    o0, o1 = _ordinal(s), _ordinal(e)
    key = (o0, o1)
    if key not in rowmask_cache:
        m = (D.day >= o0) & (D.day <= o1) & mask[D.sid]
        rowmask_cache[key] = m
    m = rowmask_cache[key]
    buckets = _bucket_starts(s, e, grain)
    starts = np.array([_ordinal(max(b0, s)) for b0, _ in buckets], dtype=np.int64)
    bi = np.searchsorted(starts, D.day[m].astype(np.int64), side="right") - 1
    nb = len(buckets)
    v = D.q[m] if measure == "quantity" else D.rev[m]
    val = np.bincount(bi, weights=v, minlength=nb)
    obs = np.bincount(bi, weights=D.obs[m].astype(float), minlength=nb)
    unk = np.bincount(bi, weights=D.unknown[m].astype(float), minlength=nb)
    runk = np.bincount(bi, weights=D.rev_unknown[m].astype(float), minlength=nb) if measure == "revenue" \
        else np.zeros(nb)
    out = []
    for i, (b0, b1) in enumerate(buckets):
        c0, c1 = max(b0, s), min(b1, e)
        outside = _out_days(D, c0, c1)
        n = (c1 - c0).days + 1
        cut = c0 != b0 or c1 != b1
        if outside >= n:
            value, status = None, "hors_historique"
        elif obs[i] == 0 and unk[i] > 0:
            value, status = None, "inconnu"
        else:
            value = float(val[i])
            status = "partiel" if (unk[i] > 0 or runk[i] > 0 or outside > 0) else "complet"
        out.append({"start": c0.isoformat(), "end": c1.isoformat(), "days": n, "cut": cut, "value": value,
                    "status": status, "unknown_days": int(unk[i])})
    return out


def timeseries(D: Data, P, R, mask, measure: str, grain: str) -> Dict[str, Any]:
    cache: Dict[str, Any] = {}
    cur = _bucket_values(D, mask, measure, P["start"], P["end"], grain, cache)
    ref = _bucket_values(D, mask, measure, R["start"], R["end"], grain, cache) if R else None
    align = "position"
    if R and grain == "day" and R.get("mode") == "yoy":
        # mêmes dates N-1 : alignement par date ; le 29 février courant n'a pas d'homologue (null, signalé)
        by = {x["start"]: x for x in ref}
        ref = [by.get(minus_year(dt.date.fromisoformat(x["start"])).isoformat())
               if not (x["start"][5:] == "02-29") else None for x in cur]
        align = "date_n_1"
    return {"grain": grain, "measure": measure, "current": cur, "reference": ref, "align": align}


# ------------------------------------------------------------------------------------------------ tableau
def breakdown(D: Data, ac, ar, mask, cls, measure, dimension, sort, page, size, table_q=None,
              all_rows: bool = False) -> Dict[str, Any]:
    vc = ac["q"] if measure == "quantity" else ac["rev"]
    vr = ar["q"] if ar is not None and measure == "quantity" else (ar["rev"] if ar is not None else None)
    g = pd.DataFrame({"key": _group_keys(D, dimension), "cur": vc, "obs_c": ac["obs"], "unk_c": ac["unknown"],
                      "zero_c": ac["zero"], "stockout_c": ac["stockout"], "runk_c": ac["rev_unknown"],
                      "est_c": ac["rev_est"]})
    if vr is not None:
        g["ref"], g["obs_r"], g["unk_r"], g["runk_r"] = vr, ar["obs"], ar["unknown"], ar["rev_unknown"]
    g["n"] = 1
    g = g[mask]
    agg = {c: "sum" for c in g.columns if c != "key"}
    t = g.groupby("key", sort=True).agg(agg).reset_index() if not g.empty else g.assign(n=0)
    rows = []
    for r in t.to_dict("records"):
        cur_known = not (r["obs_c"] == 0 and r["unk_c"] > 0)
        cur = float(r["cur"]) if cur_known else None
        ref = None
        status = "courante" if r["obs_c"] > 0 else ("inconnue" if r["unk_c"] > 0 else "sans_ligne")
        if vr is not None:
            ref_known = not (r["obs_r"] == 0 and r["unk_r"] > 0)
            ref = float(r["ref"]) if ref_known else None
            oc, orf = r["obs_c"] > 0, r["obs_r"] > 0
            status = "comparable" if oc and orf else "nouvelle" if oc else "absente" if orf else \
                ("inconnue" if (r["unk_c"] + r["unk_r"]) > 0 else "sans_ligne")
        partial = (r["unk_c"] > 0 or (measure == "revenue" and r["runk_c"] > 0)
                   or (vr is not None and (r["unk_r"] > 0 or (measure == "revenue" and r["runk_r"] > 0))))
        rows.append({"key": r["key"], "label": _label(D, dimension, r["key"]) if dimension != "series" else None,
                     "series": int(r["n"]), "current": cur, "reference": ref,
                     "variation": variation(cur, ref) if vr is not None else None, "status": status,
                     "partial": bool(partial), "observed_days": int(r["obs_c"]), "unknown_days": int(r["unk_c"]),
                     "zero_days": int(r["zero_c"]), "stockout_days": int(r["stockout_c"]),
                     "estimated_days": int(r["est_c"]) if measure == "revenue" else 0})
    if table_q:
        needle = str(table_q).strip().casefold()
        rows = [x for x in rows if needle in str(x["key"]).casefold() or needle in str(x["label"] or "").casefold()]
    rows = _sort(rows, sort)
    total = len(rows)
    size = max(1, min(int(size), 200))
    pages = max(1, -(-total // size))
    page = max(1, min(int(page), pages))
    out = rows if all_rows else rows[(page - 1) * size: page * size]
    return {"rows": out, "total": total, "page": page, "pages": pages, "size": size, "sort": sort,
            "unknown_rows": sum(1 for x in rows if x["current"] is None), "dimension": dimension}


def _sort(rows: List[Dict[str, Any]], sort: str) -> List[Dict[str, Any]]:
    """Tri déterministe (clé en dernier critère) ; une valeur INCONNUE n'est jamais classée comme une petite valeur :
    elle forme un bloc séparé, en fin de liste, signalé (`unknown_rows`)."""
    def d(x):
        v = x.get("variation") or {}
        return v.get("abs")
    keyf = {
        "ventes": (lambda x: x["current"], True),
        "hausse": (d, True), "baisse": (d, False),
        "contribution": (lambda x: None if d(x) is None else abs(d(x)), True),
        "nouvelles": (lambda x: (1 if x["status"] == "nouvelle" else 0, x["current"])
                      if x["current"] is not None else None, True),
        "ventes_nulles": (lambda x: (1 if (x["observed_days"] > 0 and x["current"] == 0) else 0,
                                     -(x["current"] or 0)) if x["current"] is not None else None, True),
        "code": (lambda x: 0, False),
    }[sort]
    f, desc = keyf
    known = [x for x in rows if f(x) is not None]
    unknown = [x for x in rows if f(x) is None]
    known.sort(key=lambda x: str(x["key"]))
    known.sort(key=f, reverse=desc)
    unknown.sort(key=lambda x: str(x["key"]))
    return known + unknown


# ------------------------------------------------------------------------------------------------ export
def export_csv(ws, **params) -> Tuple[str, str]:
    """Tableau détaillé COMPLET (toutes les pages) ; mêmes nombres que l'écran ; cellules texte protégées contre les
    formules ; identifiants écrits tels quels (zéros initiaux conservés) ; aucune dépendance à un tableur."""
    from src.ingestion.quality.quarantine import safe_cell
    measure = params.get("measure", "quantity")
    dimension = params.get("dimension", "product")
    sort = params.get("sort", "contribution")
    D = load(ws)
    P = resolve_period(D.end, params.get("period", "last28"), params.get("start"), params.get("end"))
    R = resolve_compare(P, params.get("compare", "previous"), params.get("cstart"), params.get("cend"))
    sel = select(D, params.get("stores"), params.get("products"), params.get("q"), params.get("unit"),
                 params.get("currency"))
    if measure not in MEASURES or dimension not in DIMENSIONS or sort not in SORTS:
        raise AnalyticsError("parametre_invalide", "Paramètre d'export invalide.")
    if measure == "revenue" and not D.has_price:
        raise AnalyticsError("ca_indisponible", "Chiffre d'affaires indisponible : aucun prix dans vos données.", 409)
    ac = per_series(D, P["start"], P["end"])
    ar = per_series(D, R["start"], R["end"]) if R else None
    mm = _measure_mask(D, sel, measure)
    cls = _series_class(ac, ar)
    tb = breakdown(D, ac, ar, mm, cls, measure, dimension, sort, 1, 200, params.get("table_q"), all_rows=True)
    what = (f"{'quantité' if measure == 'quantity' else 'chiffre d affaires'} en "
            f"{(sel.unit if measure == 'quantity' else sel.currency) or 'non déclaré'}")
    head = ["cle", "libelle", "references", "periode", "valeur_periode", "reference", "valeur_reference",
            "ecart", "ecart_pct", "statut", "partiel", "jours_observes", "jours_inconnus", "jours_vente_nulle",
            "jours_rupture"]
    buf = io.StringIO()
    per = f"{P['start'].isoformat()}..{P['end'].isoformat()}"
    rper = f"{R['start'].isoformat()}..{R['end'].isoformat()}" if R else ""

    def num(v):
        if v is None:
            return ""
        f = float(v)
        return str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f)
    buf.write(";".join(head) + "\n")
    for x in tb["rows"]:
        v = x["variation"] or {}
        cells = [safe_cell(x["key"]), safe_cell(x["label"] or ""), str(x["series"]), per, num(x["current"]), rper,
                 num(x["reference"]), num(v.get("abs")), num(v.get("pct")), x["status"], "oui" if x["partial"] else
                 "non", str(x["observed_days"]), str(x["unknown_days"]), str(x["zero_days"]), str(x["stockout_days"])]
        buf.write(";".join(_csv_cell(c) for c in cells) + "\n")
    buf.write(_csv_cell(safe_cell(f"Mesure : {what}. Valeur vide = inconnue (jamais zéro). Ventes observées "
                                  "seulement : aucune prévision ni imputation.")) + "\n")
    name = f"analyse_ventes_{dimension}_{P['start'].isoformat()}_{P['end'].isoformat()}.csv"
    return buf.getvalue(), name


def _csv_cell(s: str) -> str:
    """Cellule CSV (RFC 4180, séparateur « ; ») : guillemets doublés, retours à la ligne et séparateurs conservés."""
    s = "" if s is None else str(s)
    if any(ch in s for ch in (';', '"', "\n", "\r")):
        return '"' + s.replace('"', '""') + '"'
    return s
