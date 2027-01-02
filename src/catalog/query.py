"""Lectures du référentiel produits (M06-L09-BIS) : liste paginée, facettes, fiche produit, comparaison de versions,
export, correspondance pour les analyses. Lecture seule ; aucune lecture ne déclenche d'entraînement, de prévision
ni de calcul de stock.

La liste couvre l'union des références du référentiel et des codes vendus : un code vendu absent du référentiel y
figure « non classé » (c'est ce que le filtre « Produits non classés » montre)."""
from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.catalog import contract as C
from src.catalog import store as S

MAX_PAGE = 200
MAX_FACET = 300
_joined: "OrderedDict[Tuple, pd.DataFrame]" = OrderedDict()
_lock = threading.Lock()


def resolve_version(ws_path, version: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame],
                                                               Dict[str, Any]]:
    man = S.manifest(ws_path)
    vid = version or man.get("current")
    e = S.entry(man, vid)
    if version and e is None:
        raise C.CatalogError("version_inconnue", "Version du référentiel introuvable.", 404)
    if e is None:
        return None, None, man
    return e, S.read_version(ws_path, e["id"], man), man


def version_info(e: Optional[Dict[str, Any]], man: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if e is None:
        return None
    return {"id": e["id"], "published_at": e["published_at"], "active": e["id"] == man.get("current"),
            "intent": e["intent"], "references": (e.get("stats") or {}).get("references_after")}


def _sales(ws):
    from src.analytics import sales as A
    try:
        return A.load(ws)
    except A.AnalyticsError:
        return None


def joined(ws, version: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]], Dict[str, Any], Any]:
    """Table de travail (une ligne par code) : colonnes du contrat + `in_catalog`, `sold`, `stores` ; mise en cache par
    (espace, version du référentiel, version des ventes). Codes triés (ordre des points de code)."""
    e, df, man = resolve_version(ws.path, version)
    D = _sales(ws)
    key = (str(ws.path), e["id"] if e else None, e["fingerprint"] if e else None, D.key if D is not None else None)
    with _lock:
        hit = _joined.get(key)
        if hit is not None:
            _joined.move_to_end(key)
            return hit, e, man, D
    cat = df if df is not None else pd.DataFrame(columns=list(C.FIELDS))
    cat = cat.assign(in_catalog=True)
    if D is not None:
        st = D.series.groupby("product_id", sort=False)["store_id"].nunique()
        sold = pd.DataFrame({"product_id": st.index.astype(str), "stores": st.to_numpy(dtype=np.int64)})
        lab = D.series.drop_duplicates("product_id").set_index("product_id")["product_label"]
        sold["sales_label"] = sold["product_id"].map(lab)
    else:
        sold = pd.DataFrame(columns=["product_id", "stores", "sales_label"])
    out = cat.merge(sold, on="product_id", how="outer")
    out["in_catalog"] = out["in_catalog"].eq(True)
    out["sold"] = out["stores"].notna()
    out["stores"] = out["stores"].fillna(0).astype(np.int64)
    for c in C.FIELDS[1:]:
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    out["sales_label"] = out["sales_label"].astype(object).where(out["sales_label"].notna(), None)
    out = out.sort_values("product_id", kind="stable").reset_index(drop=True)
    # colonne de recherche (casse et accents conservés ; comparaison insensible à la casse)
    out["_hay"] = (out["product_id"].astype(str) + "\x1f" + out["label"].fillna("").astype(str) + "\x1f"
                   + out["sales_label"].fillna("").astype(str) + "\x1f" + out["brand"].fillna("").astype(str)
                   ).str.casefold()
    with _lock:
        _joined[key] = out
        while len(_joined) > 6:
            _joined.popitem(last=False)
    return out, e, man, D


def invalidate() -> None:
    with _lock:
        _joined.clear()
        _class_maps_cache.clear()
    S.invalidate()


def available_dimensions(df: Optional[pd.DataFrame]) -> List[str]:
    if df is None or df.empty:
        return []
    return [d for d in C.DIMENSIONS if d in df and df[d].notna().any()]


def _masks(t: pd.DataFrame, q: Optional[str], filters: Dict[str, List[str]], status: str
           ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Masques booléens : (recherche ∧ état, {dimension: masque de son filtre}). M06-L10-H (UX-92) : chaque masque est
    calculé UNE fois par requête, puis combiné pour la liste et pour chaque facette (résultats identiques)."""
    m = np.ones(len(t), dtype=bool)
    if q:
        m &= t["_hay"].str.contains(str(q).strip().casefold(), regex=False).to_numpy()
    if status == "unclassified":                   # vendu, absent du référentiel
        m &= (t["sold"] & ~t["in_catalog"]).to_numpy()
    elif status == "incomplete":                   # au référentiel, au moins un niveau utilisé non renseigné
        dims = [d for d in C.DIMENSIONS if t[d].notna().any()]
        m &= (t["in_catalog"] & t[dims].isna().any(axis=1)).to_numpy() if dims else np.zeros(len(t), bool)
    elif status == "not_sold":
        m &= (t["in_catalog"] & ~t["sold"]).to_numpy()
    elif status == "catalog":
        m &= t["in_catalog"].to_numpy()
    elif status != "all":
        raise C.CatalogError("filtre_inconnu", "Filtre d'état inconnu.")
    per_dim = {}
    for dim, values in (filters or {}).items():
        if dim not in C.DIMENSIONS or not values:
            continue
        want = set(values)
        col = t[dim]
        hit = col.isin(want - {C.UNCLASSIFIED}).to_numpy()
        if C.UNCLASSIFIED in want:
            hit |= col.isna().to_numpy()
        per_dim[dim] = hit
    return m, per_dim


def _combine(base: np.ndarray, per_dim: Dict[str, np.ndarray], skip: Optional[str] = None) -> np.ndarray:
    m = base.copy()
    for d, hit in per_dim.items():
        if d != skip:
            m &= hit
    return m


def _row(r: Dict[str, Any]) -> Dict[str, Any]:
    return {"product_id": r["product_id"], "label": r["label"], "sales_label": r["sales_label"],
            **{d: r[d] for d in C.DIMENSIONS}, "in_catalog": bool(r["in_catalog"]), "sold": bool(r["sold"]),
            "stores": int(r["stores"])}


def listing(ws, *, version: Optional[str] = None, q: Optional[str] = None,
            filters: Optional[Dict[str, List[str]]] = None, status: str = "all", page: int = 1,
            size: int = 50, sort: str = "code") -> Dict[str, Any]:
    t, e, man, D = joined(ws, version)
    dims = available_dimensions(t[t["in_catalog"]])
    base, per_dim = _masks(t, q, filters or {}, status)
    f = t[_combine(base, per_dim)]
    if sort == "label":
        f = f.assign(_k=f["label"].fillna(f["sales_label"]).fillna("").str.casefold()).sort_values(
            ["_k", "product_id"], kind="stable")
    elif sort in C.DIMENSIONS:
        f = f.sort_values([sort, "product_id"], kind="stable", na_position="last")
    elif sort != "code":
        raise C.CatalogError("tri_inconnu", "Tri inconnu.")
    size = max(1, min(int(size), MAX_PAGE))
    total = int(len(f))
    pages = max(1, -(-total // size))
    page = max(1, min(int(page), pages))
    rows = [_row(r) for r in f.iloc[(page - 1) * size: page * size].to_dict("records")]
    facets = {}
    for d in dims:
        # facette d'une dimension : calculée SANS son propre filtre (on peut passer d'une famille à une autre), avec
        # les autres filtres, la recherche et l'état
        vc = t[d][_combine(base, per_dim, skip=d)].fillna(C.UNCLASSIFIED).value_counts()
        vals = sorted(vc.items(), key=lambda kv: (kv[0] == C.UNCLASSIFIED, str(kv[0]).casefold()))
        facets[d] = {"values": [{"value": v, "count": int(n)} for v, n in vals[:MAX_FACET]],
                     "total": int(len(vc))}
    counts = {"references": int(t["in_catalog"].sum()), "sold": int(t["sold"].sum()),
              "sold_unclassified": int((t["sold"] & ~t["in_catalog"]).sum()),
              "not_sold": int((t["in_catalog"] & ~t["sold"]).sum())}
    return {"version": version_info(e, man), "sales_version": D.version_id if D is not None else None,
            "dimensions": dims, "labels": {d: C.LABELS[d] for d in C.FIELDS}, "counts": counts,
            "rows": rows, "total": total, "page": page, "pages": pages, "size": size, "sort": sort,
            "facets": facets, "status": status}


def _history_of(ws_path, man: Dict[str, Any], code: str) -> List[Dict[str, Any]]:
    """Valeurs successives de la référence, version par version (seulement quand elles changent)."""
    out: List[Dict[str, Any]] = []
    last = None
    for v in man["versions"]:
        df = S.read_version(ws_path, v["id"], man)
        hit = df[df["product_id"] == code]
        vals = None if hit.empty else {f: hit.iloc[0][f] for f in C.FIELDS[1:]}
        if vals is not None:
            vals = {k: (None if x is None or (isinstance(x, float) and x != x) else x) for k, x in vals.items()}
        if vals != last:
            out.append({"version": v["id"], "published_at": v["published_at"], "intent": v["intent"],
                        "author_id": v["author_id"], "values": vals})
            last = vals
    return out


def product(ws, code: str, *, version: Optional[str] = None) -> Dict[str, Any]:
    """Fiche d'une référence : identité, classification, provenance, historique, magasins, ventes observées (28 derniers
    jours publiés) et liens vers la prévision et la situation de stock déjà publiées (aucun calcul déclenché)."""
    t, e, man, D = joined(ws, version)
    hit = t[t["product_id"] == code]
    if hit.empty:
        raise C.CatalogError("reference_inconnue", "Référence inconnue dans cet espace (ni au référentiel, ni dans les "
                                                   "ventes publiées).", 404)
    r = _row(hit.iloc[0].to_dict())
    hist = _history_of(ws.path, man, code) if man["versions"] else []
    prov = next((h for h in reversed(hist) if h["values"] is not None), None)
    stores: List[Dict[str, Any]] = []
    sales: Optional[Dict[str, Any]] = None
    if D is not None and r["sold"]:
        from src.analytics import sales as A
        sm = (D.series["product_id"] == code).to_numpy()
        for s in sorted(D.series.loc[sm, "store_id"].unique().tolist()):
            stores.append({"id": s, "label": (D.labels.get("store") or {}).get(s)})
        import datetime as dt
        end = D.end
        start = max(D.start, end - dt.timedelta(days=27))
        agg = A.per_series(D, start, end)
        per_unit = []
        for unit in sorted(D.series.loc[sm, "unit"].unique().tolist()):
            mask = sm & (D.series["unit"] == unit).to_numpy()
            tq = A._total(D, agg, mask, "quantity", start, end)
            per_unit.append({"unit": None if unit == A.NO_UNIT else unit, "quantity": tq})
        per_cur = []
        if D.has_price:
            for cur in sorted(D.series.loc[sm, "currency"].unique().tolist()):
                mask = sm & (D.series["currency"] == cur).to_numpy()
                per_cur.append({"currency": None if cur == A.NO_CURRENCY else cur,
                                "revenue": A._total(D, agg, mask, "revenue", start, end)})
        sales = {"start": start.isoformat(), "end": end.isoformat(), "by_unit": per_unit, "by_currency": per_cur,
                 "sales_version": D.version_id}
    return {"reference": r, "version": version_info(e, man), "provenance": prov, "history": hist,
            "stores": stores, "sales": sales, "labels": {d: C.LABELS[d] for d in C.FIELDS},
            "links": _links(ws, code, stores)}


def _links(ws, code: str, stores: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Accès aux prévisions et à la situation de stock DÉJÀ publiées (liens seulement : rien n'est lu ni calculé ici)."""
    return {"forecast": [{"store": s["id"], "serie": f"{s['id']}|{code}"} for s in stores[:20]],
            "stock": [{"store": s["id"], "p": f"{s['id']}|{code}"} for s in stores[:20]]}


def compare(ws_path, a: str, b: str, *, page: int = 1, size: int = 50, change: Optional[str] = None
            ) -> Dict[str, Any]:
    man = S.manifest(ws_path)
    ea, eb = S.entry(man, a), S.entry(man, b)
    if ea is None or eb is None:
        raise C.CatalogError("version_inconnue", "Version du référentiel introuvable.", 404)
    da, db = S.read_version(ws_path, a, man), S.read_version(ws_path, b, man)
    _, stats, changes = S.merge(da, db, list(C.FIELDS), "replace")
    if change and not changes.empty:
        changes = changes[changes["change"] == change]
    size = max(1, min(int(size), MAX_PAGE))
    total = int(len(changes))
    pages = max(1, -(-total // size))
    page = max(1, min(int(page), pages))
    rows = changes.iloc[(page - 1) * size: page * size].to_dict("records") if total else []
    return {"from": version_info(ea, man), "to": version_info(eb, man), "stats": stats, "rows": rows,
            "total": total, "page": page, "pages": pages, "size": size}


def export_csv(ws, version: Optional[str] = None) -> Tuple[str, str]:
    """Export de la version (tous les codes du référentiel), cellules protégées contre les formules de tableur, codes
    écrits tels quels ; séparateur « ; » ; ligne de pied avec la version."""
    from src.analytics.sales import _csv_cell
    from src.ingestion.quality.quarantine import safe_cell
    e, df, man = resolve_version(ws.path, version)
    if e is None:
        raise C.CatalogError("aucun_referentiel", "Aucun référentiel publié : rien à exporter.", 409)
    lines = [";".join(C.FIELDS)]
    for rec in df.reindex(columns=list(C.FIELDS)).itertuples(index=False, name=None):
        lines.append(";".join(_csv_cell(safe_cell("" if v is None or (isinstance(v, float) and v != v) else str(v)))
                              for v in rec))
    lines.append(_csv_cell(safe_cell(f"Référentiel produits, version {e['id']} publiée le {e['published_at']}.")))
    return "\n".join(lines) + "\n", f"referentiel_produits_{e['id']}.csv"


def group_map(ws, version: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Dict[str, Dict[str, str]],
                                                          List[str]]:
    """Pour les analyses : {dimension: {code: valeur}} de la version demandée (active par défaut), et dimensions
    disponibles. Codes absents = non classés (décidé par l'appelant)."""
    e, df, man = resolve_version(ws.path, version)
    if e is None:
        return None, {}, []
    dims = available_dimensions(df)
    maps = {d: {k: v for k, v in zip(df["product_id"], df[d]) if v is not None and not (isinstance(v, float) and v != v)}
            for d in dims}
    labels = {k: v for k, v in zip(df["product_id"], df["label"]) if v is not None
              and not (isinstance(v, float) and v != v)}
    return {**version_info(e, man), "fingerprint": e["fingerprint"], "labels": labels}, maps, dims


FILTER_DIMENSIONS: Tuple[str, ...] = ("department", "aisle", "family", "category", "brand")
_class_maps_cache: "OrderedDict[Tuple, Dict[str, Dict[str, str]]]" = OrderedDict()


def _class_maps(ws_path, e: Optional[Dict[str, Any]], df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, str]]:
    """{dimension: {code: valeur}} des niveaux RENSEIGNÉS d'une version (M06-L10-H) ; mis en cache par (espace,
    version, empreinte), comme l'instantané lui-même : une version est immuable, l'empreinte change sinon."""
    if e is None or df is None:
        return {}
    key = (str(ws_path), e["id"], e["fingerprint"])
    with _lock:
        hit = _class_maps_cache.get(key)
        if hit is not None:
            _class_maps_cache.move_to_end(key)
            return hit
    out = {}
    for d in FILTER_DIMENSIONS:
        if d in df:
            sub = df[["product_id", d]]
            sub = sub[sub[d].notna()]
            out[d] = dict(zip(sub["product_id"].astype(str), sub[d].astype(str)))
    with _lock:
        _class_maps_cache[key] = out
        while len(_class_maps_cache) > 6:
            _class_maps_cache.popitem(last=False)
    return out


def parse_filters(raw: Dict[str, Optional[str]]) -> Dict[str, str]:
    """M06-L10-F : filtres descriptifs `{dimension: valeur}` (une valeur par dimension ; `UNCLASSIFIED` = non classé).
    Dimension inconnue ou valeur vide → ignorée par l'appelant HTTP (paramètre absent), jamais devinée."""
    out = {}
    for d, v in raw.items():
        if d not in FILTER_DIMENSIONS:
            raise C.CatalogError("dimension_inconnue", f"Dimension de classification inconnue : {d}.")
        if v is None or str(v).strip() == "":
            continue
        if len(str(v)) > 200:
            raise C.CatalogError("valeur_trop_longue", "Valeur de classification trop longue.")
        out[d] = str(v)
    return out


def selector(ws, filters: Dict[str, str]) -> Tuple[Dict[str, Any], Any]:
    """M06-L10-F : restreint une population de produits par classification, sur la version ACTIVE du référentiel.

    Renvoie (description, `keep(codes) -> masque booléen`). Un code absent du référentiel, ou dont le niveau n'est pas
    renseigné, est « non classé » : il n'est retenu que par la valeur `UNCLASSIFIED`. Sans référentiel publié, tout
    est non classé. Aucune modification de prévision, de seuil ni de recommandation : c'est un filtre d'affichage."""
    e, df, man = resolve_version(ws.path, None)
    dims = available_dimensions(df)
    known = _class_maps(ws.path, e, df)
    maps = {d: known.get(d, {}) for d in filters}

    def keep(codes) -> np.ndarray:
        # accès direct au dictionnaire : coût proportionnel aux codes demandés, pas à la taille du référentiel
        s = [str(c) for c in codes]
        m = np.ones(len(s), dtype=bool)
        for d, v in filters.items():
            mp, u = maps[d], C.UNCLASSIFIED
            m &= np.fromiter((mp.get(c, u) == v for c in s), dtype=bool, count=len(s))
        return m

    info = {"filters": [{"dimension": d, "label": C.LABELS[d], "value": v,
                         "value_text": "Non classé" if v == C.UNCLASSIFIED else v} for d, v in filters.items()],
            "catalog_version": version_info(e, man), "catalog_fingerprint": e["fingerprint"] if e else None,
            "dimensions_available": dims}
    return info, keep


def facet_values(ws, codes, dims: Optional[List[str]] = None) -> Dict[str, Any]:
    """Valeurs proposées pour chaque dimension, comptées sur la population `codes` (produits de la page), non classés
    compris. Version active du référentiel."""
    e, df, man = resolve_version(ws.path, None)
    have = available_dimensions(df)
    s = sorted(set(map(str, codes)))
    out = {}
    for d in (dims or [x for x in FILTER_DIMENSIONS if x in have]):
        if d not in have:
            continue
        mp = _class_maps(ws.path, e, df).get(d, {})
        vc = Counter(mp.get(c, C.UNCLASSIFIED) for c in s)
        vals = [{"value": k, "count": int(n)} for k, n in sorted(vc.items(), key=lambda kv: (kv[0] == C.UNCLASSIFIED, kv[0]))]
        out[d] = {"label": C.LABELS[d], "values": vals[:MAX_FACET], "truncated": len(vals) > MAX_FACET}
    return {"catalog_version": version_info(e, man), "dimensions": out}


def lookup(ws, codes: List[str]) -> Dict[str, Any]:
    """Libellés et classifications d'une liste de codes (≤ 500) pour l'affichage dans Prévoir et Approvisionner."""
    if len(codes) > 500:
        raise C.CatalogError("trop_de_codes", "500 codes au plus.")
    e, df, man = resolve_version(ws.path, None)
    if e is None:
        return {"version": None, "items": {}}
    sub = df[df["product_id"].isin(set(codes))]
    items = {r["product_id"]: {f: (None if r[f] is None or (isinstance(r[f], float) and r[f] != r[f]) else r[f])
                               for f in C.FIELDS[1:]} for r in sub.to_dict("records")}
    return {"version": version_info(e, man), "items": items, "dimensions": available_dimensions(df),
            "labels": {d: C.LABELS[d] for d in C.FIELDS}}
