"""Lectures métier de l'inventaire et des recommandations (M05-L09-B) : résumé, liste paginée, fiche produit,
fournisseurs, préparation des données, imports, saisie manuelle, scénarios, exports.

Aucune règle de décision n'est réécrite ici : les niveaux, quantités et motifs viennent du jeu de recommandations
immuable (`recommend`) ; la projection d'un scénario réutilise `position.project`. Une donnée indisponible est
publiée comme telle (`null` + motif), jamais comme 0. Aucune somme de quantités entre produits (unités) ni de
montants entre devises.

Index par espace mis en cache par (organisation, espace, version de ventes, version d'inventaire, jeu de
recommandations) : jamais partagé entre organisations ; invalidé à toute écriture.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.inventory import contract as C
from src.inventory import decision_settings as DS
from src.inventory import eligibility as E
from src.inventory import mapping as IM
from src.inventory import position as P
from src.inventory import recommend as R
from src.inventory import store as ST
from src.inventory import temporal as T
from src.workspace.display_labels import display_labels

PERISHABLE_SOON_DAYS = 7            # paramètre d'affichage publié (« proche de la péremption ») ; aucun seuil caché
LEAD_MIN_N = 5                      # effectif minimal pour décrire la variabilité d'un délai observé
FLAGS = ("rupture", "rupture_avant_livraison", "surstock", "retard", "donnees_manquantes", "peremption",
         "a_examiner", "proposition")
SORTS = ("attention", "produit", "magasin", "couverture", "niveau")
_cache: "OrderedDict[Tuple, Dict[str, Any]]" = OrderedDict()
_lock = threading.Lock()
# Ventes récentes par référence (fenêtre de la fiche) : lecture des ventes une fois par version de données, de
# configuration et de date d'observation, au lieu d'une lecture complète à chaque fiche (M06-L05 §14). Copie fidèle
# des lignes lues par `load_sales`, sans calcul ; quatre entrées au plus.
_sales_cache: "OrderedDict[Tuple, Dict[Tuple[str, str], List[Dict[str, Any]]]]" = OrderedDict()
SALES_WINDOW_DAYS = 56
_sales_load = threading.Lock()                          # une seule lecture des ventes à la fois (jamais deux en double)
# M06-L06-A (UX-52) : tables d'inventaire lues une fois par état du manifeste. Les lots publiés sont immuables
# (`store.import_table` n'écrit jamais dans un lot existant) : l'empreinte du manifeste (liste et empreintes des lots)
# identifie exactement le contenu. Chaque appel reçoit des COPIES : un appelant ne peut pas altérer le cache.
_frames_cache: "OrderedDict[Tuple[str, str], Dict[str, Optional[pd.DataFrame]]]" = OrderedDict()
FRAMES_CACHE_MAX = 4


class ViewError(ValueError):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code, self.status = code, status


def invalidate(slug: str) -> None:
    with _lock:
        for k in [k for k in _cache if k[1] == slug]:
            _cache.pop(k, None)
        for k in [k for k in _sales_cache if k[0] == slug]:
            _sales_cache.pop(k, None)
        _frames_cache.clear()                           # clé = chemin + manifeste : vider tout reste exact et simple


def _config_digest(ws) -> str:
    """Empreinte des fichiers qui gouvernent `load_sales` (configuration, réglages) : toute modification change la clé."""
    import hashlib
    h = hashlib.sha256()
    for name in ("pipeline.yaml", "settings.yaml"):
        f = Path(ws.path) / name
        h.update(name.encode())
        h.update(f.read_bytes() if f.exists() else b"-")
    return h.hexdigest()


def _recent_sales(ws, t: Optional[pd.Timestamp]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """Ventes des `SALES_WINDOW_DAYS` jours qui précèdent `t` (toutes les ventes connues si `t` est inconnu), par
    référence, telles que `load_sales` les publie."""
    key = (ws.slug, _dsv(ws), _config_digest(ws), str(t))
    with _lock:
        hit = _sales_cache.get(key)
        if hit is not None:
            _sales_cache.move_to_end(key)
            return hit
    with _sales_load:
        with _lock:
            hit = _sales_cache.get(key)
        return hit if hit is not None else _load_recent_sales(ws, t, key)


def _load_recent_sales(ws, t, key) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    from src.data.load import load_sales
    cfg = ws.config()
    df = load_sales(cfg).df
    d, y = cfg.data.date_col, cfg.data.target
    if t is not None:
        df = df[(df[d] < t) & (df[d] >= t - pd.Timedelta(days=SALES_WINDOW_DAYS))]
    out: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for s, p, day, v in zip(df["store_id"].astype(str), df["product_id"].astype(str), df[d], df[y]):
        out.setdefault((s, p), []).append({"date": str(day.date()), "quantity": _num(v)})
    with _lock:
        _sales_cache[key] = out
        while len(_sales_cache) > 4:
            _sales_cache.popitem(last=False)
    return out


def _prefetch_sales(ws, t) -> None:
    """Prépare en tâche de fond les ventes récentes de la file affichée, pour que la première fiche ouverte ne
    paie pas la lecture complète des ventes. Une erreur ici n'a aucun effet : la fiche relira elle-même.
    `HORIZON_INVENTORY_PREFETCH=0` la désactive (tests)."""
    if os.environ.get("HORIZON_INVENTORY_PREFETCH", "1") == "0":
        return

    def run():
        try:
            _recent_sales(ws, t)
        except Exception:
            pass
    threading.Thread(target=run, name="horizon-inv-sales", daemon=True).start()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _num(v) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) or np.isinf(f) else f


def _dsv(ws) -> Optional[str]:
    from src.workspace import versions as V
    return (V.read_current(ws.path) or {}).get("dataset_version_id")


def _manifest_digest(ws) -> str:
    import hashlib
    f = Path(ws.path) / ST.MANIFEST
    return hashlib.sha256(f.read_bytes() if f.exists() else b"-").hexdigest()


def _frames(ws) -> Dict[str, Optional[pd.DataFrame]]:
    key = (str(Path(ws.path).resolve()), _manifest_digest(ws))
    with _lock:
        hit = _frames_cache.get(key)
        if hit is not None:
            _frames_cache.move_to_end(key)
    if hit is None:
        hit = {}
        for k in C.TABLES:
            f = ST.read(ws.path, k)
            hit[k] = f if f is not None and not f.empty else None
        # le manifeste a-t-il changé pendant la lecture ? alors ne rien garder (lecture rejouée au prochain appel)
        if _manifest_digest(ws) == key[1]:
            with _lock:
                _frames_cache[key] = hit
                while len(_frames_cache) > FRAMES_CACHE_MAX:
                    _frames_cache.popitem(last=False)
    return {k: (None if f is None else f.copy()) for k, f in hit.items()}


def _series_units(ws) -> Dict[Tuple[str, str], str]:
    from src.forecasting import units as U
    try:
        cfg = ws.config()
    except Exception:                                   # espace sans données : aucune unité
        return {}
    m = U.key_map(U.for_training(cfg), cfg.data.series_cols) or {}
    out = {}
    for k, v in m.items():
        if " / " in k and v and v != U.UNKNOWN:
            s, p = k.split(" / ", 1)
            out[(s, p)] = v
    return out


def _reference_date(ws, rec: Optional[Dict[str, Any]], frames) -> Optional[pd.Timestamp]:
    """Date d'observation de la page : date de décision du jeu courant, sinon lendemain de la dernière information
    connue (ventes ou inventaire). Jamais l'horloge : les données peuvent être plus anciennes."""
    if rec:
        return pd.Timestamp(rec["decision_date"])
    last = []
    try:
        from src.data.load import load_sales
        cfg = ws.config()
        last.append(load_sales(cfg).df[cfg.data.date_col].max())
    except Exception:
        pass
    for f in frames.values():
        if f is not None and "effective_date" in f:
            last.append(f["effective_date"].max())
    last = [x for x in last if x is not None and not pd.isna(x)]
    return (max(last).normalize() + pd.Timedelta(days=1)) if last else None


def _rec(ws) -> Optional[Dict[str, Any]]:
    try:
        return R.load(ws.path)
    except R.RecommendationError:
        return None


# ------------------------------------------------------------------------------------------------ index
def _index(ws, organization_id: str) -> Dict[str, Any]:
    rec = _rec(ws)
    key = (organization_id, ws.slug, _dsv(ws), R.inventory_digest(ws.path), (rec or {}).get("set_id"))
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    out = _build_index(ws, organization_id, rec)
    with _lock:
        _cache[key] = out
        while len(_cache) > 16:
            _cache.popitem(last=False)
    return out


def _series_rows(df, store: str, product: str):
    if df is None or df.empty:
        return df
    return df[(df["store_id"].astype(str) == store) & (df["product_id"].astype(str) == product)]


def _by_series(df) -> Dict[Tuple[str, str], Any]:
    """Lignes d'une table regroupées par (magasin, produit), identifiants comparés comme texte."""
    if df is None or df.empty:
        return {}
    return {(str(a), str(b)): g for (a, b), g in df.groupby([df["store_id"].astype(str),
                                                             df["product_id"].astype(str)], sort=False)}


def _build_index(ws, organization_id: str, rec) -> Dict[str, Any]:
    frames = _frames(ws)
    t = _reference_date(ws, rec, frames)
    units = _series_units(ws)
    recs = {(r["store_id"], r["product_id"]): r for r in (rec or {}).get("recommendations", [])}
    keys = set(units) | set(recs)
    sn = frames.get("stock_snapshot")
    snk = T.as_known_at(sn, t, C.TABLES["stock_snapshot"]["key"]) if sn is not None and t is not None else None
    if snk is not None:
        snk = snk[snk["effective_date"] < t]
        keys |= {(str(a), str(b)) for a, b in zip(snk["store_id"], snk["product_id"])}
    lines = frames.get("purchase_order_line")
    st_lines = T.order_lines_as_of(lines, frames.get("receipt"), t) if lines is not None and t is not None \
        else None
    if st_lines is not None and not st_lines.empty:
        keys |= {(str(a), str(b)) for a, b in zip(st_lines["store_id"], st_lines["product_id"])}
    lots = frames.get("perishability")
    # regroupement unique par (magasin, produit) : coût linéaire en nombre de références (banc L09-C §18)
    if snk is not None and not snk.empty:
        last_snap = (snk.sort_values(["effective_date", "known_at"], kind="stable")
                     .drop_duplicates(["store_id", "product_id", "measure"], keep="last"))
    else:
        last_snap = None
    g_snap: Dict[Tuple[str, str], list] = {}
    for rec_ in ([] if last_snap is None else last_snap.to_dict("records")):
        g_snap.setdefault((str(rec_["store_id"]), str(rec_["product_id"])), []).append(rec_)
    g_open = _by_series(st_lines[st_lines["status"].isin(["ouverte", "partiellement_recue"])]
                        if st_lines is not None and not st_lines.empty else None)
    g_lots = _by_series(lots if t is not None else None)
    rows = []
    for s, p in sorted(keys):
        r = recs.get((s, p))
        row = {"store_id": s, "product_id": p, "unit": units.get((s, p)) or (r or {}).get("unit")}
        # relevés : chaque mesure séparée, jamais additionnée
        meas = {}
        g = g_snap.get((s, p))
        if g is not None:
            for last in g:
                m = last["measure"]
                meas[m] = {"quantity": _num(C.quantity_or_none(last["quantity"])), "date": str(
                    last["effective_date"].date()), "unit": last.get("unit")}
        row["stock"] = meas
        av = meas.get("disponible") or meas.get("final") or meas.get("physique")
        row["available"] = av["quantity"] if av else None
        row["available_measure"] = ("disponible" if "disponible" in meas else "final" if "final" in meas
                                    else "physique" if "physique" in meas else None)
        row["snapshot_date"] = av["date"] if av else None
        row["snapshot_age_days"] = int((t - pd.Timestamp(av["date"])).days) if av and t is not None else None
        row["reserved"] = (meas.get("reserve") or {}).get("quantity")
        row["in_transit"] = (meas.get("en_transit") or {}).get("quantity")
        # commandes ouvertes
        open_n, late_n, next_rec, remaining = 0, 0, None, None
        g = g_open.get((s, p))
        if g is not None:
            open_n = int(len(g))
            if open_n:
                exp = pd.to_datetime(g["expected_receipt_date"], errors="coerce")
                late_n = int(((exp < t) & exp.notna()).sum())
                fut = exp[exp >= t]
                next_rec = str(fut.min().date()) if len(fut) else None
                rem = pd.to_numeric(g["remaining"], errors="coerce")
                remaining = None if rem.isna().any() else float(rem.sum())   # même produit : une seule unité
        row.update(open_orders=open_n, late_orders=late_n, next_receipt=next_rec, on_order=remaining)
        # péremption
        soon = None
        g = g_lots.get((s, p))
        if g is not None:
            exp = pd.to_datetime(g["expiry_date"], errors="coerce").dropna()
            soon = int(((exp >= t) & (exp <= t + pd.Timedelta(days=PERISHABLE_SOON_DAYS))).sum()) if len(g) else None
        row["lots_expiring_soon"] = soon
        # recommandation
        if r:
            pj = r.get("projection") or {}
            risk = (r.get("risk_before_receipt") or {})
            row.update(level=r["level"], level_text=r["level_text"], situation=r["situation"],
                       situation_text=r["situation_text"],
                       proposal=(r.get("quantities") or {}).get("proposal") if r["level"] == E.A else None,
                       primary_reason=r.get("primary_reason"), first_risk_date=pj.get("first_risk_date"),
                       risk_before_receipt=(None if not isinstance(risk, dict) or not risk.get("measured")
                                            else {"shortfall": risk.get("projected_shortfall"),
                                                  "first_date": risk.get("first_date"),
                                                  "until": risk.get("until")}),
                       supplier_id=r.get("supplier_id"))
            fr = pj.get("first_risk_date")
            row["coverage_days"] = int((pd.Timestamp(fr) - t).days) if fr and t is not None else None
            row["overstock"] = any(w.get("code") == "surstock_possible" for w in r.get("warnings") or [])
            row["series_key"] = r.get("series_key")
        else:
            row.update(level=None, level_text="Non calculée", situation=None, situation_text=None, proposal=None,
                       primary_reason=None, first_risk_date=None, risk_before_receipt=None, coverage_days=None,
                       overstock=None, supplier_id=None, series_key=None)
        # M06-L05 : fraîcheur du relevé telle que PUBLIÉE par le calcul (motif `releve_trop_ancien`) ; aucun seuil ici
        row["stock_freshness"] = ("inconnu" if row["available"] is None else "ancien" if r and any(
            (x or {}).get("code") == "releve_trop_ancien" for x in r.get("reasons") or []) else "utilisable")
        flags = []
        if row["available"] is not None and row["available"] <= 0:
            flags.append("rupture")
        if (row.get("risk_before_receipt") or {}).get("shortfall"):
            flags.append("rupture_avant_livraison")
        if row["overstock"]:
            flags.append("surstock")
        if late_n:
            flags.append("retard")
        if row["available"] is None or (r and r["level"] == E.C):
            flags.append("donnees_manquantes" if row["available"] is None else "a_examiner")
        elif r and r["level"] == E.B:
            flags.append("a_examiner")
        if soon:
            flags.append("peremption")
        if r and r["situation"] == "proposition_calculee":
            flags.append("proposition")
        row["flags"] = flags
        row["attention"] = (3 * ("rupture" in flags) + 3 * ("rupture_avant_livraison" in flags) +
                            2 * ("retard" in flags) + ("peremption" in flags) + ("proposition" in flags))
        rows.append(row)
    return {"rows": rows, "reference_date": str(t.date()) if t is not None else None, "rec": rec,
            "built_at": _now()}


# ------------------------------------------------------------------------------------------------ résumé
# « Vos priorités aujourd'hui » (L10-C §8) : règles explicites, ordre fixe, AUCUN score. Un produit est rangé dans la
# première catégorie qui le concerne (aucun double comptage) ; ses autres situations restent listées avec lui.
PRIORITY_RULES = (
    ("rupture", "Rupture actuelle", "le dernier relevé de stock disponible est nul ou négatif"),
    ("rupture_avant_livraison", "Rupture projetée avant la réception",
     "la projection manque de stock avant qu'une commande passée aujourd'hui puisse arriver"),
    ("retard", "Commande en retard", "une commande déclarée devait être reçue et ne l'est pas entièrement"),
    ("peremption", "Péremption proche", f"un lot déclaré périme dans les {PERISHABLE_SOON_DAYS} jours"),
    ("a_examiner", "Commande à examiner", "le calcul demande une décision humaine (niveau B ou C à examiner)"),
    ("donnees_manquantes", "Informations bloquantes", "aucun relevé de stock ou une information indispensable manque"),
)
PRIORITY_MAX_ITEMS = 5


def priorities(rows: List[Mapping[str, Any]]) -> Dict[str, Any]:
    cats = {k: [] for k, _, _ in PRIORITY_RULES}
    for r in rows:
        hit = next((k for k, _, _ in PRIORITY_RULES if k in (r.get("flags") or [])), None)
        if hit is not None:
            cats[hit].append(r)
    out = []
    for k, title, rule in PRIORITY_RULES:
        lst = sorted(cats[k], key=lambda r: (str(r["store_id"]), str(r["product_id"])))
        out.append({"key": k, "title": title, "rule": rule, "count": len(lst),
                    "items": [{"store_id": r["store_id"], "product_id": r["product_id"], "level": r.get("level"),
                               "also": [f for f, _, _ in PRIORITY_RULES if f != k and f in (r.get("flags") or [])]}
                              for r in lst[:PRIORITY_MAX_ITEMS]]})
    return {"categories": out, "total": sum(c["count"] for c in out),
            "note": "Chaque produit apparaît une seule fois, dans la première catégorie qui le concerne (ordre "
                    "fixe ci-dessus) ; aucun score n'est calculé."}


def summary(ws, organization_id: str) -> Dict[str, Any]:
    ix = _index(ws, organization_id)
    rows, rec = ix["rows"], ix["rec"]
    n = len(rows)
    date = ix["reference_date"]

    def ind(key, label, value, perimeter, unavailable=None, flag=None):
        return {"key": key, "label": label, "value": value, "perimeter": perimeter, "date": date,
                "unavailable": unavailable, "flag": flag}
    with_stock = [r for r in rows if r["available"] is not None]
    with_rec = [r for r in rows if r["level"] is not None]
    out = [ind("references", "Références suivies", n, n)]
    out.append(ind("rupture", "En rupture", sum("rupture" in r["flags"] for r in with_stock), len(with_stock),
                   None if with_stock else "aucun relevé de stock", "rupture"))
    out.append(ind("rupture_avant_livraison", "Rupture projetée avant réception",
                   sum("rupture_avant_livraison" in r["flags"] for r in with_rec), len(with_rec),
                   None if with_rec else "recommandations non calculées", "rupture_avant_livraison"))
    out.append(ind("surstock", "Surstock possible", sum(bool(r["overstock"]) for r in with_rec), len(with_rec),
                   None if with_rec else "recommandations non calculées", "surstock"))
    lines_known = ST.read(ws.path, "purchase_order_line")
    lk = lines_known is not None and not lines_known.empty
    out.append(ind("commandes", "Références avec commande en attente", sum(r["open_orders"] > 0 for r in rows), n,
                   None if lk else "commandes fournisseurs non importées"))
    out.append(ind("retard", "Réceptions en retard", sum(r["late_orders"] for r in rows) if lk else None, n,
                   None if lk else "commandes fournisseurs non importées", "retard"))
    lots = ST.read(ws.path, "perishability")
    pk = lots is not None and not lots.empty
    out.append(ind("peremption", f"Lots périmant sous {PERISHABLE_SOON_DAYS} jours",
                   sum(r["lots_expiring_soon"] or 0 for r in rows) if pk else None, n,
                   None if pk else "péremption non renseignée", "peremption"))
    out.append(ind("a_examiner", "Produits à examiner", sum("a_examiner" in r["flags"] for r in with_rec),
                   len(with_rec), None if with_rec else "recommandations non calculées", "a_examiner"))
    out.append(ind("propositions", "Propositions calculées (niveau A)",
                   sum("proposition" in r["flags"] for r in with_rec), len(with_rec),
                   None if with_rec else "recommandations non calculées", "proposition"))
    quality = {"stock_connu": len(with_stock), "recommandation_calculee": len(with_rec),
               "donnees_manquantes": sum("donnees_manquantes" in r["flags"] for r in rows), "total": n}
    levels = {lv: sum(r["level"] == lv for r in rows) for lv in (E.A, E.B, E.C)}
    stale = R.staleness(ws, rec) if rec else None
    try:
        settings = DS.read(ws.path)
    except DS.SettingsError:
        settings = None
    return {"reference_date": date, "indicators": out, "quality": quality, "levels": levels,
            "priorities": {**priorities(rows),
                           "actionable": bool(stale and stale["freshness"]["actionable"]) if rec else None},
            "recommendations": None if not rec else {
                "set_id": rec["set_id"], "decision_date": rec["decision_date"], "computed_at": rec["computed_at"],
                "active_model": rec.get("active_model"), "stale": stale, "warning": rec.get("avertissement"),
                "qualification": rec.get("qualification_scientifique"),
                "qualification_simple": rec.get("qualification_simple"),
                "duration_s": rec.get("duration_s"), "known_after_decision": rec.get("known_after_decision")},
            "settings": DS.describe(settings),
            "note": "Aucune somme de quantités entre produits : les unités diffèrent (pièces, kilogrammes, litres…)."}


# ------------------------------------------------------------------------------------------------ liste
FOLLOW_STATES = ("a_traiter", "declaree", "sans_decision")
FRESH_STATES = ("inconnu", "ancien", "utilisable")


def follow_states(ws, organization_id: str, rec, actor: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """M06-L05 (présentation, non scientifique) : état du suivi de chaque série du jeu COURANT, lu dans le journal M05.
    `follow` = retour en vigueur (« sans_reponse » si aucun retour, « sans_decision » si le jeu n'est pas figé) ;
    `seen` = fiche déjà consultée par CET utilisateur pour ce jeu. Consulter n'est pas traiter."""
    from src.inventory import journal as J
    if not rec:
        return {}
    sid = rec.get("set_id")
    body = J._load_set(ws.path, sid) if sid else None
    if not isinstance(body, dict) or body.get("organization_id") != organization_id:
        return {}
    ids = {d["decision_id"]: d["series_key"] for d in body.get("decisions") or []}
    evs = [e for e in J.events(ws.path, organization_id)["events"] if e.get("decision_id") in ids]
    fb = J.effective_feedback(evs)
    seen = {e["decision_id"] for e in evs if e["type"] == "consultation" and actor and e.get("actor") == actor}
    return {sk: {"follow": (fb.get(did) or {}).get("status", "sans_reponse"), "seen": did in seen,
                 "decision_id": did} for did, sk in ids.items()}


def items(ws, organization_id: str, *, q=None, store=None, supplier=None, level=None, flag=None,
          sort="attention", page=1, size=50, state=None, seen=None, fresh=None, actor=None) -> Dict[str, Any]:
    if sort not in SORTS:
        raise ViewError("tri_inconnu", "Tri inconnu.", 422)
    if flag is not None and flag not in FLAGS:
        raise ViewError("filtre_inconnu", "Filtre inconnu.", 422)
    if state is not None and state not in FOLLOW_STATES:
        raise ViewError("filtre_inconnu", "Filtre de suivi inconnu.", 422)
    if fresh is not None and fresh not in FRESH_STATES:
        raise ViewError("filtre_inconnu", "Filtre de fraîcheur inconnu.", 422)
    if seen is not None and seen not in ("oui", "non"):
        raise ViewError("filtre_inconnu", "Filtre de consultation inconnu.", 422)
    ix = _index(ws, organization_id)
    _prefetch_sales(ws, pd.Timestamp(ix["reference_date"]) if ix["reference_date"] else None)
    fs = follow_states(ws, organization_id, ix["rec"], actor)
    # copie superficielle : l'index en cache n'est jamais modifié
    rows = [dict(r, follow=(fs.get(r.get("series_key")) or {}).get("follow", "sans_decision"),
                 seen=bool((fs.get(r.get("series_key")) or {}).get("seen"))) for r in ix["rows"]]
    if q:
        ql = q.strip().lower()
        rows = [r for r in rows if ql in r["product_id"].lower() or ql in r["store_id"].lower()]
    if store:
        rows = [r for r in rows if r["store_id"] == store]
    if supplier:
        rows = [r for r in rows if r.get("supplier_id") == supplier]
    if level:
        rows = [r for r in rows if (r["level"] or "aucun") == level]
    if flag:
        rows = [r for r in rows if flag in r["flags"]]
    if state == "a_traiter":
        rows = [r for r in rows if r["follow"] == "sans_reponse"]
    elif state == "declaree":
        rows = [r for r in rows if r["follow"] not in ("sans_reponse", "sans_decision")]
    elif state == "sans_decision":
        rows = [r for r in rows if r["follow"] == "sans_decision"]
    if fresh:
        rows = [r for r in rows if r["stock_freshness"] == fresh]
    if seen:
        rows = [r for r in rows if r["seen"] == (seen == "oui")]
    key = {"attention": lambda r: (-r["attention"], r["product_id"], r["store_id"]),
           "produit": lambda r: (r["product_id"], r["store_id"]),
           "magasin": lambda r: (r["store_id"], r["product_id"]),
           "couverture": lambda r: (r["coverage_days"] is None, r["coverage_days"] or 0, r["product_id"]),
           "niveau": lambda r: (r["level"] or "Z", r["product_id"])}[sort]
    rows = sorted(rows, key=key)
    total = len(rows)
    start = (page - 1) * size
    all_rows = ix["rows"]
    stores = sorted({r["store_id"] for r in all_rows})
    sups = sorted({r["supplier_id"] for r in all_rows if r.get("supplier_id")})
    facets = {"stores": stores[:500], "suppliers": sups[:500],
              "stores_total": len(stores), "suppliers_total": len(sups)}
    return {"total": total, "population": len(all_rows), "page": page, "size": size,
            "pages": max(1, -(-total // size)), "rows": rows[start:start + size], "facets": facets,
            "flags": list(FLAGS), "sorts": list(SORTS), "states": list(FOLLOW_STATES), "fresh": list(FRESH_STATES),
            "set_id": (ix["rec"] or {}).get("set_id"), "reference_date": ix["reference_date"],
            # M06-L11 : même état que la fiche et le résumé ; une proposition d'un jeu non actuel n'est jamais actuelle
            "stale": R.staleness(ws, ix["rec"]) if ix["rec"] else None,
            "order_note": "Ordre « Priorité » : ruptures et ruptures projetées d'abord, puis retards, péremption et "
                          "propositions (règle fixe publiée, aucun score statistique) ; à égalité, produit puis magasin."}


# ------------------------------------------------------------------------------------------------ fiche
def item(ws, organization_id: str, store: str, product: str) -> Dict[str, Any]:
    ix = _index(ws, organization_id)
    row = next((r for r in ix["rows"] if r["store_id"] == store and r["product_id"] == product), None)
    if row is None:
        raise ViewError("article_inconnu", "Produit introuvable dans cet espace.", 404)
    t = pd.Timestamp(ix["reference_date"]) if ix["reference_date"] else None
    frames = _frames(ws)
    sn = frames.get("stock_snapshot")
    history = []
    if sn is not None:
        g = sn[(sn["store_id"].astype(str) == store) & (sn["product_id"].astype(str) == product)]
        if t is not None:
            g = g[(g["effective_date"] < t) & (g["known_at"] < t + pd.Timedelta(days=1))]
        for r in g.sort_values(["effective_date", "known_at"]).to_dict("records"):
            history.append({"date": str(r["effective_date"].date()), "measure": r["measure"],
                            "quantity": _num(C.quantity_or_none(r["quantity"])), "unit": r.get("unit"),
                            "known_at": str(r["known_at"]), "source": r.get("source"),
                            "value_status": r.get("value_status")})
    lines = frames.get("purchase_order_line")
    orders = []
    if lines is not None and t is not None:
        st = T.order_lines_as_of(lines, frames.get("receipt"), t)
        g = st[(st["store_id"].astype(str) == store) & (st["product_id"].astype(str) == product)]
        for r in g.to_dict("records"):
            # M06-L06 : le moteur publie `received_known` (somme des réceptions connues à t) ; la fiche l'expose sous
            # `received` (auparavant jamais renseigné : « Reçu » s'affichait « inconnue » malgré une réception connue)
            r = {**r, "received": r.get("received_known")}
            orders.append({k: (str(v.date()) if isinstance(v, pd.Timestamp) else _num(v) if isinstance(
                v, (float, np.floating)) else v) for k, v in r.items()
                if k in ("order_id", "line_id", "supplier_id", "ordered_quantity", "received", "remaining",
                         "remaining_max", "unit", "order_date", "expected_receipt_date", "status")})
    rec = ix["rec"]
    r = next((x for x in (rec or {}).get("recommendations", []) if x["store_id"] == store and
              x["product_id"] == product), None)
    try:
        sales = [dict(x) for x in _recent_sales(ws, t).get((store, product), [])]
    except Exception:
        sales = []
    missing = []
    if r:
        missing = [x for x in r.get("reasons") or [] if x.get("missing")]
    elif row["available"] is None:
        missing.append(R._reason("stock_inconnu"))
    # M06-L05 (présentation) : jours d'ouverture DÉCLARÉS sur la fenêtre projetée, tels que connus à t (même règle que
    # la projection, `position._calendar`) ; un jour absent reste inconnu. Mode de rupture : celui du jeu calculé.
    opening = {}
    days = (r or {}).get("projection_days") or []
    if t is not None and days:
        cal = P._calendar(frames.get("calendar"), t, "ouverture")
        for d in days:
            st_ = cal.get((store, pd.Timestamp(d["date"]).normalize()))
            if st_ is not None:
                opening[d["date"]] = st_
    mode_text = ((rec or {}).get("settings") or {}).get("text") or ""
    stock_mode = None if not rec else ("commandes_en_attente" if "commandes en attente" in mode_text
                                       else "ventes_perdues")
    return {"item": row, "reference_date": ix["reference_date"], "snapshots": history, "orders": orders,
            "sales_recent": sales, "recommendation": r, "missing": missing, "opening": opening,
            "stock_mode": stock_mode,
            "stale": R.staleness(ws, rec) if rec else None,
            # M06-L11 : libellés d'affichage du fichier de ventes (jamais inventés) ; le code reste la clé
            "labels": display_labels(ws.path, store, product),
            "chart_note": "Observations : relevés de stock réels seulement (aucun historique reconstitué). "
                          "Projection : stock projeté à partir de la prévision, distinct des observations."}


# ------------------------------------------------------------------------------------------------ fournisseurs
def suppliers(ws, organization_id: str) -> Dict[str, Any]:
    frames = _frames(ws)
    ix = _index(ws, organization_id)
    t = pd.Timestamp(ix["reference_date"]) if ix["reference_date"] else None
    lines, recs, lead = frames.get("purchase_order_line"), frames.get("receipt"), frames.get("lead_time")
    sups = set()
    for f in (lines, lead, frames.get("order_constraint")):
        if f is not None:
            sups |= {str(x) for x in f["supplier_id"].dropna()}
    out = []
    st = T.order_lines_as_of(lines, recs, t) if lines is not None and t is not None else None
    obs = T.observed_lead_times(lines, recs, t) if lines is not None and recs is not None and t is not None \
        else None
    for s in sorted(sups):
        d: Dict[str, Any] = {"supplier_id": s}
        if st is not None and not st.empty:
            g = st[st["supplier_id"].astype(str) == s]
            opened = g[g["status"].isin(["ouverte", "partiellement_recue"])]
            exp = pd.to_datetime(opened["expected_receipt_date"], errors="coerce")
            d.update(open_lines=int(len(opened)), partial_lines=int((g["status"] == "partiellement_recue").sum()),
                     late_lines=int(((exp < t) & exp.notna()).sum()), lines=int(len(g)))
        else:
            d.update(open_lines=None, partial_lines=None, late_lines=None, lines=None)
        if lead is not None:
            g = lead[lead["supplier_id"].astype(str) == s]
            vals = sorted({_num(C.quantity_or_none(v)) for v in g["nominal_days"]} - {None})
            d["declared_lead_days"] = vals or None
        else:
            d["declared_lead_days"] = None
        if obs is not None and not obs.empty:
            o = obs[obs["supplier_id"].astype(str) == s]["lead_time_days"].dropna().to_numpy(float)
        else:
            o = np.array([])
        if len(o) == 0:
            d["observed_lead"] = {"n": 0, "statut": "aucun délai observé (aucune commande entièrement reçue)"}
        elif len(o) < LEAD_MIN_N:
            d["observed_lead"] = {"n": int(len(o)), "min": float(o.min()), "max": float(o.max()),
                                  "statut": f"effectif insuffisant (moins de {LEAD_MIN_N}) pour décrire la "
                                            "variabilité"}
        else:
            d["observed_lead"] = {"n": int(len(o)), "mediane": float(np.median(o)), "min": float(o.min()),
                                  "max": float(o.max()), "q25": float(np.quantile(o, .25)),
                                  "q75": float(np.quantile(o, .75)), "statut": "mesuré"}
        # M06-L05 (présentation) : décomptes tirés de l'index des références (aucune note, aucune distribution)
        mine = [r for r in ix["rows"] if r.get("supplier_id") == s]
        d["references"] = len(mine)
        d["references_missing_info"] = sum("donnees_manquantes" in r["flags"] or "a_examiner" in r["flags"]
                                           for r in mine)
        d["references_late"] = sum("retard" in r["flags"] for r in mine)
        oc = frames.get("order_constraint")
        d["constraints_declared"] = (int((oc["supplier_id"].astype(str) == s).sum())
                                     if oc is not None and not oc.empty else 0)
        out.append(d)
    return {"reference_date": ix["reference_date"], "suppliers": out,
            "unassigned_references": sum(1 for r in ix["rows"] if not r.get("supplier_id")),
            "note": "Aucune note de fournisseur : seulement des faits datés et leurs effectifs."}


# ------------------------------------------------------------------------------------------------ préparation
READINESS_ACTIONS = {
    "stock_inconnu": ("stock_snapshot", "Importer ou saisir un relevé de stock daté"),
    "releve_trop_ancien": ("stock_snapshot", "Importer un relevé récent"),
    "delai_inconnu": ("lead_time", "Déclarer le délai du fournisseur"),
    "convention_delai_inconnue": ("item_setting", "Déclarer si le délai est en jours calendaires ou de livraison"),
    "contraintes_fournisseur_inconnues": ("order_constraint", "Déclarer conditionnement, minimum et multiple, ou "
                                                              "« aucun »"),
    "fournisseur_non_determine": ("item_setting", "Déclarer le fournisseur de réapprovisionnement"),
    "commandes_ouvertes_non_renseignees": ("purchase_order_line", "Importer les commandes en cours, ou déclarer "
                                                                  "« aucune »"),
    "unite_prevision_inconnue": (None, "Réimporter les ventes avec une colonne d'unité"),
    "pas_de_commande_inconnu": ("item_setting", "Déclarer si l'unité est dénombrable ou divisible"),
}


def readiness(ws, organization_id: str) -> Dict[str, Any]:
    """Pourquoi certains calculs ne sont pas disponibles : effectifs par motif, ce qui manque, l'action suivante.
    Compléter ces informations rend le calcul POSSIBLE ; elle ne garantit jamais une proposition A."""
    ix = _index(ws, organization_id)
    rec = ix["rec"]
    checks = []
    try:
        settings = DS.read(ws.path)
    except DS.SettingsError:
        settings = None
    checks.append({"key": "reglages", "ok": bool(settings), "text": DS.describe(settings)["text"]})
    try:
        R._active_run(ws)
        run_ok, why = True, None
    except R.RecommendationError as exc:
        run_ok, why = False, str(exc) if exc.code == "modele_illisible" else None
    checks.append({"key": "modele", "ok": run_ok, "text": "Modèle de prévision entraîné" if run_ok else why or
                   "Aucun modèle de prévision : entraînez d'abord un modèle (rubrique Modèles)."})
    m = ST.manifest(ws.path)
    tables = sorted({b["table"] for b in m.get("batches", [])})
    checks.append({"key": "inventaire", "ok": bool(tables), "tables": tables,
                   "text": "Données de stock importées : " + (", ".join(
                       C.TABLES[t_]["label"] if t_ in C.TABLES else t_ for t_ in tables) if tables else "aucune")})
    counts: Dict[str, int] = {}
    for r in (rec or {}).get("recommendations", []):
        for x in r.get("reasons") or []:
            counts[x["code"]] = counts.get(x["code"], 0) + 1
    reasons = []
    for code, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        info = R._reason(code)
        table, action = READINESS_ACTIONS.get(code, (None, info.get("action")))
        reasons.append({**info, "count": n, "form": table, "next_action": action,
                        "user_fixable": code in READINESS_ACTIONS})
    return {"reference_date": ix["reference_date"], "checks": checks, "reasons": reasons,
            "computed": bool(rec), "total": len(ix["rows"]),
            "note": "Renseigner une information rend un calcul possible ; cela ne garantit pas une proposition "
                    "calculée (A). Certaines limites tiennent au moteur ou à l'historique, pas à vos données."}


def schema() -> Dict[str, Any]:
    out = C.schema()
    out["manual_tables"] = ["stock_snapshot", "lead_time", "purchase_order_line", "receipt", "order_constraint",
                            "item_setting", "promotion"]
    return out


# ------------------------------------------------------------------------------------------------ imports
def _pending(ws, uid: str) -> Tuple[Path, Dict[str, Any]]:
    d = Path(ws.path) / "inventory" / "pending" / uid
    meta_p = d / "meta.json"
    if not meta_p.exists():
        raise ViewError("depot_inconnu", "Dépôt introuvable ou expiré : déposez le fichier à nouveau.", 404)
    return d, json.loads(meta_p.read_text(encoding="utf-8"))


def _read_file(d: Path, meta: Dict[str, Any]) -> pd.DataFrame:
    from src.workspace import assemble as A
    tables, notes = A.read_tables([(meta["name"], d / meta["name"])])
    if not tables:
        raise ViewError("aucun_tableau", "Aucun tableau lisible dans ce fichier. " + " ".join(notes), 422)
    if len(tables) > 1:
        raise ViewError("plusieurs_feuilles", "Plusieurs feuilles : déposez une feuille par table.", 422)
    return tables[0].df


def preview(ws, uid: str, kind: str) -> Dict[str, Any]:
    d, meta = _pending(ws, uid)
    df = _read_file(d, meta)
    fields = [{"name": f.name, "required": f.required, "description": f.description, "choices": list(f.choices),
               "type": f.type} for f in C.fields(kind) if f.name not in ("organization_id",)]
    return {"upload_id": uid, "kind": kind, "label": C.TABLES[kind]["label"], "rows": int(len(df)),
            "columns": [str(c) for c in df.columns], "proposal": IM.propose(df.columns, kind), "fields": fields,
            "sample": df.head(5).astype(str).to_dict("records"),
            "notes": ["Rien n'est publié avant votre confirmation.",
                      "La date de connaissance n'est jamais déduite : colonne du fichier ou date déclarée."]}


def _journal(ws, entry: Dict[str, Any]) -> None:
    p = Path(ws.path) / "inventory" / "journal.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"at": _now(), **entry}, ensure_ascii=False, sort_keys=True) + "\n")


def _reference_units(ws) -> Dict[str, str]:
    """Unité de référence par produit (ventes) : une unité différente est rejetée, jamais convertie."""
    out: Dict[str, str] = {}
    for (s, p), u in _series_units(ws).items():
        out.setdefault(p, u)
    return out


def publish(ws, uid: str, mapping: Mapping[str, Optional[str]], constants: Mapping[str, str],
            known_at: Optional[str], *, organization_id: str, actor: str) -> Dict[str, Any]:
    d, meta = _pending(ws, uid)
    if meta.get("organization_id") != organization_id:
        raise ViewError("depot_inconnu", "Dépôt introuvable.", 404)
    kind = meta["kind"]
    df = _read_file(d, meta)
    rep = ST.import_table(ws.path, kind, df, dict(mapping), organization_id, source=f"fichier:{meta['name']}",
                          known_at=known_at, constants=dict(constants), reference_units=_reference_units(ws))
    _journal(ws, {"action": "import", "table": kind, "by": actor, "origin": "fichier", "batch": rep.get("batch"),
                  "status": rep.get("status"), "accepted": rep.get("accepted")})
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    return rep


def imports(ws) -> Dict[str, Any]:
    m = ST.manifest(ws.path)
    p = Path(ws.path) / "inventory" / "journal.jsonl"
    journal = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []
    return {"batches": list(reversed(m.get("batches", []))), "journal": list(reversed(journal))[:200],
            "contract": C.VERSION}


def manual_entry(ws, table: str, values: Mapping[str, Optional[str]], reason: Optional[str], *,
                 organization_id: str, actor: str) -> Dict[str, Any]:
    """Saisie : une ligne du contrat, validée comme un import, publiée en lot ; date de connaissance = instant de la
    saisie. Une correction est une nouvelle ligne connue plus tard : l'historique n'est jamais effacé."""
    if table not in schema()["manual_tables"]:
        raise ViewError("table_non_saisissable", "Cette table ne se saisit pas à la main.", 422)
    allowed = {f.name for f in C.fields(table)} - {"organization_id", "known_at", "source"}
    unknown = set(values) - allowed
    if unknown:
        raise ViewError("champ_inconnu", "Champ hors contrat : " + ", ".join(sorted(unknown)), 422)
    row = {k: ("" if v is None else str(v)) for k, v in values.items()}
    if not row.get("effective_date"):
        raise ViewError("date_effet_requise", "Indiquez la date à laquelle l'information est vraie.", 422)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")
    raw = pd.DataFrame([row])
    rep = ST.import_table(ws.path, table, raw, {c: c for c in raw.columns}, organization_id, source="saisie",
                          known_at=now, reference_units=_reference_units(ws))
    _journal(ws, {"action": "saisie", "table": table, "by": actor, "origin": "saisie", "batch": rep.get("batch"),
                  "status": rep.get("status"), "reason": reason})
    return rep


# ------------------------------------------------------------------------------------------------ recommandations
def recommendation_set(ws, organization_id: str, set_id: Optional[str]) -> Dict[str, Any]:
    doc = R.load(ws.path, set_id)
    if doc is None:
        return {"set": None, "message": "Aucune recommandation calculée pour cet espace."}
    if doc.get("organization_id") != organization_id:
        raise ViewError("jeu_inconnu", "Jeu de recommandations introuvable.", 404)
    st = R.staleness(ws, doc)
    head = {k: v for k, v in doc.items() if k != "recommendations"}
    return {"set": head, "stale": st, "count": len(doc.get("recommendations", []))}


def verify(ws, organization_id: str, set_id: str, series_key: Optional[str], digest: Optional[str]):
    doc = R.load(ws.path, set_id)
    if doc is None or doc.get("organization_id") != organization_id:
        raise ViewError("jeu_inconnu", "Jeu de recommandations introuvable.", 404)
    st = R.staleness(ws, doc)
    if st["stale"]:
        raise ViewError("recommandation_perimee", "Recommandation périmée : " + ", ".join(st["changes"]) +
                        ". Recalculez avant toute décision.", 409)
    if not st["freshness"]["actionable"]:
        raise ViewError("consultation_historique", st["freshness"]["message"], 409)
    if series_key is not None:
        r = next((x for x in doc["recommendations"] if x["series_key"] == series_key), None)
        if r is None:
            raise ViewError("serie_inconnue", "Série absente de ce jeu.", 404)
        if digest is not None and r.get("digest") != digest:
            raise ViewError("empreinte_differente", "L'empreinte ne correspond pas à la recommandation publiée.", 409)
    return {"set_id": set_id, "current": True, "fingerprint": doc["fingerprint"]}


# ------------------------------------------------------------------------------------------------ scénario
def simulate(ws, organization_id: str, body: Mapping[str, Any]) -> Dict[str, Any]:
    """Scénario sur la projection d'un produit (`position.project`), à partir du jeu courant. Lecture seule :
    aucune donnée, aucun modèle, aucune commande ni décision enregistrée n'est modifié. Les hypothèses sont
    publiées ; elles ne deviennent jamais des données validées."""
    doc = R.load(ws.path)
    if doc is None or doc.get("organization_id") != organization_id:
        raise ViewError("aucune_recommandation", "Calculez d'abord les recommandations : le scénario part de la "
                                                 "même prévision.", 409)
    store, product = body["store"], body["product"]
    r = next((x for x in doc["recommendations"] if x["store_id"] == store and x["product_id"] == product), None)
    if r is None:
        raise ViewError("article_inconnu", "Produit absent du jeu de recommandations.", 404)
    days = r.get("projection_days")
    if not days:
        raise ViewError("projection_indisponible", "Aucune projection pour ce produit (voir les motifs) : le "
                                                   "scénario n'a pas de prévision de départ.", 409)
    t = pd.Timestamp(doc["decision_date"])
    unit = r.get("unit")
    cons = pd.DataFrame([{"organization_id": organization_id, "store_id": store, "product_id": product,
                          "date": pd.Timestamp(d["date"]), "quantity": d.get("consumption"), "unit": unit,
                          "issued_at": t - pd.Timedelta(days=1), "version": "scenario", "source": "prévision"}
                         for d in days])
    # seules les lignes de ce produit dans ce magasin : la projection ne dépend d'aucune autre série
    frames = {k: (_series_rows(v, store, product) if k in ("stock_snapshot", "purchase_order_line", "receipt")
                  else v) for k, v in _frames(ws).items()}

    def run(stock=None, extra_line=None):
        lines = frames.get("purchase_order_line")
        if extra_line is not None:
            el = C.validate("purchase_order_line", pd.DataFrame([extra_line]), organization_id).frame
            lines = el if lines is None else pd.concat([lines, el], ignore_index=True)
        pr = P.project(t, len(days), cons, organization_id, snapshots=frames.get("stock_snapshot"),
                       order_lines=lines, receipts=frames.get("receipt"), calendars=frames.get("calendar"),
                       intraday=P.RECEIPTS_FIRST, mode=P.LOST, max_age_days=None,
                       declared_stock=({(store, product): float(stock)} if stock is not None else None),
                       delivery_postponement="jour_ouvert_suivant")
        g = pr.days[(pr.days["store_id"] == store) & (pr.days["product_id"] == product)] if not pr.days.empty \
            else pr.days
        srow = pr.series.iloc[0].to_dict() if len(pr.series) else {}
        return g, srow

    hyp = []
    base_days, base_row = run()
    q = body.get("quantity")
    if q is None:
        q = (r.get("quantities") or {}).get("proposal")
    pack = body.get("pack_size")
    if q is not None and pack:
        q = float(np.ceil(float(q) / float(pack)) * float(pack))
        hyp.append(f"conditionnement de {pack:g} : quantité arrondie au-dessus à {q:g}")
    lead = body.get("lead_days")
    if lead is None:
        lead = _num((r.get("protection") or {}).get("lead_days"))
    delay = int(body.get("receipt_delay_days") or 0)
    extra = None
    if q is not None and q > 0:
        if lead is None:
            raise ViewError("delai_requis", "Indiquez un délai : il est inconnu pour ce produit.", 422)
        arr = t + pd.Timedelta(days=int(lead) + delay)
        extra = {"order_id": "SCENARIO", "line_id": "1", "supplier_id": r.get("supplier_id") or "scenario",
                 "store_id": store, "product_id": product, "ordered_quantity": str(q), "cancelled_quantity": "0",
                 "unit": unit or "", "order_date": str(t.date()), "expected_receipt_date": str(arr.date()),
                 "status": "ouverte", "effective_date": str(t.date()), "known_at": str(t.date()),
                 "source": "scenario"}
        hyp.append(f"commande hypothétique de {q:g} le {t.date()} reçue le {arr.date()} (délai {int(lead)} j"
                   + (f" + retard {delay} j" if delay else "") + ")")
    stock = body.get("stock")
    if stock is not None:
        hyp.append(f"stock déclaré de {stock:g} (hypothèse, non relevé)")
    scen_days, scen_row = run(stock=stock, extra_line=extra)
    mins = body.get("minimum_stock")

    def metrics(g):
        if g is None or g.empty:
            return None
        end = pd.to_numeric(g["sellable_end"], errors="coerce")
        short = pd.to_numeric(g["shortfall"], errors="coerce")
        first = g.loc[short > 0, "date"].min() if (short > 0).any() else None
        out = {"min_stock": _num(end.min()), "end_stock": _num(end.iloc[-1]),
               "shortfall": _num(short.sum(min_count=1)), "stockout_days": int((short > 0).sum()),
               "first_stockout": str(pd.Timestamp(first).date()) if first is not None else None,
               "unknown_days": int(end.isna().sum())}
        if mins is not None:
            out["days_below_minimum"] = int((end < float(mins)).sum())
        return out
    cost = None
    cf = frames.get("cost")
    if cf is not None and q:
        g = cf[(cf["product_id"].astype(str) == product) & (cf["kind"] == "achat_unitaire")]
        if not g.empty:
            last = g.sort_values("known_at").iloc[-1]
            amt = C.quantity_or_none(last["amount"])
            cur = None if C.is_missing(last.get("currency")) else str(last["currency"])
            cost = {"purchase": float(amt) * float(q) if amt is not None and cur else None, "currency": cur,
                    "status": "connu" if amt is not None and cur else "inconnu"}
    return {"store_id": store, "product_id": product, "unit": unit, "decision_date": doc["decision_date"],
            "set_id": doc["set_id"], "hypotheses": hyp, "base": metrics(base_days), "scenario": metrics(scen_days),
            "days": [{"date": str(pd.Timestamp(a).date()), "base": _num(b), "scenario": _num(c)}
                     for a, b, c in zip(scen_days["date"], base_days["sellable_end"].to_numpy()
                                        if len(base_days) == len(scen_days) else [None] * len(scen_days),
                                        scen_days["sellable_end"])] if scen_days is not None else [],
            "cost": cost or {"status": "inconnu", "purchase": None, "currency": None},
            "waste": {"status": "non_calculable", "reason": "durées de vie et lots non simulés dans ce scénario"},
            # M06-L06-A : la base comparée est nommée (jamais « le calcul » sans précision)
            "reference": {"kind": "sans_nouvelle_commande", "label": "Sans nouvelle commande",
                          "text": "projection à partir du dernier relevé et des commandes déjà connues, sans la "
                                  "commande simulée ni la proposition (ventes perdues, réceptions avant ventes)"},
            "policy_alternatives": [],
            "policy_note": "Aucune politique alternative n'est qualifiée (L08-B) : seule la politique de référence "
                           "est simulée.",
            "note": "Simulation seulement : aucune donnée, aucune commande, aucune décision enregistrée n'est "
                    "modifiée."}


# ------------------------------------------------------------------------------------------------ export
STATUS_LABEL = {"perimee": "périmé", "historique": "historique", "actuelle": "actuel"}


def export(ws, organization_id: str, kind: str) -> Tuple[str, str]:
    """CSV protégé contre les formules. Une proposition non qualifiée ne remplit jamais une colonne de quantité ;
    l'export porte la mention « aide à la décision, pas un bon de commande »."""
    from src.ingestion.quality.quarantine import safe_cell
    buf = io.StringIO()
    if kind == "recommandations":
        doc = R.load(ws.path)
        if doc is None or doc.get("organization_id") != organization_id:
            raise ViewError("aucune_recommandation", "Aucune recommandation calculée.", 409)
        st = R.staleness(ws, doc)
        status = st["freshness"]["status"]
        # M06-L11 : l'état du jeu est porté par l'en-tête de la quantité ET par chaque ligne (un tri ou un filtre
        # dans un tableur ne le fait pas disparaître) ; la valeur historique reste exportée
        qty_head = ("Quantité proposée (niveau A seulement)" if st["freshness"]["actionable"] else
                    f"Quantité calculée le {doc['decision_date']} (jeu {STATUS_LABEL.get(status, status)} : "
                    "non utilisable comme décision actuelle)")
        head = ["Magasin", "Produit", "Unité", "Niveau", "Situation", "Besoin théorique", qty_head,
                "Motif principal", "Date de décision", "Jeu", "Empreinte", "État du jeu"]
        buf.write(";".join(head) + "\n")
        for r in doc["recommendations"]:
            qn = (r.get("quantities") or {})
            prop = qn.get("proposal") if r["level"] == E.A and r["situation"] == "proposition_calculee" else None
            cells = [r["store_id"], r["product_id"], r.get("unit") or "inconnue", r["level"], r["situation_text"],
                     "" if qn.get("theoretical_need") is None else qn.get("theoretical_need"),
                     "" if prop is None else prop, (r.get("primary_reason") or {}).get("text") or "",
                     doc["decision_date"], doc["set_id"], r.get("digest") or "", status]
            buf.write(";".join(safe_cell(c).replace(";", ",") for c in cells) + "\n")
        buf.write(safe_cell("Aide à la décision : ce document n'est pas un bon de commande. "
                            + ("JEU PÉRIMÉ : " + ", ".join(st["changes"]) if st["stale"] else
                               "CONSULTATION HISTORIQUE : " + st["freshness"]["message"]
                               if not st["freshness"]["actionable"] else "Décision du jour, versions cohérentes."))
                  + "\n")
        return buf.getvalue(), f"recommandations_{ws.slug}_{doc['decision_date']}.csv"
    rows = _index(ws, organization_id)["rows"]
    head = ["Magasin", "Produit", "Unité", "Stock disponible", "Mesure", "Date du relevé", "Réservé", "En transit",
            "Commandes ouvertes", "Prochaine réception"]
    buf.write(";".join(head) + "\n")
    for r in rows:
        cells = [r["store_id"], r["product_id"], r.get("unit") or "inconnue",
                 "" if r["available"] is None else r["available"], r.get("available_measure") or "",
                 r.get("snapshot_date") or "", "" if r["reserved"] is None else r["reserved"],
                 "" if r["in_transit"] is None else r["in_transit"], r["open_orders"], r.get("next_receipt") or ""]
        buf.write(";".join(safe_cell(c).replace(";", ",") for c in cells) + "\n")
    return buf.getvalue(), f"inventaire_{ws.slug}.csv"


# ------------------------------------------------------------------------------------------------ suivi (L10-E)
UNIT_WORDS = {"piece": ("pièce", "pièces"), "pièce": ("pièce", "pièces"), "pieces": ("pièce", "pièces"),
              "unite": ("unité", "unités"), "unité": ("unité", "unités"), "carton": ("carton", "cartons"),
              "colis": ("colis", "colis"), "lot": ("lot", "lots"), "sachet": ("sachet", "sachets"),
              "bouteille": ("bouteille", "bouteilles"), "kg": ("kg", "kg"), "g": ("g", "g"), "l": ("L", "L"),
              "litre": ("litre", "litres"), "ml": ("mL", "mL")}


def qty_text(v: Any, unit: Optional[str]) -> str:
    """Quantité en français : « 1 pièce », « 12 pièces », « 2,5 kg » ; unité inconnue reprise telle quelle, jamais
    convertie ; valeur absente = « inconnue » (jamais 0)."""
    x = _num(v)
    if x is None:
        return "inconnue"
    txt = (f"{int(x)}" if float(x).is_integer() else f"{x:.3f}".rstrip("0").rstrip(".")).replace(".", ",")
    if float(x).is_integer() and abs(x) >= 1000:
        txt = f"{int(x):,}".replace(",", " ")
    u = (unit or "").strip()
    if not u:
        return txt
    one, many = UNIT_WORDS.get(u.lower(), (u, u))
    return f"{txt} {many if abs(x) >= 2 else one}"


def _org_frames(ws, organization_id: str) -> Dict[str, Optional[pd.DataFrame]]:
    """Tables d'inventaire de l'organisation seulement (isolation, même si l'espace n'en contient qu'une)."""
    out = {}
    for k, f in _frames(ws).items():
        out[k] = f[f["organization_id"] == organization_id] if f is not None and "organization_id" in f else f
    return out


def _jfilters(**kw) -> Dict[str, Any]:
    return {k: v for k, v in kw.items() if v not in (None, "")}


def _decision_row(d: Mapping[str, Any], fb: Optional[Mapping[str, Any]], rec: Mapping[str, Any]) -> Dict[str, Any]:
    from src.inventory import journal as J
    st = (fb or {}).get("status", "sans_reponse")
    return {"decision_id": d["decision_id"], "set_id": d["set_id"], "decision_date": d["decision_date"],
            "series_key": d["series_key"], "store_id": d["store_id"], "product_id": d["product_id"],
            "supplier_id": d.get("supplier_id"), "unit": d.get("unit"), "level": d.get("level"),
            "situation": d.get("situation"), "proposal": (d.get("quantities") or {}).get("proposal"),
            "profile": d.get("profile") or {}, "status": st, "status_text": J.STATUS_TEXT[st],
            "retained_quantity": (fb or {}).get("quantity"), "motif": (fb or {}).get("motif"),
            "feedback_id": (fb or {}).get("event_id"), "feedback_corrections": max(0, (fb or {}).get("history", 1) - 1),
            "reconciliation": rec.get("status"), "lines": rec.get("lines") or [],
            "candidates": rec.get("candidates") or []}


def journal_list(ws, organization_id: str, *, start=None, end=None, store=None, product=None, supplier=None,
                 status=None, level=None, profile=None, page: int = 1, size: int = 50) -> Dict[str, Any]:
    from src.inventory import followup as F
    from src.inventory import journal as J
    decs, bad = J.decisions(ws.path, organization_id)
    evs = J.events(ws.path, organization_id)
    filt = _jfilters(store_id=store, product_id=product, supplier_id=supplier, level=level)
    pop = F.population(decs, start, end, filt, F.answered_ids(evs["events"]))["decisions"]
    if profile:
        pop = [d for d in pop if profile in (d.get("profile") or {}).values()]
    fb = J.effective_feedback(evs["events"])
    frames = _org_frames(ws, organization_id)
    rec = J.reconcile(pop, evs["events"], frames, R._today())
    rows = [_decision_row(d, fb.get(d["decision_id"]), rec[d["decision_id"]]) for d in pop]
    if status:
        rows = [r for r in rows if r["status"] == status]
    rows.sort(key=lambda r: (r["decision_date"], r["series_key"]), reverse=True)
    total = len(rows)
    s0 = (page - 1) * size
    profiles = sorted({v for d in decs for v in (d.get("profile") or {}).values() if isinstance(v, str)})
    return {"total": total, "page": page, "size": size, "pages": max(1, -(-total // size)),
            "rows": rows[s0:s0 + size], "statuses": list(J.STATUSES) + ["sans_reponse"],
            "status_text": J.STATUS_TEXT, "motifs": J.MOTIF_TEXT, "profiles": profiles,
            "illisibles": bad + evs["illisibles"], "chaine_rompue": evs["chaine_rompue"], "note": J.NOTE_SUIVIE}


def journal_item(ws, organization_id: str, store: str, product: str) -> Dict[str, Any]:
    """Chronologie d'un produit : uniquement des événements réels (décisions figées, retours, rapprochements,
    commandes et réceptions déclarées), jamais un historique reconstitué."""
    from src.inventory import followup as F
    from src.inventory import journal as J
    decs, _ = J.decisions(ws.path, organization_id)
    mine = [d for d in decs if str(d["store_id"]) == store and str(d["product_id"]) == product]
    evs = J.events(ws.path, organization_id)
    ids = {d["decision_id"] for d in mine}
    frames = _org_frames(ws, organization_id)
    rec = J.reconcile(mine, evs["events"], frames, R._today())
    fb = J.effective_feedback(evs["events"])
    tl: List[Dict[str, Any]] = []
    for d in mine:
        q = (d.get("quantities") or {}).get("proposal")
        what = qty_text(q, d.get("unit")) if q is not None else "aucune quantité proposée"
        tl.append({"at": d.get("computed_at"), "date": d["decision_date"], "kind": "decision",
                   "text": f"Proposition {d.get('level')} : {what}", "decision_id": d["decision_id"]})
    for e in evs["events"]:
        if e.get("decision_id") not in ids or e["type"] not in ("retour", "rapprochement", "rapprochement_annule"):
            continue
        if e["type"] == "retour":
            txt = J.STATUS_TEXT[e["status"]] + (f" — {qty_text(e['quantity'], e.get('unit'))}"
                                                if e.get("quantity") is not None else "")
            if e.get("motif"):
                txt += f" (motif : {J.MOTIF_TEXT.get(e['motif'], e['motif'])})"
            if e.get("corrects"):
                txt = "Correction : " + txt
        elif e["type"] == "rapprochement":
            txt = f"Rapprochée de la commande {e['order_id']} (ligne {e['line_id']})"
        else:
            txt = f"Rapprochement annulé : commande {e['order_id']} (ligne {e['line_id']})"
        tl.append({"at": e["at"], "date": e["at"][:10], "kind": e["type"], "text": txt, "by": e.get("actor"),
                   "decision_id": e.get("decision_id"), "event_id": e["event_id"]})
    lines = frames.get("purchase_order_line")
    if lines is not None:
        g = lines[(lines["store_id"].astype(str) == store) & (lines["product_id"].astype(str) == product)]
        for r in g.sort_values("known_at").drop_duplicates(["order_id", "line_id"], keep="last").to_dict("records"):
            tl.append({"at": str(r["known_at"]), "date": str(pd.Timestamp(r["order_date"]).date()),
                       "kind": "commande_declaree",
                       "text": f"Commande déclarée {r['order_id']} : "
                               f"{qty_text(C.quantity_or_none(r['ordered_quantity']), r.get('unit'))}"})
    rc = frames.get("receipt")
    if rc is not None:
        g = rc[(rc["store_id"].astype(str) == store) & (rc["product_id"].astype(str) == product)]
        for r in g.sort_values("known_at").drop_duplicates(["receipt_id"], keep="last").to_dict("records"):
            tl.append({"at": str(r["known_at"]), "date": str(pd.Timestamp(r["effective_date"]).date()),
                       "kind": "reception",
                       "text": f"Réception {r['receipt_id']} : "
                               f"{qty_text(C.quantity_or_none(r['received_quantity']), r.get('unit'))}"})
    tl.sort(key=lambda x: (x["date"], x["at"] or ""))
    return {"store_id": store, "product_id": product, "timeline": tl,
            # une décision par jour (celle à laquelle l'utilisateur a répondu, sinon la plus récente) : la fiche
            # montre la même décision que la liste du suivi ; la chronologie garde tous les calculs réels
            "decisions": [_decision_row(d, fb.get(d["decision_id"]), rec[d["decision_id"]])
                          for d in sorted(F.population(mine, None, None, {}, F.answered_ids(evs["events"]))[
                              "decisions"], key=lambda d: d["decision_date"], reverse=True)],
            "note": J.NOTE_SUIVIE}


def journal_metrics(ws, organization_id: str, *, start=None, end=None, store=None, product=None, supplier=None,
                    status=None, level=None) -> Dict[str, Any]:
    from src.inventory import followup as F
    from src.inventory import journal as J
    decs, bad = J.decisions(ws.path, organization_id)
    evs = J.events(ws.path, organization_id)
    out = F.metrics(decs, evs["events"], _org_frames(ws, organization_id), org=organization_id, start=start,
                    end=end, filters=_jfilters(store_id=store, product_id=product, supplier_id=supplier,
                                               level=level, status=status), today=R._today())
    out["illisibles"] = bad + evs["illisibles"]
    out["chaine_rompue"] = evs["chaine_rompue"]
    return out


def journal_alerts(ws, organization_id: str, *, store=None, product=None, supplier=None) -> Dict[str, Any]:
    from src.inventory import followup as F
    from src.inventory import journal as J
    decs, _ = J.decisions(ws.path, organization_id)
    evs = J.events(ws.path, organization_id)
    return F.alerts(decs, evs["events"], _org_frames(ws, organization_id), org=organization_id, today=R._today(),
                    filters=_jfilters(store_id=store, product_id=product, supplier_id=supplier))
