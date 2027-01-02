"""Versions du référentiel produits (M06-L09-BIS) : dépôts, aperçu, publication atomique, réactivation, lecture.

```text
<espace>/catalog/manifest.json          {"schema": 1, "current": <id|null>, "versions": [...]} (ordre de publication)
<espace>/catalog/versions/<id>.csv      instantané complet, immuable (UTF-8, trié par code, toutes les colonnes)
<espace>/catalog/pending/<dépôt>/       fichier déposé + meta.json (expire après 24 h)
```

- Publication par `ImportTransaction` (verrou de publication de l'espace, journal, retour arrière) : une panne avant la
  validation ne laisse ni version partielle ni manifeste modifié.
- Aperçu lié à la version active : publier après qu'une autre publication a eu lieu est refusé (409 `apercu_perime`).
- Réimport identique : aucune version créée. Réactivation : nouvelle version au contenu d'une ancienne (historique
  jamais réécrit).
- Aucun fichier de ventes n'est écrit ; l'identité des versions M03 est inchangée.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.catalog import contract as C
from src.workspace.publish import ImportTransaction

DIR = "catalog"
MANIFEST = f"{DIR}/manifest.json"
PENDING_TTL_S = 24 * 3600
MAX_UPLOAD = 64 * 1024 ** 2
_cache: "OrderedDict[Tuple[str, str, str], pd.DataFrame]" = OrderedDict()
_lock = threading.Lock()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def manifest(ws_path: Path) -> Dict[str, Any]:
    p = Path(ws_path) / MANIFEST
    if not p.exists():
        return {"schema": 1, "contract": C.VERSION, "current": None, "versions": []}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise C.CatalogError("referentiel_illisible", "Le registre du référentiel est illisible : aucune lecture "
                                                      "n'est faite sur une donnée douteuse.", 409) from exc
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("versions"), list):
        raise C.CatalogError("referentiel_illisible", "Registre du référentiel de format inconnu.", 409)
    return doc


def entry(man: Dict[str, Any], vid: Optional[str]) -> Optional[Dict[str, Any]]:
    return next((v for v in man["versions"] if v["id"] == vid), None) if vid else None


# ------------------------------------------------------------------------------------------------ contenu canonique
def canonical_csv(df: pd.DataFrame) -> str:
    """Instantané canonique : toutes les colonnes du contrat, une ligne par code, tri par code (ordre des points de
    code), cellule vide = non renseigné. Deux contenus métier identiques → même texte → même empreinte."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(C.FIELDS)
    rows = df.reindex(columns=list(C.FIELDS)).sort_values("product_id", kind="stable")
    for rec in rows.itertuples(index=False, name=None):
        w.writerow(["" if v is None or (isinstance(v, float) and v != v) else str(v) for v in rec])
    return buf.getvalue()


def parse_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")
    df = df.reindex(columns=list(C.FIELDS))
    for c in C.FIELDS[1:]:
        df[c] = df[c].where(df[c] != "", None)
    return df


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_version(ws_path: Path, vid: str, man: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Instantané d'une version, empreinte vérifiée ; mis en cache par (espace, version, empreinte)."""
    man = man or manifest(ws_path)
    e = entry(man, vid)
    if e is None:
        raise C.CatalogError("version_inconnue", "Version du référentiel introuvable.", 404)
    key = (str(Path(ws_path).resolve()), vid, e["fingerprint"])
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    p = Path(ws_path) / DIR / "versions" / e["file"]
    try:
        text = p.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise C.CatalogError("version_illisible", "Fichier de version du référentiel illisible.", 409) from exc
    if fingerprint(text) != e["fingerprint"]:
        raise C.CatalogError("version_alteree", "Le contenu de la version du référentiel ne correspond plus à son "
                                                "empreinte : lecture refusée.", 409)
    df = parse_csv(text)
    with _lock:
        _cache[key] = df
        while len(_cache) > 8:
            _cache.popitem(last=False)
    return df


def current(ws_path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
    man = manifest(ws_path)
    e = entry(man, man.get("current"))
    if e is None:
        return None, None
    return e, read_version(ws_path, e["id"], man)


def invalidate() -> None:
    with _lock:
        _cache.clear()


# ------------------------------------------------------------------------------------------------ dépôts
def pending_dir(ws_path: Path) -> Path:
    return Path(ws_path) / DIR / "pending"


def sweep_pending(ws_path: Path) -> None:
    d = pending_dir(ws_path)
    if not d.exists():
        return
    now = time.time()
    for p in d.iterdir():
        if p.is_dir() and now - p.stat().st_mtime > PENDING_TTL_S:
            shutil.rmtree(p, ignore_errors=True)


def pending(ws_path: Path, uid: str, organization_id: str) -> Tuple[Path, Dict[str, Any]]:
    d = pending_dir(ws_path) / uid
    meta_p = d / "meta.json"
    if not meta_p.exists():
        raise C.CatalogError("depot_inconnu", "Dépôt introuvable ou expiré : déposez le fichier à nouveau.", 404)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("organization_id") != organization_id:
        raise C.CatalogError("depot_inconnu", "Dépôt introuvable.", 404)
    return d, meta


def read_pending(d: Path, meta: Dict[str, Any]) -> pd.DataFrame:
    from src.workspace import assemble as A
    try:
        tables, notes = A.read_tables([(meta["name"], d / meta["name"])])
    except Exception as exc:                                  # lecteur M03 : message explicite, jamais ignoré
        raise C.CatalogError("fichier_illisible", f"Fichier illisible : {exc}") from exc
    if not tables:
        raise C.CatalogError("aucun_tableau", "Aucun tableau lisible dans ce fichier. " + " ".join(notes))
    if len(tables) > 1:
        raise C.CatalogError("plusieurs_feuilles", "Plusieurs feuilles : déposez une seule feuille (le référentiel).")
    return tables[0].df


# ------------------------------------------------------------------------------------------------ fusion et aperçu
def merge(base: Optional[pd.DataFrame], new: pd.DataFrame, fields: List[str], intent: str
          ) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    """Nouvel instantané + effectifs + lignes modifiées (avant / après).

    `update` : codes du fichier mis à jour sur les colonnes associées ; cellule vide = valeur conservée ; codes absents
    conservés. `replace` : le fichier devient le référentiel (colonnes non associées vides, codes absents retirés)."""
    if intent not in ("update", "replace"):
        raise C.CatalogError("intention_inconnue", "Intention inconnue : mise à jour ou remplacement.")
    cols = list(C.FIELDS)
    new = new.reindex(columns=cols).set_index("product_id", drop=False)
    old = (base if base is not None else pd.DataFrame(columns=cols)).reindex(columns=cols).set_index(
        "product_id", drop=False)
    empty_kept = 0
    if intent == "replace":
        result = new.copy()
    else:
        result = old.copy()
        common = new.index.intersection(old.index)
        added = new.index.difference(old.index)
        upd = old.loc[common].copy()
        for f in fields[1:]:
            vals = new.loc[common, f]
            keep = vals.isna() & upd[f].notna()
            empty_kept += int(keep.sum())
            upd[f] = vals.where(vals.notna(), upd[f])
        result.loc[common] = upd
        result = pd.concat([result, new.loc[added]]) if len(added) else result
    result = result.sort_index(kind="stable")
    result.index.name = None
    before = old.reindex(result.index.union(old.index))
    after = result.reindex(result.index.union(old.index))
    na = lambda s: s.astype(object).where(s.notna(), None)                      # noqa: E731
    b, a = before.apply(na), after.apply(na)
    in_old, in_new = b["product_id"].notna(), a["product_id"].notna()
    diff = pd.Series(False, index=a.index)
    dim_diff = pd.Series(False, index=a.index)
    for f in cols[1:]:
        d = ~((b[f] == a[f]) | (b[f].isna() & a[f].isna()))
        diff |= d
        if f in C.DIMENSIONS:
            dim_diff |= d
    added_m = in_new & ~in_old
    removed_m = in_old & ~in_new
    changed_m = in_old & in_new & diff
    file_codes = set(new.index)
    stats = {"added": int(added_m.sum()), "changed": int(changed_m.sum()),
             "unchanged": int((in_old & in_new & ~diff & a.index.isin(file_codes)).sum()),
             "kept_absent_from_file": int((in_old & in_new & ~a.index.isin(file_codes)).sum()),
             "removed": int(removed_m.sum()), "reclassified": int((in_old & in_new & dim_diff).sum()),
             "empty_cells_kept": empty_kept, "references_before": int(in_old.sum()),
             "references_after": int(in_new.sum())}
    rows = []
    for code in a.index[added_m | removed_m | changed_m]:
        kind = "ajout" if added_m[code] else "retrait" if removed_m[code] else "modification"
        rows.append({"product_id": code, "change": kind,
                     "before": {f: b.at[code, f] for f in cols[1:]} if in_old[code] else None,
                     "after": {f: a.at[code, f] for f in cols[1:]} if in_new[code] else None})
    changes = pd.DataFrame(rows)
    return result.reset_index(drop=True), stats, changes


def sold_codes(ws) -> Tuple[Optional[str], List[str]]:
    """Codes produit des ventes publiées (version M03 active), lus par le moteur d'analyse (lecture seule)."""
    from src.analytics import sales as A
    try:
        D = A.load(ws)
    except A.AnalyticsError:
        return None, []
    return D.version_id, sorted(D.series["product_id"].unique().tolist())


def _token(uid: str, mapping: Dict[str, str], intent: str, base: Optional[str], fp: str) -> str:
    raw = json.dumps({"u": uid, "m": mapping, "i": intent, "b": base, "f": fp}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def build_preview(ws, uid: str, mapping: Dict[str, Optional[str]], intent: str, organization_id: str,
                  change_rows: int = 50) -> Dict[str, Any]:
    d, meta = pending(ws.path, uid, organization_id)
    raw = read_pending(d, meta)
    clean = C.validate_mapping(mapping, raw.columns)
    canonical, issues, counts = C.normalize(raw, clean)
    man = manifest(ws.path)
    base_e = entry(man, man.get("current"))
    base = read_version(ws.path, base_e["id"], man) if base_e else None
    result, stats, changes = merge(base, canonical, counts["fields"], intent)
    sales_vid, sold = sold_codes(ws)
    sold_set = set(sold)
    file_codes = canonical["product_id"].tolist()
    result_codes = set(result["product_id"])
    lost = C.lost_zero_candidates(file_codes, sold)
    if lost:
        issues.append(C._issue("zeros_perdus_probables", C.WARNING,
                               f"{len(lost)} code(s) du fichier ressemblent à des codes vendus privés de leurs zéros "
                               "initiaux (ex. « 123 » / « 00123 »).",
                               "Ils ne correspondent à aucune vente : les ventes concernées resteraient non classées.",
                               "Exportez le fichier en conservant les codes en texte (colonne au format Texte).",
                               "Redéposez le fichier et vérifiez le nombre de correspondances.",
                               count=len(lost), examples=[f"{a} / {b}" for a, b in lost]))
    not_in_sales = [c for c in file_codes if c not in sold_set]
    sold_unclassified = [c for c in sold if c not in result_codes]
    if sales_vid is None:
        issues.append(C._issue("aucune_vente", C.INFO, "Aucune version de ventes publiée dans cet espace.",
                               "Les correspondances avec les ventes ne peuvent pas être vérifiées.",
                               "Importez vos ventes (Données › Importer des données).", "Relancez l'aperçu ensuite."))
    else:
        if not_in_sales:
            issues.append(C._issue("sans_vente", C.INFO, f"{len(not_in_sales)} référence(s) du fichier n'ont aucune "
                                   "vente publiée dans cet espace.", "Elles sont enregistrées ; elles ne créent aucune "
                                   "vente et n'apparaissent dans les analyses qu'une fois vendues.",
                                   "Aucune action si ce sont des produits nouveaux ou arrêtés ; sinon vérifiez les "
                                   "codes.", "Consultez la colonne « Vendu » du référentiel.",
                                   count=len(not_in_sales), examples=not_in_sales))
        if sold_unclassified:
            issues.append(C._issue("vendus_non_classes", C.WARNING, f"{len(sold_unclassified)} produit(s) vendu(s) "
                                   "resteraient sans classification.", "Leurs ventes sont comptées dans le groupe "
                                   "« Non classé » de chaque analyse (jamais perdues).",
                                   "Ajoutez ces codes au fichier si vous les connaissez.",
                                   "Filtre « Produits non classés » après publication.",
                                   count=len(sold_unclassified), examples=sold_unclassified))
    before_codes = set(base["product_id"]) if base is not None else set()
    newly_unclassified = sorted(c for c in sold_set & before_codes if c not in result_codes)
    massive = (stats["references_before"] >= 10
               and stats["reclassified"] > C.MASSIVE_SHARE * stats["references_before"])
    if massive:
        issues.append(C._issue("changement_massif", C.WARNING,
                               f"{stats['reclassified']} référence(s) sur {stats['references_before']} changent de "
                               "classification.", "Les analyses par classification changeront pour ces produits "
                               "(la même version s'applique aux deux périodes comparées).",
                               "Vérifiez l'association des colonnes et le fichier.",
                               "Confirmez explicitement le changement pour publier.",
                               count=stats["reclassified"]))
    new_fp = fingerprint(canonical_csv(result))
    identical = base_e is not None and new_fp == base_e["fingerprint"]
    blocking = C.blocking(issues)
    matched = len([c for c in file_codes if c in sold_set])
    order = {C.BLOCKING: 0, C.WARNING: 1, C.INFO: 2}
    issues.sort(key=lambda i: (order[i["level"]], i["code"]))
    return {
        "upload_id": uid, "file": {"name": meta["name"], "sha256": meta.get("sha256"), "rows": counts["rows_read"]},
        "mapping": clean, "intent": intent, "base_version": base_e["id"] if base_e else None,
        "sales_version": sales_vid,
        "summary": {"rows_read": counts["rows_read"], "rows_rejected": counts["rows_rejected"],
                    "references_in_file": counts["references"], "matched_sales": matched,
                    "not_in_sales": len(not_in_sales), "sold_unclassified_after": len(sold_unclassified),
                    "newly_unclassified": len(newly_unclassified), **stats},
        "newly_unclassified_examples": newly_unclassified[:10],
        "issues": issues, "blocking": len(blocking), "massive": bool(massive), "identical": bool(identical),
        "needs_confirm_replace": intent == "replace" and base_e is not None,
        "changes": changes.head(change_rows).to_dict("records") if not changes.empty else [],
        "changes_total": int(len(changes)),
        "token": _token(uid, clean, intent, base_e["id"] if base_e else None, new_fp),
        "_result": result, "_fingerprint": new_fp,
    }


def public(preview: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in preview.items() if not k.startswith("_")}


# ------------------------------------------------------------------------------------------------ publication
def _new_id(fp: str) -> str:
    return "cv-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + fp[:6]


def _write_version(tx: ImportTransaction, man: Dict[str, Any], e: Dict[str, Any], text: str) -> None:
    vdir = tx.root / DIR / "versions"
    vdir.mkdir(parents=True, exist_ok=True)
    (vdir / e["file"]).write_text(text, encoding="utf-8", newline="\n")
    new_man = {**man, "contract": C.VERSION, "current": e["id"], "versions": [*man["versions"], e]}
    (tx.root / MANIFEST).write_text(json.dumps(new_man, ensure_ascii=False, indent=1), encoding="utf-8")


def publish(ws, uid: str, mapping: Dict[str, Optional[str]], intent: str, token: str, *, organization_id: str,
            actor: str, confirm_replace: bool = False, confirm_massive: bool = False,
            audit: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Publie le dépôt `uid` après recalcul complet de l'aperçu SOUS le verrou de publication. Refus : aperçu périmé
    (409), problème bloquant (422), remplacement ou changement massif non confirmés (409). `audit(entry)` est appelé
    avant la publication : s'il échoue, rien n'est publié."""
    with ImportTransaction(ws.path) as tx:
        pv = build_preview(ws, uid, mapping, intent, organization_id)
        if pv["token"] != token:
            raise C.CatalogError("apercu_perime", "Le référentiel ou le fichier a changé depuis l'aperçu : relancez "
                                                  "l'aperçu avant de publier.", 409)
        if pv["blocking"]:
            raise C.CatalogError("publication_bloquee", "Des problèmes bloquants empêchent la publication : corrigez "
                                                        "le fichier et déposez-le à nouveau.", 422,
                                 {"issues": C.blocking(pv["issues"])})
        if pv["needs_confirm_replace"] and not confirm_replace:
            raise C.CatalogError("confirmation_remplacement", "Le remplacement complet retire "
                                 f"{pv['summary']['removed']} référence(s) : confirmez-le explicitement.", 409)
        if pv["massive"] and not confirm_massive:
            raise C.CatalogError("confirmation_changement_massif", "Changement massif de classification : "
                                                                   "confirmez-le explicitement.", 409)
        if pv["identical"]:
            shutil.rmtree(pending_dir(ws.path) / uid, ignore_errors=True)
            # même forme que « publie » et « reactive » : l'entrée de la version active (jamais un identifiant nu)
            return {"status": "inchange", "version": entry(manifest(ws.path), pv["base_version"]), "summary": pv["summary"]}
        man = manifest(ws.path)
        text = canonical_csv(pv["_result"])
        fp = pv["_fingerprint"]
        vid = _new_id(fp)
        d, meta = pending(ws.path, uid, organization_id)
        e = {"id": vid, "file": f"{vid}.csv", "published_at": _now(), "author_id": actor, "intent": intent,
             "source": {"name": meta["name"], "sha256": meta.get("sha256"), "rows": pv["summary"]["rows_read"]},
             "fingerprint": fp, "previous": man.get("current"), "sales_version": pv["sales_version"],
             "stats": {k: pv["summary"][k] for k in ("added", "changed", "unchanged", "kept_absent_from_file",
                                                     "removed", "reclassified", "empty_cells_kept",
                                                     "references_after")},
             "checks": [{"code": i["code"], "level": i["level"], "count": i["count"]} for i in pv["issues"]],
             "confirmed": {"replace": bool(confirm_replace), "massive": bool(confirm_massive)},
             "fields": sorted(pv["mapping"].keys()), "reactivated_from": None}
        _write_version(tx, man, e, text)
        if audit is not None:
            audit(e)
        tx.publish([f"{DIR}/versions/{e['file']}", MANIFEST])
    shutil.rmtree(pending_dir(ws.path) / uid, ignore_errors=True)
    return {"status": "publie", "version": e}


def reactivate(ws, vid: str, expected_current: Optional[str], *, actor: str,
               audit: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Nouvelle version au contenu exact d'une version antérieure (empreinte vérifiée). Refus si la version active a
    changé depuis l'affichage (409) ou si la version demandée est déjà active (409)."""
    with ImportTransaction(ws.path) as tx:
        man = manifest(ws.path)
        if man.get("current") != expected_current:
            raise C.CatalogError("apercu_perime", "Le référentiel a changé depuis l'affichage : rechargez la page.", 409)
        src = entry(man, vid)
        if src is None:
            raise C.CatalogError("version_inconnue", "Version du référentiel introuvable.", 404)
        cur = entry(man, man.get("current"))
        if cur is not None and cur["fingerprint"] == src["fingerprint"]:
            raise C.CatalogError("deja_active", "Le contenu de cette version est déjà celui de la version active.", 409)
        df = read_version(ws.path, vid, man)
        text = canonical_csv(df)
        new_id = _new_id(src["fingerprint"])
        base = read_version(ws.path, cur["id"], man) if cur else None
        _, stats, _ = merge(base, df, list(C.FIELDS), "replace")
        e = {"id": new_id, "file": f"{new_id}.csv", "published_at": _now(), "author_id": actor,
             "intent": "reactivate", "source": {"name": None, "sha256": None, "rows": int(len(df))},
             "fingerprint": src["fingerprint"], "previous": man.get("current"), "sales_version": None,
             "stats": {k: stats[k] for k in ("added", "changed", "unchanged", "removed", "reclassified",
                                             "references_after")},
             "checks": [], "confirmed": {"replace": True, "massive": True}, "fields": src.get("fields") or [],
             "reactivated_from": vid}
        _write_version(tx, man, e, text)
        if audit is not None:
            audit(e)
        tx.publish([f"{DIR}/versions/{e['file']}", MANIFEST])
    return {"status": "reactive", "version": e}


def history(ws_path: Path) -> Dict[str, Any]:
    man = manifest(ws_path)
    vs = list(reversed(man["versions"]))
    return {"current": man.get("current"),
            "versions": [{k: v.get(k) for k in ("id", "published_at", "author_id", "intent", "source", "stats",
                                                 "previous", "reactivated_from", "fields", "checks", "confirmed")}
                         | {"active": v["id"] == man.get("current")} for v in vs]}
