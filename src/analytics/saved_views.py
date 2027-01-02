"""Vues d'analyse enregistrées (M06-L06-K) : PARAMÈTRES seulement, personnels, par organisation et par espace.

Stockage : un fichier JSON par utilisateur (`<dossier des préférences>/<empreinte de l'utilisateur>.json`), écrit de
façon atomique (temporaire + `os.replace`), sous verrou. Dossier : `HORIZON_PREFS_DIR`, sinon `.horizon-preferences`
à côté de la base d'identité (jamais dans un espace ; jamais listé comme espace : nom commençant par un point).
Aucune donnée de vente n'est enregistrée ; aucun partage ; une vue d'un autre espace ou d'une autre organisation
n'existe pas pour l'appelant (404). Le schéma de la base de sécurité n'est pas modifié.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.analytics import sales as A
from src.workspace.publish import _retry

SCHEMA = 1
MAX_VIEWS = 50                     # par utilisateur et par espace
MAX_NAME = 80
MAX_PARAMS_BYTES = 2048
_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_lock = threading.Lock()
VIEWS = ("general", "store", "product")


class ViewsError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status


def prefs_dir() -> Path:
    raw = os.environ.get("HORIZON_PREFS_DIR")
    if raw:
        return Path(raw).resolve()
    from src.security import auth
    return auth.database_path().parent / ".horizon-preferences"


def _file(user_id: str) -> Path:
    if not user_id:
        raise ViewsError("utilisateur_inconnu", "Utilisateur non identifié.", 401)
    return prefs_dir() / (hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:40] + ".json")


def _read(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"schema": SCHEMA, "views": []}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ViewsError("preferences_illisibles", "Vos vues enregistrées sont illisibles : aucune n'est modifiée.",
                         409)
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("views"), list):
        raise ViewsError("preferences_illisibles", "Vos vues enregistrées sont illisibles : aucune n'est modifiée.",
                         409)
    return doc


def _write(path: Path, doc: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        _retry(os.replace, tmp, path)          # Windows : refusé tant qu'une sauvegarde lit le fichier
    finally:
        tmp.unlink(missing_ok=True)


def _name(v: Any) -> str:
    s = str(v or "").strip()
    if not s or len(s) > MAX_NAME or _CTRL_RE.search(s):
        raise ViewsError("nom_invalide", f"Nom de vue : 1 à {MAX_NAME} caractères, sans caractère de contrôle.")
    return s


def _text(v: Any, n: int, what: str) -> str:
    s = str(v)
    if len(s) > n or _CTRL_RE.search(s):
        raise ViewsError("parametre_invalide", f"Paramètre « {what} » invalide.")
    return s


def validate_params(p: Any) -> Dict[str, Any]:
    """Liste blanche des paramètres d'une analyse ; toute clé inconnue ou valeur hors domaine est refusée."""
    if not isinstance(p, dict):
        raise ViewsError("parametres_invalides", "Paramètres de vue invalides.")
    enums = {"period": A.PERIODS, "compare": A.COMPARES, "measure": A.MEASURES, "grain": A.GRAINS,
             "dimension": A.DIMENSIONS, "sort": A.SORTS, "view": VIEWS}
    out: Dict[str, Any] = {}
    for k, v in p.items():
        if v is None or v == "" or v == []:
            continue
        if k in enums:
            if v not in enums[k]:
                raise ViewsError("parametre_invalide", f"Paramètre « {k} » invalide.")
            out[k] = v
        elif k in ("start", "end", "cstart", "cend"):
            if not isinstance(v, str) or not _ISO_RE.match(v):
                raise ViewsError("parametre_invalide", f"Date « {k} » invalide.")
            try:
                dt.date.fromisoformat(v)
            except ValueError:
                raise ViewsError("parametre_invalide", f"Date « {k} » invalide.")
            out[k] = v
        elif k in ("stores", "products"):
            if not isinstance(v, list) or len(v) > A.MAX_LIST:
                raise ViewsError("parametre_invalide", f"Liste « {k} » invalide.")
            out[k] = [_text(x, 120, k) for x in v]
        elif k in ("q", "tq"):
            out[k] = _text(v, 120, k)
        elif k in ("unit", "currency", "store", "product"):
            out[k] = _text(v, 120, k)
        elif k == "catalog_version":                     # M06-L09-BIS : version du référentiel figée dans la vue
            out[k] = _text(v, 80, k)
        elif k.startswith("cat_") and k[4:] in A.CAT_DIMENSIONS:
            if not isinstance(v, list) or len(v) > A.MAX_CAT_VALUES:
                raise ViewsError("parametre_invalide", f"Liste « {k} » invalide.")
            out[k] = [_text(x, 120, k) for x in v]
        else:
            raise ViewsError("parametre_inconnu", f"Paramètre inconnu : « {k} ».")
    if out.get("period") == "custom" and not (out.get("start") and out.get("end")):
        raise ViewsError("parametre_invalide", "Une période personnalisée exige un début et une fin.")
    if out.get("compare") == "custom" and not (out.get("cstart") and out.get("cend")):
        raise ViewsError("parametre_invalide", "Une référence personnalisée exige un début et une fin.")
    if len(json.dumps(out, ensure_ascii=False).encode("utf-8")) > MAX_PARAMS_BYTES:
        raise ViewsError("parametres_trop_longs", f"Paramètres limités à {MAX_PARAMS_BYTES} octets.")
    return out


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _mine(doc, org: str, space: str) -> List[Dict[str, Any]]:
    return [v for v in doc["views"] if v.get("organization_id") == org and v.get("space") == space]


def _public(v: Dict[str, Any]) -> Dict[str, Any]:
    p = v["params"]
    relative = p.get("period", "last28") != "custom"
    return {"id": v["id"], "name": v["name"], "params": p, "created_at": v["created_at"],
            "updated_at": v["updated_at"], "relative": relative}


def list_views(user: str, org: str, space: str) -> List[Dict[str, Any]]:
    with _lock:
        doc = _read(_file(user))
    return [_public(v) for v in sorted(_mine(doc, org, space), key=lambda v: v["name"].casefold())]


def create(user: str, org: str, space: str, name: Any, params: Any) -> Dict[str, Any]:
    name, params = _name(name), validate_params(params)
    path = _file(user)
    with _lock:
        doc = _read(path)
        mine = _mine(doc, org, space)
        if len(mine) >= MAX_VIEWS:
            raise ViewsError("trop_de_vues", f"{MAX_VIEWS} vues au plus par espace : supprimez-en une.", 409)
        if any(v["name"].casefold() == name.casefold() for v in mine):
            raise ViewsError("nom_deja_pris", "Une vue porte déjà ce nom dans cet espace.", 409)
        v = {"id": uuid.uuid4().hex, "name": name, "params": params, "organization_id": org, "space": space,
             "created_at": _now(), "updated_at": _now()}
        doc["views"].append(v)
        _write(path, doc)
    return _public(v)


def update(user: str, org: str, space: str, view_id: str, name: Any = None, params: Any = None) -> Dict[str, Any]:
    if not _ID_RE.match(str(view_id)):
        raise ViewsError("vue_inconnue", "Vue introuvable.", 404)
    path = _file(user)
    with _lock:
        doc = _read(path)
        mine = _mine(doc, org, space)
        v = next((x for x in mine if x["id"] == view_id), None)
        if v is None:
            raise ViewsError("vue_inconnue", "Vue introuvable.", 404)
        if name is not None:
            n = _name(name)
            if any(x["id"] != view_id and x["name"].casefold() == n.casefold() for x in mine):
                raise ViewsError("nom_deja_pris", "Une vue porte déjà ce nom dans cet espace.", 409)
            v["name"] = n
        if params is not None:
            v["params"] = validate_params(params)
        v["updated_at"] = _now()
        _write(path, doc)
    return _public(v)


def delete(user: str, org: str, space: str, view_id: str) -> None:
    if not _ID_RE.match(str(view_id)):
        raise ViewsError("vue_inconnue", "Vue introuvable.", 404)
    path = _file(user)
    with _lock:
        doc = _read(path)
        before = len(doc["views"])
        doc["views"] = [x for x in doc["views"] if not (x["id"] == view_id and x.get("organization_id") == org
                                                       and x.get("space") == space)]
        if len(doc["views"]) == before:
            raise ViewsError("vue_inconnue", "Vue introuvable.", 404)
        _write(path, doc)
