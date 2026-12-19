"""Autorisation explicite d'utiliser une version de données pour l'entraînement (M03-L09, étape 10 ; M03-L10).

Fichier `<espace>/training_consent.json` (écrit de façon atomique, sous verrou) :
    {"schema": 1, "policy": "required", "required_since": ..., "grants": [
        {"dataset_version_id", "organization_id", "workspace", "actor", "at"}, ...]}

Règles (vérifiées côté serveur à la demande ET au démarrage effectif de l'entraînement) :
- l'autorisation vaut pour UNE version de données, UNE organisation et UN espace ;
- elle ne se transfère jamais : une nouvelle version publiée doit être autorisée à son tour ;
- M03-L10 (D75) : la politique est TOUJOURS « required » ; elle est fixée par le code, pas par le fichier.
  L'absence du registre (espace antérieur, fichier supprimé, sauvegarde restaurée sans lui) signifie
  « aucune autorisation », jamais un retour à un comportement plus permissif. Un registre illisible, d'un
  schéma inconnu ou invalide bloque l'entraînement ; une nouvelle autorisation explicite le remplace et la
  copie illisible est conservée à côté (`training_consent.unreadable-<horodatage>.json`), jamais effacée ;
- espaces antérieurs : modèles, rapports et prévisions restent consultables, aucun entraînement passé n'est
  réécrit, aucune autorisation n'est inventée ; l'autorisation est demandée avant le prochain entraînement ;
- une entrée mal formée ne vaut rien (ignorée, jamais « réparée ») ; l'affichage et le contrôle utilisent la
  MÊME règle de correspondance (`_matching`), donc « autorisé » à l'écran implique « autorisé » au contrôle.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

FILE = "training_consent.json"
SCHEMA = 1
_KEYS = ("dataset_version_id", "organization_id", "workspace")


class ConsentError(Exception):
    def __init__(self, status_code: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status_code, self.code, self.extra = status_code, code, extra

    @property
    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.extra}


def _now() -> str:
    from src.workspace.versions import _now as now
    return now()


@contextlib.contextmanager
def _locked(ws_path: Path, timeout: float = 15.0) -> Iterator[None]:
    from src.workspace.import_queue import _try_lock
    deadline = time.monotonic() + timeout
    while True:
        with _try_lock(Path(ws_path) / ".training_consent.lock") as handle:
            if handle is not None:
                yield
                return
        if time.monotonic() > deadline:
            raise ConsentError(409, "consent_busy", "L'autorisation est en cours de mise à jour : réessayez.")
        time.sleep(0.05)


def _unreadable(reason: str) -> ConsentError:
    return ConsentError(409, "consent_unreadable", "Le registre des autorisations d'entraînement est illisible : "
                        "aucun entraînement n'est lancé tant qu'une nouvelle autorisation n'est pas donnée.",
                        reason=reason)


def _read(ws_path: Path) -> Optional[Dict[str, Any]]:
    """Registre validé, ou None s'il n'existe pas (= aucune autorisation). Illisible / invalide : ConsentError."""
    try:
        doc = json.loads((Path(ws_path) / FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise _unreadable("format") from exc
    if not isinstance(doc, dict):
        raise _unreadable("format")
    if doc.get("schema") != SCHEMA:
        raise _unreadable("schema")                       # version de schéma inconnue : rien n'est déduit
    if doc.get("policy") != "required" or not isinstance(doc.get("grants"), list):
        raise _unreadable("structure")
    return doc


def _valid(entry: Any) -> bool:
    return isinstance(entry, dict) and all(isinstance(entry.get(k), str) and entry.get(k) for k in _KEYS)


def _matching(doc: Optional[Dict[str, Any]], *, dataset_version_id: Optional[str], organization_id: Optional[str],
              workspace: str) -> Optional[Dict[str, Any]]:
    """Seule règle de correspondance (affichage ET contrôle). `organization_id=None` n'est utilisé que par le mode
    de test/développement sans contexte d'organisation : il exige alors une autorisation de la même version et du
    même espace, quelle que soit l'organisation."""
    if doc is None or not dataset_version_id or not workspace:
        return None
    for g in reversed(doc["grants"]):
        if (_valid(g) and g["dataset_version_id"] == dataset_version_id and g["workspace"] == workspace
                and (organization_id is None or g["organization_id"] == organization_id)):
            return g
    return None


def _write(ws_path: Path, doc: Dict[str, Any]) -> None:
    path = Path(ws_path) / FILE
    tmp = path.with_name(f".{FILE}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=1).encode("utf-8"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _new(actor: str) -> Dict[str, Any]:
    return {"schema": SCHEMA, "policy": "required", "required_since": _now(), "required_by": actor or "",
            "grants": []}


def require(ws_path: Path, actor: str) -> None:
    """Trace la date à laquelle l'espace a été vu pour la première fois sous cette règle (idempotent). N'a aucun
    effet sur le contrôle : la politique est « required » que le fichier existe ou non."""
    with _locked(ws_path):
        if _read(ws_path) is None:
            _write(ws_path, _new(actor))


def grant(ws_path: Path, *, dataset_version_id: str, current_version: Optional[str], organization_id: str,
          workspace: str, actor: str) -> Dict[str, Any]:
    """Autorise l'entraînement sur `dataset_version_id`, qui doit être la version ACTIVE (vue par l'utilisateur).
    Renvoie l'entrée et, si un registre illisible a été remplacé, le nom de la copie conservée."""
    if not current_version:
        raise ConsentError(409, "no_dataset_version", "Aucune version de données publiée à autoriser.")
    if dataset_version_id != current_version:
        raise ConsentError(409, "dataset_version_changed", "Les données ont changé depuis l'affichage de cette page : "
                           "relisez la version active avant de l'autoriser.", current=current_version)
    if not (organization_id and workspace):
        raise ConsentError(409, "consent_context_missing", "Organisation ou espace inconnu : autorisation refusée.")
    kept = None
    with _locked(ws_path):
        try:
            doc = _read(ws_path) or _new(actor)
        except ConsentError:
            # registre illisible : la nouvelle autorisation explicite le remplace ; l'ancien est CONSERVÉ
            src = Path(ws_path) / FILE
            kept = f"training_consent.unreadable-{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}.json"
            os.replace(src, src.with_name(kept))
            doc = _new(actor)
            doc["replaced_unreadable"] = kept
        entry = {"dataset_version_id": dataset_version_id, "organization_id": organization_id,
                 "workspace": workspace, "actor": actor or "", "at": _now()}
        doc["grants"] = [g for g in doc["grants"] if not (_valid(g) and all(g[k] == entry[k] for k in _KEYS))]
        doc["grants"].append(entry)
        doc["grants"] = doc["grants"][-500:]
        _write(ws_path, doc)
    return {**entry, "replaced_unreadable": kept}


def status(ws_path: Path, *, current_version: Optional[str], organization_id: Optional[str],
           workspace: str) -> Dict[str, Any]:
    doc = _read(ws_path)
    found = _matching(doc, dataset_version_id=current_version, organization_id=organization_id, workspace=workspace)
    return {"policy": "required", "registry": "present" if doc is not None else "absent",
            "dataset_version_id": current_version, "granted": found is not None,
            "granted_at": found.get("at") if found else None, "granted_by": found.get("actor") if found else None}


def check(ws_path: Path, *, dataset_version_id: Optional[str], organization_id: Optional[str],
          workspace: str) -> str:
    """Contrôle avant d'entraîner (demande et démarrage effectif) : « granted », sinon ConsentError (409)."""
    doc = _read(ws_path)
    if _matching(doc, dataset_version_id=dataset_version_id, organization_id=organization_id,
                 workspace=workspace) is None:
        raise ConsentError(409, "training_consent_required", "Autorisez d'abord l'utilisation de cette version de "
                           "vos données pour préparer les prévisions.", dataset_version_id=dataset_version_id)
    return "granted"


def kept_copies(ws_path: Path) -> List[str]:
    return sorted(p.name for p in Path(ws_path).glob("training_consent.unreadable-*.json"))
