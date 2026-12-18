"""Autorisation explicite d'utiliser une version de données pour l'entraînement (M03-L09, étape 10).

Fichier `<espace>/training_consent.json` (écrit de façon atomique, sous verrou) :
    {"schema": 1, "policy": "required", "required_since": ..., "grants": [
        {"dataset_version_id", "organization_id", "workspace", "actor", "at"}, ...]}

Règles (vérifiées côté serveur, `train`) :
- l'autorisation vaut pour UNE version de données, UNE organisation et UN espace ;
- elle ne se transfère jamais : une nouvelle version publiée doit être autorisée à son tour ;
- l'entraînement épingle la version autorisée (`dataset_version_id` de la file) : un import concurrent est
  refusé pendant un entraînement, et la version entraînée est celle qui a été autorisée ;
- espaces antérieurs à L09 : sans ce fichier, la politique est « legacy ». L'entraînement reste possible comme
  avant ; aucune autorisation n'est inventée ni affichée comme donnée, aucun réglage n'est réinitialisé. La
  politique passe à « required » à la première publication par le parcours guidé (`/imports`) ou à la première
  autorisation explicite, et n'en sort plus.
"""
from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

FILE = "training_consent.json"
SCHEMA = 1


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


def _read(ws_path: Path) -> Optional[Dict[str, Any]]:
    try:
        doc = json.loads((Path(ws_path) / FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        # illisible : on ne déduit RIEN (ni autorisation, ni retour à l'ancien comportement)
        raise ConsentError(409, "consent_unreadable", "Le registre des autorisations d'entraînement est illisible : "
                           "aucun entraînement n'est lancé tant qu'il n'est pas réparé.") from exc
    if not isinstance(doc, dict) or doc.get("policy") != "required" or not isinstance(doc.get("grants"), list):
        raise ConsentError(409, "consent_unreadable", "Le registre des autorisations d'entraînement est invalide : "
                           "aucun entraînement n'est lancé tant qu'il n'est pas réparé.")
    return doc


def _write(ws_path: Path, doc: Dict[str, Any]) -> None:
    path = Path(ws_path) / FILE
    tmp = path.with_name(f".{FILE}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=1).encode("utf-8"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def require(ws_path: Path, actor: str) -> None:
    """Passe l'espace à la politique « required » (idempotent) : parcours guidé ou première autorisation."""
    with _locked(ws_path):
        if _read(ws_path) is None:
            _write(ws_path, {"schema": SCHEMA, "policy": "required", "required_since": _now(),
                             "required_by": actor or "", "grants": []})


def grant(ws_path: Path, *, dataset_version_id: str, current_version: Optional[str], organization_id: str,
          workspace: str, actor: str) -> Dict[str, Any]:
    """Autorise l'entraînement sur `dataset_version_id`, qui doit être la version ACTIVE (vue par l'utilisateur)."""
    if not current_version:
        raise ConsentError(409, "no_dataset_version", "Aucune version de données publiée à autoriser.")
    if dataset_version_id != current_version:
        raise ConsentError(409, "dataset_version_changed", "Les données ont changé depuis l'affichage de cette page : "
                           "relisez la version active avant de l'autoriser.", current=current_version)
    with _locked(ws_path):
        doc = _read(ws_path) or {"schema": SCHEMA, "policy": "required", "required_since": _now(),
                                 "required_by": actor or "", "grants": []}
        entry = {"dataset_version_id": dataset_version_id, "organization_id": organization_id,
                 "workspace": workspace, "actor": actor or "", "at": _now()}
        doc["grants"] = [g for g in doc["grants"] if not (g.get("dataset_version_id") == dataset_version_id
                                                          and g.get("organization_id") == organization_id)]
        doc["grants"].append(entry)
        doc["grants"] = doc["grants"][-500:]
        _write(ws_path, doc)
    return entry


def status(ws_path: Path, *, current_version: Optional[str], organization_id: Optional[str]) -> Dict[str, Any]:
    doc = _read(ws_path)
    if doc is None:
        return {"policy": "legacy", "dataset_version_id": current_version, "granted": None}
    found = next((g for g in reversed(doc["grants"]) if g.get("dataset_version_id") == current_version
                  and g.get("organization_id") == organization_id), None)
    return {"policy": "required", "dataset_version_id": current_version, "granted": found is not None,
            "granted_at": found and found["at"], "granted_by": found and found["actor"]}


def check(ws_path: Path, *, dataset_version_id: Optional[str], organization_id: Optional[str],
          workspace: str) -> str:
    """Contrôle avant d'entraîner : « legacy » (espace antérieur, inchangé) ou « granted » ; sinon 409."""
    doc = _read(ws_path)
    if doc is None:
        return "legacy"
    ok = any(g.get("dataset_version_id") == dataset_version_id and g.get("organization_id") == organization_id
             and g.get("workspace") == workspace for g in doc["grants"])
    if not ok:
        raise ConsentError(409, "training_consent_required", "Autorisez d'abord l'utilisation de cette version de "
                           "vos données pour préparer les prévisions (étape « Autorisation » de l'import).",
                           dataset_version_id=dataset_version_id)
    return "granted"
