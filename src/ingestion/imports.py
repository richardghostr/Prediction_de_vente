"""Machine à états d'un import (M03-L09-C, ARCHITECTURE_CIBLE §6).

Un import est un dossier de session (`<espace>/imports/<id>.json`, sans aucune donnée brute) qui suit le dépôt de
son arrivée à sa publication. Ces états sont ceux du JEU DE DONNÉES proposé. Ils sont distincts de ceux d'une tâche
de la file d'imports (`src/workspace/import_queue.py` : attente, exécution, réussite, échec, annulation,
expiration) : une action longue occupe la session (`busy`) le temps de son ticket de file, sans changer d'état
métier.

    received ──► profiled ──► mapped ──► proposals_ready ──► ready ──► published ──► superseded
        │            │          ▲  │            │              ▲
        │            ▼          │  │            ▼              │
        │      mapping_pending ─┘  │     decisions_pending ────┘
        ▼            │             ▼
    rejected   (unchanged : même contenu que la version active, aucune nouvelle version)
    abandoned ◄── tout état non final (abandon, expiration 24 h)

Toute transition passe par `transition()`. Celle-ci est :
- vérifiée contre la table `TRANSITIONS` ;
- liée à l'organisation et à l'espace ;
- associée à l'acteur ;
- journalisée dans la session (`transitions`) et dans le journal d'audit de l'espace ;
- refusée si la révision attendue ne correspond plus (double soumission, onglet périmé : 409 `import_changed`).

Les écritures sont atomiques (fichier temporaire puis `os.replace`) et faites sous un verrou de fichier par
espace : la session survit à un arrêt brutal, à l'état de la dernière transition terminée.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

SCHEMA = 1
DIR = "imports"
EXPIRY_SECONDS = 24 * 3600            # même durée que les dépôts en attente (web.PENDING_TTL)
BUSY_WITHOUT_TICKET_SECONDS = 120     # action interrompue avant d'avoir obtenu son ticket de file
ID = re.compile(r"[0-9a-f]{32}")

STATES = ("received", "profiled", "mapping_pending", "mapped", "proposals_ready", "decisions_pending", "ready",
          "published", "unchanged", "rejected", "abandoned", "superseded")
FINAL = frozenset({"unchanged", "rejected", "abandoned", "superseded"})
OPEN = frozenset(STATES) - FINAL - {"published"}

# état de départ → états d'arrivée autorisés (une correction de l'assemblage ou du mapping ramène en arrière ;
# un nouvel aperçu repart de `mapped`)
TRANSITIONS: Dict[str, frozenset] = {
    "received": frozenset({"profiled", "mapping_pending", "rejected", "abandoned"}),
    "profiled": frozenset({"profiled", "mapping_pending", "mapped", "rejected", "abandoned"}),
    "mapping_pending": frozenset({"profiled", "mapping_pending", "mapped", "rejected", "abandoned"}),
    "mapped": frozenset({"profiled", "mapping_pending", "mapped", "proposals_ready", "rejected", "abandoned"}),
    "proposals_ready": frozenset({"mapping_pending", "mapped", "decisions_pending", "ready", "rejected",
                                  "abandoned"}),
    "decisions_pending": frozenset({"profiled", "mapping_pending", "mapped", "proposals_ready", "rejected",
                                    "abandoned"}),
    "ready": frozenset({"profiled", "mapping_pending", "mapped", "proposals_ready", "decisions_pending",
                        "published", "unchanged", "rejected", "abandoned"}),
    "published": frozenset({"superseded"}),
    "unchanged": frozenset(),
    "rejected": frozenset(),
    "abandoned": frozenset(),
    "superseded": frozenset(),
}

# libellés destinés à l'utilisateur (l'identifiant d'état n'est jamais traduit)
LABELS = {
    "received": "Fichiers reçus", "profiled": "Colonnes à vérifier", "mapping_pending": "Une précision est nécessaire",
    "mapped": "Colonnes validées", "proposals_ready": "Contrôles terminés", "decisions_pending": "Décisions à prendre",
    "ready": "Prêt à publier", "published": "Publié", "unchanged": "Déjà importé : rien n'a changé",
    "rejected": "Refusé", "abandoned": "Abandonné", "superseded": "Remplacé par un import plus récent",
}

# actions d'un utilisateur et états dans lesquels le serveur les accepte (l'interface ne fait que les refléter)
ACTIONS: Dict[str, frozenset] = {
    "assembly": frozenset({"profiled", "mapping_pending", "mapped", "proposals_ready", "decisions_pending", "ready"}),
    "mapping": frozenset({"profiled", "mapping_pending", "mapped", "proposals_ready", "decisions_pending", "ready"}),
    "check": frozenset({"mapped", "proposals_ready", "decisions_pending", "ready"}),
    "publish": frozenset({"ready"}),
    "abandon": OPEN,
    "rollback": frozenset({"published"}),
}


class ImportStateError(Exception):
    """Refus d'une action sur un import : `status_code` HTTP, `code` stable, message lisible."""

    def __init__(self, status_code: int, code: str, message: str, **extra: Any):
        super().__init__(message)
        self.status_code, self.code, self.extra = status_code, code, extra

    @property
    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.extra}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _age(iso: Optional[str]) -> float:
    if not iso:
        return float("inf")
    try:
        then = datetime.datetime.fromisoformat(iso)
    except ValueError:
        return float("inf")
    return (datetime.datetime.now(datetime.timezone.utc) - then).total_seconds()


def root(ws_path: Path) -> Path:
    return Path(ws_path) / DIR


def _path(ws_path: Path, import_id: str, suffix: str = "") -> Path:
    if not ID.fullmatch(import_id or ""):
        raise ImportStateError(404, "import_not_found", "Import introuvable.")
    return root(ws_path) / f"{import_id}{suffix}.json"


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(json.dumps(doc, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ImportStateError(409, "import_unreadable", "Le suivi de cet import est illisible : déposez vos "
                               "fichiers à nouveau.") from exc


@contextlib.contextmanager
def _locked(ws_path: Path, timeout: float = 15.0) -> Iterator[None]:
    """Verrou de fichier par espace (inter-processus), tenu le temps d'une lecture-modification-écriture."""
    from src.workspace.import_queue import _try_lock
    deadline = time.monotonic() + timeout
    lock = root(ws_path) / ".lock"
    while True:
        with _try_lock(lock) as handle:
            if handle is not None:
                yield
                return
        if time.monotonic() > deadline:
            raise ImportStateError(409, "import_busy", "Cet import est en cours de mise à jour : réessayez dans "
                                   "un instant.")
        time.sleep(0.05)


def _ticket_active(ticket_id: Optional[str]) -> bool:
    if not ticket_id:
        return False
    try:
        from src.workspace import import_queue
        found = import_queue.get_queue().get(ticket_id)
    except Exception:  # noqa: BLE001 — file illisible : l'action est considérée comme encore en cours
        return True
    return bool(found) and found.get("state") in ("queued", "running")


def _fresh_busy(doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Action en cours encore vivante : liée à un ticket de file actif ou commencée depuis très peu. Après un
    arrêt brutal, le ticket est expiré par la file (M03-L08) et la session redevient utilisable, à l'état de sa
    dernière transition terminée."""
    busy = doc.get("busy")
    if not busy:
        return None
    if busy.get("ticket"):
        return busy if _ticket_active(busy["ticket"]) else None
    return busy if _age(busy.get("since")) < BUSY_WITHOUT_TICKET_SECONDS else None


def _expire(doc: Dict[str, Any]) -> bool:
    if doc["state"] in OPEN and _age(doc.get("updated_at")) > EXPIRY_SECONDS and not _fresh_busy(doc):
        _record(doc, "abandoned", action="expire", actor="system", code="expired")
        doc["busy"] = None
        return True
    return False


def _record(doc: Dict[str, Any], to: str, *, action: str, actor: str, code: Optional[str] = None) -> None:
    frm = doc.get("state")
    if frm is not None and to not in TRANSITIONS[frm]:
        raise ImportStateError(409, "invalid_transition", f"Étape impossible depuis l'état « {LABELS[frm]} ».",
                               state=frm)
    at = now()
    doc["transitions"].append({"from": frm, "to": to, "action": action, "actor": actor or "", "at": at,
                               "organization_id": doc["organization_id"], "workspace": doc["workspace"],
                               **({"code": code} if code else {})})
    doc["transitions"] = doc["transitions"][-200:]
    doc["state"], doc["updated_at"] = to, at
    doc["revision"] = int(doc.get("revision", 0)) + 1


def _audit(ws_path: Path, doc: Dict[str, Any]) -> None:
    from src.workspace import versions
    last = doc["transitions"][-1]
    try:
        versions.append_audit(ws_path, {"type": "import_state", "event_id": uuid.uuid4().hex, "import_id": doc["id"],
                                        "from": last["from"], "to": last["to"], "action": last["action"],
                                        "actor": last["actor"], "at": last["at"],
                                        "organization_id": doc["organization_id"], **({"code": last["code"]}
                                                                                       if "code" in last else {})})
    except OSError:
        pass                         # la transition est enregistrée dans la session elle-même


def create(ws_path: Path, import_id: str, *, organization_id: str, workspace: str, actor: str,
           kind: str, filename: str, busy: Optional[str] = None) -> Dict[str, Any]:
    """Session d'un dépôt autorisé : état `received` (réservée par `busy` pendant la réception et la lecture)."""
    path = _path(ws_path, import_id)
    with _locked(ws_path):
        if path.exists():
            raise ImportStateError(409, "import_exists", "Cet import existe déjà.")
        doc = {"schema": SCHEMA, "id": import_id, "organization_id": organization_id, "workspace": workspace,
               "created_by": actor or "", "created_at": now(), "updated_at": now(), "revision": 0, "state": None,
               "kind": kind, "filename": filename[:200], "rows": None, "busy": None, "mapping": None,
               "conventions": {}, "options": {}, "plan": None, "result": None, "error": None, "transitions": []}
        _record(doc, "received", action="deposit", actor=actor)
        if busy:
            doc["busy"] = {"action": busy, "since": now(), "ticket": None, "actor": actor or ""}
        _write(path, doc)
    _audit(ws_path, doc)
    return doc


def load(ws_path: Path, import_id: str, *, organization_id: str) -> Dict[str, Any]:
    """Session d'un import de CET espace et de CETTE organisation ; sinon 404 (jamais de fuite d'existence)."""
    path = _path(ws_path, import_id)
    doc = _read(path)
    if doc is None or doc.get("organization_id") != organization_id:
        raise ImportStateError(404, "import_not_found", "Import introuvable.")
    if doc["state"] in OPEN and _age(doc.get("updated_at")) > EXPIRY_SECONDS:
        with _locked(ws_path):
            doc = _read(path) or doc
            if _expire(doc):
                _write(path, doc)
                _audit(ws_path, doc)
    return doc


def list_imports(ws_path: Path, *, organization_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    out = []
    folder = root(ws_path)
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if folder.is_dir() else []:
        stem = path.name[:-5]
        if not ID.fullmatch(stem):
            continue
        try:
            out.append(load(ws_path, stem, organization_id=organization_id))
        except ImportStateError:
            continue
        if len(out) >= limit:
            break
    return out


def claim(ws_path: Path, import_id: str, action: str, *, organization_id: str, expected_revision: Optional[int],
          actor: str) -> Dict[str, Any]:
    """Réserve la session pour une action (double clic, deux onglets : la seconde est refusée en 409)."""
    path = _path(ws_path, import_id)
    with _locked(ws_path):
        doc = load(ws_path, import_id, organization_id=organization_id)
        if _expire(doc):
            _write(path, doc)
        if doc["state"] not in ACTIONS[action]:
            raise ImportStateError(409, "invalid_state", f"Cette étape n'est pas possible maintenant (« "
                                   f"{LABELS[doc['state']]} »).", state=doc["state"], revision=doc["revision"])
        busy = _fresh_busy(doc)
        if busy:
            raise ImportStateError(409, "import_busy", "Une étape de cet import est déjà en cours : attendez sa fin.",
                                   state=doc["state"], revision=doc["revision"])
        if expected_revision is not None and expected_revision != doc["revision"]:
            raise ImportStateError(409, "import_changed", "Cet import a changé depuis l'affichage de cette page "
                                   "(autre onglet ou autre personne) : relisez-le avant de continuer.",
                                   state=doc["state"], revision=doc["revision"])
        doc["busy"] = {"action": action, "since": now(), "ticket": None, "actor": actor or ""}
        _write(path, doc)
        return doc


def attach_ticket(ws_path: Path, import_id: str, ticket_id: str) -> None:
    path = _path(ws_path, import_id)
    with _locked(ws_path):
        doc = _read(path)
        if doc and doc.get("busy"):
            doc["busy"]["ticket"] = ticket_id
            _write(path, doc)


def finish(ws_path: Path, import_id: str, *, organization_id: str, actor: str, action: str,
           to: Optional[List[str]] = None, code: Optional[str] = None,
           update: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Fin d'une action : transitions successives `to` (journalisées une à une), données de session mises à
    jour, réservation levée. `to` vide : l'état ne change pas (refus récupérable, erreur temporaire)."""
    path = _path(ws_path, import_id)
    with _locked(ws_path):
        doc = _read(path)
        if doc is None or doc.get("organization_id") != organization_id:
            raise ImportStateError(404, "import_not_found", "Import introuvable.")
        before = len(doc["transitions"])
        for state in to or []:
            if state != doc["state"] or state in ("profiled", "mapping_pending", "mapped"):
                _record(doc, state, action=action, actor=actor, code=code)
        if update is not None:
            update(doc)
        if not to:
            doc["revision"] = int(doc.get("revision", 0)) + 1
            doc["updated_at"] = now()
        doc["busy"] = None
        _write(path, doc)
    for i in range(before, len(doc["transitions"])):
        _audit(ws_path, {**doc, "transitions": doc["transitions"][: i + 1]})
    return doc


def release(ws_path: Path, import_id: str) -> None:
    """Réservation levée sans changement (requête interrompue avant tout résultat)."""
    path = _path(ws_path, import_id)
    with _locked(ws_path):
        doc = _read(path)
        if doc and doc.get("busy"):
            doc["busy"] = None
            _write(path, doc)


def supersede_others(ws_path: Path, keep: str, *, organization_id: str, actor: str) -> None:
    """Une publication remplace l'import publié précédent de l'espace (état `superseded`)."""
    for doc in list_imports(ws_path, organization_id=organization_id, limit=1000):
        if doc["id"] != keep and doc["state"] == "published":
            finish(ws_path, doc["id"], organization_id=organization_id, actor=actor, action="publish",
                   to=["superseded"], code="newer_import")


def save_view(ws_path: Path, import_id: str, name: str, view: Any) -> None:
    """Vues de reprise (aperçu du dépôt, résultat des contrôles), sans données au-delà de ce qui est affiché."""
    _write(_path(ws_path, import_id, "." + name), view)


def read_view(ws_path: Path, import_id: str, name: str) -> Optional[Any]:
    return _read(_path(ws_path, import_id, "." + name))


def public(doc: Dict[str, Any], *, can_write: bool) -> Dict[str, Any]:
    """Ce que voit l'utilisateur : état, libellé, actions possibles pour SON rôle (reflet du serveur), étapes."""
    busy = _fresh_busy(doc)
    actions = sorted(a for a, states in ACTIONS.items() if doc["state"] in states) if can_write and not busy else []
    return {"id": doc["id"], "state": doc["state"], "label": LABELS[doc["state"]], "revision": doc["revision"],
            "kind": doc["kind"], "filename": doc["filename"], "rows": doc.get("rows"),
            "created_at": doc["created_at"], "updated_at": doc["updated_at"],
            "busy": {"action": busy["action"], "ticket": busy.get("ticket")} if busy else None,
            "actions": actions, "options": doc.get("options") or {}, "mapping": doc.get("mapping"),
            "result": doc.get("result"), "error": doc.get("error"), "has_plan": bool(doc.get("plan")),
            "expires_in_hours": (max(0, round((EXPIRY_SECONDS - _age(doc.get("updated_at"))) / 3600, 1))
                                 if doc["state"] in OPEN else None),
            "transitions": [{k: t[k] for k in ("from", "to", "action", "at") if k in t} | (
                {"code": t["code"]} if "code" in t else {}) for t in doc["transitions"][-30:]]}
