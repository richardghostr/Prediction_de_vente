"""Publication transactionnelle d'un import dans un espace (correctif ING-05).

Avant ce module, `ingest` écrivait en place, l'un après l'autre : fichier déposé, pipeline.yaml,
découpages, sources, quality.json, puis workspace.json. Une panne au milieu laissait un espace mixte.
Exemple : nouvelles données lues par l'entraînement, anciennes métadonnées affichées, exclusions perdues.

Principe retenu (le plus simple qui garantisse l'ensemble) :

1. **Préparation isolée.** Le nouvel état complet est construit dans
   ``<espace>/.import-staging/<id>/``. Ce dossier est une copie miniature d'un espace : il a son propre
   workspace.json, et les chemins de la configuration se résolvent donc sous lui. Il est validé entièrement
   (configuration relue, empreintes vérifiées) avant toute modification de l'espace.
2. **Journal.** ``<espace>/.import-journal.json`` est écrit atomiquement (fichier temporaire, fsync, puis
   ``os.replace``) **avant** le premier déplacement. Il liste les composants et dit si chacun existait.
3. **Bascule.** Pour chaque composant, l'ancien est déplacé dans ``.import-backup/<id>/``, puis le nouveau
   prend sa place. Ce sont des renommages sur le même volume : un composant n'est jamais à moitié écrit.
4. **Validation.** Le journal passe à ``committed`` (écriture atomique) : c'est le point de validation
   unique de la transaction. Les sauvegardes et la préparation sont ensuite effacées, puis le journal.

Plusieurs remplacements atomiques ne font pas une transaction. Ce qui en fait une ici, c'est le journal
et :func:`recover`. Après une panne, une exception ou un arrêt brutal du processus, ``recover`` remet
l'espace dans l'état d'avant tant que le journal n'est pas ``committed``. Sinon, il achève le nettoyage.
La preuve est dans ``tests/unit/test_import_atomicity.py`` : panne injectée à chaque renommage, puis
``os._exit`` dans un sous-processus.

Concurrence. L'appelant tient le verrou d'opération de l'espace (``workspace_operation_lock``, compatible
Windows et Docker) : c'est le cas des routes d'import, qui refusent aussi l'import pendant un entraînement.
Les lecteurs lancent ``recover_if_idle``, qui ne récupère que s'ils obtiennent ce verrou sans attendre :
ils ne défont donc jamais une publication en cours.

Limite connue. Pendant la bascule, qui ne dure que quelques renommages, un lecteur **sans verrou**
(l'affichage) peut voir un mélange d'ancien et de nouveau. L'entraînement prend le verrou et n'est jamais
concerné. Après une panne, le premier accès suivant répare l'espace.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, List, Optional

STAGING_DIR = ".import-staging"
BACKUP_DIR = ".import-backup"
JOURNAL = ".import-journal.json"
JOURNAL_VERSION = 1
_RETRY_SECONDS = 10.0


class PublishError(RuntimeError):
    """La publication a échoué. L'espace a été remis dans son état précédent."""


class RecoveryIncomplete(RuntimeError):
    """La remise en état n'a pas pu aboutir. Le journal est conservé pour une nouvelle tentative."""


def _retry(action, *args):
    """Windows refuse de renommer ou supprimer un fichier ouvert par un lecteur : on réessaie un moment."""
    deadline = time.monotonic() + _RETRY_SECONDS
    delay = 0.02
    while True:
        try:
            return action(*args)
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


def _replace(source: Path, target: Path) -> None:
    _retry(os.replace, source, target)


def _force_writable(func, target, _exc):
    """Fichiers rendus immuables (sources brutes, versions préparées) : effaçables seulement par la remise
    en état d'une publication qui ne les a jamais rendus visibles."""
    os.chmod(target, stat.S_IREAD | stat.S_IWRITE)
    func(target)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except PermissionError:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
        path.unlink()


def _rmtree(path: Path) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_force_writable)
    else:
        shutil.rmtree(path, onerror=_force_writable)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        _retry(_rmtree, path)
    elif path.exists() or path.is_symlink():
        _retry(_unlink, path)


def _write_journal(workspace: Path, payload: dict) -> None:
    target = workspace / JOURNAL
    temporary = workspace / f"{JOURNAL}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass                          # recover() efface les temporaires restants


def _read_journal(workspace: Path) -> Optional[dict]:
    path = workspace / JOURNAL
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != JOURNAL_VERSION or not isinstance(payload.get("components"), list):
        raise RecoveryIncomplete(f"Journal d'import illisible : {path}")
    return payload


def _safe_component(name: str) -> Path:
    # Refuse tout chemin enraciné, quelle que soit la syntaxe : sous Windows, « /etc/x » n'est pas
    # « absolu » (pas de lecteur) mais reste ancré à la racine du lecteur courant.
    if not isinstance(name, str) or PurePosixPath(name).anchor or PureWindowsPath(name).anchor:
        raise ValueError(f"Composant d'import invalide : {name!r}")
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError(f"Composant d'import invalide : {name!r}")
    if relative.parts[0] in (STAGING_DIR, BACKUP_DIR, JOURNAL):
        raise ValueError(f"Composant d'import réservé : {name!r}")
    return relative


def _rollback(workspace: Path, journal: dict) -> None:
    backup_root = workspace / BACKUP_DIR / journal["id"]
    for entry in reversed(journal["components"]):
        relative = _safe_component(entry["path"])
        target, backup = workspace / relative, backup_root / relative
        if backup.exists() or backup.is_symlink():
            # L'ancien a été mis de côté : on retire l'éventuel nouveau, puis on restaure.
            _remove(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            _replace(backup, target)
        elif not entry["existed"]:
            # Composant nouveau, sans équivalent avant l'import : on le retire.
            _remove(target)
        # existait et pas de sauvegarde : il n'a jamais été déplacé, c'est encore l'ancien.


def _cleanup(workspace: Path, transaction_id: str) -> None:
    for directory in (workspace / BACKUP_DIR / transaction_id, workspace / STAGING_DIR / transaction_id):
        _remove(directory)
    for parent in (workspace / BACKUP_DIR, workspace / STAGING_DIR):
        try:
            parent.rmdir()
        except OSError:
            pass


def recover(workspace: Path) -> Optional[str]:
    """Remet l'espace dans un état cohérent après une publication interrompue.

    Renvoie ``"rolled-back"`` ou ``"rolled-forward"`` s'il y avait un journal, ``"cleaned"`` s'il ne
    restait que des préparations orphelines, et ``None`` si l'espace était propre. L'appelant doit avoir
    l'exclusivité de l'espace : verrou d'opération, ou import en cours sous ce verrou.
    """
    workspace = Path(workspace)
    journal = _read_journal(workspace)
    outcome: Optional[str] = None
    if journal is not None:
        try:
            if journal.get("state") == "committed":
                outcome = "rolled-forward"
            else:
                _rollback(workspace, journal)
                outcome = "rolled-back"
            _cleanup(workspace, journal["id"])
        except OSError as exc:
            raise RecoveryIncomplete(f"Remise en état de l'import inachevée : {exc}") from exc
        _remove(workspace / JOURNAL)
    # Préparations et sauvegardes orphelines (panne avant l'écriture du journal) : jamais publiées.
    for parent in (workspace / STAGING_DIR, workspace / BACKUP_DIR):
        if parent.is_dir():
            for child in list(parent.iterdir()):
                _remove(child)
                outcome = outcome or "cleaned"
            try:
                parent.rmdir()
            except OSError:
                pass
    for temporary in workspace.glob(f"{JOURNAL}.*.tmp"):
        _remove(temporary)
    return outcome


def needs_recovery(workspace: Path) -> bool:
    workspace = Path(workspace)
    return (workspace / JOURNAL).exists() or (workspace / STAGING_DIR).exists() \
        or (workspace / BACKUP_DIR).exists()


def _publication_lock_path(workspace: Path, root: Optional[Path] = None) -> Path:
    """`root` : dossier des espaces explicite (programme sans le WORKSPACES_DIR du serveur)."""
    workspace = Path(workspace).resolve()
    try:
        from src.workspace.store import workspaces_dir
        root = Path(root).resolve() if root is not None else workspaces_dir().resolve()
        if workspace.parent == root:
            return root / ".operation-locks" / f"{workspace.name}.publish.lock"
    except OSError:
        pass
    return workspace / "jobs" / ".publish.lock"


@contextmanager
def publication_lock(workspace: Path, blocking: bool = True, root: Optional[Path] = None):
    """Verrou de publication PAR ESPACE (M03-L06) : une seule transaction (préparation, bascule, remise en
    état) à la fois dans un espace, même si l'appelant ne tient pas le verrou d'opération (programme, CLI,
    tests). Distinct du verrou d'opération, qu'une route tient déjà : pas de réentrance. Rend True/False."""
    from src.workspace.jobs import _process_lock
    with _process_lock(_publication_lock_path(workspace, root), blocking=blocking) as acquired:
        yield acquired


def recover_locked(workspace: Path) -> Optional[str]:
    """Remise en état sous le verrou de publication (attend la fin d'une publication en cours)."""
    with publication_lock(workspace, blocking=True):
        return recover(workspace)


def recover_if_idle(workspace: Path) -> Optional[str]:
    """Pour les lecteurs : récupère seulement si personne n'opère sur l'espace (verrous non bloquants)."""
    workspace = Path(workspace)
    if not needs_recovery(workspace):
        return None
    from src.workspace.jobs import WorkspaceOperationBusy, workspace_operation_lock
    try:
        with workspace_operation_lock(workspace / "pipeline.yaml", blocking=False):
            with publication_lock(workspace, blocking=False) as acquired:
                return recover(workspace) if acquired else None
    except WorkspaceOperationBusy:
        return None


class ImportTransaction:
    """Prépare un nouvel état d'espace à l'écart, puis le publie en une transaction.

    Usage ::

        with ImportTransaction(ws.path) as tx:
            ...                       # écrire sous tx.root (mini-espace)
            tx.publish([...])         # composants relatifs à publier
    Une exception avant ``publish``, ou levée par ``publish``, laisse l'espace dans son état antérieur
    et efface la préparation.
    """

    def __init__(self, workspace: Path):
        self.workspace = Path(workspace)
        self.id = uuid.uuid4().hex
        self.root = self.workspace / STAGING_DIR / self.id
        self.published = False
        self._locks = ExitStack()

    def __enter__(self) -> "ImportTransaction":
        # M03-L06 : la remise en état d'une publication interrompue ne doit jamais défaire celle d'une autre
        # transaction en cours dans le même espace : verrou de publication tenu jusqu'à la sortie.
        self._locks.enter_context(publication_lock(self.workspace, blocking=True))
        try:
            if not self.workspace.is_dir():         # supprimé pendant l'attente du verrou : jamais recréé
                raise FileNotFoundError(f"Espace inconnu : {self.workspace.name}")
            recover(self.workspace)
            self.root.mkdir(parents=True)
        except BaseException:
            self._locks.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if not self.published:
                try:
                    _cleanup(self.workspace, self.id)
                except OSError:
                    pass                      # recover() le fera au prochain accès
        finally:
            self._locks.close()
        return False

    def publish(self, components: Iterable[str], remove: Iterable[str] = ()) -> None:
        """Publie `components` (préparés sous `root`) et retire `remove` (vues qui n'existent pas dans le
        nouvel état), en une seule transaction."""
        names: List[str] = []
        for name in components:
            relative = _safe_component(name)
            if not (self.root / relative).exists():
                raise PublishError(f"Composant préparé manquant : {name}")
            names.append(relative.as_posix())
        removed = [_safe_component(name).as_posix() for name in remove]
        removed = [name for name in removed if name not in names and (self.workspace / name).exists()]
        journal = {
            "version": JOURNAL_VERSION,
            "id": self.id,
            "state": "publishing",
            "components": [{"path": name, "existed": (self.workspace / name).exists()} for name in names]
            + [{"path": name, "existed": True, "remove": True} for name in removed],
        }
        _write_journal(self.workspace, journal)
        backup_root = self.workspace / BACKUP_DIR / self.id
        try:
            for name in names:
                target, staged, backup = self.workspace / name, self.root / name, backup_root / name
                if target.exists() or target.is_symlink():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    _replace(target, backup)
                target.parent.mkdir(parents=True, exist_ok=True)
                _replace(staged, target)
            for name in removed:
                backup = backup_root / name
                backup.parent.mkdir(parents=True, exist_ok=True)
                _replace(self.workspace / name, backup)
            journal["state"] = "committed"
            _write_journal(self.workspace, journal)
        except BaseException as exc:
            try:
                _rollback(self.workspace, journal)
                _cleanup(self.workspace, self.id)
                _remove(self.workspace / JOURNAL)
            except BaseException as rollback_exc:  # le journal reste : recover() reprendra
                raise RecoveryIncomplete(
                    "Publication interrompue et remise en état inachevée ; elle sera reprise au prochain accès."
                ) from rollback_exc
            if isinstance(exc, Exception):
                raise PublishError(f"Publication annulée, espace inchangé : {exc}") from exc
            raise
        self.published = True
        try:
            _cleanup(self.workspace, self.id)
            _remove(self.workspace / JOURNAL)
        except OSError:
            pass                          # validé ; recover() achèvera le nettoyage
