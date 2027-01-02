"""Sauvegarde et restauration cohérentes d'un répertoire d'espaces (M03-L06, §17).

Contenu : pour chaque espace, stockage brut (raw/), manifestes d'import (imports/), versions de données
(datasets/, pointeur et journal d'audit compris), réglages (settings.yaml), configuration, rapports, modèles
(runs/), état des tâches (jobs/), inventaire, décisions et journaux (inventory/), référentiel produits (catalog/) :
TOUT le dossier de l'espace, sauf les préparations non publiées et les fichiers temporaires ; à la racine, les bases
SQLite (sécurité, mémoire des correspondances de colonnes, file d'entraînement) et les vues d'analyse enregistrées
(C00, TRV-04), même si la configuration les place hors de la racine. Ce qui n'est pas copié à la racine (verrous,
tickets d'import en cours, dossiers inconnus) est nommé dans le manifeste (`not_copied`), jamais omis en silence.
Une sauvegarde partielle (`slugs`) contient quand même les bases et les vues de TOUTES les organisations.

Garanties :
* une base SQLite est copiée par l'API de sauvegarde en ligne de SQLite (`Connection.backup`), jamais par
  copie brute de fichiers en mode WAL ; la copie est contrôlée par `PRAGMA integrity_check` ;
* chaque espace est copié sous son verrou d'opération (aucune publication, aucun entraînement ne le modifie
  pendant la copie) ; une publication interrompue est d'abord achevée ou défaite (ING-05) ;
* les fichiers écrits sans ce verrou (journal des décisions, recommandations, vues) sont recopiés jusqu'à ce que
  la copie corresponde à un état réel ; sinon la sauvegarde est refusée ;
* le manifeste est écrit en dernier : une sauvegarde interrompue n'est jamais vérifiable ni restaurable ;
* un manifeste liste l'empreinte SHA-256 de chaque fichier ; la restauration vérifie tout AVANT d'écrire,
  n'écrit que dans un répertoire neuf (jamais par-dessus des données existantes, jamais sur la source),
  puis revérifie les versions de données restaurées ; le répertoire n'apparaît sous son nom qu'une fois complet.
Liens symboliques et jonctions sont refusés. Aucune donnée ne quitte la machine.

Limite (documentée, non testée ici) : la durabilité de la copie après une coupure de courant dépend du
support de destination ; l'outil appelle fsync sur chaque fichier copié.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.workspace.publish import _retry

SCHEMA = "horizon.backup/1.1"
WITHOUT_VIEWS = "horizon.backup/1.0"          # antérieur à C00 : restaurable, sans les vues enregistrées
MANIFEST = "backup-manifest.json"
DATABASES = (".horizon-security.sqlite", ".horizon-mapping-memory.sqlite", ".training-queue.sqlite")
# préparations et copies de transition : jamais sauvegardées (état non publié)
SKIP_TOP = {".import-staging", ".import-backup"}
SKIP_PARTS = {"_pending"}
PREFERENCES = ".horizon-preferences"
PASSES = 6                                    # relectures avant de déclarer qu'un dossier ne se stabilise pas


class BackupError(RuntimeError):
    def __init__(self, code: str, message: str, details: Any = None):
        super().__init__(message)
        self.code = code
        self.details = details


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_link(path: Path) -> bool:
    try:
        return path.is_symlink() or bool(getattr(os.stat(path, follow_symlinks=False), "st_file_attributes", 0)
                                         & 0x400)              # FILE_ATTRIBUTE_REPARSE_POINT (jonction)
    except OSError:
        return False


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
        fo.flush()
        os.fsync(fo.fileno())
    shutil.copystat(src, dst, follow_symlinks=False)      # lecture seule des fichiers immuables conservée


def _backup_sqlite(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True, timeout=30)
    target = sqlite3.connect(dst)
    try:
        source.backup(target)
        target.execute("PRAGMA journal_mode=DELETE")       # copie autonome : un seul fichier
        ok = target.execute("PRAGMA integrity_check").fetchone()[0]
        if ok != "ok":
            raise BackupError("sqlite_integrity", f"Base copiée invalide : {src.name}")
    finally:
        target.close()
        source.close()


def _integrity(db: Path) -> str:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        return con.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        con.close()


def _workspace_dirs(root: Path, slugs: Optional[Iterable[str]]) -> List[Path]:
    wanted = set(slugs) if slugs is not None else None
    out = []
    for p in sorted(root.iterdir()):
        if p.name.startswith(".") or not p.is_dir():
            continue
        if _is_link(p):
            raise BackupError("link_refused", "Lien symbolique ou jonction refusé dans les espaces.")
        if not (p / "workspace.json").is_file() and not (p / ".import-journal.json").exists():
            continue
        if wanted is None or p.name in wanted:
            out.append(p)
    return out


def _scan(folder: Path) -> Dict[str, Tuple[int, int]]:
    """Fichiers durables du dossier : chemin relatif → (taille, date)."""
    out = {}
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if rel.parts[0] in SKIP_TOP or SKIP_PARTS.intersection(rel.parts) or path.name.startswith(".tmp-") \
                or path.name.endswith(".tmp"):
            continue
        if _is_link(path):
            raise BackupError("link_refused", "Lien symbolique ou jonction refusé dans un espace.")
        try:
            if path.is_file():
                st = path.stat()
                out[rel.as_posix()] = (st.st_size, st.st_mtime_ns)
        except FileNotFoundError:
            continue                                # retiré entre-temps : la passe suivante le constate
    return out


def _copy_folder(folder: Path, dest: Path, files: Dict[str, Dict[str, Any]], prefix: str) -> int:
    """Copie le dossier jusqu'à ce qu'une relecture complète ne montre plus aucun changement."""
    copied: Dict[str, Tuple[int, int]] = {}
    for attempt in range(PASSES):
        now = _scan(folder)
        if now == copied:
            for rel in copied:
                target = dest / prefix / rel
                files[f"{prefix}/{rel}"] = {"sha256": _sha(target), "size": target.stat().st_size}
            return len(copied)
        if attempt:
            time.sleep(0.05 * attempt)
        for rel in set(copied) - set(now):
            (dest / prefix / rel).unlink(missing_ok=True)
            del copied[rel]
        for rel, stamp in now.items():
            if copied.get(rel) == stamp:
                continue
            try:
                _retry(_copy_file, folder / rel, dest / prefix / rel)
                copied[rel] = stamp
            except FileNotFoundError:
                copied.pop(rel, None)
            except PermissionError as exc:
                raise BackupError("file_unreadable", f"Fichier illisible, sauvegarde abandonnée : {prefix}/{rel}",
                                  {"path": f"{prefix}/{rel}"}) from exc
    raise BackupError("changing_files", "Des fichiers changent sans cesse pendant la copie : attendez la fin des "
                                        "calculs en cours, puis relancez la sauvegarde.", {"folder": prefix})


def _sources(root: Path) -> Tuple[Dict[str, Path], Path]:
    """Emplacement réel des bases et des vues : la configuration peut les placer hors des espaces."""
    from src.workspace.store import workspaces_dir
    bases, views = {name: root / name for name in DATABASES}, root / PREFERENCES
    if root == workspaces_dir().resolve():
        from src.analytics.saved_views import prefs_dir
        from src.ingestion.memory import database_path as memory_path
        from src.security.auth import database_path as security_path
        bases[".horizon-security.sqlite"] = security_path()
        bases[".horizon-mapping-memory.sqlite"] = memory_path()
        views = prefs_dir()
    return bases, views


def _require_space(dest: Path, needed: int) -> None:
    free = shutil.disk_usage(dest).free
    if free < needed:
        raise BackupError("insufficient_space", "Espace disque insuffisant : rien n'a été copié.",
                          {"needed": needed, "free": free})


def create_backup(root: Path, dest: Path, *, slugs: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Sauvegarde cohérente de `root` (répertoire des espaces) dans `dest`, répertoire neuf ou vide."""
    from src.workspace import versions
    from src.workspace.jobs import workspace_operation_lock
    from src.workspace.publish import needs_recovery, publication_lock, recover
    root, dest = Path(root).resolve(), Path(dest).resolve()
    if dest == root or root in dest.parents or dest in root.parents:
        raise BackupError("unsafe_destination", "La sauvegarde doit être écrite hors du répertoire des espaces.")
    if dest.exists() and any(dest.iterdir()):
        raise BackupError("destination_not_empty", "Le répertoire de sauvegarde doit être neuf ou vide.")
    dest.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Dict[str, Any]] = {}
    databases = {}
    sources, views = _sources(root)
    folders = _workspace_dirs(root, slugs)
    _require_space(dest, sum(size for f in [*folders, views] if f.is_dir() for size, _ in _scan(f).values())
                   + sum(p.stat().st_size for p in sources.values() if p.is_file()))
    for name, src in sources.items():
        if src.is_file():
            _backup_sqlite(src, dest / "databases" / name)
            databases[name] = {"sha256": _sha(dest / "databases" / name), "integrity": "ok"}
    spaces = []
    for ws in folders:
        with workspace_operation_lock(ws / "pipeline.yaml", blocking=True), \
                publication_lock(ws, blocking=True):
            if not ws.is_dir():
                continue                        # supprimé par son propriétaire depuis l'inventaire
            if needs_recovery(ws):
                recover(ws)                     # jamais d'état à moitié publié dans une sauvegarde
            info = versions.lineage(ws)
            _copy_folder(ws, dest, files, f"workspaces/{ws.name}")
        spaces.append({"slug": ws.name, "dataset_version_id": info.get("dataset_version_id"),
                       "status": info["status"], "versions": versions.version_ids(ws)})
    if _is_link(views):
        raise BackupError("link_refused", "Lien symbolique ou jonction refusé pour les vues enregistrées.")
    preferences = _copy_folder(views, dest, files, "preferences") if views.is_dir() else 0
    kept = {s["slug"] for s in spaces} | set(databases) | {PREFERENCES}
    not_copied = sorted(p.name for p in root.iterdir() if p.name not in kept and not p.name.endswith(("-wal", "-shm")))
    manifest = {"schema": SCHEMA, "preferences": preferences, "not_copied": not_copied, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"), "workspaces": spaces, "databases": databases, "files": files}
    partial = dest / f"{MANIFEST}.tmp"
    partial.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(partial, dest / MANIFEST)        # en dernier : sans lui, la sauvegarde n'est pas utilisable
    return {"preferences": preferences, "not_copied": not_copied, "workspaces": len(spaces), "files": len(files), "databases": sorted(databases),
            "bytes": sum(f["size"] for f in files.values())}


def verify_backup(src: Path) -> List[Dict[str, str]]:
    """Contrôle complet d'une sauvegarde : fichiers attendus et seulement eux, empreintes, bases SQLite."""
    src = Path(src)
    problems: List[Dict[str, str]] = []
    try:
        manifest = json.loads((src / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [{"code": "manifest_unreadable", "path": MANIFEST}]
    if manifest.get("schema") not in (SCHEMA, WITHOUT_VIEWS):
        return [{"code": "manifest_schema", "path": MANIFEST}]
    for rel, entry in manifest["files"].items():
        path = src / rel
        if ".." in Path(rel).parts or Path(rel).parts[0] not in ("workspaces", "preferences") or _is_link(path) or not path.is_file():
            problems.append({"code": "file_missing", "path": rel})
        elif _sha(path) != entry["sha256"]:
            problems.append({"code": "file_altered", "path": rel})
    present = {p.relative_to(src).as_posix() for d in ("workspaces", "preferences") if (src / d).is_dir()
               for p in (src / d).rglob("*") if p.is_file()}
    for rel in sorted(present - set(manifest["files"])):
        problems.append({"code": "file_unexpected", "path": rel})
    for name, entry in manifest.get("databases", {}).items():
        db = src / "databases" / name
        if not db.is_file() or _sha(db) != entry["sha256"]:
            problems.append({"code": "database_altered", "path": name})
        elif _integrity(db) != "ok":
            problems.append({"code": "database_corrupted", "path": name})
    return problems


def restore_backup(src: Path, target: Path) -> Dict[str, Any]:
    """Restaure une sauvegarde VÉRIFIÉE dans `target`, répertoire neuf (jamais par-dessus des données). Les bases et
    les vues y reprennent leur emplacement par défaut. `not_included` : ce que l'ancien format ne contenait pas."""
    src, target = Path(src).resolve(), Path(target).resolve()
    if target == src or src in target.parents or target in src.parents:
        raise BackupError("unsafe_destination", "La restauration doit viser un autre répertoire que la sauvegarde.")
    if target.exists() and any(target.iterdir()):
        raise BackupError("destination_not_empty", "La restauration n'écrit que dans un répertoire neuf ou vide.")
    problems = verify_backup(src)
    if problems:
        raise BackupError("backup_invalid", "Sauvegarde incomplète ou altérée : restauration refusée.", problems)
    manifest = json.loads((src / MANIFEST).read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    _require_space(target.parent, sum(p.stat().st_size for p in src.rglob("*") if p.is_file()))
    partial = target.with_name(f".{target.name}.partiel-{uuid.uuid4().hex[:8]}")
    try:
        report = _restore_into(src, partial, manifest)
        if target.exists():
            target.rmdir()                      # vide, vérifié plus haut ; refusé par le système sinon
        _retry(partial.rename, target)
    except BaseException:
        shutil.rmtree(partial, **({"onexc": _unlock} if sys.version_info >= (3, 12) else {"onerror": _unlock}))
        raise
    return report


def _unlock(func, path, _exc) -> None:
    """Fichiers immuables en lecture seule : protection levée, sur la copie partielle seulement."""
    try:
        os.chmod(path, 0o700)
        func(path)
    except OSError:
        pass


def _restore_into(src: Path, target: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    from src.workspace import versions
    target.mkdir()
    for name in manifest.get("databases", {}):
        _copy_file(src / "databases" / name, target / name)
    for rel in manifest["files"]:
        top, *rest = Path(rel).parts
        _copy_file(src / rel, target.joinpath(*((PREFERENCES,) if top == "preferences" else ()), *rest))
    report = []
    for space in manifest["workspaces"]:
        ws = target / space["slug"]
        bad = {vid: [p["code"] for p in versions.verify_version(ws, vid, deep=True)]
               for vid in versions.version_ids(ws)}
        bad = {k: v for k, v in bad.items() if v}
        info = versions.lineage(ws)
        if bad or info.get("dataset_version_id") != space["dataset_version_id"] or (
                info["status"] == "versioned" and not info["view_consistent"]):
            raise BackupError("restore_mismatch", "Les versions restaurées ne correspondent pas à la sauvegarde.",
                              {"workspace": space["slug"], "versions": bad})
        report.append({"slug": space["slug"], "dataset_version_id": info.get("dataset_version_id"),
                       "versions": len(versions.version_ids(ws))})
    for name in manifest.get("databases", {}):
        if _integrity(target / name) != "ok":
            raise BackupError("sqlite_integrity", f"Base restaurée invalide : {name}")
    return {"workspaces": report, "databases": sorted(manifest.get("databases", {})),
            "not_included": ["vues enregistrées"] if manifest["schema"] == WITHOUT_VIEWS else []}
