"""Audit and safely migrate workspace configuration paths.

Run ``python -m src.workspace.migrate_paths --dry-run`` first. Historical run
configs and serialized models are read-compatible and are never rewritten.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, Optional, Tuple

import yaml

from src.config import load_config
from src.workspace.jobs import WorkspaceOperationBusy, workspace_operation_lock
from src.workspace.paths import (
    PathResolutionError,
    legacy_workspace_relative,
    workspace_ref_key,
)
from src.workspace.queue import _file_lock
from src.workspace.store import Workspace, list_workspaces, workspaces_dir

PATH_FIELDS = {
    ("data", "original_dir"): ("data", "original"),
    ("data", "sources_dir"): ("data", "sources"),
    ("paths", "runs_dir"): ("runs",),
    ("paths", "reports_dir"): ("reports",),
}
ACTIVE_STATES = ("queued", "claimed", "running", "cancelling")


class MigrationError(RuntimeError):
    """A workspace cannot be migrated safely in its current state."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialized_path_hits(path: Path) -> int:
    pattern = re.compile(rb"(?i)(?:[A-Z]:[\\/]|/(?:app|home|Users|var|tmp|mnt)/)")
    count = 0
    carry = b""
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            data = carry + chunk
            boundary = len(carry)
            for match in pattern.finditer(data):
                if match.start() >= boundary or match.end() > boundary:
                    count += 1
            carry = data[-64:]
    return count


def _atomic_write(path: Path, data: bytes, mode: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode is None and path.exists():
        mode = stat.S_IMODE(path.stat().st_mode)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(temporary, mode)
        os.replace(temporary, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            pass
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _field_value(raw: Dict[str, Any], section: str, key: str) -> Any:
    value = raw.get(section)
    return value.get(key) if isinstance(value, dict) else None


def _set_field(raw: Dict[str, Any], section: str, key: str, value: str) -> None:
    raw.setdefault(section, {})[key] = value


def _path_kind(value: Any, workspace: Workspace, expected: Tuple[str, ...]) -> Tuple[str, Optional[str]]:
    """Return workspace-relative, external, or ambiguous without guessing."""
    if not isinstance(value, str) or not value.strip():
        return "ambiguous", None
    text = value.strip()
    normalized = PurePosixPath(text.replace("\\", "/"))
    if not normalized.is_absolute() and not re.match(r"^[A-Za-z]:[\\/]", text):
        if any(part in (".", "..") for part in normalized.parts):
            return "ambiguous", None
        parts = tuple(normalized.parts)
        if parts == expected:
            return "workspace", PurePosixPath(*parts).as_posix()
        return "ambiguous", None

    path = Path(text)
    if path.is_absolute():
        try:
            relative = path.resolve().relative_to(workspace.path.resolve())
            if relative.parts and not any(part in (".", "..") for part in relative.parts):
                return "workspace", PurePosixPath(*relative.parts).as_posix()
        except ValueError:
            pass
    try:
        rebound = legacy_workspace_relative(text, workspace_root=workspace.path)
    except PathResolutionError:
        return "ambiguous", None
    if rebound is not None:
        try:
            relative = rebound.relative_to(workspace.path.resolve())
            if relative.parts and not any(part in (".", "..") for part in relative.parts):
                return "workspace", PurePosixPath(*relative.parts).as_posix()
        except ValueError:
            return "ambiguous", None
    # A native absolute path outside the workspace is an intentional external path.
    if path.is_absolute():
        return "external", None
    # A foreign absolute path (POSIX on Windows, drive path on Linux) without a workspace ownership
    # marker cannot be resolved on this host: load_config would reject it after the rewrite. Report it
    # as ambiguous so that nothing is written and an operator decides (WIN-SUITE-01).
    return "ambiguous", None


def _replace_scalar_line(text: str, section: str, key: str, value: str) -> str:
    lines = text.splitlines(keepends=True)
    section_start = None
    for index, line in enumerate(lines):
        if re.match(rf"^{re.escape(section)}\s*:\s*(?:#.*)?(?:\r?\n)?$", line):
            if section_start is not None:
                raise MigrationError(f"Configuration section {section!r} is duplicated")
            section_start = index
    if section_start is None:
        raise MigrationError(f"Configuration section {section!r} is missing")
    section_end = len(lines)
    for index in range(section_start + 1, len(lines)):
        line = lines[index]
        if line.strip() and not line.lstrip().startswith("#") and not line[0].isspace():
            section_end = index
            break
    matches = []
    for index in range(section_start + 1, section_end):
        match = re.match(rf"^(\s*){re.escape(key)}\s*:\s*(.*?)(\r?\n)?$", lines[index])
        if match:
            matches.append((index, match))
    if len(matches) != 1:
        raise MigrationError(f"Expected one {section}.{key} scalar, found {len(matches)}")
    index, match = matches[0]
    old_value = match.group(2)
    comment = ""
    comment_match = re.search(r"\s+#.*$", old_value)
    if comment_match:
        comment = comment_match.group(0)
    newline = match.group(3) or ""
    lines[index] = f'{match.group(1)}{key}: {json.dumps(value)}{comment}{newline}'
    return "".join(lines)


def _make_portable_text(text: str, raw: Dict[str, Any], updates: Dict[Tuple[str, str], str]) -> bytes:
    result = text
    for (section, key), value in updates.items():
        result = _replace_scalar_line(result, section, key, value)
    if raw.get("schema_version") is None:
        result = "schema_version: 1\npath_base: workspace\n" + result
    else:
        result = re.sub(r"(?m)^schema_version\s*:\s*.*$", "schema_version: 1", result, count=1)
        if re.search(r"(?m)^path_base\s*:", result):
            result = re.sub(r"(?m)^path_base\s*:\s*.*$", "path_base: workspace", result, count=1)
        else:
            result = "path_base: workspace\n" + result
    return result.encode("utf-8")


def _workspace_lock(workspace: Workspace):
    root = workspaces_dir().resolve()
    queue_db = root / ".training-queue.sqlite"
    lock_path = queue_db.with_suffix(queue_db.suffix + ".dispatcher.lock")
    if queue_db.exists():
        lock_context = _file_lock(lock_path, blocking=False)
    else:
        from contextlib import nullcontext
        lock_context = nullcontext(True)
    return root, queue_db, lock_context


def _active_queue_rows(queue_db: Path, workspace: Workspace, root: Path) -> list:
    if not queue_db.is_file():
        return []
    try:
        db = sqlite3.connect(f"file:{queue_db.resolve().as_posix()}?mode=ro", uri=True, timeout=2)
        try:
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_queue'"
            ).fetchone()
            if not exists:
                return []
            rows = db.execute(
                "SELECT id,workspace,state FROM training_queue WHERE state IN (?,?,?,?)",
                ACTIVE_STATES,
            ).fetchall()
        finally:
            db.close()
    except sqlite3.Error as exc:
        raise MigrationError(f"Impossible d'auditer la file SQLite : {type(exc).__name__}") from exc

    expected = f"@workspace/{workspace.slug}"
    active = []
    for job_id, stored_workspace, state in rows:
        try:
            key = workspace_ref_key(stored_workspace, root)
        except (PathResolutionError, OSError, ValueError):
            # Unknown active paths are treated as potentially belonging to this workspace.
            active.append({"id": job_id, "state": state, "workspace": "unresolved"})
            continue
        if key == expected:
            active.append({"id": job_id, "state": state, "workspace": workspace.slug})
    return active


def _audit_workspace(workspace: Workspace, queue_db: Path, root: Path) -> Dict[str, Any]:
    history = sorted((workspace.path / "runs").glob("*/config.yaml"))
    history_readable = 0
    history_errors = []
    for config_path in history:
        try:
            load_config(config_path)
            history_readable += 1
        except Exception as exc:
            history_errors.append({"config": config_path.parent.name, "error_type": type(exc).__name__})

    json_path_values = 0
    model_files = 0
    serialized_path_hits = 0
    for file in workspace.path.rglob("*"):
        if not file.is_file():
            continue
        if file.suffix.lower() in (".pkl", ".pickle", ".joblib"):
            model_files += 1
            try:
                serialized_path_hits += _serialized_path_hits(file)
            except OSError:
                pass
    for file in workspace.path.rglob("*.json"):
        try:
            obj = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        stack = [obj]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str) and (
                re.match(r"(?i)^[A-Z]:[\\/]", item) or item.startswith("/")
            ):
                json_path_values += 1

    queue_db_exists = queue_db.is_file()
    active = _active_queue_rows(queue_db, workspace, root)
    sqlite_legacy_absolute_paths = 0
    sqlite_relocatable_paths = 0
    if queue_db_exists:
        uri = f"file:{queue_db.resolve().as_posix()}?mode=ro"
        try:
            with sqlite3.connect(uri, uri=True, timeout=2) as database:
                has_queue = database.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_queue'"
                ).fetchone()
                if has_queue:
                    for stored_workspace, stored_config in database.execute(
                        "SELECT workspace,config FROM training_queue"
                    ):
                        for value in (stored_workspace, stored_config):
                            if value.startswith("@workspace/"):
                                sqlite_relocatable_paths += 1
                            elif re.match(r"(?i)^[A-Z]:[\\/]", value) or value.startswith("/"):
                                sqlite_legacy_absolute_paths += 1
        except sqlite3.Error as exc:
            raise MigrationError(f"Impossible d'auditer la file SQLite : {type(exc).__name__}") from exc
    return {
        "workspace": workspace.slug,
        "pipeline_config": str(workspace.config_path),
        "historical_run_configs_preserved": len(history),
        "historical_run_configs_readable": history_readable,
        "historical_run_config_errors": history_errors,
        "json_absolute_path_values": json_path_values,
        "serialized_model_artifacts": model_files,
        "serialized_path_pattern_hits": serialized_path_hits,
        "sqlite_queue_present": queue_db_exists,
        "sqlite_legacy_absolute_path_values": sqlite_legacy_absolute_paths,
        "sqlite_relocatable_path_values": sqlite_relocatable_paths,
        "active_queue_jobs": active,
    }


def _plan(workspace: Workspace) -> Dict[str, Any]:
    if not workspace.config_path.is_file():
        return {"workspace": workspace.slug, "status": "no-pipeline-config", "changes": []}
    original = workspace.config_path.read_bytes()
    text = original.decode("utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise MigrationError(f"{workspace.slug}: pipeline.yaml must contain a YAML mapping")
    if raw.get("schema_version") is not None:
        try:
            version = int(raw["schema_version"])
        except (TypeError, ValueError) as exc:
            raise MigrationError(f"{workspace.slug}: invalid configuration schema version") from exc
        if version != 1:
            raise MigrationError(f"{workspace.slug}: unsupported schema version {version}")
        if raw.get("path_base") == "workspace":
            load_config(workspace.config_path)
            return {"workspace": workspace.slug, "status": "already-portable", "changes": []}
        return {"workspace": workspace.slug, "status": "custom-path-base-preserved", "changes": []}

    updates: Dict[Tuple[str, str], str] = {}
    changes = []
    ambiguous = []
    external = []
    for field, expected in PATH_FIELDS.items():
        section, key = field
        value = _field_value(raw, section, key)
        kind, relative = _path_kind(value, workspace, expected)
        if kind == "workspace" and relative is not None:
            if value != relative:
                updates[field] = relative
                changes.append({"field": f"{section}.{key}", "from_kind": "legacy-or-absolute",
                                "to": relative})
        elif kind == "external":
            external.append(f"{section}.{key}")
        else:
            ambiguous.append(f"{section}.{key}")
    if ambiguous:
        return {"workspace": workspace.slug, "status": "ambiguous", "changes": [],
                "fields": ambiguous, "external_paths": external}
    if not updates:
        return {"workspace": workspace.slug, "status": "no-change-needed", "changes": [],
                "external_paths": external}
    modified = _make_portable_text(text, raw, updates)
    return {"workspace": workspace.slug, "status": "ready", "changes": changes,
            "external_paths": external, "original": original, "modified": modified}


def _guarded(workspace: Workspace, action):
    root, queue_db, dispatcher_context = _workspace_lock(workspace)
    with dispatcher_context as acquired:
        if not acquired:
            raise MigrationError("Le dispatcher détient la file; arrêtez les services avant migration.")
        try:
            with workspace_operation_lock(workspace.config_path, blocking=False):
                active = _active_queue_rows(queue_db, workspace, root)
                if active:
                    ids = ", ".join(item["id"] for item in active[:10])
                    raise MigrationError(
                        f"Migration refusée: tâche(s) active(s) ou en attente ({ids}). "
                        "Terminez ou annulez la file puis réessayez."
                    )
                return action(root, queue_db)
        except WorkspaceOperationBusy as exc:
            raise MigrationError("Migration refusée: une opération du workspace est active.") from exc


def migrate_workspace(workspace: Workspace, *, apply: bool = False) -> Dict[str, Any]:
    """Dry-run by default; apply backs up and atomically updates pipeline.yaml only."""
    def operation(root: Path, queue_db: Path) -> Dict[str, Any]:
        report = _audit_workspace(workspace, queue_db, root)
        plan = _plan(workspace)
        for key in ("status", "changes", "external_paths", "fields"):
            if key in plan:
                report[key] = plan[key]
        report["mode"] = "apply" if apply else "dry-run"
        if plan["status"] == "ambiguous":
            report["message"] = "Aucune écriture effectuée; chemins relatifs ambigus à examiner manuellement."
            return report
        if not apply or plan["status"] != "ready":
            return report

        original = plan["original"]
        modified = plan["modified"]
        backup_root = root / ".portability-backups" / workspace.slug
        backup_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        backup_dir = backup_root / backup_id
        backup_dir.mkdir(parents=True, exist_ok=False)
        backup_file = backup_dir / "pipeline.yaml.orig"
        _atomic_write(backup_file, original, stat.S_IMODE(workspace.config_path.stat().st_mode))
        manifest = {
            "manifest_version": 1,
            "workspace": workspace.slug,
            "config_relative_path": "pipeline.yaml",
            "backup_relative_path": backup_file.relative_to(root).as_posix(),
            "original_sha256": _sha256(original),
            "migrated_sha256": _sha256(modified),
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "state": "prepared",
            "historical_run_configs_rewritten": False,
            "queue_database_rewritten": False,
        }
        manifest_path = backup_dir / "manifest.json"
        _atomic_write(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
        try:
            _atomic_write(workspace.config_path, modified, stat.S_IMODE(workspace.config_path.stat().st_mode))
            load_config(workspace.config_path)
        except BaseException:
            _atomic_write(workspace.config_path, original)
            manifest["state"] = "rolled-back-after-validation-error"
            _atomic_write(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
            raise
        manifest["state"] = "migrated"
        _atomic_write(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
        report.update(status="migrated", backup_manifest=str(manifest_path),
                      migrated_config_sha256=manifest["migrated_sha256"])
        return report

    return _guarded(workspace, operation)


def rollback(manifest_path: Path) -> Dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    root = workspaces_dir().resolve()
    try:
        manifest_path.relative_to((root / ".portability-backups").resolve())
    except ValueError as exc:
        raise MigrationError("Le manifeste de rollback doit provenir de .portability-backups.") from exc
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationError("Manifeste de rollback illisible.") from exc
    workspace = Workspace(str(manifest.get("workspace", "")), root / str(manifest.get("workspace", "")))
    if not workspace.slug or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,79}", workspace.slug):
        raise MigrationError("Slug de workspace invalide dans le manifeste.")
    backup_file = (root / str(manifest.get("backup_relative_path", ""))).resolve()
    try:
        backup_file.relative_to((root / ".portability-backups").resolve())
    except ValueError as exc:
        raise MigrationError("Chemin de sauvegarde invalide dans le manifeste.") from exc
    original = backup_file.read_bytes()
    if _sha256(original) != manifest.get("original_sha256"):
        raise MigrationError("La sauvegarde ne correspond pas à son empreinte.")

    def operation(_root: Path, _queue_db: Path) -> Dict[str, Any]:
        current = workspace.config_path.read_bytes()
        current_hash = _sha256(current)
        if current_hash == manifest.get("original_sha256"):
            return {"workspace": workspace.slug, "status": "already-rolled-back", "restored": False}
        if current_hash != manifest.get("migrated_sha256"):
            raise MigrationError("Rollback refusé: pipeline.yaml a changé depuis la migration.")
        _atomic_write(workspace.config_path, original)
        load_config(workspace.config_path)
        return {"workspace": workspace.slug, "status": "rolled-back", "restored": True,
                "restored_sha256": manifest["original_sha256"]}

    return _guarded(workspace, operation)


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Auditer sans modifier les configs (défaut).")
    mode.add_argument("--apply", action="store_true", help="Sauvegarder puis migrer pipeline.yaml de façon atomique.")
    mode.add_argument("--rollback", metavar="MANIFEST", help="Restaurer depuis un manifeste de sauvegarde.")
    parser.add_argument("--workspace", help="Limiter à un slug de workspace (défaut: tous).")
    args = parser.parse_args(argv)
    results = []
    try:
        if args.rollback:
            results = [rollback(Path(args.rollback))]
        else:
            workspaces = list_workspaces()
            if args.workspace:
                workspaces = [workspace for workspace in workspaces if workspace.slug == args.workspace]
                if not workspaces:
                    raise MigrationError(f"Workspace introuvable: {args.workspace}")
            for workspace in workspaces:
                try:
                    results.append(migrate_workspace(workspace, apply=args.apply))
                except (MigrationError, PathResolutionError, OSError, ValueError) as exc:
                    print(json.dumps({
                        "status": "partial" if results else "refused",
                        "results": results,
                        "failed_workspace": workspace.slug,
                        "error": str(exc),
                    }, ensure_ascii=False, indent=2))
                    return 2
    except (MigrationError, PathResolutionError, OSError, ValueError) as exc:
        print(json.dumps({"status": "refused", "results": results,
                          "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps({"status": "ok", "results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
