"""Explicit, reversible assignment of legacy workspace directories to organizations.

The default command is read-only. This module never moves, deletes, or rewrites
workspace files; application and rollback modes require explicit confirmation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import time

from src.security import auth
from src.workspace.store import list_workspaces, workspaces_dir


def _snapshot(source_path: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        os.chmod(destination.parent, 0o700)
    source = sqlite3.connect(source_path)
    target = None
    try:
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.close(descriptor)
        target = sqlite3.connect(destination)
        source.backup(target)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    finally:
        if target is not None:
            target.close()
        source.close()


def _restore(source_path: Path, destination: Path) -> None:
    source = sqlite3.connect(source_path)
    target = sqlite3.connect(destination)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()


def _report(mapping: dict[str, str]) -> dict:
    workspaces = {workspace.slug for workspace in list_workspaces()}
    with auth.connection() as db:
        existing = {row["workspace_slug"]: row["organization_id"] for row in db.execute(
            "SELECT workspace_slug,organization_id FROM workspace_bindings"
        )}
        organizations = {row["id"] for row in db.execute("SELECT id FROM organizations WHERE status='active'")}
    unknown = sorted(set(mapping) - workspaces)
    invalid_orgs = sorted({org_id for org_id in mapping.values() if org_id not in organizations})
    rows = []
    for slug in sorted(workspaces):
        requested = mapping.get(slug)
        current = existing.get(slug)
        if requested and requested not in organizations:
            status = "invalid_organization"
        elif requested and current and current != requested:
            status = "conflict_reassignment_requires_admin_api"
        elif requested:
            status = "already_assigned" if current == requested else "ready"
        else:
            status = "assigned" if current else "unassigned_blocked"
        rows.append({"workspace": slug, "status": status,
                     "current_organization_id": current,
                     "requested_organization_id": requested})
    return {"status": "ok" if not unknown and not invalid_orgs else "blocked",
            "workspaces": rows, "unknown_workspaces": unknown, "unknown_organizations": invalid_orgs}


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit or explicitly assign legacy Horizon workspaces")
    parser.add_argument("--mapping-file", type=Path, help="JSON object mapping workspace slug to organization ID")
    parser.add_argument("--apply", action="store_true", help="apply the reviewed mapping")
    parser.add_argument("--confirm", default="", help="must equal ASSIGN WORKSPACES to apply")
    parser.add_argument("--rollback-from", type=Path, help="restore a prior security database snapshot")
    parser.add_argument("--confirm-rollback", default="", help="must equal RESTORE SECURITY DATABASE")
    args = parser.parse_args()
    auth.initialize_database()
    active = auth.database_path()
    backup_dir = workspaces_dir().resolve() / ".security-backups"

    if args.rollback_from:
        if args.confirm_rollback != "RESTORE SECURITY DATABASE":
            parser.error("rollback requires --confirm-rollback 'RESTORE SECURITY DATABASE'")
        if not args.rollback_from.is_file():
            parser.error("rollback snapshot does not exist")
        safety_copy = backup_dir / f"before-rollback-{time.strftime('%Y%m%d-%H%M%S')}.sqlite"
        _snapshot(active, safety_copy)
        _restore(args.rollback_from.resolve(), active)
        print(json.dumps({"status": "restored", "safety_snapshot": str(safety_copy)}, indent=2))
        return 0

    mapping = {}
    if args.mapping_file:
        try:
            loaded = json.loads(args.mapping_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"mapping file is not valid JSON: {exc}")
        if not isinstance(loaded, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                               for k, v in loaded.items()):
            parser.error("mapping file must be a JSON object of workspace slugs to organization IDs")
        mapping = loaded
    report = _report(mapping)
    if not args.apply:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["status"] == "ok" else 2
    if args.confirm != "ASSIGN WORKSPACES":
        parser.error("apply requires --confirm 'ASSIGN WORKSPACES'")
    if not args.mapping_file or report["status"] != "ok":
        parser.error("a valid mapping file is required; unmapped spaces remain blocked")
    if any(row["status"] in ("invalid_organization", "conflict_reassignment_requires_admin_api")
           for row in report["workspaces"]):
        parser.error("resolve mapping conflicts before applying")

    backup = backup_dir / f"before-assignment-{time.strftime('%Y%m%d-%H%M%S')}.sqlite"
    _snapshot(active, backup)
    applied = []
    try:
        for row in report["workspaces"]:
            if row["status"] == "ready":
                auth.assign_workspace(row["workspace"], row["requested_organization_id"], actor_id=None)
                applied.append(row["workspace"])
    except Exception:
        print(json.dumps({"status": "partial", "applied": applied,
                          "backup": str(backup), "rollback_required": True}, indent=2))
        raise
    report.update(status="applied", applied=applied, backup=str(backup))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
