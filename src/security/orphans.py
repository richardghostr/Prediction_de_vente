"""Diagnostic EN LECTURE SEULE des rattachements d'espaces (C00, TRV-03) : `python -m src.security.orphans`.

Compare la base d'identité aux dossiers d'espaces et n'affiche que des identifiants techniques, en JSON : aucun nom
d'entreprise, aucune organisation, aucun chemin. Ne crée, ne corrige et ne supprime rien ; la base est ouverte en
lecture seule. Code de sortie : 0 sans écart, 1 avec écart, 2 si la base est absente ou illisible.
"""
from __future__ import annotations

import datetime
import json
import sqlite3
import sys

MARGIN_S = 60       # création du dossier puis association : quelques instants


def report() -> dict[str, list[str]]:
    from src.security.auth import database_path
    from src.workspace.store import workspaces_dir
    db = sqlite3.connect(f"{database_path().as_uri()}?mode=ro", uri=True)
    try:
        bound = dict(db.execute("SELECT workspace_slug,assigned_at FROM workspace_bindings").fetchall())
    finally:
        db.close()
    root = workspaces_dir()
    entries = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    folders = {p.name: p for p in entries if not p.name.startswith(".")}
    unreadable, newer = [], []
    for slug, path in sorted(folders.items()):
        try:
            meta = json.loads((path / "workspace.json").read_text(encoding="utf-8"))
            if meta.get("slug") != slug:
                raise ValueError("slug")
            created = datetime.datetime.fromisoformat(meta["created_at"]).timestamp()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            unreadable.append(slug)
            continue
        if slug in bound and created > bound[slug] + MARGIN_S:
            newer.append(slug)                  # dossier recréé sous un ancien rattachement : à examiner
    return {"bindings_without_folder": sorted(set(bound) - set(folders)),
            "folders_without_binding": sorted(set(folders) - set(bound)),
            "folders_newer_than_binding": newer, "unreadable_metadata": unreadable,
            "interrupted_deletions": sorted(p.name for p in entries
                                            if p.name.startswith((".retrait-", ".suppression-", ".conflit-")))}


def main() -> int:
    try:
        found = report()
    except sqlite3.Error as exc:
        print(f"Base d'identité absente ou illisible ({type(exc).__name__}) : aucun diagnostic.", file=sys.stderr)
        return 2
    print(json.dumps(found, ensure_ascii=False, indent=2))
    return 1 if any(found.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
