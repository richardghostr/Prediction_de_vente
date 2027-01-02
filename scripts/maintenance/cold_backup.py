"""Sauvegarde à froid vérifiée d'une installation Horizon, et restauration vers un dossier VIDE.

Procédure : `docs/module_03/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md` §2 et
`docs/module_05/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`. Format du manifeste : `horizon.cold-backup/1`
(identique aux sauvegardes `avant-m03-…` et `avant-m04-…`).

Garanties :
- la source n'est **jamais modifiée** (lecture seule ; bases SQLite ouvertes en `mode=ro&immutable=1` sur la COPIE) ;
- la destination doit être un dossier neuf : jamais d'écrasement d'une sauvegarde existante ;
- chaque fichier est haché avant la copie, après la copie (source) et dans la copie : un fichier modifié pendant la
  copie arrête tout (verdict `echec`) ;
- les fichiers sensibles (`.env`) sont copiés mais leur contenu n'est jamais affiché ni journalisé ;
- `restore` n'écrit que dans un dossier absent ou vide, jamais par-dessus des fichiers existants.

Usage :
    python scripts/maintenance/cold_backup.py backup  --source <installation> --dest <dossier-neuf> [--git-sha S]
    python scripts/maintenance/cold_backup.py verify  --backup <dossier>
    python scripts/maintenance/cold_backup.py restore --backup <dossier> --target <dossier-vide>
    python scripts/maintenance/cold_backup.py compare --backup <dossier> --source <installation>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

SCHEMA = "horizon.cold-backup/1"
ROOTS = ["workspaces", "models", "reports", "archive", "data", "configs", "notebooks", ".env"]
EXCLUDED_DIRS = [".ipynb_checkpoints", "__pycache__"]
SENSITIVE = [".env"]
STATE_VARIABLES = ("HORIZON_SECURITY_DB", "HORIZON_PREFS_DIR", "HORIZON_MAPPING_MEMORY_DB")
SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")
LIVE_SUFFIXES = ("-wal", "-shm", "-journal")


class BackupError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_files(source: Path, roots=ROOTS):
    for root in roots:
        p = source / root
        if p.is_file():
            yield p
        elif p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
                for name in sorted(filenames):
                    yield Path(dirpath) / name


def live_files(source: Path, roots=ROOTS):
    """Fichiers qui prouvent une base SQLite ouverte en écriture : la sauvegarde à froid est alors refusée."""
    return [str(p.relative_to(source)).replace("\\", "/") for p in iter_files(source, roots)
            if p.name.endswith(LIVE_SUFFIXES)]


def sqlite_check(path: Path) -> str:
    # `immutable=1` : la copie est un instantané à froid ; aucune écriture, aucun verrou, et surtout aucun fichier
    # annexe -wal/-shm créé à côté d'une base en mode WAL (`mode=ro` seul en crée).
    uri = "file:" + path.resolve().as_posix() + "?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        return con.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        con.close()


def _write_json_atomic(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _manifest_digest(entries) -> str:
    h = hashlib.sha256()
    for e in entries:
        h.update(f"{e['path']}\0{e['bytes']}\0{e['sha256']}\n".encode("utf-8"))
    return h.hexdigest()


def _other_installation(source: Path) -> bool:
    """La configuration du processus place les espaces hors de `source` : elle décrit une autre installation."""
    spaces = os.environ.get("WORKSPACES_DIR")
    return bool(spaces) and source not in Path(spaces).resolve().parents


def _state_elsewhere(source: Path, roots=ROOTS) -> list[str]:
    """Variables qui placent les espaces, une base ou les vues là où cette sauvegarde ne copie rien (C00, TRV-04).
    Limite : seules les variables du processus courant sont connues."""
    if _other_installation(source):
        return []

    def copied(path: Path) -> bool:
        return any(source / r == path or source / r in path.parents for r in roots) \
            and not set(EXCLUDED_DIRS).intersection(path.parts)
    return [v for v in ("WORKSPACES_DIR", *STATE_VARIABLES) if os.environ.get(v)
            and not copied(Path(os.environ[v]).resolve())]


def backup(source: Path, dest: Path, git_sha: str | None = None, roots=ROOTS) -> dict:
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if dest.exists():
        raise BackupError("la destination existe déjà : une sauvegarde n'est jamais écrasée")
    if source == dest or source in dest.parents:
        raise BackupError("la destination doit être hors de l'installation sauvegardée")
    live = live_files(source, roots)
    if live:
        raise BackupError(f"base SQLite ouverte (fichiers {len(live)} -wal/-shm/-journal) : arrêter Horizon d'abord")
    outside = _state_elsewhere(source, roots)
    if outside:
        raise BackupError(f"des données durables sont placées hors des dossiers copiés par {', '.join(outside)} : "
                          "la sauvegarde serait incomplète")
    files_dir = dest / "files"
    files_dir.mkdir(parents=True)
    entries, problems, integrity = [], [], {}
    total = 0
    for src in iter_files(source, roots):
        rel = str(src.relative_to(source)).replace("\\", "/")
        before = sha256(src)
        out = files_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        after, copy = sha256(src), sha256(out)
        if not (before == after == copy):
            problems.append({"path": rel, "probleme": "fichier modifié pendant la copie ou copie différente"})
        size = out.stat().st_size
        total += size
        entries.append({"path": rel, "bytes": size, "sha256": copy})
        if src.name.endswith(SQLITE_SUFFIXES):
            try:
                integrity[rel] = sqlite_check(out)
            except sqlite3.DatabaseError as exc:
                integrity[rel] = f"illisible : {type(exc).__name__}"
            if integrity[rel] != "ok":
                problems.append({"path": rel, "probleme": "intégrité SQLite"})
    manifest = {
        "schema": SCHEMA, "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_git_sha": git_sha, "roots": list(roots), "excluded_dirs": EXCLUDED_DIRS,
        "espaces_configures_ailleurs": _other_installation(source),
        "sensitive_files": [s for s in SENSITIVE if (source / s).exists()],
        "files": len(entries), "bytes": total, "manifest_digest": _manifest_digest(entries),
        "sqlite_integrity": integrity, "verification": "ok" if not problems else "echec",
        "problems": problems, "entries": entries}
    _write_json_atomic(dest / "backup-manifest.json", manifest)
    return manifest


def _load(backup_dir: Path) -> dict:
    m = json.loads((Path(backup_dir) / "backup-manifest.json").read_text(encoding="utf-8"))
    if m.get("schema") != SCHEMA:
        raise BackupError("manifeste de sauvegarde inconnu")
    return m


def verify(backup_dir: Path) -> dict:
    backup_dir = Path(backup_dir)
    m = _load(backup_dir)
    files_dir = backup_dir / "files"
    bad = [e["path"] for e in m["entries"]
           if not (files_dir / e["path"]).is_file() or sha256(files_dir / e["path"]) != e["sha256"]]
    listed = {e["path"] for e in m["entries"]}
    present = {str(p.relative_to(files_dir)).replace("\\", "/") for p in files_dir.rglob("*") if p.is_file()}
    extra = sorted(present - listed)
    sqlite = {rel: sqlite_check(files_dir / rel) for rel in m["sqlite_integrity"]}
    ok = (not bad and not extra and m["verification"] == "ok" and _manifest_digest(m["entries"]) == m["manifest_digest"]
          and all(v == "ok" for v in sqlite.values()))
    return {"verification": "ok" if ok else "echec", "files": len(m["entries"]), "modifies_ou_absents": bad,
            "en_trop": extra, "sqlite_integrity": sqlite}


def restore(backup_dir: Path, target: Path) -> dict:
    """Restaure dans un dossier absent ou vide. Ne remplace jamais un fichier existant."""
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise BackupError("la cible n'est pas vide : la restauration n'écrit jamais par-dessus des fichiers")
    v = verify(backup_dir)
    if v["verification"] != "ok":
        raise BackupError("sauvegarde non vérifiée : restauration refusée")
    m = _load(backup_dir)
    files_dir = Path(backup_dir) / "files"
    for e in m["entries"]:
        out = target / e["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(files_dir / e["path"], out)
        if sha256(out) != e["sha256"]:
            raise BackupError(f"copie restaurée différente : {e['path']}")
    return compare(backup_dir, target)


def compare(backup_dir: Path, source: Path) -> dict:
    """Compare une installation au manifeste : manquants, ajoutés, différents (chemins seulement)."""
    m = _load(backup_dir)
    source = Path(source)
    ref = {e["path"]: e["sha256"] for e in m["entries"]}
    now = {str(p.relative_to(source)).replace("\\", "/"): p for p in iter_files(source, m["roots"])}
    missing = sorted(set(ref) - set(now))
    added = sorted(set(now) - set(ref))
    changed = sorted(r for r in set(ref) & set(now) if sha256(now[r]) != ref[r])
    return {"compares": len(set(ref) & set(now)), "manquants": missing, "ajoutes": added, "differents": changed,
            "identique": not (missing or added or changed)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--source", required=True)
    b.add_argument("--dest", required=True)
    b.add_argument("--git-sha")
    v = sub.add_parser("verify")
    v.add_argument("--backup", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--backup", required=True)
    r.add_argument("--target", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--backup", required=True)
    c.add_argument("--source", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "backup":
            m = backup(Path(a.source), Path(a.dest), a.git_sha)
            out = {k: m[k] for k in ("files", "bytes", "manifest_digest", "sqlite_integrity", "verification",
                                     "problems")}
        elif a.cmd == "verify":
            out = verify(Path(a.backup))
        elif a.cmd == "restore":
            out = restore(Path(a.backup), Path(a.target))
        else:
            out = compare(Path(a.backup), Path(a.source))
    except BackupError as exc:
        print(json.dumps({"erreur": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1))
    ok = out.get("verification", "ok") == "ok" and out.get("identique", True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
