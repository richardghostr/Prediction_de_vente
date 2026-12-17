"""Mémoire des correspondances, par organisation et par espace (M03-L03).

Ce qui est retenu : « tel en-tête (clé normalisée) = tel champ », avec la *signature* du contenu au moment de
la confirmation (nature, devise, pourcentage, décimales, séparateur décimal), le nombre de confirmations,
les dates et l'empreinte du `MappingSpec` publié. Aucune valeur de cellule, aucun nom de fichier.

Stockage : une base SQLite **dédiée** (`HORIZON_MAPPING_MEMORY_DB`, chemin absolu ; sinon
`WORKSPACES_DIR/.horizon-mapping-memory.sqlite`). Pourquoi pas la base d'identité : elle porte comptes,
sessions et autorisations ; y mêler des données métier couplerait leurs cycles de vie, de sauvegarde et de
migration. Pourquoi pas un fichier JSON par organisation : pas de transaction, écritures concurrentes
incohérentes (l'ancienne `mapping_memory.json` en est l'exemple). SQLite donne la transaction
(`BEGIN IMMEDIATE`), le verrouillage entre processus (API et worker d'import) et se sauvegarde avec
`WORKSPACES_DIR` (procédure de `docs/security/MIGRATION_AND_RECOVERY.md`), sans nouvelle dépendance.

Portées : `organization` (toute l'organisation) et `workspace` (surcharge d'un espace). Une nouvelle
confirmation dans un espace remplace l'ancien sens de l'en-tête *dans cet espace* ; au niveau organisation,
deux sens différents coexistent et s'annulent (aucune suggestion tant qu'un espace ne tranche pas).
Isolation : chaque requête porte l'identifiant d'organisation ; aucune lecture n'est possible sans lui.

Règles d'apprentissage : uniquement après confirmation explicite, validation serveur réussie et
**publication** de l'import (`remember` est appelé après `ingest`). Un import refusé, annulé, interrompu
ou non publié n'écrit rien. Si l'écriture échoue après la publication, l'import reste publié et le
résultat le dit (note « mémoire non mise à jour ») : la mémoire n'est qu'une aide.

L'ancienne mémoire `mapping_memory.json` (par espace) est lue en lecture seule par `web._memory` et
transmise au moteur comme indice « legacy » ; elle n'est ni migrée, ni modifiée, ni supprimée.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from src.ingestion import concepts as K
from src.ingestion.mapping import CONTRACT_REF, ENGINE_VERSION, MemoryHint

SCHEMA_VERSION = 1
MAX_ENTRIES_PER_ORGANIZATION = 5000
_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_ORG = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")


def database_path() -> Path:
    raw = os.environ.get("HORIZON_MAPPING_MEMORY_DB")
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            raise RuntimeError("HORIZON_MAPPING_MEMORY_DB must be an absolute path")
        return path
    from src.workspace.store import workspaces_dir
    return workspaces_dir() / ".horizon-mapping-memory.sqlite"


def _check(organization_id: Any, workspace: Optional[Any] = None) -> None:
    if not isinstance(organization_id, str) or not _ORG.fullmatch(organization_id):
        raise ValueError("Organisation invalide pour la mémoire de mapping.")
    if workspace is not None and (not isinstance(workspace, str) or not _SLUG.fullmatch(workspace)):
        raise ValueError("Espace invalide pour la mémoire de mapping.")


@contextmanager
def _connect(write: bool = False) -> Iterator[sqlite3.Connection]:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path), timeout=15, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        _ensure(db)
        yield db
        db.execute("COMMIT")
    except BaseException:
        try:
            db.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise
    finally:
        db.close()


def _ensure(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS entries (
        organization_id TEXT NOT NULL,
        scope TEXT NOT NULL,                 -- '' : organisation ; sinon identifiant de l'espace
        header_key TEXT NOT NULL,
        field TEXT NOT NULL,
        header TEXT NOT NULL,
        signature TEXT NOT NULL,
        contract TEXT NOT NULL,
        engine TEXT NOT NULL,
        confirmations INTEGER NOT NULL DEFAULT 1,
        first_confirmed TEXT NOT NULL,
        last_confirmed TEXT NOT NULL,
        spec_fingerprint TEXT,
        PRIMARY KEY (organization_id, scope, header_key, field))""")
    db.execute("CREATE INDEX IF NOT EXISTS entries_org ON entries (organization_id, scope)")
    row = db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    if row is None:
        db.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
    elif int(row["value"]) > SCHEMA_VERSION:
        raise RuntimeError("Mémoire de mapping plus récente que ce code : mise à jour requise.")


def _major(version: str) -> str:
    return str(version).split("@")[-1].split(".")[0]


def hints(organization_id: str, workspace: str) -> List[MemoryHint]:
    """Souvenirs utilisables pour un espace : ceux de l'espace, puis ceux de l'organisation. Un souvenir d'un
    contrat ou d'un moteur d'une autre version majeure est ignoré (évolution du schéma canonique)."""
    _check(organization_id, workspace)
    if not database_path().exists():
        return []
    with _connect() as db:
        rows = db.execute("SELECT * FROM entries WHERE organization_id=? AND scope IN ('', ?)",
                          (organization_id, workspace)).fetchall()
    out = []
    for r in rows:
        if r["contract"].split("@")[0] != CONTRACT_REF.split("@")[0] or _major(r["contract"]) != _major(CONTRACT_REF):
            continue
        if _major(r["engine"]) != _major(ENGINE_VERSION) or r["field"] not in K.FIELDS:
            continue
        try:
            sig = json.loads(r["signature"])
        except ValueError:
            continue
        out.append(MemoryHint(r["header_key"], r["field"], "workspace" if r["scope"] else "organization",
                              sig, r["last_confirmed"]))
    return out


def remember(organization_id: str, workspace: str, items: Sequence[Tuple[str, str, Dict[str, Any], str]],
             spec_fingerprint: Optional[str] = None, *, now: Optional[str] = None) -> int:
    """Retient les correspondances d'un import **publié**. `items` : (clé, champ, signature, en-tête)."""
    _check(organization_id, workspace)
    stamp = now or dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    clean = []
    for key, fld, sig, header in items:
        if not key or fld not in K.FIELDS:
            continue
        clean.append((key[:200], fld, json.dumps(sig, sort_keys=True, allow_nan=False), str(header)[:200]))
    if not clean:
        return 0
    with _connect(write=True) as db:
        for key, fld, sig, header in clean:
            # dans l'espace, la nouvelle confirmation remplace l'ancien sens de cet en-tête
            db.execute("DELETE FROM entries WHERE organization_id=? AND scope=? AND header_key=? AND field<>?",
                       (organization_id, workspace, key, fld))
            for scope in (workspace, ""):
                db.execute("""INSERT INTO entries (organization_id, scope, header_key, field, header, signature,
                                  contract, engine, confirmations, first_confirmed, last_confirmed, spec_fingerprint)
                              VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                              ON CONFLICT (organization_id, scope, header_key, field) DO UPDATE SET
                                  header=excluded.header, signature=excluded.signature, contract=excluded.contract,
                                  engine=excluded.engine, confirmations=entries.confirmations + 1,
                                  last_confirmed=excluded.last_confirmed, spec_fingerprint=excluded.spec_fingerprint""",
                           (organization_id, scope, key, fld, header, sig, CONTRACT_REF, ENGINE_VERSION, stamp, stamp,
                            spec_fingerprint))
        n = db.execute("SELECT COUNT(*) FROM entries WHERE organization_id=?", (organization_id,)).fetchone()[0]
        if n > MAX_ENTRIES_PER_ORGANIZATION:
            db.execute("""DELETE FROM entries WHERE rowid IN (SELECT rowid FROM entries WHERE organization_id=?
                          ORDER BY last_confirmed ASC LIMIT ?)""", (organization_id, n - MAX_ENTRIES_PER_ORGANIZATION))
    return len(clean)


def entries(organization_id: str, workspace: str) -> List[Dict[str, Any]]:
    """Souvenirs visibles depuis un espace (les siens et ceux de l'organisation), pour consultation."""
    _check(organization_id, workspace)
    if not database_path().exists():
        return []
    with _connect() as db:
        rows = db.execute("""SELECT scope, header_key, field, header, signature, confirmations, first_confirmed,
                                    last_confirmed FROM entries WHERE organization_id=? AND scope IN ('', ?)
                             ORDER BY header_key, scope""", (organization_id, workspace)).fetchall()
    return [{"scope": "workspace" if r["scope"] else "organization", "key": r["header_key"], "field": r["field"],
             "field_label": K.FIELD_LABELS.get(r["field"], r["field"]), "header": r["header"],
             "confirmations": r["confirmations"], "first_confirmed": r["first_confirmed"],
             "last_confirmed": r["last_confirmed"]} for r in rows]


def forget(organization_id: str, workspace: str, scope: str, key: Optional[str] = None,
           field: Optional[str] = None) -> int:
    """Oublie un souvenir (clé + champ), tous ceux d'une clé, ou toute une portée. → nombre supprimé."""
    _check(organization_id, workspace)
    if scope not in ("workspace", "organization"):
        raise ValueError("Portée inconnue.")
    if field is not None and field not in K.FIELDS:
        raise ValueError("Champ inconnu.")
    if not database_path().exists():
        return 0
    where = ["organization_id=?", "scope=?"]
    args: List[Any] = [organization_id, workspace if scope == "workspace" else ""]
    if key is not None:
        where.append("header_key=?")
        args.append(key)
    if field is not None:
        where.append("field=?")
        args.append(field)
    with _connect(write=True) as db:
        cur = db.execute("DELETE FROM entries WHERE " + " AND ".join(where), args)
        return cur.rowcount


def hints_to_payload(items: Sequence[MemoryHint]) -> List[Dict[str, Any]]:
    return [{"key": m.key, "field": m.field, "scope": m.scope, "signature": m.signature,
             "confirmed_at": m.confirmed_at, "legacy_key": m.legacy_key} for m in items]


def hints_from_payload(items: Any) -> List[MemoryHint]:
    out = []
    for d in items or []:
        if not isinstance(d, dict) or d.get("field") not in K.FIELDS or d.get("scope") not in (
                "workspace", "organization", "legacy") or not isinstance(d.get("key"), str):
            continue
        sig = d.get("signature") if isinstance(d.get("signature"), dict) else None
        out.append(MemoryHint(d["key"], d["field"], d["scope"], sig, d.get("confirmed_at"), bool(d.get("legacy_key"))))
    return out
