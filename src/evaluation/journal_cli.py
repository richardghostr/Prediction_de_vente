"""Commande d'archivage du journal des prévisions émises (consolidation métier M04, lot D).

    python -m src.evaluation.journal_cli archive --space <espace> --before AAAA-MM-JJ [--run <run>] [--execute]
                                                 [--workspaces-dir <dossier>] [--json]

Réutilise `src.evaluation.journal.archive` (K1) ; ne purge jamais rien et ne crée aucune tâche automatique.

- **Simulation par défaut** : inventaire des émissions concernées et estimation de l'espace récupérable ; rien
  n'est écrit. `--execute` est exigé pour archiver.
- **Portée explicite** : un seul espace (`--space`, identifiant d'espace, jamais un chemin), une date de coupure
  (`--before`, origines strictement antérieures), éventuellement un seul run (`--run`).
- **Chemins contrôlés** : l'espace, son dossier de runs et chaque journal doivent être de vrais dossiers situés
  sous le dossier des espaces (`WORKSPACES_DIR` ou `--workspaces-dir`) ; liens symboliques et jonctions refusés.
- **Écritures concurrentes** : en exécution, le verrou d'opération de l'espace (entraînement, import) est pris
  sans attente ; s'il est tenu, refus (code 3) sans rien toucher. `journal.archive` tient en plus le verrou du
  journal et relit chaque fichier libre avant de le retirer (écart = mois annulé, tout reste en place).
- **Idempotence** : une seconde exécution ne trouve plus rien à archiver.
- **Résultat détaillé** : par run et par mois (émissions, octets, archive, statut), sur la sortie standard ;
  `--json` pour un document JSON strict.

Codes de sortie : 0 succès (y compris rien à archiver), 2 portée ou chemin refusé, 3 espace ou journal occupé,
4 conflit d'écriture constaté (mois annulés).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_SPACE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_RUN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class ScopeError(ValueError):
    """Portée ou chemin refusé : rien n'est lu au-delà, rien n'est écrit."""


_REPARSE_POINT = 0x400      # FILE_ATTRIBUTE_REPARSE_POINT : lien symbolique ou jonction Windows (Python 3.11)


def _is_link(p: Path) -> bool:
    if p.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)          # Python ≥ 3.12
    if is_junction and is_junction(p):
        return True
    try:
        return bool(getattr(os.lstat(p), "st_file_attributes", 0) & _REPARSE_POINT)
    except OSError:
        return False


def _real_dir_under(p: Path, root: Path, what: str) -> Path:
    if _is_link(p):
        raise ScopeError(f"{what} : lien symbolique ou jonction refusé.")
    if not p.is_dir():
        raise ScopeError(f"{what} : dossier introuvable.")
    real = Path(os.path.realpath(p))
    if real != root and root not in real.parents:
        raise ScopeError(f"{what} : situé hors du dossier des espaces.")
    return real


def resolve_space(space: str, workspaces_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Espace et journaux concernés, après contrôle des chemins (aucune écriture, aucune réparation)."""
    from src.config import load_config
    from src.workspace.store import Workspace, workspaces_dir as default_dir
    if not _SPACE.match(space or ""):
        raise ScopeError("Identifiant d'espace invalide : un identifiant (lettres minuscules, chiffres, tirets) est "
                         "attendu, jamais un chemin.")
    root = Path(workspaces_dir or default_dir())
    if _is_link(root) or not root.is_dir():
        raise ScopeError("Dossier des espaces introuvable ou lien refusé.")
    root = Path(os.path.realpath(root))
    ws_path = _real_dir_under(root / space, root, f"Espace « {space} »")
    ws = Workspace(space, ws_path)
    if not ws.meta_path.is_file() or not ws.config_path.is_file():
        raise ScopeError(f"Espace « {space} » sans données ni configuration : rien à archiver.")
    cfg = load_config(ws.config_path)
    runs_dir = Path(cfg.runs_dir)
    if not runs_dir.exists():
        return {"workspace": ws, "root": root, "runs_dir": None, "config": cfg}
    runs_dir = _real_dir_under(runs_dir, ws_path, "Dossier des runs")
    return {"workspace": ws, "root": root, "runs_dir": runs_dir, "config": cfg}


def run_dirs(scope: Dict[str, Any], run: Optional[str] = None) -> List[Path]:
    """Runs à journal (un seul si `run`), chacun contrôlé ; un journal lien ou hors espace est refusé."""
    from src.evaluation import journal
    if run is not None and not _RUN.match(run):
        raise ScopeError("Identifiant de run invalide.")
    rd = scope["runs_dir"]
    if rd is None:
        if run is not None:
            raise ScopeError(f"Run « {run} » introuvable dans cet espace.")
        return []
    ws_path = scope["workspace"].path
    if run is not None:
        candidates = [rd / run]
        if not (rd / run).is_dir():
            raise ScopeError(f"Run « {run} » introuvable dans cet espace.")
    else:
        candidates = sorted(p for p in rd.iterdir() if p.is_dir() or _is_link(p))
    out = []
    for p in candidates:
        if not _RUN.match(p.name):
            continue
        real = _real_dir_under(p, ws_path, f"Run « {p.name} »")
        jd = journal.journal_dir(real)
        if jd.exists() or _is_link(jd):
            _real_dir_under(jd, ws_path, f"Journal du run « {p.name} »")
            out.append(real)
    return out


def archive_space(space: str, before: str, execute: bool = False, run: Optional[str] = None,
                  workspaces_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Simulation (défaut) ou archivage d'un espace ; document détaillé, JSON strict."""
    import pandas as pd
    from src.evaluation import journal
    try:
        cut = pd.Timestamp(before)
    except (TypeError, ValueError):
        raise ScopeError("Date de coupure invalide (format AAAA-MM-JJ).") from None
    if pd.isna(cut) or not re.match(r"^\d{4}-\d{2}-\d{2}$", str(before)):
        raise ScopeError("Date de coupure invalide (format AAAA-MM-JJ).")
    scope = resolve_space(space, workspaces_dir)
    doc: Dict[str, Any] = {"space": space, "before": str(cut.date()), "mode": "exécution" if execute else "simulation",
                           "runs": [], "totals": {"issues": 0, "bytes_loose": 0, "bytes_archive_estimate": 0,
                                                  "bytes_archived": 0, "bytes_recoverable_estimate": 0,
                                                  "conflicts": 0}}

    def one(rd: Path) -> None:
        res = journal.archive(rd, str(cut.date()), execute=execute)
        doc["runs"].append({"run": rd.name, **res})
        for k in doc["totals"]:
            doc["totals"][k] += int(res.get(k) or 0)

    targets = run_dirs(scope, run)
    if execute:
        from src.workspace.jobs import WorkspaceOperationBusy, workspace_operation_lock
        try:
            with workspace_operation_lock(scope["workspace"].config_path, blocking=False, root=scope["root"]):
                for rd in targets:
                    one(rd)
        except WorkspaceOperationBusy as exc:
            raise journal.JournalBusy("L'espace est occupé (entraînement ou import en cours) : rien n'a été "
                                      "archivé ; réessayez plus tard.") from exc
    else:
        for rd in targets:
            one(rd)
    doc["note"] = ("Simulation : rien n'a été écrit. Relancez avec --execute pour archiver."
                   if not execute else "Archivage terminé : aucune émission supprimée, les fichiers sont dans "
                   "journal/archive/ et restent lus par le suivi.")
    return doc


def _human(doc: Dict[str, Any]) -> str:
    def mo(n: int) -> str:
        return f"{n / 1e6:.2f} Mo" if n >= 1e5 else f"{n / 1e3:.1f} ko"
    t = doc["totals"]
    lines = [f"Espace « {doc['space']} » — {doc['mode']} — émissions d'origine antérieure au {doc['before']}"]
    for r in doc["runs"]:
        for a in r["archives"]:
            lines.append(f"  run {r['run']} · {a['month']} : {a['issues']} émission(s), {mo(a['bytes_loose'])} libres, "
                         f"archive estimée {mo(a['bytes_archive_estimate'])}"
                         + (f" → {a['archive']} ({mo(a.get('bytes_archived') or 0)})" if a.get("archive") else "")
                         + (f" [{a['status']}]" if a.get("status") else ""))
    if not t["issues"]:
        lines.append("  Rien à archiver.")
    lines.append(f"Total : {t['issues']} émission(s), {mo(t['bytes_loose'])} libres, espace récupérable estimé "
                 f"{mo(t['bytes_recoverable_estimate'])}"
                 + (f", archivé {mo(t['bytes_archived'])}" if doc["mode"] == "exécution" else "")
                 + (f", {t['conflicts']} conflit(s)" if t["conflicts"] else "") + ".")
    lines.append(doc["note"])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    from src.evaluation import journal
    ap = argparse.ArgumentParser(prog="python -m src.evaluation.journal_cli",
                                 description="Archivage du journal des prévisions émises (simulation par défaut).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("archive", help="archiver les émissions anciennes d'un espace")
    a.add_argument("--space", required=True, help="identifiant de l'espace (jamais un chemin)")
    a.add_argument("--before", required=True, help="date de coupure AAAA-MM-JJ (origines strictement antérieures)")
    a.add_argument("--run", help="un seul run de l'espace")
    a.add_argument("--execute", action="store_true", help="archiver réellement (sinon simulation)")
    a.add_argument("--workspaces-dir", help="dossier des espaces (défaut : WORKSPACES_DIR)")
    a.add_argument("--json", action="store_true", help="résultat en JSON strict")
    args = ap.parse_args(argv)
    try:
        doc = archive_space(args.space, args.before, execute=args.execute, run=args.run,
                            workspaces_dir=Path(args.workspaces_dir) if args.workspaces_dir else None)
    except ScopeError as exc:
        print(f"Refusé : {exc}", file=sys.stderr)
        return 2
    except journal.JournalBusy as exc:
        print(f"Occupé : {exc}", file=sys.stderr)
        return 3
    print(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False) if args.json else _human(doc))
    return 4 if doc["totals"]["conflicts"] else 0


if __name__ == "__main__":
    sys.exit(main())
