"""Archivage du journal des décisions de stock (M05-L10-E §20). Simulation par défaut ; `--execute` pour archiver.

    python -m src.inventory.journal_cli archive --space <identifiant> --before AAAA-MM-JJ [--execute]

Seuls les mois CLOS antérieurs au mois de `--before` sont archivés ; chaque archive est relue et vérifiée avant le
retrait des fichiers libres ; aucune purge, jamais. Un archivage concurrent est refusé (verrou du journal).
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.inventory.journal_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("archive", help="archiver les mois clos (simulation par défaut)")
    a.add_argument("--space", required=True)
    a.add_argument("--before", required=True)
    a.add_argument("--execute", action="store_true")
    args = ap.parse_args(argv)
    from src.inventory import journal as J
    from src.workspace.store import get_workspace
    ws = get_workspace(args.space)
    try:
        out = J.archive(ws.path, args.before, execute=args.execute)
    except J.JournalError as exc:
        print(json.dumps({"erreur": exc.code, "message": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
