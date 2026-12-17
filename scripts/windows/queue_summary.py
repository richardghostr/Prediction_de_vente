"""Résumé lisible par machine de la file d'entraînement (utilisé par les scripts Windows).

Lecture seule : n'ouvre la file que si elle existe déjà. Imprime une ligne JSON.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.workspace.store import workspaces_dir  # noqa: E402


def main() -> int:
    path = workspaces_dir() / ".training-queue.sqlite"
    if not path.exists():
        print(json.dumps({"exists": False}))
        return 0
    from src.workspace.queue import TrainingQueue

    queue = TrainingQueue(path)
    status = queue.dispatcher_status()
    print(json.dumps({
        "exists": True,
        "counts": queue.counts(),
        "dispatcher_ready": bool(status.get("ready")),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
