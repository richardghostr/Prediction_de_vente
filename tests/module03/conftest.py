"""Fixtures du module 03 : espaces isolés par test, données synthétiques uniquement."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))       # m03_synth, m03_defects

from m03_defects import KNOWN_DEFECTS  # noqa: E402


def pytest_collection_modifyitems(config, items):
    """Refuse tout xfail du dossier qui ne cite pas un défaut du registre (pas de xfail générique)."""
    here = Path(__file__).parent
    bad = []
    for item in items:
        if here not in Path(str(item.fspath)).parents:
            continue
        for mark in item.iter_markers("xfail"):
            reason = str(mark.kwargs.get("reason", ""))
            ident = reason.split(" ", 1)[0]
            if ident not in KNOWN_DEFECTS or not mark.kwargs.get("strict") \
                    or mark.kwargs.get("raises") is not AssertionError:
                bad.append(item.nodeid)
    if bad:
        raise pytest.UsageError("xfail non conforme (identifiant ING inconnu, non strict ou non ciblé) : "
                                + ", ".join(bad))


@pytest.fixture
def ws_root(tmp_path, monkeypatch):
    """Racine d'espaces propre au test : aucun espace réel ni partagé n'est touché."""
    root = tmp_path / "workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(root))
    return root


@pytest.fixture
def new_ws(ws_root):
    from src.workspace.store import create_workspace
    return create_workspace
