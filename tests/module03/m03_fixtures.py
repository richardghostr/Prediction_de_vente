"""Fixtures du module 03 : espaces isolés par test, données synthétiques uniquement.

Pas de `conftest.py` dans ce dossier : sans `__init__.py`, pytest l'importerait sous le nom de module
`conftest` et masquerait `tests/conftest.py` pour les tests qui font `from conftest import …`
(régression constatée en L01 sur `test_phase1_flow`). Les tests importent ces fixtures explicitement
(`fixture_*`, exposées sous les noms `ws_root` et `new_ws`).
"""
from __future__ import annotations

import pytest


@pytest.fixture(name="ws_root")
def fixture_ws_root(tmp_path, monkeypatch):
    """Racine d'espaces propre au test : aucun espace réel ni partagé n'est touché."""
    root = tmp_path / "workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(root))
    return root


@pytest.fixture(name="new_ws")
def fixture_new_ws(ws_root):
    from src.workspace.store import create_workspace
    return create_workspace
