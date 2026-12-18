"""M03-L08-G — limites de ressources : budget de lignes exact pour les dépôts assemblés, répertoires temporaires
par créneau, refus explicable d'un dépassement mémoire. Données exclusivement synthétiques."""
from __future__ import annotations

import pandas as pd
import pytest

from src.ingestion import reader
from src.serve import web
from src.workspace import import_limits


def test_assembled_table_is_written_without_doubled_line_endings(tmp_path):
    """Régression L08 : `to_csv()` rend « \\r\\n » sous Windows ; écrit en mode texte il devenait « \\r\\r\\n »,
    un enregistrement vide après chaque ligne compté dans le budget (dépôt de 500 000 lignes refusé)."""
    table = pd.DataFrame({"date": ["2024-01-01"] * 3, "store_id": ["001", "002", "003"], "quantity": [1, 2, 3]})
    path = tmp_path / "x__assemblage.csv"
    web._atomic_text(path, table.to_csv(index=False))
    data = path.read_bytes()
    assert b"\r\r" not in data and data.count(b"\n") == len(table) + 1
    budget = {"rows": 0, "cells": 0}
    reader.scan_csv(path, budget=budget, collect=False)
    assert budget["rows"] <= len(table) + 1              # en-tête + lignes, aucune ligne fantôme


def test_assembled_deposit_under_the_row_limit_is_not_refused(tmp_path, monkeypatch):
    from src.workspace import assemble as asm
    monkeypatch.setattr(asm, "MAX_IMPORT_ROWS", 6_000)
    rows = 5_037
    table = pd.DataFrame({"date": pd.date_range("2010-01-01", periods=rows).strftime("%Y-%m-%d"),
                          "store_id": "M1", "product_id": "0042", "quantity": range(rows)})
    path = tmp_path / "y__assemblage.csv"
    web._atomic_text(path, table.to_csv(index=False))
    profile, frame = reader.scan_csv(path, budget={"rows": 0, "cells": 0})
    assert len(frame) == rows


def test_each_slot_cleans_only_its_own_orphan_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    temp = tmp_path / ".horizon-import-temp"
    (temp / "worker-1-abcdefgh").mkdir(parents=True)       # import en cours sur le créneau 1
    (temp / "worker-0-zzzzzzzz").mkdir()                     # orphelin du créneau 0
    (temp / "workerabcdefgh").mkdir()                        # nom étranger : jamais touché
    with import_limits.import_slot(0) as fd:
        assert import_limits._SLOT_INDEX[fd] == 0
        import_limits.run_import_worker("probe", {}, acquire_slot=False, lock_fd=fd)
    assert (temp / "worker-1-abcdefgh").is_dir()
    assert not (temp / "worker-0-zzzzzzzz").exists()
    assert (temp / "workerabcdefgh").is_dir()
    assert fd not in import_limits._SLOT_INDEX       # ce créneau est libéré (un ticket d'un autre test peut attendre le GC)


def test_memory_refusal_is_explainable():
    detail = import_limits.memory_limit_detail(2 * 1024 ** 3)
    assert detail["code"] == "import_memory_limit"
    assert "mémoire" in detail["message"] and "2" in detail["message"]
    assert "Traceback" not in detail["message"] and "\\" not in detail["message"]


def test_worker_memory_error_becomes_a_controlled_413():
    """Le gestionnaire du processus enfant transforme `MemoryError` en refus 413 explicable (jamais un 500)."""
    source = import_limits._BOOTSTRAP
    handler = source[source.index("except MemoryError:"):source.index("except Exception:\n    result")]
    assert '"status_code": 413' in handler and "memory_limit_detail(memory)" in handler


@pytest.mark.parametrize("index", [-1, 16])
def test_slot_index_is_bounded(index):
    with pytest.raises(ValueError):
        with import_limits.import_slot(index):
            pass
