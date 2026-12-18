"""ING-05 (P0) : un import réussi, échoué, interrompu ou tué laisse l'espace cohérent.

« Cohérent » veut dire, après **échec**, que l'espace est identique **octet pour octet** à son état
d'avant : données, sources et empreintes, configuration (exclusions et réglages personnalisés compris),
rapport qualité, métadonnées, fichier déposé. Aucun fichier temporaire ne doit rester.

Après **succès**, chaque composant décrit le même import : les métadonnées, la configuration, les
découpages et les empreintes concordent.

Les données sont exclusivement synthétiques.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from src.config import ROOT, load_config
from src.data.load import verify_checksums
from src.workspace import ingest as ingest_module
from src.workspace.ingest import ingest, set_exclusions
from src.workspace.store import Workspace, create_workspace, get_workspace

MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}
OLD_START, NEW_START = "2024-01-01", "2025-03-01"
RESIDUES = (".import-staging", ".import-backup", ".import-journal.json")
SKIP_DIRS = {"runs", "reports", "jobs"}


def _raw(start: str, days: int = 200, qty: int = 3) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d")
    frames = [pd.DataFrame({"Date": dates, "Magasin": store, "Article": product, "Qte": str(qty)})
              for store in ("M1", "M2") for product in ("A1", "A2")]
    return pd.concat(frames, ignore_index=True)


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def _snapshot(ws: Workspace) -> dict:
    """Tous les fichiers de l'espace, sauf runs, reports et jobs, que l'import ne touche pas."""
    out = {}
    for path in sorted(ws.path.rglob("*")):
        relative = path.relative_to(ws.path)
        if relative.parts[0] in SKIP_DIRS or path.is_dir():
            continue
        out[relative.as_posix()] = path.read_bytes()
    return out


def _residues(ws: Workspace) -> list:
    return [name for name in RESIDUES if (ws.path / name).exists()] + \
        [p.name for p in ws.path.glob(".import-journal.json.*.tmp")]


def _do_import(ws: Workspace, start: str, qty: int = 3):
    frame = _raw(start, qty=qty)
    # M03-L07 : chaque dépôt de ces tests remplace tout l'historique ; ce remplacement est désormais
    # explicite et confirmé (jamais silencieux).
    return ingest(ws, frame, MAPPING, upload_name="ventes.csv", upload_bytes=_csv_bytes(frame),
                  mode="replace", confirm=True)


def _assert_coherent(ws: Workspace, start: str) -> None:
    """Tous les composants décrivent le même import."""
    assert _residues(ws) == []
    meta = ws.meta
    cfg = load_config(ws.config_path)
    verify_checksums(cfg)                                    # sources = empreintes enregistrées
    train = pd.read_csv(cfg.data.source_path("train"))
    assert str(meta["stats"]["start"])[:10] == start == train["date"].min()
    assert meta["plan"]["train"][0] == start
    original = pd.read_csv(cfg.data.original_dir / "train.csv")
    assert original.equals(train)                            # original et copie de travail concordent
    quality = json.loads((ws.path / "quality.json").read_text(encoding="utf-8"))
    assert quality["corrupted"] == meta["proposed_exclusions"]
    expected_upload = _csv_bytes(_raw(start, qty=int(train["quantity"].iloc[0])))
    assert (ws.path / "upload" / meta["upload"]).read_bytes() == expected_upload


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """Espace synthétique déjà importé, avec une exclusion et un réglage personnalisé de l'utilisateur."""
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    workspace = create_workspace("Client A")
    _do_import(workspace, OLD_START)
    set_exclusions(workspace, ["M2 / A2"])
    raw = yaml.safe_load(workspace.config_path.read_text(encoding="utf-8"))
    raw["seed"] = 7                                          # réglage personnalisé
    workspace.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    load_config(workspace.config_path)
    return workspace


def _assert_previous_state_intact(ws: Workspace, before: dict) -> None:
    assert _residues(ws) == []
    after = _snapshot(ws)
    assert sorted(after) == sorted(before)
    changed = [name for name in before if after[name] != before[name]]
    assert changed == [], f"composants modifiés après échec : {changed}"
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert raw["data"]["excluded_series"][0]["store_id"] == "M2"   # exclusion conservée
    assert raw["seed"] == 7                                         # réglage conservé
    _assert_coherent(ws, OLD_START)


# --------------------------------------------------------------------------- import normal
def test_normal_import_publishes_a_coherent_state_without_residue(ws):
    _assert_coherent(ws, OLD_START)
    _do_import(ws, NEW_START, qty=5)
    _assert_coherent(ws, NEW_START)


def test_first_import_into_an_empty_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    workspace = create_workspace("Neuf")
    _do_import(workspace, OLD_START)
    _assert_coherent(workspace, OLD_START)


# --------------------------------------------------------------------------- échecs à chaque étape
class Boom(RuntimeError):
    pass


def _fail(*_args, **_kwargs):
    raise Boom("panne injectée")


STEP_FAILURES = {
    # préparation
    "preparation:build_config": ("build_config", _fail),
    # écriture de la configuration (relecture de la configuration préparée)
    "configuration:load_config": ("load_config", _fail),
    # écriture des données (sources et empreintes)
    "data:import_sources": ("import_sources", _fail),
    # contrôle des données
    "data:validate_frame": ("validate_frame", _fail),
    # rapport qualité
    "quality:quality_report": ("quality_report", _fail),
    # dernier contrôle avant publication
    "before-publish:verify_checksums": ("verify_checksums", _fail),
}


@pytest.mark.parametrize("step", sorted(STEP_FAILURES))
def test_failure_at_each_preparation_step_leaves_previous_state_intact(ws, monkeypatch, step):
    before = _snapshot(ws)
    name, replacement = STEP_FAILURES[step]
    monkeypatch.setattr(ingest_module, name, replacement)
    with pytest.raises(Boom):
        _do_import(ws, NEW_START, qty=5)
    _assert_previous_state_intact(ws, before)


def test_failure_while_writing_data_files_leaves_previous_state_intact(ws, monkeypatch):
    before = _snapshot(ws)
    real = pd.DataFrame.to_csv

    def to_csv(self, path=None, *args, **kwargs):
        if path is not None and str(path).endswith("test.csv"):
            raise OSError("disque plein (simulé)")
        return real(self, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", to_csv)
    with pytest.raises(OSError, match="disque plein"):
        _do_import(ws, NEW_START, qty=5)
    monkeypatch.setattr(pd.DataFrame, "to_csv", real)
    _assert_previous_state_intact(ws, before)


def test_failure_while_writing_metadata_leaves_previous_state_intact(ws, monkeypatch):
    before = _snapshot(ws)
    monkeypatch.setattr(Workspace, "update_meta", _fail)
    with pytest.raises(Boom):
        _do_import(ws, NEW_START, qty=5)
    monkeypatch.undo()
    _assert_previous_state_intact(ws, before)


def _count_publish_renames(tmp_path, monkeypatch) -> int:
    from src.workspace import publish
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "count"))
    probe = create_workspace("Comptage")
    _do_import(probe, OLD_START)
    calls = []
    real = publish._replace
    monkeypatch.setattr(publish, "_replace", lambda a, b: (calls.append(1), real(a, b))[1])
    _do_import(probe, NEW_START, qty=5)
    monkeypatch.setattr(publish, "_replace", real)
    return len(calls)


def test_failure_at_every_rename_of_the_publication_rolls_back(tmp_path, monkeypatch):
    """Panne injectée à chacun des renommages de la bascule, y compris l'écriture du journal validé."""
    from src.workspace import publish
    total = _count_publish_renames(tmp_path, monkeypatch)
    assert total >= 12                                       # journal + 6 composants × 2 + validation
    for failing_call in range(1, total + 1):
        monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / f"run-{failing_call}"))
        workspace = create_workspace("Client A")
        _do_import(workspace, OLD_START)
        set_exclusions(workspace, ["M2 / A2"])
        before = _snapshot(workspace)
        calls = []
        real = publish._replace

        def flaky(a, b, real=real, calls=calls, failing_call=failing_call):
            calls.append(1)
            if len(calls) == failing_call:
                raise OSError(f"panne au renommage {failing_call}")
            return real(a, b)

        monkeypatch.setattr(publish, "_replace", flaky)
        with pytest.raises((publish.PublishError, OSError)):
            _do_import(workspace, NEW_START, qty=5)
        monkeypatch.setattr(publish, "_replace", real)
        assert _residues(workspace) == [], failing_call
        assert _snapshot(workspace) == before, f"état modifié après une panne au renommage {failing_call}"


# --------------------------------------------------------------------------- arrêt brutal (os._exit)
_CRASH_SCRIPT = r"""
import os, sys
import pandas as pd
from src.workspace import ingest as ingest_module, publish
from src.workspace.store import Workspace
from src.workspace.ingest import ingest

slug, path, csv_path, mode, n = sys.argv[1:6]
n = int(n)
calls = []
if mode == "replace":
    real = publish._replace
    def crash(a, b):
        calls.append(1)
        if len(calls) == n:
            os._exit(3)
        return real(a, b)
    publish._replace = crash
elif mode == "after-commit":
    publish._cleanup = lambda *args: os._exit(3)
elif mode == "preparation":
    ingest_module.quality_report = lambda *args, **kwargs: os._exit(3)
frame = pd.read_csv(csv_path, dtype=str)
ingest(Workspace(slug, __import__("pathlib").Path(path)), frame,
       {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
        "price": None, "on_promo": None, "stock": None},
       upload_name="ventes.csv", upload_path=__import__("pathlib").Path(csv_path), mode="replace", confirm=True)
"""


def _crash_import(ws: Workspace, tmp_path: Path, mode: str, n: int = 0) -> int:
    csv_path = tmp_path / f"new-{mode}-{n}.csv"
    csv_path.write_bytes(_csv_bytes(_raw(NEW_START, qty=5)))
    child = subprocess.run([sys.executable, "-c", _CRASH_SCRIPT, ws.slug, str(ws.path), str(csv_path), mode,
                            str(n)], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    return child.returncode


def test_hard_kill_during_preparation_then_restart(ws, tmp_path):
    before = _snapshot(ws)
    assert _crash_import(ws, tmp_path, "preparation") == 3
    assert (ws.path / ".import-staging").exists()            # la préparation orpheline est bien là
    get_workspace(ws.slug)                                   # « redémarrage » : premier accès
    _assert_previous_state_intact(ws, before)


@pytest.mark.parametrize("crash_at", [1, 2, 3, 6, 9, 12, 13])
def test_hard_kill_during_publication_then_restart_restores_previous_state(ws, tmp_path, crash_at):
    """Processus tué (os._exit) au renommage n : le journal n'est pas validé, donc retour à l'état antérieur."""
    before = _snapshot(ws)
    assert _crash_import(ws, tmp_path, "replace", crash_at) == 3
    assert (ws.path / ".import-journal.json").exists() or crash_at == 1
    get_workspace(ws.slug)
    _assert_previous_state_intact(ws, before)
    # l'espace réparé accepte un nouvel import
    _do_import(ws, NEW_START, qty=5)
    _assert_coherent(ws, NEW_START)


def test_hard_kill_after_commit_rolls_forward_on_restart(ws, tmp_path):
    assert _crash_import(ws, tmp_path, "after-commit") == 3
    journal = json.loads((ws.path / ".import-journal.json").read_text(encoding="utf-8"))
    assert journal["state"] == "committed"
    get_workspace(ws.slug)
    _assert_coherent(ws, NEW_START)


def test_training_worker_recovers_under_its_lock_before_reading(ws, tmp_path):
    from src.workspace.publish import needs_recovery, recover
    before = _snapshot(ws)
    assert _crash_import(ws, tmp_path, "replace", 6) == 3
    assert needs_recovery(ws.path)
    # c'est ce que fait run_job sous workspace_operation_lock (src/workspace/jobs.py)
    recover(ws.path)
    _assert_previous_state_intact(ws, before)


# --------------------------------------------------------------------------- concurrence
def test_two_concurrent_imports_one_is_refused_and_state_is_not_mixed(ws, monkeypatch):
    from src.workspace.jobs import WorkspaceOperationBusy, workspace_operation_lock
    inside, release = threading.Event(), threading.Event()
    real_quality = ingest_module.quality_report

    def slow_quality(*args, **kwargs):
        inside.set()
        release.wait(30)
        return real_quality(*args, **kwargs)

    monkeypatch.setattr(ingest_module, "quality_report", slow_quality)
    errors = []

    def first():
        try:
            with workspace_operation_lock(ws.config_path, blocking=False):
                _do_import(ws, NEW_START, qty=5)
        except BaseException as exc:  # pragma: no cover - remonté ci-dessous
            errors.append(exc)

    worker = threading.Thread(target=first)
    worker.start()
    assert inside.wait(60)
    with pytest.raises(WorkspaceOperationBusy):
        with workspace_operation_lock(ws.config_path, blocking=False):
            _do_import(ws, "2026-01-01", qty=9)
    release.set()
    worker.join(120)
    assert errors == []
    _assert_coherent(ws, NEW_START)


def test_import_is_refused_while_training_is_active(ws, monkeypatch):
    from fastapi import HTTPException

    from src.serve import web
    from src.workspace.jobs import workspace_operation_lock

    monkeypatch.setattr(web, "_authorize_workspace_request", lambda *args, **kwargs: None)
    monkeypatch.setattr(web, "ctx_or_404", lambda *args, **kwargs: SimpleNamespace(config_path=ws.config_path, ws=ws))
    monkeypatch.setattr(web, "_persistent_queue", lambda: None)

    # 1) un entraînement est enregistré comme actif
    monkeypatch.setattr(web, "latest_job_status", lambda _path: {"state": "running"})
    dependency = web._require_training_idle(ws.slug, None)
    with pytest.raises(HTTPException) as refused:
        next(dependency)
    assert refused.value.status_code == 409

    # 2) un entraînement tient le verrou de l'espace (autre fil)
    monkeypatch.setattr(web, "latest_job_status", lambda _path: None)
    held, release = threading.Event(), threading.Event()

    def training():
        with workspace_operation_lock(ws.config_path, blocking=True):
            held.set()
            release.wait(30)

    worker = threading.Thread(target=training)
    worker.start()
    assert held.wait(30)
    try:
        dependency = web._require_training_idle(ws.slug, None)
        with pytest.raises(HTTPException) as busy:
            next(dependency)
        assert busy.value.status_code == 409
    finally:
        release.set()
        worker.join(30)


def test_reader_never_recovers_while_an_operation_holds_the_workspace(ws, tmp_path):
    """Un lecteur ne doit pas défaire une publication en cours : il ne répare que s'il obtient le verrou."""
    from src.workspace.jobs import workspace_operation_lock
    from src.workspace.publish import recover_if_idle
    assert _crash_import(ws, tmp_path, "replace", 6) == 3
    with workspace_operation_lock(ws.config_path, blocking=True):
        result = []
        reader = threading.Thread(target=lambda: result.append(recover_if_idle(ws.path)))
        reader.start()
        reader.join(30)
        assert result == [None]
        assert (ws.path / ".import-journal.json").exists()
    assert recover_if_idle(ws.path) == "rolled-back"


# --------------------------------------------------------------------------- isolation
def test_failure_and_recovery_in_one_workspace_never_touch_another(ws, tmp_path, monkeypatch):
    other = create_workspace("Organisation B")
    _do_import(other, "2023-06-01", qty=2)
    other_before = _snapshot(other)
    assert _crash_import(ws, tmp_path, "replace", 6) == 3
    get_workspace(other.slug)                                # l'accès à B ne répare pas A…
    assert (ws.path / ".import-journal.json").exists()
    get_workspace(ws.slug)                                   # …l'accès à A le répare
    monkeypatch.setattr(ingest_module, "quality_report", _fail)
    with pytest.raises(Boom):
        _do_import(ws, NEW_START)
    assert _snapshot(other) == other_before
    assert _residues(other) == []


def test_publication_components_are_confined_to_the_workspace(ws):
    from src.workspace.publish import ImportTransaction
    with ImportTransaction(ws.path) as tx:
        for bad in ("../evil", "/etc/passwd", ".import-journal.json", ".import-backup/x"):
            with pytest.raises(ValueError):
                tx.publish([bad])
    assert _residues(ws) == []
