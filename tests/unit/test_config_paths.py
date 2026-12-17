"""Synthetic coverage for portable configs, migrations, queue refs and rollback."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from src.config import ROOT, load_config
from src.workspace.ingest import build_config
from src.workspace.migrate_paths import MigrationError, migrate_workspace, rollback
from src.workspace.paths import PathResolutionError
from src.workspace.queue import TrainingQueue
from src.workspace.store import Workspace


def _workspace(tmp_path: Path, monkeypatch, slug: str = "richard") -> Workspace:
    root = tmp_path / "workspaces"
    path = root / slug
    path.mkdir(parents=True)
    monkeypatch.setenv("WORKSPACES_DIR", str(root))
    (path / "workspace.json").write_text(json.dumps({"slug": slug, "name": slug}), encoding="utf-8")
    for directory in ("data/original", "data/sources", "runs", "reports", "jobs"):
        (path / directory).mkdir(parents=True, exist_ok=True)
    return Workspace(slug, path)


def _raw_config(workspace: Workspace) -> dict:
    raw = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    old_root = rf"C:\Users\legacy\Prediction_de_vente\workspaces\{workspace.slug}"
    raw["data"]["original_dir"] = old_root + r"\data\original"
    raw["data"]["sources_dir"] = old_root + r"\data\sources"
    raw["paths"]["runs_dir"] = old_root + r"\runs"
    raw["paths"]["reports_dir"] = old_root + r"\reports"
    return raw


def _write_raw(workspace: Workspace, raw: dict) -> bytes:
    contents = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False).encode("utf-8")
    workspace.config_path.write_bytes(contents)
    return contents


def test_new_workspace_configuration_uses_relative_paths(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch)
    raw = build_config(workspace, ["price"], {"overrides": {}}, "none")
    assert raw["schema_version"] == 1
    assert raw["path_base"] == "workspace"
    assert raw["data"]["original_dir"] == "data/original"
    assert raw["data"]["sources_dir"] == "data/sources"
    assert raw["paths"] == {"runs_dir": "runs", "reports_dir": "reports"}
    workspace.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    config = load_config(workspace.config_path)
    assert config.data.original_dir == workspace.path / "data/original"
    assert config.runs_dir == workspace.path / "runs"


def test_legacy_windows_and_linux_paths_resolve_from_workspace_and_historical_run(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch)
    raw = _raw_config(workspace)
    _write_raw(workspace, raw)
    config = load_config(workspace.config_path)
    assert config.data.original_dir == workspace.path / "data/original"
    assert config.data.sources_dir == workspace.path / "data/sources"
    assert config.runs_dir == workspace.path / "runs"

    run_config = workspace.path / "runs" / "20261215-120000" / "config.yaml"
    run_config.parent.mkdir(parents=True)
    raw["data"]["original_dir"] = rf"/old/install/workspaces/{workspace.slug}/data/original"
    raw["data"]["sources_dir"] = rf"/old/install/workspaces/{workspace.slug}/data/sources"
    run_config.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    historical = load_config(run_config)
    assert historical.data.sources_dir == workspace.path / "data/sources"
    assert historical.runs_dir == workspace.path / "runs"


def test_moved_workspace_resolves_historical_config_without_rewriting_it(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch)
    original = _write_raw(workspace, _raw_config(workspace))
    run_config = workspace.path / "runs" / "legacy-run" / "config.yaml"
    run_config.parent.mkdir(parents=True)
    run_bytes = yaml.safe_dump(_raw_config(workspace), allow_unicode=True).encode("utf-8")
    run_config.write_bytes(run_bytes)
    old_root = workspace.path.parent
    new_root = tmp_path / "relocated" / "workspaces"
    new_root.mkdir(parents=True)
    moved = new_root / workspace.slug
    shutil.move(str(workspace.path), moved)
    monkeypatch.setenv("WORKSPACES_DIR", str(new_root))
    relocated = Workspace(workspace.slug, moved)

    config = load_config(relocated.config_path)
    historical = load_config(moved / "runs" / "legacy-run" / "config.yaml")
    assert config.data.sources_dir == moved / "data/sources"
    assert historical.data.original_dir == moved / "data/original"
    assert (moved / "runs" / "legacy-run" / "config.yaml").read_bytes() == run_bytes
    assert original == relocated.config_path.read_bytes()
    assert old_root != new_root


def test_global_and_custom_config_bases_remain_explicit(tmp_path):
    global_config = load_config(ROOT / "configs" / "pipeline.yaml")
    assert global_config.runs_dir == ROOT / "models/runs"

    custom = tmp_path / "custom" / "pipeline.yaml"
    custom.parent.mkdir()
    raw = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    raw.update(schema_version=1, path_base="config")
    raw["data"]["original_dir"] = "data/original"
    raw["data"]["sources_dir"] = "data/sources"
    raw["paths"] = {"runs_dir": "runs", "reports_dir": "reports"}
    custom.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(custom)
    assert config.data.original_dir == custom.parent / "data/original"
    assert config.reports_dir == custom.parent / "reports"


def test_workspace_path_traversal_is_rejected(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch)
    raw = _raw_config(workspace)
    raw.update(schema_version=1, path_base="workspace")
    raw["data"]["original_dir"] = "../../outside"
    _write_raw(workspace, raw)
    with pytest.raises(PathResolutionError, match="traverse|escapes"):
        load_config(workspace.config_path)


def test_migration_is_dry_run_atomic_idempotent_and_rollback_preserves_history(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch)
    original = _write_raw(workspace, _raw_config(workspace))
    run_config = workspace.path / "runs" / "old-run" / "config.yaml"
    run_config.parent.mkdir(parents=True)
    historical_bytes = yaml.safe_dump(_raw_config(workspace), allow_unicode=True).encode("utf-8")
    run_config.write_bytes(historical_bytes)
    model = run_config.parent / "model_production.pkl"
    model.write_bytes(b"synthetic-model-bytes")

    dry_run = migrate_workspace(workspace)
    assert dry_run["status"] == "ready"
    assert dry_run["historical_run_configs_preserved"] == 1
    assert dry_run["serialized_model_artifacts"] == 1
    assert workspace.config_path.read_bytes() == original

    applied = migrate_workspace(workspace, apply=True)
    assert applied["status"] == "migrated"
    manifest_path = Path(applied["backup_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(original).hexdigest() == manifest["original_sha256"]
    migrated = yaml.safe_load(workspace.config_path.read_text(encoding="utf-8"))
    assert migrated["schema_version"] == 1 and migrated["path_base"] == "workspace"
    assert migrated["data"]["sources_dir"] == "data/sources"
    assert run_config.read_bytes() == historical_bytes
    assert model.read_bytes() == b"synthetic-model-bytes"
    assert load_config(workspace.config_path).data.sources_dir == workspace.path / "data/sources"
    assert migrate_workspace(workspace, apply=True)["status"] == "already-portable"

    restored = rollback(manifest_path)
    assert restored["status"] == "rolled-back"
    assert workspace.config_path.read_bytes() == original
    assert run_config.read_bytes() == historical_bytes
    assert model.read_bytes() == b"synthetic-model-bytes"
    assert rollback(manifest_path)["status"] == "already-rolled-back"


def test_ambiguous_and_external_paths_are_not_rewritten(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch, "client-a")
    raw = _raw_config(workspace)
    raw["data"]["original_dir"] = "some-relative-folder"
    original = _write_raw(workspace, raw)
    report = migrate_workspace(workspace, apply=True)
    assert report["status"] == "ambiguous"
    assert workspace.config_path.read_bytes() == original

    # External = absolute path *native to this host*, outside the workspace: preserved as is.
    external_dir = (tmp_path / "shared" / "client-a" / "original-data").resolve()
    raw = _raw_config(workspace)
    raw["data"]["original_dir"] = str(external_dir)
    _write_raw(workspace, raw)
    report = migrate_workspace(workspace, apply=True)
    assert report["status"] == "migrated"
    updated = yaml.safe_load(workspace.config_path.read_text(encoding="utf-8"))
    assert updated["data"]["original_dir"] == str(external_dir)
    assert "data.original_dir" in report["external_paths"]


@pytest.mark.parametrize("foreign", ["/mnt/shared/client-a/original-data", r"D:\shared\client-a\original-data"])
def test_foreign_absolute_path_is_ambiguous_and_never_written(tmp_path, monkeypatch, foreign):
    """WIN-SUITE-01: an absolute path of the *other* OS, without workspace marker, is unresolvable here.

    Before the fix it was classified "external", the migration rewrote pipeline.yaml, load_config then
    raised PathResolutionError and the file was rolled back: a crash instead of a report. On the host
    where the path is native it stays an external path (previous test).
    """
    native = Path(foreign).is_absolute()
    workspace = _workspace(tmp_path, monkeypatch, "client-a")
    raw = _raw_config(workspace)
    raw["data"]["original_dir"] = foreign
    original = _write_raw(workspace, raw)
    report = migrate_workspace(workspace, apply=True)
    if native:
        assert report["status"] == "migrated"
        assert "data.original_dir" in report["external_paths"]
        return
    assert report["status"] == "ambiguous"
    assert "data.original_dir" in report["fields"]
    assert workspace.config_path.read_bytes() == original
    assert not (workspace.path.parent / ".portability-backups").exists()


def test_migration_refuses_queued_training_and_preserves_task_identity(tmp_path, monkeypatch):
    workspace = _workspace(tmp_path, monkeypatch)
    _write_raw(workspace, _raw_config(workspace))
    queue = TrainingQueue(workspace.path.parent / ".training-queue.sqlite")
    job_id = queue.enqueue(workspace.path, workspace.config_path)
    with pytest.raises(MigrationError, match="active|attente"):
        migrate_workspace(workspace, apply=True)
    assert queue.get(job_id)["state"] == "queued"
    assert queue.cancel(job_id, workspace=workspace.path)
    assert queue.get(job_id)["id"] == job_id
    assert migrate_workspace(workspace, apply=True)["status"] == "migrated"


def test_legacy_sqlite_queue_paths_rebase_after_workspace_move(tmp_path, monkeypatch):
    old_root = tmp_path / "old" / "workspaces"
    workspace_path = old_root / "richard"
    workspace_path.mkdir(parents=True)
    (workspace_path / "workspace.json").write_text('{"slug":"richard"}', encoding="utf-8")
    for directory in ("data/original", "data/sources", "runs", "reports"):
        (workspace_path / directory).mkdir(parents=True, exist_ok=True)
    raw = _raw_config(Workspace("richard", workspace_path))
    config_path = workspace_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    (workspace_path / "data/sources" / "checksums.json").write_text("{}", encoding="utf-8")
    queue = TrainingQueue(old_root / ".training-queue.sqlite")
    job_id = queue.enqueue(workspace_path, config_path)
    # ``with sqlite3.connect(...)`` only commits: it never closes the connection. On Windows an open
    # handle forbids moving the database, so the test must close what it opens (the product does).
    with closing(sqlite3.connect(queue.path)) as database:
        fingerprint = database.execute(
            "SELECT input_fingerprint FROM training_queue WHERE id=?", (job_id,)
        ).fetchone()[0]
    assert fingerprint

    legacy_workspace = r"C:\Users\legacy\Prediction_de_vente\workspaces\richard"
    legacy_config = legacy_workspace + r"\pipeline.yaml"
    with closing(sqlite3.connect(queue.path)) as db, db:
        db.execute("UPDATE training_queue SET workspace=?,config=? WHERE id=?",
                   (legacy_workspace, legacy_config, job_id))

    new_root = tmp_path / "new" / "workspaces"
    new_root.parent.mkdir(parents=True)
    shutil.move(str(old_root), new_root)
    monkeypatch.setenv("WORKSPACES_DIR", str(new_root))
    relocated_queue = TrainingQueue(new_root / ".training-queue.sqlite")
    status = relocated_queue.latest(new_root / "richard")
    assert status["id"] == job_id and status["state"] == "queued"
    claimed = relocated_queue.claim(1)
    assert claimed["id"] == job_id
    assert claimed["workspace"] == str(new_root / "richard")
    assert claimed["config"] == str(new_root / "richard" / "pipeline.yaml")
    assert claimed["input_fingerprint"] == fingerprint


def test_resume_uses_migrated_workspace_run_without_retraining(tmp_path, monkeypatch, fresh_env):
    workspace = _workspace(tmp_path, monkeypatch)
    shutil.copytree(fresh_env.data.original_dir, workspace.path / "data/original", dirs_exist_ok=True)
    shutil.copytree(fresh_env.data.sources_dir, workspace.path / "data/sources", dirs_exist_ok=True)
    _write_raw(workspace, _raw_config(workspace))
    assert migrate_workspace(workspace, apply=True)["status"] == "migrated"
    run_id = "20261215-120000"
    run_dir = workspace.path / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text('{"run_id":"20261215-120000"}', encoding="utf-8")
    (run_dir / "selection.json").write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "0")

    from src import pipeline

    monkeypatch.setattr(pipeline, "evaluate_test", lambda cfg, selected, progress=None:
                        calls.append(("test", cfg.runs_dir, selected)))
    monkeypatch.setattr(pipeline, "fit_production", lambda cfg, selected, before_publish=None:
                        calls.append(("production", cfg.runs_dir, selected)))
    config = load_config(workspace.config_path)
    assert pipeline.run_pipeline(config, resume=run_id) == run_id
    assert calls == [("test", workspace.path / "runs", run_id),
                     ("production", workspace.path / "runs", run_id)]


def test_batch_migration_reports_prior_manifests_on_later_refusal(monkeypatch, capsys, tmp_path):
    from src.workspace import migrate_paths

    workspaces = [Workspace("first", tmp_path / "first"), Workspace("second", tmp_path / "second")]
    monkeypatch.setattr(migrate_paths, "list_workspaces", lambda: workspaces)

    def migrate(workspace, *, apply):
        assert apply
        if workspace.slug == "first":
            return {
                "workspace": "first",
                "status": "migrated",
                "backup_manifest": ".portability-backups/first/manifest.json",
            }
        raise MigrationError("second workspace needs manual review")

    monkeypatch.setattr(migrate_paths, "migrate_workspace", migrate)
    assert migrate_paths.main(["--apply"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "partial"
    assert report["failed_workspace"] == "second"
    assert report["results"][0]["backup_manifest"].endswith("manifest.json")
