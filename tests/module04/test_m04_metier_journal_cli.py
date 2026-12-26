"""Consolidation métier, lot D : commande d'archivage du journal (`src/evaluation/journal_cli.py`).

Données synthétiques dans un dossier temporaire (espaces fabriqués, jamais les espaces du propriétaire).
Critères (`PROTOCOLE_CONSOLIDATION_METIER.md` §4) : simulation par défaut, mode exécution explicite, inventaire,
estimation de l'espace récupérable, contrôle des chemins, isolation des espaces, archive vérifiée avant retrait,
résultat détaillé, idempotence, protection contre les écritures concurrentes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ORIGINS = ("2024-01-07", "2024-01-14", "2024-02-04", "2024-03-03")


def _per(origin, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=14)
    return pd.DataFrame([{"date": d, "store_id": "S1", "product_id": f"P{i}", "h": h + 1,
                          "pred": float(rng.uniform(1, 9))} for i in range(3) for h, d in enumerate(days)])


def _space(root: Path, slug: str, runs=("r1",)) -> Path:
    from conftest import write_config
    from src.evaluation import journal
    ws = root / slug
    ws.mkdir(parents=True)
    (ws / "workspace.json").write_text(json.dumps({"name": slug}), encoding="utf-8")
    write_config(ws)
    for r in runs:
        rd = ws / "runs" / r
        rd.mkdir(parents=True)
        for o in ORIGINS:
            journal.record(rd, _per(o), run={"run_id": r, "selected": "weekday_mean"}, info={"origin": o},
                           date_col="date", series_cols=["store_id", "product_id"], horizon=14,
                           dataset_version_id="v1", dataset_status="publiée")
    return ws


def _files(p: Path):
    return sorted(str(x.relative_to(p)) for x in p.rglob("*") if x.is_file())


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "espaces"
    r.mkdir()
    (r / ".horizon-owner.json").write_text('{"owner": "horizon", "project": "prediction-de-vente", '
                                           '"kind": "qa-run"}', encoding="utf-8")
    return r


def _cli(args, root):
    from src.evaluation import journal_cli
    return journal_cli.main([*args, "--workspaces-dir", str(root)])


def test_simulation_is_the_default_and_writes_nothing(root, capsys):
    ws = _space(root, "alpha")
    before = _files(ws)
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01"], root) == 0
    out = capsys.readouterr().out
    assert "simulation" in out and "Relancez avec --execute" in out and "3 émission(s)" in out
    assert _files(ws) == before


def test_json_inventory_and_estimate(root, capsys):
    _space(root, "alpha")
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--json"], root) == 0
    doc = json.loads(capsys.readouterr().out)
    t = doc["totals"]
    assert doc["mode"] == "simulation" and t["issues"] == 3 and t["bytes_archived"] == 0
    assert 0 < t["bytes_archive_estimate"] < t["bytes_loose"] and t["bytes_recoverable_estimate"] > 0
    inv = [i for a in doc["runs"][0]["archives"] for i in a["inventory"]]
    assert sorted(i["origin"] for i in inv) == ["2024-01-07", "2024-01-14", "2024-02-04"]
    assert all(i["bytes"] > 0 and i["model"] == "weekday_mean" for i in inv)


def test_execute_archives_verifies_and_is_idempotent(root, capsys):
    from src.evaluation import journal
    ws = _space(root, "alpha")
    rd = ws / "runs" / "r1"
    metas_before = journal.scan(rd)[0]
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--execute", "--json"], root) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["totals"]["issues"] == 3 and doc["totals"]["bytes_archived"] > 0 and doc["totals"]["conflicts"] == 0
    assert {a["status"] for a in doc["runs"][0]["archives"]} == {"archivé"}
    assert journal.scan(rd)[0] == metas_before                       # mêmes émissions, lues depuis l'archive
    assert len(list(journal.journal_dir(rd).glob("*.json"))) == 1     # seule l'émission de mars reste libre
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--execute", "--json"], root) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["totals"]["issues"] == 0 and again["totals"]["bytes_archived"] == 0


def test_space_isolation_and_single_run_scope(root, capsys):
    a = _space(root, "alpha", runs=("r1", "r2"))
    b = _space(root, "beta")
    b_before = _files(b)
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--run", "r2", "--execute", "--json"],
                root) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["run"] for r in doc["runs"]] == ["r2"]
    assert len(list((a / "runs" / "r1" / "journal").glob("*.json"))) == 4     # r1 intact
    assert _files(b) == b_before                                             # autre espace intact


@pytest.mark.parametrize("space", ["../beta", "alpha/..", "C:\\x", "", "Alpha", ".cache"])
def test_paths_are_refused(root, space, capsys):
    _space(root, "alpha")
    assert _cli(["archive", "--space", space, "--before", "2024-03-01"], root) == 2
    assert "Refusé" in capsys.readouterr().err


def test_unknown_space_run_or_date_are_refused(root, capsys):
    _space(root, "alpha")
    assert _cli(["archive", "--space", "gamma", "--before", "2024-03-01"], root) == 2
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--run", "r9"], root) == 2
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--run", "../r1"], root) == 2
    assert _cli(["archive", "--space", "alpha", "--before", "mars"], root) == 2


def _link(target: Path, link: Path) -> None:
    """Jonction sous Windows (sans privilège), lien symbolique ailleurs."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def test_linked_journal_outside_the_space_is_refused(root, tmp_path, capsys):
    ws = _space(root, "alpha")
    outside = tmp_path / "ailleurs"
    outside.mkdir()
    rd = ws / "runs" / "r3"
    rd.mkdir()
    _link(outside, rd / "journal")
    assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01"], root) == 2
    assert "lien symbolique ou jonction refusé" in capsys.readouterr().err
    assert list(outside.iterdir()) == []


def test_linked_space_is_refused(root, tmp_path, capsys):
    other = _space(tmp_path / "hors", "alpha")
    _link(other, root / "beta")
    assert _cli(["archive", "--space", "beta", "--before", "2024-03-01", "--execute"], root) == 2
    assert "lien symbolique ou jonction refusé" in capsys.readouterr().err
    assert len(list((other / "runs" / "r1" / "journal").glob("*.json"))) == 4


def test_busy_workspace_or_journal_refuses_without_touching_anything(root, capsys):
    from src.evaluation import journal
    from src.workspace.jobs import _process_lock, workspace_operation_lock
    ws = _space(root, "alpha")
    before = _files(ws)
    with workspace_operation_lock(ws / "pipeline.yaml", blocking=False, root=root):
        assert _cli(["archive", "--space", "alpha", "--before", "2024-03-01", "--execute"], root) == 3
    assert "occupé" in capsys.readouterr().err and _files(ws) == before
    rd = ws / "runs" / "r1"
    with _process_lock(rd / journal.ARCHIVE_LOCK, blocking=False) as got:
        assert got
        with pytest.raises(journal.JournalBusy):
            journal.archive(rd, "2024-03-01", execute=True)
    assert len(list(journal.journal_dir(rd).glob("*.json"))) == 4


def test_concurrent_change_cancels_the_month_and_keeps_everything(root, monkeypatch):
    """Un fichier libre modifié pendant l'archivage (écriture concurrente simulée) : mois annulé, rien retiré."""
    from src.evaluation import journal
    ws = _space(root, "alpha")
    rd = ws / "runs" / "r1"
    jd = journal.journal_dir(rd)
    jan = sorted(p.stem for p in jd.glob("*.json")
                 if json.loads(p.read_text(encoding="utf-8"))["origin"].startswith("2024-01"))
    assert len(jan) == 2
    victim = jd / f"{jan[0]}.csv"
    real_write = journal._write_archive

    def write_then_touch(target, members):
        real_write(target, members)
        if target.name.startswith("2024-01"):
            victim.write_bytes(victim.read_bytes() + b"\n")
    monkeypatch.setattr(journal, "_write_archive", write_then_touch)
    res = journal.archive(rd, "2024-03-01", execute=True)
    by_month = {a["month"]: a for a in res["archives"]}
    assert by_month["2024-01"]["status"] == "conflit" and by_month["2024-01"]["conflict_files"] == [victim.name]
    assert by_month["2024-02"]["status"] == "archivé" and res["conflicts"] == 1
    assert not (journal.archive_dir(rd) / "2024-01.zip").exists()
    assert sorted(p.stem for p in jd.glob("*.json") if p.stem in jan) == jan    # janvier conservé libre
    assert len(list(jd.glob("*.json"))) == 3                                    # + mars, hors portée
    metas, bad = journal.scan(rd)
    assert bad == 0 and len(metas) == 4
