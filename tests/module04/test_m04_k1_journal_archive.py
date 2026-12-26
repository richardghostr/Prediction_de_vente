"""Consolidation complémentaire K1 : archivage du journal des prévisions émises (protocole §2).

Données synthétiques dans un dossier temporaire. Critères : suivi identique avant et après, empreintes
vérifiées, échec en cours d'écriture sans perte, archive ou membre altéré compté (jamais ignoré), idempotence,
aucune réémission d'une émission archivée, refus des noms sortants.
"""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

ORIGINS = ("2024-01-07", "2024-01-14", "2024-02-04", "2024-03-03")


def _per(origin, n_series=3, horizon=14, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range(pd.Timestamp(origin) + pd.Timedelta(days=1), periods=horizon)
    return pd.DataFrame([{"date": d, "store_id": "S1", "product_id": f"P{i}", "h": h + 1,
                          "pred": float(rng.uniform(1, 9))} for i in range(n_series) for h, d in enumerate(days)])


def _record(run_dir, origin, version="v1"):
    from src.evaluation import journal
    return journal.record(run_dir, _per(origin), run={"run_id": "r1", "selected": "weekday_mean"},
                          info={"origin": origin}, date_col="date", series_cols=["store_id", "product_id"],
                          horizon=14, dataset_version_id=version, dataset_status="publiée")


def _history():
    rng = np.random.default_rng(1)
    days = pd.date_range("2024-01-01", "2024-03-31")
    h = pd.DataFrame([{"date": d, "store_id": "S1", "product_id": f"P{i}"} for i in range(3) for d in days])
    h["quantity"] = rng.poisson(5, len(h)).astype(float)
    return h


def _weeks(run_dir):
    from src.evaluation import tracking
    return tracking.journal_weeks(run_dir, _history(), "quantity", "2024-03-31", "v1")


@pytest.fixture
def run_dir(tmp_path):
    for o in ORIGINS:
        assert _record(tmp_path, o)["written"]
    return tmp_path


def _loose(run_dir):
    from src.evaluation import journal
    return sorted(p.name for p in journal.journal_dir(run_dir).glob("*") if p.is_file())


def test_dry_run_changes_nothing(run_dir):
    from src.evaluation import journal
    before = _loose(run_dir)
    plan = journal.archive(run_dir, "2024-03-01")
    assert plan["executed"] is False and plan["issues"] == 3
    assert [a["month"] for a in plan["archives"]] == ["2024-01", "2024-02"]
    assert _loose(run_dir) == before and not journal.archive_dir(run_dir).exists()


def test_tracking_is_identical_before_and_after_archiving(run_dir):
    from src.evaluation import journal
    w0 = _weeks(run_dir)                          # fige les réels initiaux (`.actuals.csv`, restent libres)
    metas0, bad0 = journal.scan(run_dir)
    rows0 = {m["issue_id"]: journal.load_rows(run_dir, m) for m in metas0}
    res = journal.archive(run_dir, "2024-03-01", execute=True)
    assert res["issues"] == 3 and [a["archive"] for a in res["archives"]] == ["2024-01.zip", "2024-02.zip"]
    left = _loose(run_dir)
    assert [n for n in left if n.endswith(".json")] == [f"{metas0[-1]['issue_id']}.json"]   # mars reste libre
    assert sum(n.endswith(".actuals.csv") for n in left) == 4
    metas1, bad1 = journal.scan(run_dir)
    assert metas1 == metas0 and bad1 == bad0 == 0
    assert _weeks(run_dir) == w0
    for m in metas0:                               # lignes relues à l'identique, émission par émission
        pd.testing.assert_frame_equal(journal.load_rows(run_dir, m), rows0[m["issue_id"]])


def test_archive_holds_original_bytes_with_verified_digests(run_dir):
    import hashlib
    from src.evaluation import journal
    d = journal.journal_dir(run_dir)
    originals = {p.name: p.read_bytes() for p in d.glob("*.json")} | {p.name: p.read_bytes() for p in d.glob("*.csv")
                                                                      if not p.name.endswith(".actuals.csv")}
    journal.archive(run_dir, "2024-03-01", execute=True)
    for z in sorted(journal.archive_dir(run_dir).glob("*.zip")):
        with zipfile.ZipFile(z) as f:
            man = json.loads(f.read("manifest.json"))
            for name, meta in man["files"].items():
                data = f.read(name)
                assert data == originals[name]
                assert meta == {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_archived_issue_is_never_issued_again(run_dir):
    from src.evaluation import journal
    journal.archive(run_dir, "2024-03-01", execute=True)
    r = _record(run_dir, ORIGINS[0])
    assert r["written"] is False
    assert not (journal.journal_dir(run_dir) / f"{r['issue_id']}.json").exists()


def test_idempotent_and_never_rewrites_an_existing_archive(run_dir):
    from src.evaluation import journal
    journal.archive(run_dir, "2024-03-01", execute=True)
    z = journal.archive_dir(run_dir) / "2024-01.zip"
    raw = z.read_bytes()
    again = journal.archive(run_dir, "2024-03-01", execute=True)
    assert again["issues"] == 0 and again["archives"] == []
    _record(run_dir, "2024-01-21")                 # nouvelle émission de janvier : archive séparée
    res = journal.archive(run_dir, "2024-03-01", execute=True)
    assert [a["archive"] for a in res["archives"]] == ["2024-01-1.zip"] and z.read_bytes() == raw
    assert len(journal.scan(run_dir)[0]) == 5


def test_failure_while_writing_loses_nothing(run_dir, monkeypatch):
    from src.evaluation import journal
    before = {p.name: p.read_bytes() for p in journal.journal_dir(run_dir).glob("*") if p.is_file()}

    def broken(self, name, data, *a, **k):
        raise OSError("disque plein (simulé)")
    monkeypatch.setattr(zipfile.ZipFile, "writestr", broken)
    with pytest.raises(OSError):
        journal.archive(run_dir, "2024-03-01", execute=True)
    after = {p.name: p.read_bytes() for p in journal.journal_dir(run_dir).glob("*") if p.is_file()}
    assert after == before
    a = journal.archive_dir(run_dir)
    assert not a.exists() or not any(a.iterdir())       # ni archive publiée, ni temporaire laissé


def test_corrupt_archive_is_counted_never_silently_ignored(run_dir):
    from src.evaluation import journal
    journal.archive(run_dir, "2024-03-01", execute=True)
    (journal.archive_dir(run_dir) / "2024-02.zip").write_bytes(b"pas une archive")
    metas, bad = journal.scan(run_dir)
    assert len(metas) == 3 and bad == 1
    assert _weeks(run_dir)["unreadable"] >= 1


def test_tampered_member_is_detected(run_dir):
    from src.evaluation import journal
    journal.archive(run_dir, "2024-03-01", execute=True)
    z = journal.archive_dir(run_dir) / "2024-02.zip"
    with zipfile.ZipFile(z) as f:
        items = {n: f.read(n) for n in f.namelist()}
    csv = next(n for n in items if n.endswith(".csv"))
    items[csv] = items[csv].replace(b".", b",", 1)        # une prévision modifiée, manifeste inchangé
    with zipfile.ZipFile(z, "w") as f:
        for n, b in items.items():
            f.writestr(n, b)
    meta = next(m for m in journal.scan(run_dir)[0] if m["issue_id"] == csv[:-4])
    with pytest.raises(ValueError, match="altéré"):
        journal.load_rows(run_dir, meta)


@pytest.mark.parametrize("name", ["../../evil.json", "sub/x.json", "0123456789abcdef0123.txt"])
def test_member_names_outside_the_journal_are_refused(tmp_path, name):
    import hashlib
    from src.evaluation import journal
    a = journal.archive_dir(tmp_path)
    a.mkdir(parents=True)
    data = b"{}"
    with zipfile.ZipFile(a / "2024-01.zip", "w") as f:
        f.writestr(name, data)
        f.writestr("manifest.json", json.dumps({"schema": 1, "files": {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": 2}}}))
    metas, bad = journal.scan(tmp_path)
    assert metas == [] and bad == 1
    assert not (tmp_path.parent / "evil.json").exists()


def test_archive_name_outside_the_pattern_is_counted(tmp_path):
    from src.evaluation import journal
    a = journal.archive_dir(tmp_path)
    a.mkdir(parents=True)
    (a / "autre.zip").write_bytes(b"x")
    assert journal.scan(tmp_path) == ([], 1)
