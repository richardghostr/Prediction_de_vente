"""M04-L14 : résilience du journal des prévisions émises et compatibilité des artefacts antérieurs.

Données synthétiques construites dans un dossier temporaire ; aucun run de la session n'est modifié.
ML-52 reproduit en xfail strict sur le code d'avant correction, puis non-régression.
"""
import json

import numpy as np
import pandas as pd
import pytest

from m04_defects import known_defect

ORIGIN = "2024-01-07"


def _per(n_series=3, horizon=14, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range(pd.Timestamp(ORIGIN) + pd.Timedelta(days=1), periods=horizon)
    rows = [{"date": d, "store_id": "S1", "product_id": f"P{i}", "h": h + 1, "pred": float(rng.uniform(1, 9))}
            for i in range(n_series) for h, d in enumerate(days)]
    return pd.DataFrame(rows)


def _history(per, seed=1):
    rng = np.random.default_rng(seed)
    h = per[["date", "store_id", "product_id"]].copy()
    h["quantity"] = rng.poisson(5, len(h)).astype(float)
    return h


def _record(run_dir, scenario="sans_plan", version="v1", origin=ORIGIN):
    from src.evaluation import journal
    per = _per()
    return journal.record(run_dir, per, run={"run_id": "r1", "selected": "weekday_mean"},
                          info={"origin": origin}, date_col="date", series_cols=["store_id", "product_id"],
                          horizon=14, dataset_version_id=version, dataset_status="publiée", scenario=scenario), per


def _weeks(run_dir, per):
    from src.evaluation import tracking
    return tracking.journal_weeks(run_dir, _history(per), "quantity", "2024-01-31", "v1")


@known_defect("ML-52", "métadonnée illisible ignorée en silence")
@pytest.mark.parametrize("damage", ["corrompu", "autre_schema"])
def test_ml52_unreadable_journal_metadata_is_counted_not_silently_ignored(tmp_path, damage):
    from src.evaluation import journal
    _, per = _record(tmp_path)
    r2, _ = _record(tmp_path, scenario="plan:abc")
    meta = journal.journal_dir(tmp_path) / f"{r2['issue_id']}.json"
    if damage == "corrompu":
        meta.write_text('{"schema": 1, "issue_id": ', encoding="utf-8")       # écriture tronquée
    else:
        m = json.loads(meta.read_text(encoding="utf-8"))
        meta.write_text(json.dumps({**m, "schema": 99}), encoding="utf-8")
    res = _weeks(tmp_path, per)
    assert len(res["weeks"]) == 1                    # l'émission saine reste suivie
    assert res["unreadable"] == 1, "une émission illisible doit être comptée, jamais ignorée en silence"


def test_interrupted_write_rows_without_metadata_is_not_an_issue_and_is_rewritten(tmp_path):
    from src.evaluation import journal
    r, per = _record(tmp_path)
    (journal.journal_dir(tmp_path) / f"{r['issue_id']}.json").unlink()      # coupure entre lignes et métadonnées
    assert journal.issues(tmp_path) == []
    r2, _ = _record(tmp_path)
    assert r2 == {"issue_id": r["issue_id"], "written": True}
    assert len(journal.issues(tmp_path)) == 1


def test_leftover_temporary_files_are_ignored(tmp_path):
    from src.evaluation import journal
    r, per = _record(tmp_path)
    d = journal.journal_dir(tmp_path)
    (d / f"{r['issue_id']}.json.4242.tmp").write_text("{", encoding="utf-8")
    (d / f"{r['issue_id']}.csv.4242.tmp").write_text("x", encoding="utf-8")
    assert [m["issue_id"] for m in journal.issues(tmp_path)] == [r["issue_id"]]
    assert _weeks(tmp_path, per)["unreadable"] == 0


def test_existing_issue_is_never_rewritten_even_with_other_values(tmp_path):
    from src.evaluation import journal
    r, per = _record(tmp_path)
    before = journal.load_rows(tmp_path, journal.issues(tmp_path)[0])
    other = per.assign(pred=per["pred"] * 10)
    r2 = journal.record(tmp_path, other, run={"run_id": "r1", "selected": "weekday_mean"}, info={"origin": ORIGIN},
                        date_col="date", series_cols=["store_id", "product_id"], horizon=14,
                        dataset_version_id="v1", dataset_status="publiée")
    assert r2["written"] is False
    after = journal.load_rows(tmp_path, journal.issues(tmp_path)[0])
    pd.testing.assert_frame_equal(before, after)


def test_corrupted_actuals_counted_unreadable_other_issues_still_read(tmp_path):
    from src.evaluation import journal
    r1, per = _record(tmp_path)
    _record(tmp_path, scenario="plan:abc")
    assert len(_weeks(tmp_path, per)["weeks"]) == 2                          # réels initiaux figés
    (journal.journal_dir(tmp_path) / f"{r1['issue_id']}.actuals.csv").write_text("", encoding="utf-8")
    res = _weeks(tmp_path, per)
    assert len(res["weeks"]) == 1 and res["unreadable"] == 1


def test_no_journal_directory_old_run(tmp_path):
    from src.evaluation import journal, tracking
    assert journal.issues(tmp_path) == []
    assert tracking.journal_weeks(tmp_path, _history(_per()), "quantity", "2024-01-31") == {"weeks": [],
                                                                                           "unreadable": 0}


def test_old_tracking_weeks_without_source_are_marked_replayed():
    from src.evaluation import tracking
    old = [{"origin": "2024-01-07", "weekly_WAPE": 0.2, "actual": 10.0, "forecast": 9.0}]
    assert tracking.merge_weeks(old, []) == [{**old[0], "source": "rejeu"}]


def test_explain_monitoring_on_a_pre_l13_run(tmp_path):
    from src.serve import explain
    (tmp_path / "tracking.json").write_text(json.dumps({"status": "stable", "weeks": [{"origin": ORIGIN}]}),
                                            encoding="utf-8")
    mo = explain.monitoring(tmp_path, {"run_id": "ancien"})            # ni zero_rule ni journal
    assert mo["issued_forecasts"] == 0 and mo["zero_rule"] is None and mo["status"] == "stable"
    assert "avant M04-L13" in mo["motif"]


def test_model_pickled_before_z1_is_unaffected():
    """Un modèle sérialisé avant L12 n'a pas d'attribut `zero_rule` : Z1 ne s'applique pas ; un modèle qui la
    porte l'applique (même historique : 60 jours observés, tous nuls)."""
    from src.forecasting import zero_rule
    days = pd.date_range("2023-11-09", ORIGIN)
    hist = pd.DataFrame({"date": days, "store_id": "S1", "product_id": "P0", "quantity": 0.0})
    fut = pd.DataFrame({"date": pd.date_range(pd.Timestamp(ORIGIN) + pd.Timedelta(days=1), periods=7),
                        "store_id": "S1", "product_id": "P0"})
    pred = pd.Series(3.0, index=fut.index)

    class Old:
        pass
    args = (hist, fut, pred, None, ["store_id", "product_id"], "date", "quantity")
    p_old, _, n_old = zero_rule.apply(getattr(Old(), "zero_rule", None), *args, origin=ORIGIN)
    assert n_old == 0 and p_old.tolist() == [3.0] * 7
    p_new, _, n_new = zero_rule.apply(zero_rule.from_config(type("C", (), {"raw": {}})()), *args, origin=ORIGIN)
    assert n_new == 7 and p_new.tolist() == [0.0] * 7
