import pandas as pd

from src.models.uncertainty import fit_tables, weekly


def test_weekly_excludes_incomplete_and_duplicate_horizons():
    rows = []
    for key, horizons in [
        ("complete", range(1, 8)),
        ("partial", range(1, 7)),
        ("duplicate", [1, 2, 3, 4, 5, 6, 6]),
    ]:
        for h in horizons:
            rows.append(dict(series_key=key, origin="2026-01-01", h=h,
                             y_true=2.0, y_pred=3.0))
    result = weekly(pd.DataFrame(rows))
    assert result["series_key"].tolist() == ["complete"]
    assert result["y_true"].tolist() == [14.0]
    assert result["y_pred"].tolist() == [21.0]


def test_sparse_positive_predictions_abstain():
    preds = pd.DataFrame([
        dict(series_key=str(i), origin="2026-01-01", h=1,
             y_true=2.0, y_pred=1.0 if i < 10 else 0.0)
        for i in range(40)
    ])
    tables = fit_tables(preds)
    # M04-L09 : une seule origine (lignes dépendantes) : aucun niveau étalonné, motif publié pour chacun
    for lvl in ("day", "week"):
        t = tables[lvl]
        assert t is None or (all(v is None for v in t["levels"].values()) and set(t["motifs"]) == set(t["levels"]))
