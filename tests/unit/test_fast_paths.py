"""Versions vectorisées : même résultat que le calcul ligne à ligne qu'elles remplacent."""
import numpy as np
import pandas as pd
import pandas.testing as pt

from src.data.keys import join_key


def test_join_key_matches_rowwise_join():
    df = pd.DataFrame({"store_id": ["S1", "S2", None, "S 4"], "product_id": [1, 2.5, 3, np.nan],
                       "x": ["a", "b", "c", "d"]})
    for cols in (["store_id", "product_id"], ["store_id"], ["store_id", "x", "product_id"]):
        old = df[cols].astype(str).agg(" / ".join, axis=1)
        pt.assert_series_equal(join_key(df, cols), old, check_names=False)


def test_join_key_keeps_index():
    df = pd.DataFrame({"a": ["1", "2"], "b": ["x", "y"]}, index=[10, 3])
    assert list(join_key(df, ["a", "b"]).index) == [10, 3]


def test_complete_calendar_fast_path_matches_loop(cfg):
    """Sans jour manquant, le chemin rapide (tri seul) rend exactement ce que rendait la boucle."""
    from src.data.load import complete_calendar
    d = cfg.data
    rng = np.random.default_rng(0)
    rows = [{"date": t, "store_id": s, "product_id": p, "quantity": float(rng.integers(0, 9)), "price": 2.0,
             "on_promo": 0.0}
            for s in ("S2", "S1") for p in ("P2", "P1") for t in pd.date_range("2024-01-01", periods=20)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
    df = df[[d.date_col, *d.series_cols, d.target, *[c for c in d.known_future if c in df]]]
    fast, n = complete_calendar(df, cfg)
    parts = [part for _, part in df.groupby(d.series_cols, sort=True)]
    loop = pd.concat(parts, ignore_index=True).sort_values([*d.series_cols, d.date_col]).reset_index(drop=True)
    assert n == 0
    pt.assert_frame_equal(fast, loop, check_exact=True)
    # avec un trou, la boucle reste utilisée et le jour ajouté a une vente vide
    gap, added = complete_calendar(df[df[d.date_col] != pd.Timestamp("2024-01-05")], cfg)
    assert added == 4 and gap[d.target].isna().sum() == 4
