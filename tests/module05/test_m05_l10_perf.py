"""M05-L10-D : les optimisations ne changent aucun résultat (équivalence exacte avec le chemin de référence)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting import backcast as BC


def _ct(seed: int = 20261229) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    origins = pd.date_range("2025-01-01", periods=60, freq="D")
    for s in ("M1 / P1", "M1 / P2", "M2 / P1"):
        for o in origins:
            for m in ("naive", "weekday_mean"):
                if m == "weekday_mean" and rng.random() < 0.15:
                    continue                                  # population incomplète : refus d'un candidat
                for h in range(1, 15):
                    d = o + pd.Timedelta(days=h)
                    y = None if rng.random() < 0.1 else float(rng.integers(0, 20))
                    rows.append({"series_key": s, "origin": o, "h": h, "date": d, "model": m,
                                 "y_pred": float(rng.integers(0, 20)), "y_true": y})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=3).reset_index(drop=True)   # ordre quelconque
    return df


def test_select_sorted_equals_reference():
    ct = _ct()
    srt = BC._by_origin(ct)
    for cands in (("naive", "weekday_mean"), ("weekday_mean", "naive"), ("naive",)):
        proc = BC.Procedure(candidates=cands, horizon=14)
        for o in pd.date_range("2025-01-05", periods=70, freq="D"):
            ref = BC.select(ct, o, proc)
            fast = BC.select(srt, o, proc, sorted_by_origin=True)
            assert ref == fast, (cands, o)


def test_select_empty_window():
    ct = _ct()
    proc = BC.Procedure(candidates=("naive", "weekday_mean"), horizon=14)
    o = pd.Timestamp("2024-06-01")                            # avant toute origine
    assert BC.select(ct, o, proc) == BC.select(BC._by_origin(ct), o, proc, sorted_by_origin=True)
    assert BC.select(ct, o, proc)["selection"] == "selection_par_defaut"


def test_single_candidate_restricted_join_equals_reference():
    """Chemin de production (un candidat) : ne joindre que h = 1 … 7 ne change aucune sélection."""
    ct = _ct()
    ct = ct[ct["model"] == "naive"]
    proc = BC.Procedure(candidates=("naive",), horizon=14)
    short = BC._by_origin(ct[(ct["h"] >= 1) & (ct["h"] <= 7)])
    for o in pd.date_range("2025-01-05", periods=70, freq="D"):
        assert BC.select(ct, o, proc) == BC.select(short, o, proc, sorted_by_origin=True), o
