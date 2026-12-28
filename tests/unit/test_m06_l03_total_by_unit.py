"""M06-L03 : total par unité du tableau de bord (extension en lecture seule, D-M06-33).

Avec plusieurs unités, aucun total commun n'est publié (ML-43) ; le serveur publie un total PAR UNITÉ, calculé
comme le total unique mais restreint aux séries prévues de cette unité. Vérifié sans entraînement : le calcul de
la courbe est remplacé par un relevé des séries reçues.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.serve import service


def _ctx():
    return SimpleNamespace(cfg=SimpleNamespace(data=SimpleNamespace(series_cols=["store_id", "product_id"])))


def test_each_unit_receives_only_its_own_series(monkeypatch):
    ctx = _ctx()
    dates = pd.date_range("2025-08-01", periods=5)
    h = pd.concat([pd.DataFrame({"date": dates, "store_id": s, "product_id": p, "quantity": q})
                   for s, p, q in (("M1", "KG", 2.5), ("M1", "PIECE", 3.0), ("M2", "PIECE", 4.0),
                                   ("M1", "SANS", 1.0), ("M2", "ABST", 9.0))], ignore_index=True)
    fut = pd.date_range("2025-08-06", periods=2)
    per = pd.concat([pd.DataFrame({"date": fut, "store_id": s, "product_id": p, "pred": v, "h": [1, 2], "unit": u})
                     for s, p, v, u in (("M1", "KG", 2.0, "kg"), ("M1", "PIECE", 3.0, "piece"),
                                        ("M2", "PIECE", 5.0, "piece"), ("M1", "SANS", 1.0, np.nan))],
                    ignore_index=True)                     # M2 / ABST : en abstention, aucune prévision
    per["series_key"] = service._key(per, ctx.cfg)
    seen = {}

    def fake(ctx_, hh, pp, info, last):
        u = str(pp["unit"].iloc[0])
        seen[u] = {"hist": set(service._key(hh, ctx_.cfg)), "pred": float(pp["pred"].sum())}
        return {"history": [], "forecast": []}

    monkeypatch.setattr(service, "_total_chart", fake)
    out = service._total_by_unit(ctx, h, per, {}, dates[-1])
    assert set(out) == {"kg", "piece", "inconnue"}
    keys = lambda *pairs: set(service._key(pd.DataFrame(pairs, columns=["store_id", "product_id"]), ctx.cfg))
    assert seen["kg"]["hist"] == keys(("M1", "KG"))
    assert seen["piece"]["hist"] == keys(("M1", "PIECE"), ("M2", "PIECE"))
    assert seen["inconnue"]["hist"] == keys(("M1", "SANS"))     # unité absente : jamais rangée dans une unité déclarée
    assert all("ABST" not in k for v in seen.values() for k in v["hist"])  # série sans prévision : exclue
    assert seen["piece"]["pred"] == 16.0 and seen["kg"]["pred"] == 4.0
