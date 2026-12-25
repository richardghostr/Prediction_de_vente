"""M04-L12 : défauts constatés à l'audit de robustesse (démarrage à froid), reproduits sur le code avant correction.

Xfail stricts au commit 8e250c1 (reproduction), réussis après correction : non-régressions.
"""
import numpy as np
import pandas as pd

COLS = ["store_id", "product_id"]


def _hist(units):
    """Historique de 8 semaines : le produit P1 vendu dans S1 et S2 (unités `units`), nouveau dans S3."""
    d = pd.date_range("2026-03-01", periods=56, freq="D")
    rows = []
    for store, (level, unit) in {"S1": (2.0, units[0]), "S2": (40.0, units[1])}.items():
        rows += [{"date": x, "store_id": store, "product_id": "P1", "quantity": level, "unit": unit} for x in d]
    return pd.DataFrame(rows)


def _future(unit):
    return pd.DataFrame({"date": pd.date_range("2026-04-26", periods=7, freq="D"), "store_id": "S3",
                         "product_id": "P1", "unit": unit})


def _resolve(hist, fut):
    from src.forecasting import fallback as fb
    return fb.resolve(hist, fut, np.ones(len(fut), bool), COLS, "date", "quantity", "série sans historique")


# --- ML-49 : repli « même produit » sans contrôle des unités ---------------------------------------------------
def test_ml49_same_product_fallback_only_borrows_the_same_unit():
    pred, trace = _resolve(_hist(("kg", "pièce")), _future("kg"))
    assert np.allclose(pred.to_numpy(float), 2.0)                       # seule la série en kg est empruntée
    assert "1 série" in trace["fallback_source"].iloc[0]


def test_ml49_unknown_unit_never_borrows_a_declared_unit():
    from src.forecasting import fallback as fb
    pred, trace = _resolve(_hist(("kg", "pièce")), _future("inconnue"))
    assert pred.isna().all() and (trace["fallback_method"] == fb.ABSTAIN).all()
    assert "unité" in trace["fallback_motif"].iloc[0]


def test_ml49_same_unit_and_spaces_without_units_keep_the_median():
    pred, _ = _resolve(_hist(("kg", "kg")), _future("kg"))
    assert np.allclose(pred.to_numpy(float), 21.0)
    pred, _ = _resolve(_hist(("kg", "kg")).drop(columns="unit"), _future("kg").drop(columns="unit"))
    assert np.allclose(pred.to_numpy(float), 21.0)                      # espace sans unités : comportement inchangé
