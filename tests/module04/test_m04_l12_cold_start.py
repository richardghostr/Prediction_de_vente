"""M04-L12 : démarrage à froid — cas métier du repli (`src/forecasting/fallback.py`), non-régressions.

Données synthétiques ; chaque test isole une règle : information à l'origine seulement, jour inconnu jamais
compté comme une vente nulle, zéro justifié conservé, jamais d'emprunt à un autre produit, médiane du même
produit dans les autres magasins, abstention motivée sinon.
"""
import numpy as np
import pandas as pd

COLS = ["store_id", "product_id"]
ORIGIN = pd.Timestamp("2026-04-25")


def _series(store, product, level, days=56, start=None, nan_days=0, unit=None):
    d = pd.date_range(start or ORIGIN - pd.Timedelta(days=days - 1), periods=days, freq="D")
    q = np.full(len(d), float(level))
    if nan_days:
        q[:nan_days] = np.nan
    df = pd.DataFrame({"date": d, "store_id": store, "product_id": product, "quantity": q})
    if unit is not None:
        df["unit"] = unit
    return df


def _future(store, product):
    return pd.DataFrame({"date": pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=7, freq="D"),
                         "store_id": store, "product_id": product})


def _resolve(hist, fut):
    from src.forecasting import fallback as fb
    return fb.resolve(hist, fut, np.ones(len(fut), bool), COLS, "date", "quantity", "série sans historique")


def test_new_product_never_borrows_another_product_of_the_same_store():
    from src.forecasting import fallback as fb
    hist = pd.concat([_series("S1", "P1", 30.0), _series("S1", "P2", 12.0)])
    pred, trace = _resolve(hist, _future("S1", "P9"))
    assert pred.isna().all()
    assert (trace["fallback_method"] == fb.ABSTAIN).all()
    assert "aucune série du même produit" in trace["fallback_motif"].iloc[0]


def test_same_product_median_of_other_stores():
    from src.forecasting import fallback as fb
    hist = pd.concat([_series("S1", "P1", 10.0), _series("S2", "P1", 20.0), _series("S3", "P1", 60.0)])
    pred, trace = _resolve(hist, _future("S4", "P1"))
    assert np.allclose(pred.to_numpy(float), 20.0)
    assert (trace["fallback_method"] == fb.SAME_PRODUCT).all()
    assert "3 série(s)" in trace["fallback_source"].iloc[0]


def test_only_information_available_at_the_origin_is_read():
    from src.forecasting import fallback as fb
    # le même produit n'est vendu ailleurs qu'APRÈS l'origine : rien à emprunter
    late = _series("S2", "P1", 50.0, days=14, start=ORIGIN + pd.Timedelta(days=1))
    pred, trace = _resolve(late, _future("S1", "P1"))
    assert pred.isna().all() and (trace["fallback_method"] == fb.ABSTAIN).all()


def test_unknown_days_are_never_counted_as_zero_sales():
    from src.forecasting import fallback as fb
    # 56 jours dont 40 inconnus : 16 jours observés à 9 → niveau 9, pas 9 × 16 / 56
    hist = _series("S1", "P1", 9.0, nan_days=40)
    pred, trace = _resolve(hist, _future("S1", "P1"))
    assert np.allclose(pred.to_numpy(float), 9.0) and (trace["fallback_method"] == fb.OWN).all()
    # 5 jours observés seulement (< MIN_OBSERVED) : pas de niveau propre, abstention
    few = _series("S1", "P1", 9.0, nan_days=56 - (fb.MIN_OBSERVED - 2))
    pred2, trace2 = _resolve(few, _future("S1", "P1"))
    assert pred2.isna().all() and (trace2["fallback_method"] == fb.ABSTAIN).all()


def test_a_justified_zero_stays_zero():
    from src.forecasting import fallback as fb
    hist = _series("S1", "P1", 0.0)                       # série observée qui ne vend pas
    pred, trace = _resolve(hist, _future("S1", "P1"))
    assert np.allclose(pred.to_numpy(float), 0.0) and (trace["fallback_method"] == fb.OWN).all()


def test_store_without_comparable_and_declared_units_abstains_with_motif():
    from src.forecasting import fallback as fb
    hist = pd.concat([_series("S1", "P1", 10.0, unit="kg"), _series("S2", "P1", 20.0, unit="kg")])
    fut = _future("S3", "P1").assign(unit="pièce")
    pred, trace = _resolve(hist, fut)
    assert pred.isna().all() and (trace["fallback_method"] == fb.ABSTAIN).all()
    assert "autre unité" in trace["fallback_motif"].iloc[0]


def test_recent_store_uses_its_own_observed_days_once_it_has_a_week():
    from src.forecasting import fallback as fb
    hist = pd.concat([_series("S1", "P1", 100.0), _series("S2", "P1", 4.0, days=10)])   # magasin ouvert il y a 10 j
    pred, trace = _resolve(hist, _future("S2", "P1"))
    # son propre niveau (4), jamais celui d'un magasin établi de volume très différent (100)
    assert np.allclose(pred.to_numpy(float), 4.0) and (trace["fallback_method"] == fb.OWN).all()
    assert "10 jour(s)" in trace["fallback_source"].iloc[0]
