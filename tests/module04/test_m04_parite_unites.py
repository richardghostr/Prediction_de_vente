"""M04 (mission du 26/12/2026) : parité des unités entre le backtest et la production (ML-53).

Même produit P1 dans deux magasins établis (S1 niveau 2, S2 niveau 40) ; un magasin S4 sans aucun jour observé
avant l'origine (repli « même produit » obligatoire). À origine, historique et métadonnées de version identiques,
le chemin de validation (`backtest`) et le chemin de production (`predict.forecast`, modèle rechargé comme en
production) doivent rendre la même prévision ou la même abstention, avec le même motif — et appliquer la règle
d'unité de ML-49 (même unité seulement ; unité inconnue jamais empruntée à une unité déclarée).

Modèle construit par `registry.make_model` (chemin normal d'entraînement), métadonnées lues dans `labels.json`
de la version (à côté de `pipeline.yaml`), modèle sérialisé puis rechargé (`save_model` / `load_model`).
Données synthétiques ; reproduction en xfail strict au 9b5b9f2 (code d'avant correction), non-régression ensuite.
"""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import write_config

ORIGIN = "2024-03-31"
H = 7


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", "2024-04-07")
    rows = [pd.DataFrame({"date": dates, "store_id": s, "product_id": "P1", "quantity": lv, "price": 10.0,
                          "on_promo": 0.0}) for s, lv in (("S1", 2.0), ("S2", 40.0))]
    q = np.where(dates > pd.Timestamp(ORIGIN), 5.0, np.nan)           # S4 : aucun jour observé avant l'origine
    rows.append(pd.DataFrame({"date": dates, "store_id": "S4", "product_id": "P1", "quantity": q, "price": 10.0,
                              "on_promo": 0.0}))
    return pd.concat(rows, ignore_index=True)


def _env(tmp_path, units):
    """`units` : {magasin: unité} écrit dans labels.json (None : version sans colonne d'unité)."""
    from src.config import load_config
    path = write_config(tmp_path, data={
        "original_dir": str(tmp_path / "original"), "sources_dir": str(tmp_path / "sources"),
        "files": {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"},
        "date_col": "date", "series_cols": ["store_id", "product_id"], "target": "quantity",
        "known_future": ["price", "on_promo"], "excluded_series": []})
    if units is not None:
        doc = {"units": {"unit_column": "Unité", "currency_column": None,
                         "series": [{"store_id": s, "product_id": "P1", "unit": u} for s, u in units.items()]}}
        (tmp_path / "labels.json").write_text(json.dumps(doc), encoding="utf-8")
    return load_config(path)


def _both_paths(tmp_path, units, old_run=False):
    from src.evaluation.backtest import backtest
    from src.features.build import FeatureSpec
    from src.inference import predict
    from src.models.registry import load_model, make_model, save_model
    cfg = _env(tmp_path, units)
    panel = _panel()
    model = make_model("weekday_mean", cfg).fit(panel[panel["date"] <= ORIGIN])
    if old_run:                                   # modèle sérialisé avant la correction : aucun attribut d'unités
        model.__dict__.pop("series_units", None)
    save_model(model, tmp_path / "m.pkl")
    model = load_model(tmp_path / "m.pkl")        # comme en production
    spec = FeatureSpec.from_config(cfg)
    bt = backtest(model, panel, [pd.Timestamp(ORIGIN)], H, panel["date"].max(), spec)
    b = bt[bt["store_id"].astype(str) == "S4"].sort_values("date")
    run = {"run_id": "parite", "selected": "weekday_mean",
           "spec": {"horizon": H, "lags": [7, 14], "windows": [7]}, "series": [],
           "production_trained_through": ORIGIN}
    res = predict.forecast(panel[panel["date"] <= ORIGIN], H, cfg=cfg, model=model, run=run)
    per = res.per_series
    rows = (per["store_id"].astype(str) == "S4").to_numpy()
    trace = model.last_fallback
    if rows.any():
        f_pred = per.loc[rows, "quantity_pred"].to_numpy(float)
        f_trace = trace.loc[per.index[rows]]
    else:                       # abstention : série retirée du résultat et déclarée (ML-05), jamais un 0 inventé
        assert len(res.model_info["abstained_series"]) == 1
        assert "S4" in res.model_info["abstained_series"][0]
        f_trace = trace.loc[~trace.index.isin(per.index)]
        f_pred = np.full(len(f_trace), np.nan)
    return b, f_pred, f_trace


def _assert_parity(b, f_pred, f_trace):
    assert len(b) == H and len(f_pred) == H
    np.testing.assert_array_equal(np.isnan(b["y_pred"].to_numpy(float)), np.isnan(f_pred))
    np.testing.assert_allclose(b["y_pred"].to_numpy(float), f_pred, equal_nan=True)
    assert list(b["fallback_method"]) == list(f_trace["fallback_method"])
    assert list(b["fallback_motif"]) == list(f_trace["fallback_motif"])


def test_identical_units_same_median_on_both_paths(tmp_path):
    from src.forecasting import fallback as fb
    b, f_pred, f_trace = _both_paths(tmp_path, {"S1": "kg", "S2": "kg", "S4": "kg"})
    _assert_parity(b, f_pred, f_trace)
    assert np.allclose(f_pred, 21.0) and set(b["fallback_method"]) == {fb.SAME_PRODUCT}


@pytest.mark.parametrize("units,expected", [
    ({"S1": "kg", "S2": "pièce", "S4": "kg"}, "même_unité"),          # n'emprunte que S1 (kg)
    ({"S1": "pièce", "S2": "pièce", "S4": "kg"}, "incompatible"),      # aucune série de même unité
    ({"S1": "kg", "S2": "kg"}, "inconnue"),                            # unité de S4 inconnue dans la version
])
def test_ml53_unit_rule_applies_identically_on_the_normal_path(tmp_path, units, expected):
    from src.forecasting import fallback as fb
    b, f_pred, f_trace = _both_paths(tmp_path, units)
    _assert_parity(b, f_pred, f_trace)
    if expected == "même_unité":
        assert np.allclose(f_pred, 2.0) and set(b["fallback_method"]) == {fb.SAME_PRODUCT}
    else:
        assert np.isnan(f_pred).all() and set(b["fallback_method"]) == {fb.ABSTAIN}
        word = "autre unité" if expected == "incompatible" else "unité du produit inconnue"
        assert all(word in m for m in b["fallback_motif"])


def test_old_run_without_unit_metadata_keeps_previous_behaviour_on_both_paths(tmp_path):
    from src.forecasting import fallback as fb
    b, f_pred, f_trace = _both_paths(tmp_path, {"S1": "kg", "S2": "pièce", "S4": "kg"}, old_run=True)
    _assert_parity(b, f_pred, f_trace)
    assert np.allclose(f_pred, 21.0) and set(b["fallback_method"]) == {fb.SAME_PRODUCT}


def test_space_without_unit_column_keeps_previous_behaviour(tmp_path):
    b, f_pred, f_trace = _both_paths(tmp_path, None)
    _assert_parity(b, f_pred, f_trace)
    assert np.allclose(f_pred, 21.0)
