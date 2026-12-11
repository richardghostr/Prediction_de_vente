"""Import guidé d'un historique d'entreprise : correspondance, normalisation, découpage, stock."""
import numpy as np
import pandas as pd
import pytest

from src.data.load import DataValidationError, censor_stockouts
from src.workspace.ingest import MIN_DAYS, normalize, plan_splits, suggest_mapping
from src.workspace.store import create_workspace, list_workspaces, slugify

MAP = {"date": "Date", "product_id": "Article", "quantity": "Qté", "store_id": "Magasin",
       "price": "Prix", "on_promo": "Promo", "stock": None}


def _raw(days=200, **cols):
    d = pd.date_range("2024-01-01", periods=days).strftime("%d/%m/%Y")
    base = {"Date": d, "Magasin": "M1", "Article": "A1", "Qté": "3", "Prix": "2,50", "Promo": "non"}
    base.update(cols)
    return pd.DataFrame(base)


def test_mapping_recognises_french_and_favorita_headers():
    m = suggest_mapping(["Date", "Magasin", "Article", "Qté", "Prix", "Promo"])
    assert m == {**MAP}
    fav = suggest_mapping(["id", "date", "store_nbr", "family", "sales", "onpromotion"])
    assert fav["store_id"] == "store_nbr" and fav["product_id"] == "family" and fav["quantity"] == "sales"
    assert fav["on_promo"] == "onpromotion" and fav["price"] is None


def test_normalize_parses_french_formats():
    df, rep = normalize(_raw(), MAP)
    assert df["date"].min() == pd.Timestamp("2024-01-01") and df["quantity"].eq(3).all()
    assert df["price"].eq(2.5).all() and df["on_promo"].eq(0).all()
    assert rep["stats"]["n_series"] == 1 and rep["stats"]["days"] == 200


def test_ticket_lines_are_aggregated_with_weighted_price():
    raw = pd.concat([_raw(days=150), _raw(days=1, **{"Qté": "1", "Prix": "4"})])
    df, rep = normalize(raw, MAP)
    first = df.iloc[0]
    assert first["quantity"] == 4 and first["price"] == pytest.approx((3 * 2.5 + 4) / 4)
    assert any("agrégée" in n for n in rep["notes"])


def test_negative_daily_total_becomes_unknown():
    raw = _raw(days=150)
    raw.loc[5, "Qté"] = "-2"
    df, rep = normalize(raw, MAP)
    assert np.isnan(df.loc[5, "quantity"]) and any("négatif" in n for n in rep["notes"])


@pytest.mark.parametrize("mode,expected", [("zero", 0.0), ("unknown", None)])
def test_missing_days_follow_user_choice(mode, expected):
    raw = _raw(days=150).drop(index=[10, 11])
    df, rep = normalize(raw, MAP, missing_days=mode)
    gap = df[df["date"].isin(pd.to_datetime(["2024-01-11", "2024-01-12"]))]["quantity"]
    assert len(gap) == 2
    assert (gap == 0).all() if expected == 0.0 else gap.isna().all()
    assert df["price"].notna().all()


def test_single_store_file_gets_default_store():
    raw = _raw(days=150).drop(columns="Magasin")
    df, rep = normalize(raw, {**MAP, "store_id": None})
    assert (df["store_id"] == "MAGASIN").all() and any("magasin unique" in n for n in rep["notes"])


def test_weekly_data_is_refused():
    raw = _raw(days=60)
    raw["Date"] = pd.date_range("2024-01-01", periods=60, freq="7D").strftime("%d/%m/%Y")
    with pytest.raises(DataValidationError, match="hebdomadaires"):
        normalize(raw, MAP)


def test_missing_required_field_is_refused():
    with pytest.raises(DataValidationError, match="obligatoires"):
        normalize(_raw(), {**MAP, "quantity": None})


@pytest.mark.parametrize("days,profile,val", [(1000, "long", 91), (500, "moyen", 56), (200, "court", 28)])
def test_split_profiles(days, profile, val):
    end = pd.Timestamp("2025-12-31")
    plan = plan_splits(end - pd.Timedelta(days=days - 1), end)
    assert plan["profile"].startswith(profile)
    v0, v1 = map(pd.Timestamp, plan["validation"])
    t0, t1 = map(pd.Timestamp, plan["test"])
    assert (v1 - v0).days + 1 == val and t1 == end
    assert pd.Timestamp(plan["train"][1]) + pd.Timedelta(days=1) == v0 and v1 + pd.Timedelta(days=1) == t0


def test_too_short_history_is_refused():
    end = pd.Timestamp("2025-12-31")
    with pytest.raises(DataValidationError, match="au moins"):
        plan_splits(end - pd.Timedelta(days=MIN_DAYS - 2), end)


def test_stockout_days_are_censored(cfg):
    from dataclasses import replace
    c = replace(cfg, data=replace(cfg.data, stock_col="stock"))
    df = pd.DataFrame({"quantity": [5.0, 0.0, 2.0, np.nan], "stock": [10, 0, -1, 0]})
    out, n = censor_stockouts(df, c)
    assert n == 2 and out["quantity"].tolist()[:1] == [5.0] and out["quantity"].iloc[1:].isna().all()
    assert censor_stockouts(df, cfg)[1] == 0          # sans colonne de stock configurée : rien


def test_workspaces_are_isolated():
    a, b = create_workspace("Épicerie du Coin"), create_workspace("Épicerie du Coin")
    assert a.slug == "epicerie-du-coin" and b.slug == "epicerie-du-coin-2" and a.path != b.path
    assert {w.slug for w in list_workspaces()} >= {a.slug, b.slug}
    assert slugify("  ") == "espace"
