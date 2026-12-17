"""L00 — règles métier ([A] caractérisation, [B] non-régression, [C] défaut connu)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from m03_defects import known_defect
from m03_synth import days

from src.data.load import DataValidationError
from src.workspace import assemble as asm
from src.workspace import ingest as ing

MAP = {"date": "date", "product_id": "p", "quantity": "q"}


def _day(df, i, n=200):
    return df.set_index("date").loc[pd.Timestamp(days(n)[i]), "quantity"]


# --- Montant / quantité ---------------------------------------------------
def test_b_explicit_quantity_column_wins_over_amount_columns():
    f = pd.DataFrame({"Date": days(100), "Article": "A", "Montant TTC": ["12,50"] * 100, "Qté": ["2"] * 100})
    g, _ = asm.guess_columns_scored(f, {})
    assert g.get("quantity") == "Qté"


@known_defect("ING-02", "chemin multi-fichiers : « Sales » retenu sans question (confiance 0,88)")
def test_c_multi_file_revenue_only_asks_a_question():
    sales = pd.DataFrame({"Order Date": days(200), "Product ID": "FUR-1",
                          "Sales": [f"{x:.2f}" for x in np.random.default_rng(0).uniform(10, 900, 200)]})
    cat = pd.DataFrame({"Product ID": ["FUR-1"], "Product Name": ["Chaise"]})
    _, rep = asm.assemble([asm.Table("t0", "orders.csv", sales), asm.Table("t1", "products.csv", cat)])
    assert rep["tables"][0]["used"].get("quantity") != "Sales" or rep["questions"]


# --- Retours / annulations -------------------------------------------------
def test_b_cancelled_orders_are_removed_and_reported():
    raw = pd.DataFrame({"id": range(400), "date": np.repeat(days(200), 2), "p": "A", "q": [2, 3] * 200,
                        "statut": ["ok", "annulé"] * 200})
    df, rep = ing.normalize(raw, MAP)
    assert df["quantity"].sum() == 2 * 200
    assert any("annulées" in n for n in rep["notes"])


@known_defect("ING-07", "quantités brutes et retours non conservés séparément")
def test_c_returns_are_kept_as_a_separate_measure():
    raw = pd.DataFrame({"date": days(200) + [days(200)[5]], "p": "A", "q": [10] * 200 + [-4]})
    df, _ = ing.normalize(raw, MAP)
    assert {"quantity_sold", "quantity_returned"} <= set(df.columns)


# --- Jours absents, zéros explicites, ruptures -----------------------------
def test_b_explicit_zero_is_kept_and_absent_day_unknown_when_asked():
    """[B] Avec missing_days='unknown', un zéro écrit reste 0 et un jour absent reste inconnu."""
    d = days(200)
    raw = pd.DataFrame({"date": d[::2], "p": "A", "q": ([5, 0] * 50)})
    df, _ = ing.normalize(raw, MAP, missing_days="unknown")
    s = df.set_index("date")["quantity"]
    assert s.loc[pd.Timestamp(d[2])] == 0                # zéro écrit (2e ligne du fichier)
    assert np.isnan(s.loc[pd.Timestamp(d[1])])           # jour absent


def test_a_default_missing_days_policy_is_zero():
    """[A] Défaut actuel : jours absents = zéro vente (décision 03 : deviendra « inconnu », lot L04)."""
    d = days(200)
    df, rep = ing.normalize(pd.DataFrame({"date": d[::2], "p": "A", "q": 5}), MAP)
    assert _day(df, 1) == 0
    assert any("comptés comme zéro vente" in n for n in rep["notes"])


@known_defect("ING-08", "défaut « zéro » au lieu de « inconnu » (décision 03)")
def test_c_absent_day_is_unknown_by_default():
    d = days(200)
    df, _ = ing.normalize(pd.DataFrame({"date": d[::2], "p": "A", "q": 5}), MAP)
    assert np.isnan(_day(df, 1))


def test_b_stockout_days_are_counted():
    raw = pd.DataFrame({"date": days(150), "p": "A", "q": [3] * 140 + [0] * 10, "s": [5] * 140 + [0] * 10})
    _, rep = ing.normalize(raw, {**MAP, "stock": "s"})
    assert rep["stats"]["stockout_days"] == 10


# --- Doublons --------------------------------------------------------------
def test_b_exact_duplicates_with_line_id_counted_once():
    raw = pd.DataFrame({"id": list(range(200)) * 2, "date": days(200) * 2, "p": "A", "q": 2})
    df, rep = ing.normalize(raw, MAP)
    assert df["quantity"].sum() == 400
    assert any("en double" in n for n in rep["notes"])


def test_b_identical_legitimate_transactions_without_line_id_are_kept():
    raw = pd.DataFrame({"date": np.repeat(days(200), 2), "p": "A", "q": 2})
    df, _ = ing.normalize(raw, MAP)
    assert df["quantity"].sum() == 800


# --- Données agrégées, mono-magasin ---------------------------------------
def test_a_history_without_product_is_refused_with_explanation():
    """[A] Sans colonne produit : refus explicite (décision 10 : ingestion agrégée à venir, sur
    confirmation, avec niveau d'agrégation déclaré — jamais de désagrégation)."""
    raw = pd.DataFrame({"date": days(150), "total": 50})
    with pytest.raises(DataValidationError, match="Produit"):
        ing.normalize(raw, {"date": "date", "product_id": None, "quantity": "total"})


def test_a_single_store_without_column_uses_implicit_label():
    """[A] Sans colonne magasin : libellé « MAGASIN », annoncé dans les notes. Décision 01 : identifiant
    réservé `__single__` + caractère implicite tracé (lots L01 pour le contrat, L04/L09 pour l'import)."""
    df, rep = ing.normalize(pd.DataFrame({"date": days(150), "p": "A", "q": 1}), MAP)
    assert df["store_id"].unique().tolist() == [ing.SINGLE_STORE] == ["MAGASIN"]
    assert any("magasin unique" in n for n in rep["notes"])


@known_defect("ING-25", "un vrai magasin nommé « MAGASIN » est indiscernable du magasin implicite")
def test_c_implicit_store_cannot_collide_with_a_real_store():
    a, _ = ing.normalize(pd.DataFrame({"date": days(150), "p": "A", "q": 1}), MAP)
    b, _ = ing.normalize(pd.DataFrame({"date": days(150), "m": "MAGASIN", "p": "A", "q": 1}),
                         {**MAP, "store_id": "m"})
    assert a["store_id"].iloc[0] != b["store_id"].iloc[0]


def test_b_weekly_data_is_refused():
    w = pd.date_range("2023-01-02", periods=60, freq="7D").strftime("%Y-%m-%d")
    with pytest.raises(DataValidationError, match="hebdomadaires"):
        ing.normalize(pd.DataFrame({"date": w, "p": "A", "q": 5}), MAP)
