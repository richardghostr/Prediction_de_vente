"""L00 — règles métier ([A] caractérisation, [B] non-régression, [C] défaut connu)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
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


def test_b_returns_are_kept_as_a_separate_measure():
    """ING-07 corrigé (L04) : ventes brutes (cible « quantity », contrat : quantity_sold) et lignes
    négatives à part (« quantity_returned ») ; rien n'est soustrait ni écarté."""
    raw = pd.DataFrame({"date": days(200) + [days(200)[5]], "p": "A", "q": [10] * 200 + [-4]})
    df, rep = ing.normalize(raw, MAP)
    assert {"quantity", "quantity_returned"} <= set(df.columns)
    d5 = df.set_index("date").loc[pd.Timestamp(days(200)[5])]
    assert d5["quantity"] == 10 and d5["quantity_returned"] == 4
    assert rep["stats"]["target"] == "quantity_sold"


# --- Jours absents, zéros explicites, ruptures -----------------------------
def test_b_explicit_zero_is_kept_and_absent_day_unknown_when_asked():
    """[B] Avec missing_days='unknown', un zéro écrit reste 0 et un jour absent reste inconnu."""
    d = days(200)
    raw = pd.DataFrame({"date": d[::2], "p": "A", "q": ([5, 0] * 50)})
    df, _ = ing.normalize(raw, MAP, missing_days="unknown")
    s = df.set_index("date")["quantity"]
    assert s.loc[pd.Timestamp(d[2])] == 0                # zéro écrit (2e ligne du fichier)
    assert np.isnan(s.loc[pd.Timestamp(d[1])])           # jour absent


def test_b_zero_policy_remains_available_when_chosen():
    """[B] « Zéro vente » reste possible si l'utilisateur le choisit (ou si l'espace l'avait choisi avant
    L04) : le jour est alors marqué « imputed », jamais confondu avec un zéro écrit."""
    d = days(200)
    df, rep = ing.normalize(pd.DataFrame({"date": d[::2], "p": "A", "q": 5}), MAP, missing_days="zero")
    assert _day(df, 1) == 0 and df["day_status"].iloc[1] == "imputed"
    assert any("comptés comme zéro vente" in n for n in rep["notes"])


def test_b_absent_day_is_unknown_by_default():
    """ING-08 corrigé (L04, décision 03) : un jour absent est inconnu par défaut, avec son statut."""
    d = days(200)
    df, _ = ing.normalize(pd.DataFrame({"date": d[::2], "p": "A", "q": 5}), MAP)
    assert np.isnan(_day(df, 1)) and df["day_status"].iloc[1] == "unknown"
    assert df["day_status"].iloc[0] == "observed"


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


def test_b_single_store_without_column_uses_reserved_implicit_id():
    """[B] Sans colonne magasin : identifiant réservé `__single__` (décision 01, L04), annoncé et tracé."""
    df, rep = ing.normalize(pd.DataFrame({"date": days(150), "p": "A", "q": 1}), MAP)
    assert df["store_id"].unique().tolist() == [ing.SINGLE_STORE] == ["__single__"]
    assert any("magasin unique" in n for n in rep["notes"])
    assert any(a["rule_id"] == "identifiers.implicit_store" for a in rep["data_quality"]["anomalies"])


def test_b_implicit_store_cannot_collide_with_a_real_store():
    """ING-25 corrigé (L04) : un vrai magasin « MAGASIN » reste « MAGASIN » ; le code réservé
    `__single__` écrit dans un fichier part en quarantaine."""
    a, _ = ing.normalize(pd.DataFrame({"date": days(150), "p": "A", "q": 1}), MAP)
    b, _ = ing.normalize(pd.DataFrame({"date": days(150), "m": "MAGASIN", "p": "A", "q": 1}),
                         {**MAP, "store_id": "m"})
    assert a["store_id"].iloc[0] != b["store_id"].iloc[0]
    raw = pd.DataFrame({"date": days(150) + [days(150)[3]], "m": ["S1"] * 150 + ["__single__"], "p": "A", "q": 1})
    with pytest.raises(ing.QualityDecisionRequired, match="quarantaine"):
        ing.normalize(raw, {**MAP, "store_id": "m"})


def test_b_weekly_data_is_refused():
    w = pd.date_range("2023-01-02", periods=60, freq="7D").strftime("%Y-%m-%d")
    with pytest.raises(DataValidationError, match="hebdomadaires"):
        ing.normalize(pd.DataFrame({"date": w, "p": "A", "q": 5}), MAP)


def test_b_test_marker_only_drops_lines_where_it_describes_the_order():
    """ING-27 (M03-L04) : « TEST » dans une colonne de statut = commande de test (écartée par défaut, tracé) ;
    ailleurs (ex. un nom de client), c'est une vraie valeur, conservée par défaut."""
    d = days(150)
    raw = pd.DataFrame({"date": d, "p": "A", "q": 2, "statut": ["TEST" if i == 5 else "OK" for i in range(150)],
                        "client": ["Test" if i == 9 else "Dupont" for i in range(150)]})
    out, rep = ing.normalize(raw, {"date": "date", "product_id": "p", "quantity": "q"}, "zero")
    rules = {a["rule_id"]: a for a in rep["data_quality"]["anomalies"]}
    assert rules["lines.test_orders"]["default"] == "exclude"
    assert rules["lines.test_value_elsewhere"]["default"] == "keep"
    assert out["quantity"].sum() == 2 * 149                      # seule la ligne « statut = TEST » est écartée
    assert rep["stats"]["rows_excluded"] == 1
