"""Reconnaissance des colonnes : chaque entreprise nomme ses colonnes à sa façon."""
import numpy as np
import pandas as pd
import pytest

from src.workspace.assemble import guess_columns, guess_columns_scored

N = 60
RNG = np.random.default_rng(0)
DATES = pd.date_range("2024-01-01", periods=N).strftime("%d/%m/%Y").tolist()
CODES = [f"A{i % 7:03d}" for i in range(N)]
NAMES = [f"Produit numero {i % 7}" for i in range(N)]
QTY = RNG.integers(1, 20, N).tolist()
PRICE = np.round(RNG.uniform(0.5, 9.9, N), 2).tolist()
SHOPS = [["Lyon", "Paris"][i % 2] for i in range(N)]


@pytest.mark.parametrize("cols, expected", [
    # même information, cinq façons de nommer
    ({"Date vente": DATES, "ID produit": CODES, "Qté vendue": QTY, "PU TTC": PRICE},
     {"date": "Date vente", "product_id": "ID produit", "quantity": "Qté vendue", "price": "PU TTC"}),
    ({"InvoiceDate": DATES, "Invoice": list(range(N)), "StockCode": CODES, "Description": NAMES,
      "Quantity": QTY, "Price": PRICE, "Customer ID": list(range(N)), "Country": ["UK"] * N},
     {"date": "InvoiceDate", "product_id": "StockCode", "product_label": "Description", "quantity": "Quantity",
      "price": "Price"}),
    ({"fecha": DATES, "tienda": SHOPS, "codigo_producto": CODES, "cantidad": QTY},
     {"date": "fecha", "store_id": "tienda", "product_id": "codigo_producto", "quantity": "cantidad"}),
    ({"IdProduit": CODES, "DateJour": DATES, "QteVendue": QTY, "CodeMagasin": SHOPS, "LibelleArticle": NAMES},
     {"product_id": "IdProduit", "date": "DateJour", "quantity": "QteVendue", "store_id": "CodeMagasin",
      "product_label": "LibelleArticle"}),
    ({"Jour": DATES, "Réf. art.": CODES, "Désig.": NAMES, "Quantitée": QTY, "Prix unitaire": PRICE},
     {"date": "Jour", "product_id": "Réf. art.", "product_label": "Désig.", "quantity": "Quantitée",
      "price": "Prix unitaire"}),
])
def test_headers_are_recognised_whatever_the_naming(cols, expected):
    g = guess_columns(pd.DataFrame(cols))
    assert {k: g[k] for k in expected} == expected


def test_sale_id_is_not_taken_for_a_product():
    """« ID vente » est un numéro de ticket : le produit est « Article », même placé après."""
    g = guess_columns(pd.DataFrame({"ID vente": [f"T{i}" for i in range(N)], "Date": DATES,
                                    "Article": CODES, "Quantité": QTY}))
    assert g["product_id"] == "Article" and g["quantity"] == "Quantité"


def test_content_vetoes_a_misleading_name():
    g = guess_columns(pd.DataFrame({"Date": DATES, "Produit": CODES, "Quantité": QTY, "Prix": DATES}))
    assert g["price"] is None


def test_content_alone_when_names_say_nothing():
    g, conf = guess_columns_scored(pd.DataFrame({"A": DATES, "B": CODES, "C": QTY}))
    assert (g["date"], g["product_id"], g["quantity"]) == ("A", "B", "C")
    assert max(conf["date"], conf["product_id"], conf["quantity"]) < 0.5      # affiché « à vérifier »


def test_confidence_is_high_for_clear_names():
    _, conf = guess_columns_scored(pd.DataFrame({"Date": DATES, "Code article": CODES, "Quantité": QTY}))
    assert min(conf["date"], conf["product_id"], conf["quantity"]) >= 0.75


def test_company_memory_wins():
    """Une correction de l'entreprise (« Mesure » = quantité vendue) prime ensuite."""
    df = pd.DataFrame({"Date": DATES, "Article": CODES, "Mesure": PRICE})
    assert guess_columns(df)["quantity"] is None
    g, conf = guess_columns_scored(df, {"mesure": "quantity"})
    assert g["quantity"] == "Mesure" and conf["quantity"] == 1.0
