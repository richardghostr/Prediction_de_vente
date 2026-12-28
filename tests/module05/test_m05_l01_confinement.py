"""M05-L01, partie A : confinement de STK-05, STK-06, STK-09 et STK-10.

Seuls les textes, l'API et le remplissage de fichiers changent ; aucun calcul du moteur M04. Les valeurs
attendues sont calculées à la main dans chaque test.
"""
import io

import pandas as pd
import pytest

from src.workspace import fill

END = pd.Timestamp("2026-12-13")
STORES, PRODUCTS = ["S1"], ["P1", "P2"]


def fc(h):
    """Prévision fixe : P1 = 2 par jour, P2 = 0,5 par jour, magasin S1."""
    return pd.DataFrame([{"store": "S1", "product": p, "h": k, "pred": v}
                         for p, v in (("P1", 2.0), ("P2", 0.5)) for k in range(1, h + 1)])


def run(txt):
    outs, rep = fill.fill_files([("achats.csv", txt.encode("utf-8"))], fc, END, STORES, PRODUCTS, horizon=7)
    (_, data), = outs
    return pd.read_csv(io.StringIO(data.decode("utf-8-sig")), sep=";", dtype=str, keep_default_na=False), rep


@pytest.mark.parametrize("col", ["Qté à commander", "Commande", "Besoin", "Réassort", "Order qty",
                                 "Purchase quantity", "Quantité à commander"])
def test_order_column_is_never_filled_and_a_sales_forecast_column_is_added(col):
    """STK-09 : 7 jours × 2 = 14 (P1) et 7 × 0,5 = 3,5 → 4 (P2). Ces valeurs vont dans « Prévision de ventes » ;
    la colonne de commande reste vide."""
    df, rep = run(f"Produit;Magasin;{col}\nP1;S1;\nP2;S1;\n")
    assert df[col].tolist() == ["", ""]
    assert df["Prévision de ventes"].tolist() == ["14", "4"]
    e = rep["files"][0]
    assert e["created"] and e["columns"]["fill"] == "Prévision de ventes"
    assert e["refused_order_columns"] == [col] and "pas une quantité à commander" in e["warning"]


def test_true_forecast_columns_keep_working():
    """Une vraie colonne de prévision est remplie comme avant, même à côté d'une colonne de commande."""
    df, rep = run("Produit;Magasin;Prévision;Qté à commander\nP1;S1;;\n")
    assert df["Prévision"].tolist() == ["14"] and df["Qté à commander"].tolist() == [""]
    assert rep["files"][0]["columns"]["fill"] == "Prévision" and not rep["files"][0]["created"]
    assert "Prévision de ventes" not in df.columns


def test_plain_quantity_file_unchanged():
    """Sans colonne de commande : comportement antérieur (« Quantité prévue » ajoutée, aucun avertissement)."""
    df, rep = run("Produit;Magasin\nP1;S1\n")
    assert df["Quantité prévue"].tolist() == ["14"]
    assert "warning" not in rep["files"][0]


def test_api_meaning_says_nominal_pooled_and_not_an_order_quantity():
    from src.serve.service import STOCK_90_MEANING as m
    assert m["level"] == 0.9 and m["horizon_days"] == 7 and m["basis"] == "ventes enregistrées"
    assert m["per_product_service_level"] is False and m["order_quantity"] is False
    assert "stock présent" in m["not_considered"] and "délai de livraison" in m["not_considered"]


def test_tracking_reason_no_longer_speaks_of_a_promise():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "src" / "evaluation" / "tracking.py").read_text(encoding="utf-8")
    assert "moins souvent que promis" not in src and "quantile nominal 90 %" in src
