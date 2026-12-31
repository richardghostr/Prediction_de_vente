"""M06-L08-K : « Compléter un fichier » (P-17) — non-régression de STK-09 et des cas d'écriture difficiles.

Aucune modification de `src/workspace/fill.py` : ces tests vérifient que la refonte de l'interface n'a rien
changé à la règle. Une colonne de commande n'est JAMAIS remplie avec une prévision ; les codes à zéros initiaux,
l'Unicode et les formules restent tels qu'écrits. Valeurs attendues calculées à la main (P1 = 2/j, P2 = 0,5/j)."""
import io

import pandas as pd
import pytest

from src.workspace import fill

END = pd.Timestamp("2026-12-13")


def fc(h):
    return pd.DataFrame([{"store": "S1", "product": p, "h": k, "pred": v}
                         for p, v in (("P1", 2.0), ("0042", 0.5), ("Café crème", 1.0)) for k in range(1, h + 1)])


def run(txt, products=("P1", "0042", "Café crème")):
    outs, rep = fill.fill_files([("fichier.csv", txt.encode("utf-8"))], fc, END, ["S1"], list(products), horizon=7)
    (_, data), = outs
    return pd.read_csv(io.StringIO(data.decode("utf-8-sig")), sep=";", dtype=str, keep_default_na=False), rep, data


@pytest.mark.parametrize("col", ["Qté à commander", "QTÉ À COMMANDER", "Commande", "commande_semaine", "Réassort",
                                 "REASSORT", "Besoin", "Besoin réappro", "Order", "Order quantity", "Purchase",
                                 "purchase_qty", "Quantité à commander", "Qte a commander", "À livrer"])
def test_order_column_never_filled(col):
    df, rep, _ = run(f"Produit;Magasin;{col}\nP1;S1;\n")
    assert df[col].tolist() == [""]
    assert df["Prévision de ventes"].tolist() == ["14"]
    assert rep["files"][0]["refused_order_columns"] == [col]


def test_leading_zero_codes_and_unicode_kept_as_written():
    df, rep, data = run("Produit;Magasin;Prévision\n0042;S1;\nCafé crème;S1;\n")
    assert df["Produit"].tolist() == ["0042", "Café crème"]            # zéros initiaux et accents conservés
    assert df["Prévision"].tolist() == ["4", "7"]                       # 7 × 0,5 = 3,5 → 4 ; 7 × 1 = 7
    assert "0042" in data.decode("utf-8-sig")


def test_unknown_product_is_never_filled_with_zero():
    df, rep, _ = run("Produit;Magasin;Prévision\nINCONNU;S1;\nP1;S1;\n")
    assert df["Prévision"].tolist()[0] in ("",) and df["Prévision"].tolist()[1] == "14"


def test_formula_like_text_is_not_executed():
    df, _, data = run("Produit;Magasin;Prévision\n=HYPERLINK(\"x\");S1;\nP1;S1;\n")
    txt = data.decode("utf-8-sig")
    assert "\n=HYPERLINK" not in txt and ";=HYPERLINK" not in txt      # neutralisé à l'écriture
