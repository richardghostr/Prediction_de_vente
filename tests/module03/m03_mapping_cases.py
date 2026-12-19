"""Cas de référence du mapping (M03-L03) : entreprises K à X et jeux d'en-têtes étiquetés.

Deux jeux **séparés** :

- `TUNING` : en-têtes qui ont servi à régler le vocabulaire et les seuils de `src/ingestion/mapping.py`
  (fort 0,80 / moyen 0,60 / faible 0,40 / marge 0,15). On peut les regarder pour ajuster le moteur.
- `EVALUATION` (`EVAL_HEADERS` + entreprises K à X) : écrit après le réglage, il mesure le moteur. Toute
  modification du moteur motivée par un échec de ce jeu doit être consignée dans `RAPPORT_L03.md` (biais
  d'évaluation), sans changer la référence pour « faire passer ».

Chaque entreprise donne : le tableau (synthétique, graine fixe), le **mapping de référence** (ce qu'un
humain attend, établi sans regarder la sortie du moteur), les champs qui doivent être suggérés, les questions
attendues (ambiguïtés), les affectations interdites (refus ou confirmation obligatoire), les réponses de
confirmation et le mapping final après réponses.

Les valeurs sont 100 % synthétiques ; les références sont écrites à la main, jamais calculées par le code testé.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

N = 120


def _days(n: int = N, start: str = "2024-01-01", fmt: str = "%Y-%m-%d") -> List[str]:
    return list(pd.date_range(start, periods=n, freq="D").strftime(fmt))


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


@dataclass
class MappingCase:
    key: str
    language: str                                   # fr, en, es, de, pt, multi, none
    description: str
    frame: pd.DataFrame
    reference: Dict[str, Optional[str]]             # champ (vocabulaire assemblage) → colonne attendue (None = aucune)
    suggested: Tuple[str, ...] = ()                 # champs que le moteur doit suggérer d'emblée
    questions: Tuple[str, ...] = ()                 # identifiants de question attendus (préfixes « role:<champ> »)
    forbidden: Tuple[Tuple[str, str], ...] = ()     # (champ, colonne) jamais proposés automatiquement
    guarded: Tuple[Tuple[str, str], ...] = ()       # (champ, colonne) : choisis à la main → confirmation ou refus
    refused: Tuple[Tuple[str, str], ...] = ()       # refus ferme (aucune confirmation ne le contourne)
    answers: Dict[str, str] = field(default_factory=dict)   # réponses de l'utilisateur (validation serveur)
    final: Dict[str, Optional[str]] = field(default_factory=dict)  # mapping d'import envoyé après réponses


# ---------------------------------------------------------------------------------------------------------
# Entreprises K à X
# ---------------------------------------------------------------------------------------------------------
def case_k() -> MappingCase:
    """Supérette FR : abréviations (Dt, Réf art, Lib art, Qté, PU HT, Mag)."""
    r = _rng(311)
    rows = []
    for d in _days(60):
        for s in ("M01", "M02"):
            for p, lib, pu in (("A100", "Café moulu", 3.49), ("A200", "Thé vert", 2.15)):
                rows.append([d, p, lib, int(r.integers(0, 9)), pu, s])
    df = pd.DataFrame(rows, columns=["Dt", "Réf art", "Lib art", "Qté", "PU HT", "Mag"]).astype(str)
    ref = {"date": "Dt", "product_id": "Réf art", "product_label": "Lib art", "quantity": "Qté",
           "price": "PU HT", "store_id": "Mag"}
    return MappingCase("K", "fr", "abréviations françaises", df, ref,
                       suggested=("date", "product_id", "quantity", "price", "store_id"),
                       forbidden=(("quantity", "PU HT"), ("price", "Qté")),
                       guarded=(("quantity", "PU HT"), ("price", "Qté")),
                       final={"date": "Dt", "product_id": "Réf art", "quantity": "Qté", "price": "PU HT",
                              "store_id": "Mag"})


def case_l() -> MappingCase:
    """Commerce EN : Units, Unit Price, Sales Amount, Revenue (montants), Sales ne désigne pas les unités."""
    r = _rng(312)
    rows = []
    for d in _days(60):
        for sku, price in (("SKU-1", 4.5), ("SKU-2", 12.25), ("SKU-3", 0.99)):
            u = int(r.integers(1, 12))
            rows.append([d, sku, "Store 7", u, f"{price:.2f}", f"{u * price:.2f}", f"{u * price * 1.2:.2f}"])
    df = pd.DataFrame(rows, columns=["Date", "SKU", "Store", "Units", "Unit Price", "Sales Amount",
                                     "Revenue"]).astype(str)
    ref = {"date": "Date", "product_id": "SKU", "store_id": "Store", "quantity": "Units", "price": "Unit Price"}
    return MappingCase("L", "en", "Sales / Amount / Units / Revenue", df, ref,
                       suggested=("date", "product_id", "quantity", "price", "store_id"),
                       forbidden=(("quantity", "Sales Amount"), ("quantity", "Revenue"), ("price", "Revenue")),
                       guarded=(("quantity", "Sales Amount"), ("quantity", "Revenue"), ("price", "Revenue")),
                       final={"date": "Date", "product_id": "SKU", "quantity": "Units", "price": "Unit Price",
                              "store_id": "Store"})


def case_m() -> MappingCase:
    """Tienda ES : Fecha, Código producto, Descripción, Tienda, Cantidad vendida, Precio unitario, Importe."""
    r = _rng(313)
    rows = []
    for d in _days(60, fmt="%d/%m/%Y"):
        for c, desc, p in (("P-01", "Aceite", 5.2), ("P-02", "Arroz", 1.35)):
            q = int(r.integers(0, 15))
            rows.append([d, c, desc, "Madrid", q, f"{p:.2f}", f"{q * p:.2f}"])
    df = pd.DataFrame(rows, columns=["Fecha", "Código producto", "Descripción", "Tienda", "Cantidad vendida",
                                     "Precio unitario", "Importe"]).astype(str)
    ref = {"date": "Fecha", "product_id": "Código producto", "product_label": "Descripción", "store_id": "Tienda",
           "quantity": "Cantidad vendida", "price": "Precio unitario"}
    return MappingCase("M", "es", "espagnol", df, ref,
                       suggested=("date", "product_id", "quantity", "price", "store_id"),
                       forbidden=(("quantity", "Importe"),), guarded=(("quantity", "Importe"),),
                       final={"date": "Fecha", "product_id": "Código producto", "quantity": "Cantidad vendida",
                              "price": "Precio unitario", "store_id": "Tienda"})


def case_n() -> MappingCase:
    """Filiale DE : trois dates (commande, vente, livraison) ; la date de vente est la bonne."""
    r = _rng(314)
    rows = []
    days = pd.date_range("2024-01-05", periods=60, freq="D")
    for d in days:
        for art in ("4711", "4712"):
            rows.append([(d - pd.Timedelta(days=3)).strftime("%d.%m.%Y"), d.strftime("%d.%m.%Y"),
                         (d + pd.Timedelta(days=2)).strftime("%d.%m.%Y"), art, "Berlin",
                         int(r.integers(1, 20)), "3,99"])
    df = pd.DataFrame(rows, columns=["Bestelldatum", "Verkaufsdatum", "Lieferdatum", "Artikelnummer", "Filiale",
                                     "Menge", "Einzelpreis"]).astype(str)
    ref = {"date": "Verkaufsdatum", "product_id": "Artikelnummer", "store_id": "Filiale", "quantity": "Menge",
           "price": "Einzelpreis"}
    return MappingCase("N", "de", "allemand, plusieurs dates", df, ref,
                       suggested=("date", "product_id", "quantity", "store_id"),
                       forbidden=(("date", "Bestelldatum"), ("date", "Lieferdatum")),
                       guarded=(("date", "Bestelldatum"), ("date", "Lieferdatum")),
                       final={"date": "Verkaufsdatum", "product_id": "Artikelnummer", "quantity": "Menge",
                              "price": "Einzelpreis", "store_id": "Filiale"})


def case_o() -> MappingCase:
    """Mercearia PT : vente au poids (kg, trois décimales) et prix au kg."""
    r = _rng(315)
    rows = []
    for d in _days(60):
        for c, nome, pk in (("F01", "Maçã", 2.49), ("F02", "Banana", 1.79)):
            kg = round(float(r.uniform(0.2, 40.0)), 3)
            rows.append([d, c, nome, "Porto", f"{kg:.3f}", f"{pk:.2f}"])
    df = pd.DataFrame(rows, columns=["Data", "Código", "Produto", "Loja", "Peso (kg)", "Preço por kg"]).astype(str)
    ref = {"date": "Data", "product_id": "Código", "product_label": "Produto", "store_id": "Loja",
           "quantity": "Peso (kg)", "price": "Preço por kg"}
    return MappingCase("O", "pt", "portugais, vente au poids", df, ref,
                       suggested=("date", "product_id", "quantity", "store_id"),
                       forbidden=(("quantity", "Preço por kg"),), guarded=(("quantity", "Preço por kg"),),
                       final={"date": "Data", "product_id": "Código", "quantity": "Peso (kg)",
                              "price": "Preço por kg", "store_id": "Loja"})


def case_p() -> MappingCase:
    """Export multilingue : en-têtes FR, EN, ES et DE dans le même fichier."""
    r = _rng(316)
    rows = []
    for d in _days(60):
        for p in ("X1", "X2", "X3"):
            rows.append([d, p, "Lyon", int(r.integers(0, 8)), "2.50"])
    df = pd.DataFrame(rows, columns=["Datum", "Product code", "Tienda", "Qté vendue", "Prix unitaire"]).astype(str)
    ref = {"date": "Datum", "product_id": "Product code", "store_id": "Tienda", "quantity": "Qté vendue",
           "price": "Prix unitaire"}
    return MappingCase("P", "multi", "multilingue", df, ref,
                       suggested=("date", "product_id", "quantity", "store_id", "price"),
                       final={"date": "Datum", "product_id": "Product code", "quantity": "Qté vendue",
                              "price": "Prix unitaire", "store_id": "Tienda"})


def case_q() -> MappingCase:
    """Chiffre d'affaires seul : aucune quantité ; Horizon ne la déduit pas, il demande."""
    r = _rng(317)
    rows = [[d, p, f"{float(r.uniform(50, 900)):.2f}"] for d in _days(90) for p in ("R1", "R2")]
    df = pd.DataFrame(rows, columns=["Date", "Produit", "Chiffre d'affaires"]).astype(str)
    ref = {"date": "Date", "product_id": "Produit", "quantity": None}
    return MappingCase("Q", "fr", "chiffre d'affaires seul", df, ref,
                       suggested=("date", "product_id"), questions=("role:quantity",),
                       forbidden=(("quantity", "Chiffre d'affaires"),), guarded=(("quantity", "Chiffre d'affaires"),),
                       answers={"role:quantity:c2": "yes"},
                       final={"date": "Date", "product_id": "Produit", "quantity": "Chiffre d'affaires"})


def case_r() -> MappingCase:
    """Ventes, stock et commandes fournisseur dans le même fichier."""
    r = _rng(318)
    rows = []
    for d in _days(60):
        for a in ("B1", "B2"):
            rows.append([d, a, "Lille", int(r.integers(0, 10)), int(r.integers(20, 80)), int(r.integers(0, 50))])
    df = pd.DataFrame(rows, columns=["Date", "Article", "Magasin", "Ventes (unités)", "Stock fin de journée",
                                     "Commandes fournisseur"]).astype(str)
    ref = {"date": "Date", "product_id": "Article", "store_id": "Magasin", "quantity": "Ventes (unités)",
           "stock": "Stock fin de journée"}
    return MappingCase("R", "fr", "ventes, stock, commandes", df, ref,
                       suggested=("date", "product_id", "quantity", "store_id", "stock"),
                       forbidden=(("quantity", "Stock fin de journée"), ("quantity", "Commandes fournisseur"),
                                  ("stock", "Ventes (unités)")),
                       guarded=(("quantity", "Stock fin de journée"), ("quantity", "Commandes fournisseur"),
                                ("stock", "Ventes (unités)")),
                       final={"date": "Date", "product_id": "Article", "quantity": "Ventes (unités)",
                              "stock": "Stock fin de journée", "store_id": "Magasin"})


def case_s() -> MappingCase:
    """Plusieurs prix (HT, TTC), remise en %, TVA, montant TTC."""
    r = _rng(319)
    rows = []
    for d in _days(60):
        for sku, ht in (("S1", 10.0), ("S2", 4.0)):
            q = int(r.integers(1, 6))
            rem = int(r.choice([0, 0, 10, 20]))
            rows.append([d, sku, q, f"{ht:.2f}", f"{ht * 1.2:.2f}", f"{rem}%", "20%",
                         f"{q * ht * 1.2 * (1 - rem / 100):.2f}"])
    df = pd.DataFrame(rows, columns=["Date", "SKU", "Qty", "Prix HT", "Prix TTC", "Remise %", "TVA",
                                     "Montant TTC"]).astype(str)
    ref = {"date": "Date", "product_id": "SKU", "quantity": "Qty", "price": "Prix HT", "promo": "Remise %"}
    return MappingCase("S", "multi", "prix, remises, taxes", df, ref,
                       suggested=("date", "product_id", "quantity"),
                       forbidden=(("quantity", "Montant TTC"), ("quantity", "TVA"), ("price", "TVA"),
                                  ("quantity", "Remise %")),
                       guarded=(("quantity", "Montant TTC"), ("price", "TVA")),
                       refused=(("quantity", "Remise %"), ("quantity", "TVA")),
                       final={"date": "Date", "product_id": "SKU", "quantity": "Qty", "price": "Prix HT"})


def case_t() -> Tuple[MappingCase, MappingCase]:
    """Réimport avec schéma modifié : « Mesure » (unités) apprise, puis « Mesure » devient un prix."""
    r = _rng(320)
    v1 = pd.DataFrame([[d, p, int(r.integers(0, 9))] for d in _days(60) for p in ("T1", "T2")],
                      columns=["Date", "Code", "Mesure"]).astype(str)
    v2 = pd.DataFrame([[d, p, f"{float(r.uniform(1, 9)):.2f}", int(r.integers(0, 9))]
                       for d in _days(60) for p in ("T1", "T2")],
                      columns=["Date", "Code", "Mesure", "Qté"]).astype(str)
    a = MappingCase("T", "fr", "réimport (version 1)", v1, {"date": "Date", "product_id": "Code",
                                                             "quantity": "Mesure"},
                    suggested=("date", "product_id"),
                    final={"date": "Date", "product_id": "Code", "quantity": "Mesure"})
    b = MappingCase("T2", "fr", "réimport (schéma modifié)", v2, {"date": "Date", "product_id": "Code",
                                                                  "quantity": "Qté"},
                    suggested=("date", "product_id", "quantity"),
                    forbidden=(("quantity", "Mesure"),),
                    final={"date": "Date", "product_id": "Code", "quantity": "Qté"})
    return a, b


UNICODE_CODES = ("東京-001", "Ñandú-7", "ΑΒΓ-3", "Straße 12", "café", "cafe\u0301")


def case_u() -> MappingCase:
    """Identifiants et en-têtes Unicode (japonais, grec, NFC/NFD) : valeurs jamais traduites ni normalisées."""
    r = _rng(321)
    rows = [[d, c, int(r.integers(0, 9))] for d in _days(40) for c in UNICODE_CODES]
    df = pd.DataFrame(rows, columns=["日付", "商品コード", "数量"]).astype(str)
    ref = {"date": "日付", "product_id": "商品コード", "quantity": "数量"}
    return MappingCase("U", "none", "Unicode", df, ref, suggested=("date",),
                       final={"date": "日付", "product_id": "商品コード", "quantity": "数量"})


def case_v() -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Deux organisations, mêmes noms, sens différents : « Volume » = unités vendues chez l'une, stock chez
    l'autre. Le même tableau sert aux deux ; seule la mémoire de chaque organisation diffère."""
    r = _rng(322)
    df = pd.DataFrame([[d, p, int(r.integers(0, 30))] for d in _days(60) for p in ("V1", "V2")],
                      columns=["Date", "Code", "Volume"]).astype(str)
    return df, {"org-1": "quantity", "org-2": "stock"}


def case_w() -> Dict[str, pd.DataFrame]:
    """Plusieurs fichiers aux conventions incompatibles : virgule décimale et JJ/MM d'un côté, point décimal
    et MM/JJ de l'autre. Chaque fichier garde sa propre lecture."""
    a = pd.DataFrame({"date": [f"{d:02d}/03/2024" for d in range(1, 29)] * 2,
                      "produit": ["W1"] * 28 + ["W2"] * 28, "qte": ["3"] * 56, "prix": ["2,50"] * 56})
    b = pd.DataFrame({"date": [f"03/{d:02d}/2024" for d in range(1, 29)] * 2,
                      "produit": ["W1"] * 28 + ["W2"] * 28, "qte": ["4"] * 56, "prix": ["1.75"] * 56})
    return {"magasin_fr.csv": a, "magasin_us.csv": b}


def case_x() -> MappingCase:
    """Colonnes ambiguës (« Valeur », « Nombre », « Total ») : le moteur s'abstient et demande."""
    r = _rng(323)
    rows = [[d, p, int(r.integers(0, 9)), int(r.integers(0, 9)), int(r.integers(0, 20))]
            for d in _days(60) for p in ("Z1", "Z2")]
    df = pd.DataFrame(rows, columns=["Date", "Code", "Valeur", "Nombre", "Total"]).astype(str)
    ref = {"date": "Date", "product_id": "Code", "quantity": None}
    return MappingCase("X", "fr", "abstention", df, ref, suggested=("date", "product_id"), questions=("role:quantity",),
                       answers={"role:quantity:c3": "yes"},
                       forbidden=(("quantity", "Valeur"), ("quantity", "Nombre"), ("quantity", "Total")),
                       final={"date": "Date", "product_id": "Code", "quantity": "Nombre"})


SINGLE_CASES = {"K": case_k, "L": case_l, "M": case_m, "N": case_n, "O": case_o, "P": case_p, "Q": case_q,
                "R": case_r, "S": case_s, "U": case_u, "X": case_x}


# ---------------------------------------------------------------------------------------------------------
# En-têtes étiquetés : (en-tête, langue, contenu, concepts acceptés). Contenu : date, code, label, int,
# price, money, pct, decimal, flag.
# ---------------------------------------------------------------------------------------------------------
TUNING: List[Tuple[str, str, str, Tuple[str, ...]]] = [
    ("Date", "fr", "date", ("sale_date",)), ("Qté vendue", "fr", "int", ("quantity_sold",)),
    ("Quantité", "fr", "int", ("quantity_sold",)), ("Prix unitaire", "fr", "price", ("unit_price",)),
    ("Code article", "fr", "code", ("product_id",)), ("Magasin", "fr", "code", ("store_id",)),
    ("Chiffre d'affaires", "fr", "money", ("revenue",)), ("Stock", "fr", "int", ("stock_available",)),
    ("Units sold", "en", "int", ("quantity_sold",)), ("Unit price", "en", "price", ("unit_price",)),
    ("Sales", "en", "money", ("revenue",)), ("SKU", "en", "code", ("sku", "product_id")),
    ("Store", "en", "code", ("store_id",)), ("Product name", "en", "label", ("product_name",)),
    ("Fecha", "es", "date", ("sale_date",)), ("Cantidad", "es", "int", ("quantity_sold",)),
    ("Menge", "de", "int", ("quantity_sold",)), ("Datum", "de", "date", ("sale_date",)),
    ("Quantidade", "pt", "int", ("quantity_sold",)), ("Preço", "pt", "price", ("unit_price",)),
    ("Promo", "fr", "flag", ("promotion",)), ("Remise", "fr", "price", ("discount",)),
]

EVAL_HEADERS: List[Tuple[str, str, str, Tuple[str, ...]]] = [
    # français
    ("Date de vente", "fr", "date", ("sale_date",)), ("Jour", "fr", "date", ("sale_date", "period")),
    ("Date commande", "fr", "date", ("order_date",)), ("Date de livraison", "fr", "date", ("delivery_date",)),
    ("Réf produit", "fr", "code", ("product_id",)), ("Code EAN", "fr", "code", ("barcode",)),
    ("Désignation", "fr", "label", ("product_name",)), ("Libellé article", "fr", "label", ("product_name",)),
    ("Famille", "fr", "label", ("category",)), ("Rayon", "fr", "label", ("category",)),
    ("Nb ventes", "fr", "int", ("quantity_sold",)), ("Unités vendues", "fr", "int", ("quantity_sold",)),
    ("Qte", "fr", "int", ("quantity_sold",)), ("Quantité retournée", "fr", "int", ("quantity_returned",)),
    ("Prix de vente", "fr", "price", ("unit_price",)), ("Prix TTC", "fr", "price", ("unit_price_gross",)),
    ("Prix d'achat", "fr", "price", ("cost_price",)), ("CA HT", "fr", "money", ("revenue_net", "revenue")),
    ("Montant", "fr", "money", ("amount", "revenue")), ("Marge", "fr", "money", ("profit",)),
    ("Stock disponible", "fr", "int", ("stock_available",)), ("Taux de remise", "fr", "pct", ("discount_rate",)),
    ("En promotion", "fr", "flag", ("promotion",)), ("Point de vente", "fr", "code", ("store_id",)),
    ("Enseigne", "fr", "label", ("store_name", "brand")), ("Devise", "fr", "label", ("currency",)),
    # anglais
    ("Sale date", "en", "date", ("sale_date",)), ("Order date", "en", "date", ("order_date",)),
    ("Invoice date", "en", "date", ("invoice_date",)), ("Item code", "en", "code", ("product_id",)),
    ("Barcode", "en", "code", ("barcode",)), ("Description", "en", "label", ("product_name",)),
    ("Category", "en", "label", ("category",)), ("Qty", "en", "int", ("quantity_sold",)),
    ("Quantity sold", "en", "int", ("quantity_sold",)), ("Returns", "en", "int", ("quantity_returned",)),
    ("Price", "en", "price", ("unit_price",)), ("Net price", "en", "price", ("unit_price_net", "unit_price")),
    ("Revenue", "en", "money", ("revenue",)), ("Amount", "en", "money", ("amount",)),
    ("Discount", "en", "price", ("discount",)), ("On promo", "en", "flag", ("promotion",)),
    ("Stock on hand", "en", "int", ("stock_available",)), ("Closing stock", "en", "int", ("stock_end",)),
    ("Store name", "en", "label", ("store_name",)), ("Outlet", "en", "code", ("store_id",)),
    ("Region", "en", "label", ("region",)), ("Channel", "en", "label", ("channel",)),
    # espagnol
    ("Fecha de venta", "es", "date", ("sale_date",)), ("Código", "es", "code", ("product_id",)),
    ("Producto", "es", "label", ("product_name", "product_id")), ("Unidades", "es", "int", ("quantity_sold",)),
    ("Precio", "es", "price", ("unit_price",)), ("Ventas", "es", "money", ("revenue",)),
    ("Tienda", "es", "code", ("store_id",)), ("Existencias", "es", "int", ("stock_available",)),
    ("Descuento", "es", "price", ("discount",)), ("Categoría", "es", "label", ("category",)),
    # allemand
    ("Verkaufsdatum", "de", "date", ("sale_date",)), ("Artikelnummer", "de", "code", ("product_id",)),
    ("Artikelbezeichnung", "de", "label", ("product_name",)), ("Stückzahl", "de", "int", ("quantity_sold",)),
    ("Preis", "de", "price", ("unit_price",)), ("Umsatz", "de", "money", ("revenue",)),
    ("Filiale", "de", "code", ("store_id",)), ("Lagerbestand", "de", "int", ("stock_available",)),
    ("Rabatt", "de", "price", ("discount",)), ("Warengruppe", "de", "label", ("category",)),
    # portugais
    ("Data da venda", "pt", "date", ("sale_date",)), ("Código do produto", "pt", "code", ("product_id",)),
    ("Descrição", "pt", "label", ("product_name",)), ("Qtd", "pt", "int", ("quantity_sold",)),
    ("Preço unitário", "pt", "price", ("unit_price",)), ("Faturamento", "pt", "money", ("revenue",)),
    ("Loja", "pt", "code", ("store_id",)), ("Estoque", "pt", "int", ("stock_available",)),
    ("Desconto", "pt", "price", ("discount",)), ("Categoria", "pt", "label", ("category",)),
]

assert not {h for h, *_ in TUNING} & {h for h, *_ in EVAL_HEADERS}, "jeux d'ajustement et d'évaluation disjoints"


def content(kind: str, n: int = 80, seed: int = 0) -> List[str]:
    """Valeurs synthétiques d'un type de contenu (pour évaluer un en-tête seul)."""
    r = _rng(1000 + seed)
    if kind == "date":
        return _days(n)
    if kind == "code":
        return [f"C{int(x):04d}" for x in r.integers(1, 40, n)]
    if kind == "label":
        return [["Pomme", "Poire", "Lait", "Pain", "Riz"][int(x)] for x in r.integers(0, 5, n)]
    if kind == "int":
        return [str(int(x)) for x in r.integers(0, 30, n)]
    if kind == "price":
        return [f"{x:.2f}" for x in r.uniform(0.5, 20, n)]
    if kind == "money":
        return [f"{x:.2f}" for x in r.uniform(100, 5000, n)]
    if kind == "pct":
        return [f"{int(x)}%" for x in r.integers(0, 40, n)]
    if kind == "flag":
        return [["oui", "non"][int(x)] for x in r.integers(0, 2, n)]
    raise ValueError(kind)
