"""Construit UNE FOIS les jeux indépendants du benchmark de mapping (L04-A, consigne E).

Trois jeux disjoints : `dev` (développement), `calibration` (réglage éventuel des seuils), `final` (évaluation
finale, exécutée une seule fois). Chaque jeu a ses propres en-têtes : aucun en-tête (normalisé : casse,
accents, ponctuation) n'est commun à deux jeux, ni aux jeux L03 (`TUNING`, `EVAL_HEADERS`, entreprises K à X).

Les valeurs des cellules sont écrites dans les fichiers JSON : le jeu ne dépend plus du code qui l'a produit.
`MANIFEST.json` consigne l'empreinte SHA-256 de chaque fichier et des critères (`CRITERES.md`) ; le banc
(`run_holdout.py`) refuse de s'exécuter si une empreinte a changé.

Usage (une seule fois, avant toute exécution) :
    python -X utf8 tests/performance/mapping_holdout/build_holdout.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "module03"))

SEED = {"dev": 41_001, "calibration": 41_002, "final": 41_003}
N_TABLES = {"dev": 20, "calibration": 20, "final": 30}
ROWS = 96

# (en-tête, contenu) par rôle. Rôles : champs de l'assemblage + colonnes « distractrices » (montants, autres).
POOLS = {
    "dev": {
        "date": [("date_vente", "date"), ("DT_VENTE", "date"), ("Jour vente", "date"), ("Txn Date", "date"),
                 ("Dia da venda", "date"), ("Fecha venta", "date")],
        "product_id": [("code_art", "code"), ("Ref.", "code"), ("Item No", "code"), ("Cod. articulo", "code"),
                       ("Art.-Nr.", "code"), ("Prod. code", "code")],
        "product_label": [("lib_article", "label"), ("Item description", "label"), ("Nom produit", "label"),
                          ("Bezeichnung", "label"), ("Nome produto", "label")],
        "store_id": [("code_mag", "store"), ("Shop", "store"), ("Sucursal", "store"), ("Store code", "store"),
                     ("Magasin n°", "store")],
        "quantity": [("qte_sortie", "int"), ("Qty sold", "int"), ("Cant.", "int"), ("Anzahl", "int"),
                     ("Quantité vendue (u)", "int"), ("Unit count", "int")],
        "price": [("pu_ttc", "price"), ("Selling price", "price"), ("Precio venta", "price"),
                  ("VK-Preis", "price"), ("Prix unit.", "price")],
        "stock": [("stock_fin", "stock"), ("Inventory", "stock"), ("Stock magasin", "stock")],
        "promo": [("flag_promo", "flag"), ("Promotion?", "flag"), ("Oferta", "flag")],
        "money": [("ca_ttc", "money"), ("Total sales", "money"), ("Importe total", "money"),
                  ("Gesamtbetrag", "money")],
        "other": [("id_ticket", "ticket"), ("Customer", "customer"), ("Caissier", "person")],
    },
    "calibration": {
        "date": [("Date opération", "date"), ("dtOperation", "date"), ("SALE_DT", "date"),
                 ("Fecha operación", "date"), ("Belegdatum", "date"), ("Business day", "date")],
        "product_id": [("Code produit", "code"), ("PLU", "code"), ("Item ID", "code"), ("Codigo prod", "code"),
                       ("Artikel-ID", "code"), ("Cód. item", "code")],
        "product_label": [("Désignation produit", "label"), ("Item name", "label"),
                          ("Nombre artículo", "label"), ("Produktname", "label"), ("Intitulé article", "label")],
        "store_id": [("Site", "store"), ("Store no", "store"), ("Num magasin", "store"), ("Filial-Nr", "store"),
                     ("Punto venta", "store")],
        "quantity": [("Volume", "int"), ("Qtés", "int"), ("Pieces sold", "int"), ("Uds vendidas", "int"),
                     ("Verkaufte Menge", "int"), ("nb_articles", "int")],
        "price": [("Prix public", "price"), ("Retail price", "price"), ("PVP", "price"),
                  ("Stückpreis", "price"), ("price_unit", "price")],
        "stock": [("Qté en stock", "stock"), ("Stock level", "stock"), ("Bestand", "stock")],
        "promo": [("Promo active", "flag"), ("Promo flag", "flag"), ("En oferta", "flag")],
        "money": [("Montant encaissé", "money"), ("Net sales", "money"), ("Facturación", "money"),
                  ("Erlös", "money")],
        "other": [("N° facture", "ticket"), ("Vendeur", "person"), ("Terminal", "terminal")],
    },
    "final": {
        "date": [("Date transaction", "date"), ("trans_date", "date"), ("Fecha ticket", "date"),
                 ("Verkaufstag", "date"), ("Date ticket", "date"), ("DATE_JOUR", "date")],
        "product_id": [("Code article interne", "code"), ("Product ID", "code"), ("Ref. producto", "code"),
                       ("Artikelcode", "code"), ("item_ref", "code"), ("Réf. interne", "code")],
        "product_label": [("Libellé", "label"), ("Product label", "label"), ("Descripción artículo", "label"),
                          ("Artikeltext", "label"), ("libelle_produit", "label")],
        "store_id": [("Code boutique", "store"), ("Branch", "store"), ("Tienda id", "store"), ("Markt", "store"),
                     ("store_ref", "store")],
        "quantity": [("Qté facturée", "int"), ("Quantity", "int"), ("Unidades vendidas", "int"),
                     ("Absatz", "int"), ("nb_unites", "int"), ("Vol. vendu", "int")],
        "price": [("Prix de vente unitaire", "price"), ("Price per unit", "price"), ("Precio unidad", "price"),
                  ("Preis pro Stück", "price"), ("prix_vente", "price")],
        "stock": [("Stock soir", "stock"), ("Stock qty", "stock"), ("Inventario", "stock")],
        "promo": [("Opération promo", "flag"), ("Is promo", "flag"), ("Promoción", "flag")],
        "money": [("Total TTC", "money"), ("Gross sales", "money"), ("Total venta", "money"),
                  ("Umsatz brutto", "money")],
        "other": [("Ticket", "ticket"), ("Client", "customer"), ("Caisse", "terminal")],
    },
}

# Concepts acceptés pour un en-tête seul (évaluation « en-tête + contenu »). () = abstention attendue.
ACCEPTED = {
    "date": ("sale_date", "period", "invoice_date"),
    "product_id": ("product_id", "sku"),
    "product_label": ("product_name",),
    "store_id": ("store_id",),
    "quantity": ("quantity_sold", "quantity_net", "quantity_gross"),
    "price": ("unit_price", "unit_price_gross", "unit_price_net"),
    "stock": ("stock_available", "stock_end", "stock_start"),
    "promo": ("promotion",),
    "money": ("revenue", "revenue_gross", "revenue_net", "amount"),
}
OTHER_ACCEPTED = {"ticket": ("transaction_id", "order_id"), "customer": ("customer",), "person": (),
                  "terminal": ()}
CORE = ("date", "product_id", "store_id", "quantity", "price")   # absents d'une table : abstention attendue


def norm(h: str) -> str:
    s = unicodedata.normalize("NFKD", h).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def check_disjoint() -> None:
    import m03_mapping_cases as C
    old = {norm(h) for h, *_ in C.TUNING + C.EVAL_HEADERS}
    for make in C.SINGLE_CASES.values():
        old |= {norm(c) for c in make().frame.columns}
    seen = {}
    for split, pools in POOLS.items():
        for role, items in pools.items():
            for h, _ in items:
                k = norm(h)
                assert k not in old, f"{split}: « {h} » déjà utilisé en L03"
                assert k not in seen or seen[k] == split, f"« {h} » commun à {seen[k]} et {split}"
                assert k not in seen, f"« {h} » en double dans {split}"
                seen[k] = split


def values(kind: str, rng: np.random.Generator, days, fmt: str, products, stores):
    n = len(days)
    if kind == "date":
        return [d.strftime(fmt) for d in days]
    if kind == "code":
        return [products[i % len(products)][0] for i in range(n)]
    if kind == "label":
        return [products[i % len(products)][1] for i in range(n)]
    if kind == "store":
        return [stores[(i // len(products)) % len(stores)] for i in range(n)]
    if kind == "int":
        return [str(int(x)) for x in rng.integers(0, 25, n)]
    if kind == "stock":
        return [str(int(x)) for x in rng.integers(20, 400, n)]
    if kind == "price":
        return [f"{products[i % len(products)][2]:.2f}" for i in range(n)]
    if kind == "money":
        return [f"{x:.2f}" for x in rng.uniform(40, 900, n)]
    if kind == "flag":
        return [["0", "1"][int(x)] for x in (rng.random(n) < 0.2)]
    if kind == "ticket":
        return [f"T{100000 + i}" for i in range(n)]
    if kind == "customer":
        return [f"CL{int(x):05d}" for x in rng.integers(1, 3000, n)]
    if kind == "person":
        return [["Alice", "Bruno", "Chen", "Dara"][int(x)] for x in rng.integers(0, 4, n)]
    if kind == "terminal":
        return [f"POS-{int(x)}" for x in rng.integers(1, 6, n)]
    raise ValueError(kind)


DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y", "%Y/%m/%d"]
PRODUCTS = [("P-1001", "Lait demi-écrémé", 1.15), ("P-1002", "Pain de mie", 2.30), ("P-1003", "Yaourt nature", 0.85),
            ("P-1004", "Jus d'orange", 2.95), ("P-1005", "Café moulu", 4.60), ("P-1006", "Riz basmati", 3.10)]


def build_split(split: str):
    import pandas as pd
    rng = np.random.default_rng(SEED[split])
    pools = POOLS[split]
    tables, headers = [], []
    for role, items in pools.items():
        for h, kind in items:
            acc = OTHER_ACCEPTED[kind] if role == "other" else ACCEPTED[role]
            headers.append({"header": h, "role": role, "content": kind, "accepted": list(acc)})
    for t in range(N_TABLES[split]):
        n_prod = int(rng.integers(2, 6))
        products = [PRODUCTS[i] for i in rng.choice(len(PRODUCTS), n_prod, replace=False)]
        stores = [f"S{int(x):02d}" for x in rng.choice(40, int(rng.integers(1, 4)), replace=False)]
        start = pd.Timestamp("2024-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)))
        per_day = n_prod * len(stores)
        days = [start + pd.Timedelta(days=i // per_day) for i in range(ROWS)]
        fmt = DATE_FORMATS[int(rng.integers(0, len(DATE_FORMATS)))]
        if fmt != "%Y-%m-%d" and max(d.day for d in days) <= 12:          # jamais ambigu : on mesure le mapping
            fmt = "%Y-%m-%d"
        roles = ["date", "product_id", "quantity"]
        for role, p in (("store_id", 0.7), ("price", 0.6), ("product_label", 0.5), ("stock", 0.25),
                        ("promo", 0.3), ("money", 0.5), ("other", 0.5)):
            if rng.random() < p:
                roles.append(role)
        cols, ref = {}, {}
        for role in roles:
            h, kind = pools[role][int(rng.integers(0, len(pools[role])))]
            cols[h] = values(kind, rng, days, fmt, products, stores)
            if role not in ("money", "other"):
                ref[role if role != "promo" else "promo"] = h
        order = list(cols)
        rng.shuffle(order)
        reference = {f: ref.get(f) for f in CORE}
        for f in ("product_label", "stock", "promo"):
            if f in ref:
                reference[f] = ref[f]
        tables.append({"id": f"{split}-{t:02d}", "date_format": fmt, "columns": order,
                       "rows": [[cols[c][i] for c in order] for i in range(ROWS)], "reference": reference})
    return {"split": split, "seed": SEED[split], "tables": tables, "headers": headers}


def sha(path: Path) -> str:
    """SHA-256 du contenu, fins de ligne ramenées à LF (Git peut les convertir à l'extraction)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    check_disjoint()
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    manifest = {"version": "1.0", "built_with_seed": SEED, "files": {}}
    for split in POOLS:
        p = out / f"{split}.json"
        if p.exists():
            print(f"{p.name} existe déjà : jeu figé, non régénéré.")
        else:
            p.write_text(json.dumps(build_split(split), ensure_ascii=False, indent=1), encoding="utf-8")
        manifest["files"][f"data/{split}.json"] = sha(p)
    manifest["files"]["CRITERES.md"] = sha(HERE / "CRITERES.md")
    (HERE / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
