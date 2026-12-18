"""Entreprises synthétiques AO à BF (M03-L05, assemblage multi-fichiers).

Mêmes règles que `m03_synth` : 100 % synthétique, graines fixes, références (`expected`) calculées par le
générateur à partir de ce qu'il écrit — jamais par le code testé. Tailles petites (150 jours au plus).
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from m03_synth import Company, csv_bytes, days, xlsx_bytes

H = ["date", "magasin", "produit", "qte"]


def _sales(n_days, stores, products, seed, start="2024-01-01", lo=1, hi=9):
    rng = np.random.default_rng(seed)
    rows, total = [], 0
    for d in days(n_days, start):
        for s in stores:
            for p in products:
                q = int(rng.integers(lo, hi))
                total += q
                rows.append([d, s, p, q])
    return rows, total


def company_ao(seed: int = 301) -> Company:
    """Jointures n-1 valides : ventes (2 magasins × 3 produits), catalogue et liste de magasins à clés uniques."""
    rows, total = _sales(150, ["M1", "M2"], ["A1", "B2", "C3"], seed)
    cat = [["A1", "Baguette"], ["B2", "Croissant"], ["C3", "Café"]]
    st = [["M1", "Lyon"], ["M2", "Nice"]]
    return Company("AO", "jointures n-1 valides", {
        "ventes.csv": csv_bytes(H, rows), "articles.csv": csv_bytes(["produit", "libelle"], cat),
        "magasins.csv": csv_bytes(["magasin", "nom_magasin"], st)},
        {"rows": len(rows), "qty": total, "labels": dict(cat), "store_labels": dict(st)})


def company_ap(seed: int = 302) -> Company:
    """Catalogue à clé dupliquée : A1 deux fois avec deux libellés différents, B2 deux fois à l'identique."""
    rows, total = _sales(150, ["M1"], ["A1", "B2"], seed)
    cat = [["A1", "Lait demi-écrémé"], ["A1", "Lait entier"], ["B2", "Beurre"], ["B2", "Beurre"]]
    return Company("AP", "catalogue à clé dupliquée", {
        "ventes.csv": csv_bytes(H, rows), "articles.csv": csv_bytes(["produit", "libelle"], cat)},
        {"rows": len(rows), "qty": total, "conflicting_keys": 1, "strict": 1, "labels_default": {"B2": "Beurre"},
         "labels_join": {"A1": "Lait demi-écrémé / Lait entier", "B2": "Beurre"}})


def company_aq(seed: int = 303) -> Company:
    """n-n accidentel : tickets (3 lignes par jour) et stock avec deux relevés contradictoires par jour. Une
    jointure naïve multiplierait les ventes par deux."""
    rng = np.random.default_rng(seed)
    rows, total = [], 0
    stock = []
    for d in days(150):
        for _ in range(3):
            q = int(rng.integers(1, 6))
            total += q
            rows.append([d, "M1", "P1", q])
        stock += [[d, "M1", "P1", 10], [d, "M1", "P1", 12]]
    return Company("AQ", "n-n accidentel", {
        "tickets.csv": csv_bytes(H, rows), "stock.csv": csv_bytes(["date", "magasin", "produit", "stock"], stock)},
        {"rows": len(rows), "qty": total, "stock_conflicting_keys": 150, "stock_sum": 22})


def company_ar(seed: int = 304) -> Company:
    """Deux produits au même libellé : les identifiants restent distincts, le libellé n'en devient aucun."""
    rows, total = _sales(150, ["M1"], ["A1", "A2"], seed)
    cat = [["A1", "Yaourt nature"], ["A2", "Yaourt nature"]]
    return Company("AR", "deux produits, même libellé", {
        "ventes.csv": csv_bytes(H, rows), "articles.csv": csv_bytes(["produit", "libelle"], cat)},
        {"rows": len(rows), "qty": total, "ids": {"A1", "A2"}})


def company_as(seed: int = 305) -> Company:
    """Zéros initiaux CSV / Excel : ventes Excel (cellules numériques 42 et 7), catalogue CSV « 00042 »,
    « 00007 », et « 0099 » (sans vente : rien à relier)."""
    rng = np.random.default_rng(seed)
    cells = [["date", "magasin", "produit", "qte"]]
    total = 0
    for d in days(150):
        for p in (42, 7):
            q = int(rng.integers(1, 9))
            total += q
            cells.append([d, "M1", p, q])
    cat = [["00042", "Thé vert"], ["00007", "Thé noir"], ["0099", "Tisane"]]
    return Company("AS", "zéros initiaux CSV/Excel", {
        "ventes.xlsx": xlsx_bytes({"Ventes": cells}), "catalogue.csv": csv_bytes(["produit", "libelle"], cat)},
        {"rows": len(cells) - 1, "qty": total, "pairs": [["00007", "7"], ["00042", "42"]],
         "labels_linked": {"42": "Thé vert", "7": "Thé noir"}}, cells={"Ventes": cells})


def company_at(seed: int = 306) -> Company:
    """Dix fichiers de ventes consécutifs (15 jours chacun), sans aucun chevauchement : aucune question."""
    files, total, n = {}, 0, 0
    for k in range(10):
        rows, t = _sales(15, ["M1"], ["P1", "P2"], seed + k, start=days(150)[15 * k])
        files[f"ventes_{k:02d}.csv"] = csv_bytes(H, rows)
        total += t
        n += len(rows)
    return Company("AT", "10 fichiers sans chevauchement", files, {"rows": n, "qty": total, "files": 10})


def company_au(seed: int = 307) -> Company:
    """Chevauchement partiel contradictoire : janvier-mars et mars-mai, chiffres différents en mars."""
    d = days(152)
    rng = np.random.default_rng(seed)
    a = [[x, "M1", "P1", int(rng.integers(1, 9))] for x in d[:91]]          # 1er janvier → 31 mars
    b = [[x, "M1", "P1", int(rng.integers(10, 19))] for x in d[60:]]        # 1er mars → 31 mai
    common = set(d[60:91])
    qa_common = sum(r[3] for r in a if r[0] in common)
    qb_common = sum(r[3] for r in b if r[0] in common)
    qa, qb = sum(r[3] for r in a), sum(r[3] for r in b)
    return Company("AU", "chevauchement partiel contradictoire", {
        "export_t1.csv": csv_bytes(H, a), "export_t2.csv": csv_bytes(H, b)},
        {"common_days": len(common), "qa_common": qa_common, "qb_common": qb_common,
         "keep_all": qa + qb, "prefer_t1": qa + qb - qb_common, "prefer_t2": qa + qb - qa_common,
         "rows_keep_all": len(a) + len(b)})


def company_av(seed: int = 308) -> Company:
    """Transactions identiques légitimes dans deux fichiers (deux caisses du même magasin) : 1 unité de P1
    chaque jour dans chaque caisse. Identiques ne veut pas dire doublons : rien n'est retiré d'office."""
    rows = [[d, "M1", "P1", 1] for d in days(150)]
    return Company("AV", "transactions identiques légitimes", {
        "caisse_1.csv": csv_bytes(H, rows), "caisse_2.csv": csv_bytes(H, rows)},
        {"keep_all": 300, "dedupe": 150})


def company_aw(seed: int = 309) -> Company:
    """Deux magasins en deux fichiers sans colonne magasin, mêmes jours et produits, chiffres différents."""
    ra, ta = _sales(150, ["x"], ["P1", "P2"], seed)
    rb, tb = _sales(150, ["x"], ["P1", "P2"], seed + 1, lo=20, hi=30)
    strip = lambda rows: [[r[0], r[2], r[3]] for r in rows]  # noqa: E731
    return Company("AW", "deux magasins sans colonne magasin", {
        "lyon/ventes.csv": csv_bytes(["date", "produit", "qte"], strip(ra)),
        "nice/ventes.csv": csv_bytes(["date", "produit", "qte"], strip(rb))},
        {"qty_lyon": ta, "qty_nice": tb, "rows": len(ra) + len(rb)})


def company_ax(seed: int = 310) -> Company:
    """Catalogue (prix actuel 9,99) et historique de prix contradictoire : deux prix le 1er mars pour P1."""
    rows, total = _sales(150, ["M1"], ["P1"], seed)
    cat = [["P1", "Savon", "9.99"]]
    prices = [["2024-01-01", "M1", "P1", "2.00"], ["2024-03-01", "M1", "P1", "2.50"],
              ["2024-03-01", "M1", "P1", "2.70"], ["2024-04-01", "M1", "P1", "3.00"],
              ["2024-06-15", "M1", "P1", "4.00"]]                       # prix futur pour les ventes antérieures
    d = days(150)
    expected_default = {x: (2.0 if x < "2024-03-01" else (None if x < "2024-04-01" else 3.0)) for x in d}
    expected_low = {x: (2.0 if x < "2024-03-01" else (2.5 if x < "2024-04-01" else 3.0)) for x in d}
    return Company("AX", "catalogue et prix contradictoires", {
        "ventes.csv": csv_bytes(H, rows), "articles.csv": csv_bytes(["produit", "libelle", "prix"], cat),
        "prix.csv": csv_bytes(["date", "magasin", "produit", "prix"], prices)},
        {"rows": len(rows), "qty": total, "price_default": expected_default, "price_lowest": expected_low,
         "last_sale": d[-1]})


def company_ay(seed: int = 311) -> Company:
    """Promotions superposées : P1 en promotion du 1er au 10 mars et du 5 au 15 mars (6 jours communs, du 5 au 10)."""
    rows, total = _sales(150, ["M1"], ["P1", "P2"], seed)
    promos = [["P1", "M1", "2024-03-01", "2024-03-10", "20%"], ["P1", "M1", "2024-03-05", "2024-03-15", "10%"]]
    return Company("AY", "promotions superposées", {
        "ventes.csv": csv_bytes(H, rows),
        "promos.csv": csv_bytes(["produit", "magasin", "date debut", "date fin", "remise"], promos)},
        {"rows": len(rows), "qty": total, "promo_days_p1": 15, "stacked": 6})


def company_az(seed: int = 312) -> Company:
    """Stocks à granularités différentes : relevé par emplacement (réserve + rayon, 2 lignes par jour) et un
    inventaire hebdomadaire. Additionner les emplacements est une décision, jamais un défaut."""
    rows, total = _sales(150, ["M1"], ["P1"], seed)
    loc = [[d, "M1", "P1", "reserve", 5] for d in days(150)] + [[d, "M1", "P1", "rayon", 3] for d in days(150)]
    return Company("AZ", "stocks par emplacement", {
        "ventes.csv": csv_bytes(H, rows),
        "stock.csv": csv_bytes(["date", "magasin", "produit", "emplacement", "stock"], loc)},
        {"rows": len(rows), "qty": total, "stock_sum": 8, "conflicting_keys": 150})


def company_ba(seed: int = 313) -> Company:
    """Plusieurs devises et unités : fichier France (kg, EUR) et fichier Suisse (pièce, CHF), produits
    distincts ; quantités et montants jamais additionnés entre unités ou devises."""
    rng = np.random.default_rng(seed)
    fr, ch = [], []
    exp = {"kg": 0.0, "pièce": 0, "EUR": 0.0, "CHF": 0.0}
    for d in days(150):
        q = round(float(rng.integers(5, 40)) / 10, 1)
        fr.append([d, "M1", "VRAC", q, "kg", "2.40", "EUR"])
        exp["kg"] += q
        exp["EUR"] += q * 2.40
        n = int(rng.integers(1, 6))
        ch.append([d, "M9", "BOITE", n, "pièce", "3.10", "CHF"])
        exp["pièce"] += n
        exp["CHF"] += n * 3.10
    hdr = ["date", "magasin", "produit", "qte", "unite", "prix", "devise"]
    return Company("BA", "devises et unités", {"ventes_fr.csv": csv_bytes(hdr, fr), "ventes_ch.csv": csv_bytes(hdr, ch)},
                   {"kg": round(exp["kg"], 1), "piece": exp["pièce"], "EUR": round(exp["EUR"], 2),
                    "CHF": round(exp["CHF"], 2), "rows": 300})


def company_bb(seed: int = 314) -> Company:
    """Lignes invalides dans deux fichiers : date illisible, produit vide, quantité illisible, commande de test,
    ligne annulée. Rien ne disparaît à l'assemblage ; tout est compté par le rapport de qualité."""
    rows_a, ta = _sales(150, ["M1"], ["P1"], seed)
    rows_b, tb = _sales(150, ["M1"], ["P2"], seed + 1)
    a = [r + ["payée", ""] for r in rows_a]
    b = [r + ["payée", ""] for r in rows_b]
    a[10][0] = "pas une date"                       # enregistrement 11 de ventes_a.csv
    b[20][2] = ""                                   # enregistrement 21 de ventes_b.csv : produit vide
    b[30][3] = "abc"                                # enregistrement 31 : quantité illisible
    a[40][4] = "Annulée"                            # enregistrement 41 : annulation
    b[50][5] = "TEST"                               # enregistrement 51 : commande de test
    hdr = H + ["statut", "commande"]
    return Company("BB", "lignes invalides", {"ventes_a.csv": csv_bytes(hdr, a), "ventes_b.csv": csv_bytes(hdr, b)},
                   {"rows": 300, "bad": {("ventes_a.csv", 11): "date", ("ventes_b.csv", 21): "produit",
                                         ("ventes_b.csv", 31): "quantité"}})


ASSEMBLY_COMPANIES: Dict[str, Callable[[], Company]] = {
    "AO": company_ao, "AP": company_ap, "AQ": company_aq, "AR": company_ar, "AS": company_as, "AT": company_at,
    "AU": company_au, "AV": company_av, "AW": company_aw, "AX": company_ax, "AY": company_ay, "AZ": company_az,
    "BA": company_ba, "BB": company_bb,
}
