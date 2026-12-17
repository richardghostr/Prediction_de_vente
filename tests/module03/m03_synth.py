"""Générateurs synthétiques du module 03 (entreprises A à J et petits jeux de sondes).

Règles :
- 100 % synthétique, graine fixe par entreprise : même appel = mêmes octets (CSV) ou mêmes cellules (XLSX).
- Les références (`expected`) sont calculées **par le générateur**, à partir des valeurs qu'il écrit,
  jamais par le code d'ingestion testé : pas de test circulaire.
- Tailles par défaut petites (< 5 000 lignes) pour rester sous la seconde ; paramétrables pour L08.
"""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

START = "2024-01-01"


def days(n: int = 200, start: str = START) -> List[str]:
    return list(pd.date_range(start, periods=n, freq="D").strftime("%Y-%m-%d"))


def csv_bytes(header: List[str], rows: List[List[object]], sep: str = ",", encoding: str = "utf-8") -> bytes:
    lines = [sep.join(header)] + [sep.join("" if v is None else str(v) for v in r) for r in rows]
    return ("\n".join(lines) + "\n").encode(encoding)


def xlsx_bytes(sheets: Dict[str, List[List[object]]]) -> bytes:
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def zip_bytes(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))    # horodatage fixe : octets stables
            zf.writestr(info, data)
    return buf.getvalue()


@dataclass
class Company:
    key: str
    description: str
    files: Dict[str, bytes]
    expected: Dict[str, object] = field(default_factory=dict)
    cells: Dict[str, List[List[object]]] = field(default_factory=dict)   # contenu XLSX, pour l'empreinte

    def digest(self) -> str:
        """Empreinte stable : octets des fichiers texte, valeurs des cellules pour les classeurs."""
        h = hashlib.sha256()
        for name in sorted(self.files):
            h.update(name.encode())
            if name.endswith(".xlsx"):
                h.update(repr(self.cells[name]).encode())
            else:
                h.update(self.files[name])
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Entreprises A à J (docs/module_03/PLAN_VALIDATION.md §2), version réduite par défaut
# ---------------------------------------------------------------------------
def company_a(n_days: int = 160, seed: int = 101) -> Company:
    """Commerce FR : un CSV cp1252, « ; », décimales « , », en-têtes accentués, 3 magasins × 4 produits."""
    rng = np.random.default_rng(seed)
    rows, qty_total, revenue = [], 0, 0.0
    for d in days(n_days):
        for s in ("Lyon", "Nîmes", "Sète"):
            for p, price in (("CAFÉ-250", 3.5), ("THÉ-100", 2.25), ("SUCRE-1K", 1.1), ("LAIT-1L", 0.95)):
                q = int(rng.integers(1, 9))
                qty_total += q
                revenue += q * price
                rows.append([d, s, p, f"Libellé {p}", q, f"{price:.2f}".replace(".", ",")])
    header = ["Date", "Magasin", "Code article", "Libellé", "Qté vendue", "Prix unitaire"]
    return Company("A", "CSV français cp1252", {"ventes_a.csv": csv_bytes(header, rows, ";", "cp1252")},
                   {"qty_total": qty_total, "revenue_total": round(revenue, 2), "n_series": 12, "rows": len(rows)})


def company_b(n_days: int = 150, seed: int = 102) -> Company:
    """Excel anglais : feuille Sales avec 2 lignes de titre, Products, Notes ; SKU numériques."""
    rng = np.random.default_rng(seed)
    sales = [["Monthly export — store 12"], [None], ["Date", "SKU", "Units sold"]]
    qty_total = 0
    for d in days(n_days):
        for sku in (42, 1001, 77):
            q = int(rng.integers(0, 6))
            qty_total += q
            sales.append([pd.Timestamp(d).to_pydatetime(), sku, q])
    products = [["SKU", "Product name"], ["00042", "Green tea"], ["01001", "Black tea"], ["00077", "Mint"]]
    notes = [["Free text: figures exported by the accountant"]]
    cells = {"Sales": sales, "Products": products, "Notes": notes}
    return Company("B", "Excel anglais multi-feuilles", {"export_b.xlsx": xlsx_bytes(cells)},
                   {"qty_total": qty_total, "n_products": 3}, cells={"export_b.xlsx": cells})


def company_c(n_days: int = 150, seed: int = 103) -> Company:
    """Multi-fichiers : ventes, produits (une clé en double), magasins, promotions, stocks."""
    rng = np.random.default_rng(seed)
    d = days(n_days)
    sales, qty_total = [], 0
    for day in d:
        for s in ("S1", "S2"):
            for p in ("P1", "P2", "P3"):
                q = int(rng.integers(0, 7))
                qty_total += q
                sales.append([day, s, p, q])
    products = [["P1", "Pain"], ["P2", "Beurre"], ["P3", "Lait"], ["P3", "Lait entier"]]
    stores = [["S1", "Nord"], ["S2", "Sud"]]
    promos = [["2024-02-01", "2024-02-10", "S1", "P1", "oui"]]
    stocks = [[day, s, p, 5] for day in d[::7] for s in ("S1", "S2") for p in ("P1", "P2", "P3")]
    files = {
        "ventes.csv": csv_bytes(["date", "magasin", "produit", "qte"], sales),
        "produits.csv": csv_bytes(["produit", "libelle"], products),
        "magasins.csv": csv_bytes(["magasin", "nom_magasin"], stores),
        "promotions.csv": csv_bytes(["debut", "fin", "magasin", "produit", "promo"], promos),
        "stocks.csv": csv_bytes(["date", "magasin", "produit", "stock"], stocks),
    }
    return Company("C", "multi-fichiers", files,
                   {"qty_total": qty_total, "sales_rows": len(sales), "duplicate_catalog_keys": ["P3"]})


def company_d(n_days: int = 160, seed: int = 104) -> Company:
    """Total journalier sans produit ni magasin."""
    rng = np.random.default_rng(seed)
    rows = [[day, int(rng.integers(50, 120))] for day in days(n_days)]
    return Company("D", "journalier agrégé sans produit",
                   {"totaux_d.csv": csv_bytes(["date", "total_ventes"], rows)},
                   {"qty_total": sum(r[1] for r in rows), "has_product": False})


def company_e(n_stores: int = 2, n_products: int = 5, n_days: int = 150, seed: int = 105) -> Company:
    """Volume paramétrable (palier par défaut minuscule ; les paliers L08 l'agrandissent)."""
    rng = np.random.default_rng(seed)
    d = days(n_days)
    q = rng.poisson(0.7, size=(n_days, n_stores, n_products))
    rows = [[d[i], f"S{s}", f"P{p:05d}", int(q[i, s, p])]
            for i in range(n_days) for s in range(n_stores) for p in range(n_products)]
    return Company("E", "volume", {"volume_e.csv": csv_bytes(["date", "store", "sku", "qty"], rows)},
                   {"qty_total": int(q.sum()), "rows": len(rows), "n_series": n_stores * n_products})


def company_f(n_days: int = 200, seed: int = 106) -> Company:
    """Qualité : doublons exacts avec n° de ligne, dates illisibles (< 1 %), date en 1970."""
    rng = np.random.default_rng(seed)
    rows, line = [], 0
    for day in days(n_days):
        for p in ("A", "B"):
            line += 1
            rows.append([f"L{line:06d}", day, p, int(rng.integers(1, 5))])
    valid_qty = sum(r[3] for r in rows)
    dup = [list(r) for r in rows[:6]]                     # export répété : mêmes n° de ligne
    bad_dates = [[f"X{i}", "32/13/2024", "A", 1] for i in range(2)]
    epoch = [["Z1", "1970-01-01", "A", 9]]
    all_rows = rows + dup + bad_dates + epoch
    return Company("F", "anomalies de qualité",
                   {"qualite_f.csv": csv_bytes(["ligne", "date", "produit", "qte"], all_rows)},
                   {"valid_qty_total": valid_qty, "exact_duplicates": len(dup), "unreadable_dates": len(bad_dates),
                    "epoch_rows": len(epoch), "rows": len(all_rows)})


def company_g(n_days: int = 150, seed: int = 107) -> Company:
    """Retours : ventes, retours négatifs, annulations (statut)."""
    rng = np.random.default_rng(seed)
    rows, gross, returns, cancelled = [], 0, 0, 0
    for i, day in enumerate(days(n_days)):
        for _ in range(3):
            q = int(rng.integers(1, 6))
            gross += q
            rows.append([day, "A", q, "validée"])
        if i % 10 == 0:
            returns += 2
            rows.append([day, "A", -2, "validée"])
        if i % 15 == 0:
            cancelled += 4
            rows.append([day, "A", 4, "annulée"])
    return Company("G", "retours et annulations",
                   {"tickets_g.csv": csv_bytes(["date", "produit", "qte", "statut"], rows)},
                   {"gross": gross, "returns": returns, "cancelled": cancelled, "net": gross - returns})


def company_h(seed: int = 108) -> Company:
    """Incrémental : 4 dépôts (S1 janv.-juin, S2 juil.-déc., correction oct.-déc., S2 renommé/réordonné)."""
    rng = np.random.default_rng(seed)
    year = days(366, "2024-01-01")
    q = {day: int(rng.integers(1, 9)) for day in year}
    h1 = [[day, "P1", q[day]] for day in year if day < "2024-07-01"]
    h2 = [[day, "P1", q[day]] for day in year if day >= "2024-07-01"]
    h3 = [[day, "P1", q[day] + (1 if day >= "2024-10-01" else 0)] for day in year if day >= "2024-10-01"]
    h4 = [[r[2], r[1], r[0]] for r in reversed(h2)]
    files = {"depot1.csv": csv_bytes(["date", "produit", "qte"], h1),
             "depot2.csv": csv_bytes(["date", "produit", "qte"], h2),
             "depot3.csv": csv_bytes(["date", "produit", "qte"], h3),
             "depot4.csv": csv_bytes(["qte", "produit", "date"], h4)}
    return Company("H", "incrémental", files,
                   {"qty_h1": sum(r[2] for r in h1), "qty_h2": sum(r[2] for r in h2), "rows_h1": len(h1)})


def company_i(n_days: int = 180, seed: int = 109) -> Company:
    """Intermittent : 70 % de jours sans ligne, fermetures (dimanches), ruptures (stock 0)."""
    rng = np.random.default_rng(seed)
    rows, status = [], {"observed": 0, "closed": 0, "stockout": 0, "absent": 0}
    for day in days(n_days):
        ts = pd.Timestamp(day)
        if ts.dayofweek == 6:
            status["closed"] += 1
            continue
        r = rng.random()
        if r < 0.7:
            status["absent"] += 1
        elif r < 0.75:
            status["stockout"] += 1
            rows.append([day, "P1", 0, 0])
        else:
            status["observed"] += 1
            rows.append([day, "P1", int(rng.integers(1, 4)), 10])
    calendar = [[day, "fermé"] for day in days(n_days) if pd.Timestamp(day).dayofweek == 6]
    return Company("I", "intermittent", {"ventes_i.csv": csv_bytes(["date", "produit", "qte", "stock"], rows),
                                         "calendrier_i.csv": csv_bytes(["date", "evenement"], calendar)},
                   {"status_counts": status})


def company_j(seed: int = 110) -> Company:
    """Identifiants piégés et dates MM/JJ toutes ambiguës."""
    codes = ["00123", "123", "A-1", "A1", "LAIT 1L", "LAIT1L"]
    rows = []
    for m in range(1, 13):
        for d in range(1, 13):
            for i, c in enumerate(codes):
                rows.append([f"{m:02d}/{d:02d}/2024", c, i + 1])
    return Company("J", "identifiants piégés", {"ventes_j.csv": csv_bytes(["date", "code", "qte"], rows)},
                   {"n_products": len(codes), "first_dates": ["2024-01-01", "2024-01-02"],
                    "qty_per_code_day": {c: i + 1 for i, c in enumerate(codes)}})


COMPANIES: Dict[str, Callable[[], Company]] = {
    "A": company_a, "B": company_b, "C": company_c, "D": company_d, "E": company_e,
    "F": company_f, "G": company_g, "H": company_h, "I": company_i, "J": company_j,
}
