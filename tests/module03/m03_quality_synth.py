"""Entreprises synthétiques Y à AN (M03-L04, qualité des données).

Mêmes règles que `m03_synth` : 100 % synthétique, graine fixe, références (`expected`) calculées par le
générateur à partir de ce qu'il écrit, jamais par le code testé. Tailles petites (150 à 200 jours).
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import pandas as pd
from m03_synth import Company, csv_bytes, days

H = ["date", "magasin", "produit", "qte"]


def company_y(n_days: int = 150, seed: int = 201) -> Company:
    """Unicode et zéros initiaux : six codes distincts, dont des paires qui ne diffèrent que par l'écriture."""
    rng = np.random.default_rng(seed)
    codes = ["00123", "123", "Café", "CAFE", "Ελιά", "茶"]
    rows, per = [], {c: 0 for c in codes}
    for d in days(n_days):
        for c in codes:
            q = int(rng.integers(1, 5))
            per[c] += q
            rows.append([d, "Mägäsïn-01", c, q])
    return Company("Y", "Unicode et zéros initiaux", {"ventes_y.csv": csv_bytes(H, rows)},
                   {"per_code": per, "groups": 2})


def company_z(n_days: int = 150, seed: int = 202) -> Company:
    """Tickets bruts : plusieurs lignes par jour, retours négatifs, annulations (statut)."""
    rng = np.random.default_rng(seed)
    rows, gross, returns, cancelled = [], 0, 0, 0
    for i, d in enumerate(days(n_days)):
        for _ in range(int(rng.integers(2, 5))):
            q = int(rng.integers(1, 6))
            gross += q
            rows.append([d, "M1", "P1", q, "payée"])
        if i % 9 == 0:
            returns += 1
            rows.append([d, "M1", "P1", -1, "payée"])
        if i % 13 == 0:
            cancelled += 1
            rows.append([d, "M1", "P1", 7, "Annulée"])
    return Company("Z", "brut, retours, annulations", {"tickets_z.csv": csv_bytes(H + ["statut"], rows)},
                   {"gross": gross, "returns": returns, "cancelled_lines": cancelled})


def company_aa(n_days: int = 160, seed: int = 203) -> Company:
    """Jours absents et zéros explicites : un jour sur cinq absent, un sur sept écrit « 0 »."""
    rng = np.random.default_rng(seed)
    rows, status = [], {"observed": 0, "explicit_zero": 0, "unknown": 0}
    for i, d in enumerate(days(n_days)):
        if i and i % 5 == 0:
            status["unknown"] += 1
            continue
        q = 0 if i and i % 7 == 0 else int(rng.integers(1, 9))
        status["observed" if q else "explicit_zero"] += 1
        rows.append([d, "M1", "P1", q])
    return Company("AA", "jours absents et zéros explicites", {"ventes_aa.csv": csv_bytes(H, rows)},
                   {"status": status, "qty": sum(r[3] for r in rows)})


def company_ab(n_days: int = 154, seed: int = 204) -> Company:
    """Fermé le dimanche : aucune ligne le dimanche, ventes tous les autres jours."""
    rng = np.random.default_rng(seed)
    rows, sundays = [], 0
    for d in days(n_days):
        if pd.Timestamp(d).weekday() == 6:
            sundays += 1
            continue
        rows.append([d, "M1", "P1", int(rng.integers(3, 12))])
    first_is_sunday = pd.Timestamp(days(1)[0]).weekday() == 6
    last_is_sunday = pd.Timestamp(days(n_days)[-1]).weekday() == 6
    # dimanches entre la première et la dernière vente (ceux du bord ne sont pas dans la série)
    inner = sundays - int(first_is_sunday) - int(last_is_sunday)
    return Company("AB", "fermé le dimanche", {"ventes_ab.csv": csv_bytes(H, rows)},
                   {"closed_days": inner, "qty": sum(r[3] for r in rows)})


def company_ac(n_days: int = 150, seed: int = 205) -> Company:
    """Ruptures : stock fin de journée à 0 certains jours (ventes nulles écrites ces jours-là)."""
    rng = np.random.default_rng(seed)
    rows, stockouts = [], 0
    for i, d in enumerate(days(n_days)):
        if i and i % 11 == 0:
            stockouts += 1
            rows.append([d, "M1", "P1", 0, 0])
        else:
            rows.append([d, "M1", "P1", int(rng.integers(1, 7)), int(rng.integers(5, 40))])
    return Company("AC", "ruptures", {"ventes_ac.csv": csv_bytes(H + ["stock"], rows)},
                   {"stockout_days": stockouts})


def company_ad(n_days: int = 150, seed: int = 206) -> Company:
    """Prix manquants et promotions : pas de prix les 10 premiers jours, puis un prix absent un jour sur six ;
    promotion (« oui ») un jour sur dix."""
    rng = np.random.default_rng(seed)
    rows, src = [], {"observed": 0, "carried_forward": 0, "unknown": 0}
    for i, d in enumerate(days(n_days)):
        promo = "oui" if i % 10 == 3 else "non"
        if i < 10:
            price, kind = "", "unknown"
        elif i % 6 == 0:
            price, kind = "", "carried_forward"
        else:
            price, kind = f"{2.0 + 0.5 * (promo == 'non'):.2f}", "observed"
        src[kind] += 1
        rows.append([d, "M1", "P1", int(rng.integers(1, 9)), price, promo])
    return Company("AD", "prix manquants et promotions", {"ventes_ad.csv": csv_bytes(H + ["prix", "promo"], rows)},
                   {"price_source": src, "promo_days": sum(r[5] == "oui" for r in rows)})


def company_ae(n_days: int = 150, seed: int = 207) -> Company:
    """Transactions légitimes identiques : deux clients achètent la même chose le même jour (sans n° de ligne)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, d in enumerate(days(n_days)):
        rows.append([d, "M1", "P1", int(rng.integers(1, 4))])
        if i % 4 == 0:
            rows += [[d, "M1", "P1", 1], [d, "M1", "P1", 1]]          # deux ventes identiques, toutes deux réelles
    return Company("AE", "transactions identiques légitimes", {"ventes_ae.csv": csv_bytes(H, rows)},
                   {"qty": sum(r[3] for r in rows), "rows": len(rows)})


def company_af(n_days: int = 150, seed: int = 208) -> Company:
    """Doublons techniques : export répété de certaines lignes, avec leur numéro de ligne."""
    rng = np.random.default_rng(seed)
    rows, n = [], 0
    for i, d in enumerate(days(n_days)):
        n += 1
        rows.append([f"L{n:05d}", d, "M1", "P1", int(rng.integers(1, 6))])
    unique_qty = sum(r[4] for r in rows)
    repeated = [r for k, r in enumerate(rows) if k % 10 == 0]
    return Company("AF", "doublons techniques", {"ventes_af.csv": csv_bytes(["ligne"] + H, rows + repeated)},
                   {"qty": unique_qty, "duplicates": len(repeated)})


def company_ag(n_days: int = 150, seed: int = 209) -> Company:
    """Valeurs extrêmes légitimes : deux jours d'événement à 40 fois la vente habituelle."""
    rng = np.random.default_rng(seed)
    rows, spikes = [], []
    for i, d in enumerate(days(n_days)):
        q = int(rng.integers(4, 7))
        if i in (60, 120):
            q *= 40
            spikes.append(q)
        rows.append([d, "M1", "P1", q])
    return Company("AG", "valeurs extrêmes légitimes", {"ventes_ag.csv": csv_bytes(H, rows)},
                   {"qty": sum(r[3] for r in rows), "spikes": spikes})


def company_ah(n_days: int = 150, seed: int = 210) -> Company:
    """Devises et unités : magasin de Genève en CHF, de Lyon en EUR ; fromage au kg, pain à la pièce.
    Variantes : unités mêlées dans une série (refus) ; devises mêlées dans une série (prix inconnus)."""
    rng = np.random.default_rng(seed)
    head = H + ["prix", "devise", "unite"]
    ok, mixed_unit, mixed_cur = [], [], []
    for i, d in enumerate(days(n_days)):
        for store, cur in (("LYON", "EUR"), ("GENEVE", "CHF")):
            ok.append([d, store, "FROMAGE", f"{rng.integers(5, 30) / 10:.1f}", "18.50", cur, "kg"])
            ok.append([d, store, "PAIN", int(rng.integers(5, 20)), "1.20", cur, "pièce"])
        mixed_unit.append([d, "LYON", "FROMAGE", 2, "18.50", "EUR", "kg" if i % 2 else "pièce"])
        mixed_cur.append([d, "LYON", "PAIN", 3, "1.20", "EUR" if i % 2 else "CHF", "pièce"])
    return Company("AH", "devises et unités", {
        "ventes_ah.csv": csv_bytes(head, ok), "unites_melees.csv": csv_bytes(head, mixed_unit),
        "devises_melees.csv": csv_bytes(head, mixed_cur)},
        {"series": 4, "mixed_currency_rows": len(mixed_cur)})


def company_ai(n_days: int = 150, seed: int = 211) -> Company:
    """Quarantaine : dates illisibles, produit vide, code réservé, formule de tableur dans une cellule."""
    rng = np.random.default_rng(seed)
    rows, bad = [], 0
    for i, d in enumerate(days(n_days)):
        rows.append([d, "M1", "P1", int(rng.integers(1, 9))])
    rows[10] = ["32/13/2024", "M1", "P1", 5]
    rows[20] = [rows[20][0], "M1", "", 4]
    rows[30] = [rows[30][0], "M1", "__single__", 3]
    rows[40] = ["=1+1", "M1", "=HYPERLINK(\"http://exemple.invalid\")", 2]
    bad = 4
    return Company("AI", "quarantaine", {"ventes_ai.csv": csv_bytes(H, rows)},
                   {"rows": len(rows), "quarantined": bad,
                    "qty_valid": sum(int(r[3]) for k, r in enumerate(rows) if k not in (10, 20, 30, 40))})


def company_aj(n_days: int = 160, seed: int = 212) -> Company:
    """Import interrompu : deux dépôts complets ; le second échoue en cours de publication (test)."""
    rng = np.random.default_rng(seed)
    first = [[d, "M1", "P1", int(rng.integers(1, 9))] for d in days(n_days)]
    second = [[d, "M1", "P1", int(rng.integers(20, 30))] for d in days(n_days)]
    return Company("AJ", "import interrompu", {"depot1.csv": csv_bytes(H, first), "depot2.csv": csv_bytes(H, second)},
                   {"qty1": sum(r[3] for r in first)})


def company_ak(n_days: int = 60, seed: int = 213) -> Company:
    """Historique insuffisant : 60 jours (le minimum est 140)."""
    rng = np.random.default_rng(seed)
    rows = [[d, "M1", "P1", int(rng.integers(1, 9))] for d in days(n_days)]
    return Company("AK", "historique insuffisant", {"ventes_ak.csv": csv_bytes(H, rows)}, {"days": n_days})


def company_al(n_days: int = 150, seed: int = 214) -> Company:
    """Vente au poids : quantités décimales en kg (0,35 ; 1,2…), séparateur décimal virgule, CSV « ; »."""
    rng = np.random.default_rng(seed)
    rows, total = [], 0
    for d in days(n_days):
        for _ in range(3):
            grams = int(rng.integers(150, 1800))
            total += grams
            rows.append([d, "M1", "POMMES", f"{grams / 1000:.3f}".replace(".", ","), "kg"])
    return Company("AL", "vente au poids", {"ventes_al.csv": csv_bytes(H + ["unite"], rows, sep=";")},
                   {"kg_total_grams": total})


def company_am(n_days: int = 150, seed: int = 215) -> Company:
    """NA et NULL comme identifiants : des codes produit « NA », « NULL », « N/A », « None »."""
    rng = np.random.default_rng(seed)
    codes = ["NA", "NULL", "N/A", "None", "P1"]
    rows, per = [], {c: 0 for c in codes}
    for d in days(n_days):
        for c in codes:
            q = int(rng.integers(1, 5))
            per[c] += q
            rows.append([d, "M1", c, q])
    return Company("AM", "NA et NULL comme identifiants", {"ventes_am.csv": csv_bytes(H, rows)}, {"per_code": per})


def company_an(n_days: int = 150, seed: int = 216) -> Company:
    """Ventes nettes seulement : un total par jour, négatif certains jours (retours supérieurs aux ventes)."""
    rng = np.random.default_rng(seed)
    rows, negative, pos_total = [], 0, 0
    for i, d in enumerate(days(n_days)):
        q = -2 if i and i % 17 == 0 else int(rng.integers(1, 9))
        negative += q < 0
        pos_total += max(q, 0)
        rows.append([d, "M1", "P1", q])
    return Company("AN", "ventes nettes seulement", {"ventes_an.csv": csv_bytes(H, rows)},
                   {"negative_days": negative, "positive_total": pos_total})


QUALITY_COMPANIES: Dict[str, Callable[[], Company]] = {
    "Y": company_y, "Z": company_z, "AA": company_aa, "AB": company_ab, "AC": company_ac, "AD": company_ad,
    "AE": company_ae, "AF": company_af, "AG": company_ag, "AH": company_ah, "AI": company_ai, "AJ": company_aj,
    "AK": company_ak, "AL": company_al, "AM": company_am, "AN": company_an,
}
