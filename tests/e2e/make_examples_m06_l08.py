"""M06-L08 (§15) : génère les modèles de fichiers SYNTHÉTIQUES téléchargeables (`src/web/assets/exemples/`).

Déterministe (graine d'interface 6408, jamais une graine scientifique). Les fichiers sont des MODÈLES : les petits
modèles n'ont pas l'historique minimal d'un entraînement (indiqué dans l'interface) ; seul `ventes_demo_200_jours.csv`
permet de suivre le premier parcours jusqu'à la préparation des prévisions. Aucun fichier n'est publié dans un espace.
Contrôle : `tests/unit/test_m06_l08_examples.py` les fait passer dans les vrais lecteurs (M03, M05).
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "exemples"
SEED = 6408


def _write(name: str, df: pd.DataFrame) -> None:
    # « date » (date de l'information) en tête : la correspondance M05 prend le premier nom exact rencontré, et
    # « date_commande » pourrait sinon être lue comme la date de l'information
    first = [c for c in ("date", "date_connaissance") if c in df.columns]
    df = df[first + [c for c in df.columns if c not in first]]
    # point-virgule et virgule décimale : convention française courante, reconnue par le lecteur M03
    text = df.to_csv(index=False, sep=";", decimal=",", lineterminator="\n")
    (OUT / name).write_bytes(("\ufeff" + text).encode("utf-8"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    days = pd.date_range("2026-06-01", periods=14, freq="D")
    rows = [{"date": d.strftime("%d/%m/%Y"), "produit": p, "quantite": int(rng.poisson(lam))}
            for d in days for p, lam in (("000123", 12), ("Café moulu 250 g", 5))]
    _write("ventes_simple.csv", pd.DataFrame(rows))
    rows = [{"date": d.strftime("%d/%m/%Y"), "magasin": s, "produit": p, "quantite": int(rng.poisson(lam)),
             "prix_unitaire": price, "unite": "pièce", "devise": "XOF"}
            for d in days for s in ("M01", "M02") for p, lam, price in (("000123", 10, 650.0), ("THE-VERT", 4, 1250.5))]
    _write("ventes_multi_magasins_prix.csv", pd.DataFrame(rows))
    # jeu de démonstration complet : 200 jours, 2 magasins, 4 produits (saisonnalité hebdomadaire, une promotion)
    d200 = pd.date_range("2026-01-01", periods=200, freq="D")
    rows = []
    for s, scale in (("M01", 1.0), ("M02", 0.6)):
        for p, lam, price in (("000123", 14, 650.0), ("THE-VERT", 5, 1250.5), ("Riz 5 kg", 8, 4200.0), ("Savon", 6, 300.0)):
            for d in d200:
                promo = int(p == "Savon" and 120 <= (d - d200[0]).days < 127)
                week = 1.3 if d.dayofweek >= 5 else 1.0
                rows.append({"date": d.strftime("%Y-%m-%d"), "magasin": s, "produit": p,
                             "quantite": int(rng.poisson(lam * scale * week * (1.6 if promo else 1.0))),
                             "prix_unitaire": price, "promotion": promo})
    _write("ventes_demo_200_jours.csv", pd.DataFrame(rows))
    k = "2026-06-14T18:00:00"
    _write("inventaire_releves.csv", pd.DataFrame([
        {"date": "2026-06-14", "date_connaissance": k, "magasin": s, "produit": p, "mesure": m, "quantite": q, "unite": "pièce"}
        for s, p, m, q in (("M01", "000123", "physique", 48), ("M01", "000123", "disponible", 45),
                           ("M02", "THE-VERT", "physique", 12), ("M02", "THE-VERT", "disponible", 12))]))
    _write("commandes_fournisseur.csv", pd.DataFrame([
        {"commande": "CF-2026-001", "ligne": 1, "fournisseur": "F-SUD", "magasin": "M01", "produit": "000123",
         "quantite_commandee": 60, "quantite_annulee": "", "unite": "pièce", "date_commande": "2026-06-10",
         "date_reception_prevue": "2026-06-17", "statut": "partiellement_recue", "date": "2026-06-10",
         "date_connaissance": "2026-06-10T09:00:00"},
        {"commande": "CF-2026-001", "ligne": 2, "fournisseur": "F-SUD", "magasin": "M02", "produit": "THE-VERT",
         "quantite_commandee": 24, "quantite_annulee": 0, "unite": "pièce", "date_commande": "2026-06-10",
         "date_reception_prevue": "2026-06-18", "statut": "ouverte", "date": "2026-06-10",
         "date_connaissance": "2026-06-10T09:00:00"}]))
    _write("receptions.csv", pd.DataFrame([
        {"reception": "R-0001", "commande": "CF-2026-001", "ligne": 1, "magasin": "M01", "produit": "000123",
         "quantite_recue": 36, "unite": "pièce", "date": "2026-06-13", "date_connaissance": "2026-06-13T16:00:00"}]))
    _write("delais_fournisseur.csv", pd.DataFrame([
        {"fournisseur": "F-SUD", "produit": "", "delai": 7, "date": "2026-06-01", "date_connaissance": "2026-06-01T08:00:00"},
        {"fournisseur": "F-SUD", "produit": "THE-VERT", "delai": 9, "date": "2026-06-01", "date_connaissance": "2026-06-01T08:00:00"}]))
    _write("contraintes_commande.csv", pd.DataFrame([
        {"fournisseur": "F-SUD", "produit": "000123", "unite": "pièce", "colisage": 12, "minimum_commande": 24,
         "multiple": 12, "date": "2026-06-01", "date_connaissance": "2026-06-01T08:00:00"}]))


if __name__ == "__main__":
    main()
