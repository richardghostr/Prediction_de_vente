"""Fichiers synthétiques de la recette navigateur : python -X utf8 tests/e2e/make_files.py <dossier>."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    prods = [("A-001", 2.5), ("A-002", 4.1), ("B-010", 1.2)]
    days = [pd.Timestamp(2024, m, d) for m in range(1, 13) for d in range(1, 13)]   # jour et mois ≤ 12
    rows = [[d.strftime("%d/%m/%Y"), p, "M01", int(rng.integers(0, 15)), f"{pr:.2f}".replace(".", ",")]
            for p, pr in prods for d in days]                                       # trié par produit
    pd.DataFrame(rows, columns=["Date", "Produit", "Magasin", "Quantité", "Prix"]).to_csv(
        out / "ventes_jjmm_ambigu.csv", sep=";", index=False)
    rows = [[d.strftime("%Y-%m-%d"), p, "M01", int(rng.integers(0, 15)), f"{pr:.2f}".replace(".", ",")]
            for p, pr in prods for d in pd.date_range("2025-01-01", "2025-06-30")]
    pd.DataFrame(rows, columns=["Date", "Produit", "Magasin", "Quantité", "Prix"]).to_csv(
        out / "ventes_iso.csv", sep=";", index=False)
    # L04 : une ligne à date illisible (quarantaine) dont le produit est une formule de tableur
    rows[10] = ["pas une date", '=HYPERLINK("http://exemple.invalid")', "M01", 3, "2,50"]
    pd.DataFrame(rows, columns=["Date", "Produit", "Magasin", "Quantité", "Prix"]).to_csv(
        out / "ventes_quarantaine.csv", sep=";", index=False)
    # L05 : deux exports qui se recouvrent en mars (chiffres différents) et un catalogue d'articles
    d = pd.date_range("2025-01-01", "2025-05-31")
    t1 = [[x.strftime("%Y-%m-%d"), "M01", "00123", int(rng.integers(1, 9))] for x in d[:90]]
    t2 = [[x.strftime("%Y-%m-%d"), "M01", "00123", int(rng.integers(10, 19))] for x in d[59:]]
    cols = ["Date", "Magasin", "Code article", "Quantité"]
    pd.DataFrame(t1, columns=cols).to_csv(out / "export_t1.csv", sep=";", index=False)
    pd.DataFrame(t2, columns=cols).to_csv(out / "export_t2.csv", sep=";", index=False)
    pd.DataFrame([["00123", "Yaourt nature"]], columns=["Code article", "Libellé"]).to_csv(
        out / "articles.csv", sep=";", index=False)
    # M03-L07 : scénario H (ajout, correction, ancien fichier renommé/réordonné) et codes sans rapport
    def h(start, end, bump=0, stores=("M1", "M2")):
        return pd.DataFrame([{"Date": x.strftime("%Y-%m-%d"), "Magasin": s, "Article": p,
                              "Quantité": (x.dayofyear * 5 + ord(s[-1]) + 2 * ord(p[-1])) % 7 + 1 + bump}
                             for x in pd.date_range(start, end) for s in stores for p in ("A1", "A2")])
    h("2024-01-01", "2024-06-30").to_csv(out / "h_base.csv", sep=";", index=False)
    suite = h("2024-07-01", "2024-12-31")
    suite.to_csv(out / "h_suite.csv", sep=";", index=False)
    h("2024-10-01", "2024-12-31", bump=2).to_csv(out / "h_correction.csv", sep=";", index=False)
    suite.sample(frac=1, random_state=4)[["Quantité", "Article", "Magasin", "Date"]].to_csv(
        out / "h_ancien.csv", sep=";", index=False)
    h("2024-03-01", "2024-10-31", stores=("M9",)).to_csv(out / "h_autre.csv", sep=";", index=False)
    (out / "assemblage_attendu.json").write_text(json.dumps(
        {"keep_all": sum(r[3] for r in t1 + t2), "rows": len(t1) + len(t2)}), encoding="utf-8")
    l09(out / "l09")


def l09(out: Path) -> None:
    """M03-L09 : entreprises synthétiques A (CSV cp1252), C (multi-fichiers), F (qualité), H (incrémental) du
    plan de validation, telles que les tests les construisent (`tests/module03/m03_synth.py`)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "module03"))
    import m03_synth  # noqa: E402 — générateur partagé avec les tests

    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for key in ("A", "C", "F", "H"):
        company = m03_synth.COMPANIES[key]()
        for name, data in company.files.items():
            (out / name).write_bytes(data)
        expected[key] = company.expected
    (out / "attendu.json").write_text(json.dumps(expected, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
