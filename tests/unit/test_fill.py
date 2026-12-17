"""Compléter le fichier d'une entreprise avec nos prévisions (src/workspace/fill.py)."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

from src.workspace import assemble as asm
from src.workspace import fill

END = pd.Timestamp("2026-12-13")
STORES = ["S01", "S02"]
PRODUCTS = ["0042", "A7", "Pain (P9)"]
RATE = {"S01": 1.5, "S02": 0.5}          # ventes prévues par jour, tous produits


def fc(H):
    return pd.DataFrame([{"store": s, "product": p, "h": h, "pred": RATE[s]}
                         for s in STORES for p in PRODUCTS for h in range(1, H + 1)])


def run(files, **kw):
    return fill.fill_files(files, fc, END, STORES, PRODUCTS, **{"horizon": 7, **kw})


def csv_out(outs):
    (name, data), = outs
    return name, pd.read_csv(io.StringIO(data.decode("utf-8-sig")), sep=";", dtype=str, keep_default_na=False)


def test_csv_periods_codes_and_remarks():
    txt = ("Code article;Désignation;Magasin;Du;Au;Quantité attendue;Quantité prévue\n"
           "42;Lait;S1;14/12/2026;20/12/2026;9;\n"          # code sans zéros, magasin « S1 » = « S01 »
           "A7;Beurre;;;;;\n"                                # tous magasins, 7 prochains jours
           "P9;Pain;S02;01/12/2026;15/12/2026;;\n"          # en partie passée, code entre parenthèses
           "ZZ;Inconnu;S01;;;;\n"
           "A7;Beurre;S01;;;;7\n")                           # valeur saisie : jamais écrasée
    outs, rep = run([("commande.csv", txt.encode("cp1252"))])
    name, df = csv_out(outs)
    assert name == "commande_previsions.csv"
    assert list(df.columns[:7]) == ["Code article", "Désignation", "Magasin", "Du", "Au", "Quantité attendue",
                                    "Quantité prévue"]
    q = df["Quantité prévue"].tolist()
    assert q == ["11", "14", "1", "", "7"]             # 7 × 1,5 = 10,5 → 11 ; 7 × (1,5 + 0,5) ; 2 × 0,5
    assert "absent de vos ventes" in df["Remarque prévision"][3]
    assert "en partie passée" in df["Remarque prévision"][2]
    e = rep["files"][0]
    assert e["columns"]["fill"] == "Quantité prévue" and not e["created"]
    assert e["kept"] == 1 and e["unknown_products"] == 1 and e["examples_unknown"] == ["ZZ"]
    assert e["expected"] == {"column": "Quantité attendue", "rows": 1, "theirs": 9.0, "ours": 11.0}


def test_new_column_when_none_to_fill_and_never_renamed_over():
    txt = "produit;magasin\nA7;S01\n0042;S02\n"
    outs, rep = run([("liste.csv", txt.encode())], horizon=14)
    _, df = csv_out(outs)
    assert list(df.columns) == ["produit", "magasin", "Quantité prévue"]
    assert df["Quantité prévue"].tolist() == ["21", "7"]
    assert rep["files"][0]["created"] and rep["files"][0]["period"] == ["2026-12-14", "2026-12-27"]


def test_partly_filled_quantity_column_is_company_data_not_overwritten():
    # « Quantité » en partie remplie, sans mot « prévision » : ce sont des données de l'entreprise
    txt = "produit;Quantité\nA7;3\n0042;\n"
    outs, _ = run([("x.csv", txt.encode())])
    _, df = csv_out(outs)
    assert df["Quantité"].tolist() == ["3", ""]
    assert "Quantité prévue" in df.columns


def test_small_values_are_not_rounded_to_zero():
    txt = "produit;magasin;date;prévision\nA7;S02;15/12/2026;\n"
    outs, _ = run([("x.csv", txt.encode())])
    _, df = csv_out(outs)
    assert df["prévision"].tolist() == ["0,5"]


def _workbook():
    wb = Workbook()
    ws = wb.active
    ws.title = "Commande"
    ws["A1"] = "Bon de commande semaine 51"            # titre au-dessus des en-têtes
    for col, v in zip("ABCD", ["Produit", "Magasin", "Date", "Prévision"]):
        ws[f"{col}3"] = v
        ws[f"{col}3"].font = Font(bold=True)
    for i, (p, s, d) in enumerate([("0042", "S01", "2026-12-15"), ("a7", "S02", "2026-12-16"),
                                   ("A7", "S01", "2027-06-01")], start=4):
        ws.cell(i, 1, p)
        ws.cell(i, 2, s)
        ws.cell(i, 3, pd.Timestamp(d).to_pydatetime())
    ws["F10"] = "=SUM(D4:D6)"
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


def test_excel_filled_in_place_with_format_and_formulas_kept():
    outs, rep = run([("bon.xlsx", _workbook())])
    (name, data), = outs
    assert name == "bon_previsions.xlsx"
    ws = load_workbook(io.BytesIO(data))["Commande"]
    assert ws["A1"].value == "Bon de commande semaine 51" and ws["A3"].font.b
    assert [ws["D4"].value, ws["D5"].value, ws["D6"].value] == [2, 0.5, None]
    assert "90 jours" in ws["E6"].value and ws["E3"].value == "Remarque prévision" and ws["E3"].font.b
    assert ws["F10"].value == "=SUM(D4:D6)"
    assert rep["files"][0]["columns"]["fill"] == "Prévision"


def test_several_files_and_problems_reported():
    outs, rep = run([("a.csv", b"produit;prevision\nA7;\n"), ("b.csv", b"foo;bar\n1;2\n"), ("c.xls", b"x")])
    assert [n for n, _ in outs] == ["a_previsions.csv"]
    assert any("xls" in n for n in rep["notes"])
    assert any(f.get("problem") for f in rep["files"])


def test_zip_archive_members_are_streamed_into_fill_pipeline():
    archive = io.BytesIO()
    source = b"produit;magasin\nA7;S01\n"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr("commandes/commande.csv", source)
    outputs, report = run([("commandes.zip", archive.getvalue())])
    assert outputs[0][0] == "commande_previsions.csv"
    assert report["files"][0]["filled"] == 1
    assert csv_out(outputs)[1]["Quantité prévue"].tolist() == ["11"]


def test_fill_csv_obeys_import_row_budget(monkeypatch):
    monkeypatch.setattr(asm, "MAX_IMPORT_ROWS", 2)
    with pytest.raises(asm.ImportLimitError, match="lignes"):
        run([("large.csv", b"produit;magasin\nA7;S01\nA7;S02\n")])


def test_nothing_usable_raises_a_clear_message():
    with pytest.raises(fill.FillError, match="produits"):
        run([("b.csv", b"foo;bar\n1;2\n")])


def test_template_lists_series_for_next_days():
    t = fill.template(pd.DataFrame({"store": ["S01"], "product": ["A7"]}), END, 7)
    df = pd.read_csv(io.StringIO(t.lstrip("﻿")), sep=";", dtype=str, keep_default_na=False)
    assert df.iloc[0].tolist() == ["S01", "A7", "14/12/2026", "20/12/2026", ""]
    outs, _ = run([("modele.csv", t.encode("utf-8"))])
    _, back = csv_out(outs)
    assert back["Quantité prévue"].tolist() == [str(int(np.floor(7 * 1.5 + 0.5)))]


def test_period_beyond_limit_is_left_empty_not_partially_summed():
    """Un mois qui dépasse la limite des 90 jours : une somme partielle passerait pour le total du mois."""
    txt = "produit;magasin;du;au;prévision\nA7;S01;01/03/2027;31/03/2027;\nA7;S01;01/12/2026;15/12/2026;\n"
    outs, rep = run([("x.csv", txt.encode())])
    _, df = csv_out(outs)
    assert df["prévision"].tolist() == ["", "3"]                  # 2 jours à venir × 1,5
    assert "au-delà de 90 jours" in df["Remarque prévision"][0]
    assert rep["files"][0]["max_day"] == 2
