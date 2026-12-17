"""L00 — formats de fichiers et cohérence aperçu / import ([A] caractérisation, [B] non-régression,
[C] défaut connu)."""
from __future__ import annotations

import pandas as pd
import pytest
from m03_defects import known_defect
from m03_synth import csv_bytes, days, xlsx_bytes, zip_bytes

from src.workspace import assemble as asm

BUDGET = {"rows": 0, "cells": 0}
HEADER = ["date", "produit", "qte"]
ROWS = [[d, "CAFÉ", 2] for d in days(30)]


def _read(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return asm.read_csv_path(p, dict(BUDGET))[0]


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_b_separators_and_encodings(tmp_path, sep, encoding):
    df = _read(tmp_path, "f.csv", csv_bytes(HEADER, ROWS, sep, encoding))
    assert list(df.columns) == HEADER
    assert df["produit"].unique().tolist() == ["CAFÉ"]
    assert len(df) == len(ROWS)


def test_b_values_are_read_as_text(tmp_path):
    """[B] Tout est lu en texte : zéros initiaux et grands entiers intacts avant toute conversion."""
    rows = [["2024-01-01", "00042", "1"], ["2024-01-02", "9007199254740993", "1"]]
    df = _read(tmp_path, "f.csv", csv_bytes(["date", "sku", "qte"], rows))
    assert df["sku"].tolist() == ["00042", "9007199254740993"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_b_preview_matches_import_for_utf8(tmp_path, encoding):
    from src.serve import web
    p = tmp_path / "f.csv"
    p.write_bytes(csv_bytes(["Date", "Quantité vendue", "Article"], [[d, 1, "É"] for d in days(20)], ";", encoding))
    assert list(web._read_csv(p, 5).columns) == list(asm.read_csv_path(p, dict(BUDGET))[0].columns)


@known_defect("ING-03", "aperçu utf-8+replace contre import cp1252")
def test_c_preview_matches_import_for_cp1252(tmp_path):
    from src.serve import web
    p = tmp_path / "f.csv"
    p.write_bytes(csv_bytes(["Date", "Quantité vendue"], [[d, 1] for d in days(20)], ";", "cp1252"))
    assert list(web._read_csv(p, 5).columns) == list(asm.read_csv_path(p, dict(BUDGET))[0].columns)


@known_defect("ING-22", "BOM UTF-16 ignoré")
@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_c_utf16(tmp_path, encoding):
    data = ("﻿" if encoding != "utf-16" else "") + "date\tproduit\tqte\n2024-01-01\tA\t1\n"
    try:
        df = _read(tmp_path, "u.txt", data.encode(encoding))
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(str(exc)) from exc
    assert list(df.columns) == HEADER


def test_b_xlsx_sheet_read_with_header_offset(tmp_path):
    p = tmp_path / "f.xlsx"
    p.write_bytes(xlsx_bytes({"Ventes": [["Export du 01/02"], [None], HEADER] + ROWS}))
    tables, _ = asm.read_tables([("f.xlsx", p)])
    assert list(tables[0].df.columns) == HEADER
    assert len(tables[0].df) == len(ROWS)


def test_b_zip_members_are_read(tmp_path):
    p = tmp_path / "f.zip"
    p.write_bytes(zip_bytes({"ventes.csv": csv_bytes(HEADER, ROWS), "lisezmoi.txt": b"notes"}))
    tables, _ = asm.read_tables([("f.zip", p)])
    sales = [t for t in tables if t.name.endswith("ventes.csv")]
    assert len(sales) == 1 and len(sales[0].df) == len(ROWS)


def test_a_header_only_file_gives_an_empty_table(tmp_path):
    """[A] En-têtes sans ligne : table vide ; le refus vient ensuite de normalize (« aucune vente »)."""
    assert _read(tmp_path, "h.csv", b"date,produit,qte\n").shape == (0, 3)


@known_defect("ING-32", "fichier vide : EmptyDataError anglaise")
def test_c_empty_file_gives_a_french_validation_error(tmp_path):
    from src.data.load import DataValidationError
    try:
        _read(tmp_path, "vide.csv", b"")
    except DataValidationError:
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"{type(exc).__name__}: {exc}") from exc
    raise AssertionError("fichier vide accepté")


@known_defect("ING-31", "ligne trop longue : champs excédentaires pris comme index, colonnes décalées")
def test_c_ragged_rows_are_not_silently_shifted(tmp_path):
    try:
        df = _read(tmp_path, "r.csv", b"date,produit,qte\n2024-01-01,A,1,9,9\n2024-01-02,A,2\n")
    except Exception:  # noqa: BLE001 — refus explicite acceptable
        return
    assert df.iloc[0]["date"] == "2024-01-01" and df.iloc[0]["qte"] == "1"


def test_b_import_limits_still_apply_in_reader(tmp_path, monkeypatch):
    """[B] Les limites du module 02 restent appliquées par le lecteur (ne pas les abaisser)."""
    monkeypatch.setattr(asm, "MAX_IMPORT_ROWS", 10)
    with pytest.raises(asm.ImportLimitError):
        _read(tmp_path, "big.csv", csv_bytes(HEADER, ROWS))


def test_b_identical_frames_from_reader_and_pandas_oracle(tmp_path):
    """[B] Le lecteur rend exactement ce qu'un oracle pandas minimal lit du même fichier UTF-8."""
    data = csv_bytes(HEADER, ROWS, ";")
    df = _read(tmp_path, "o.csv", data)
    oracle = pd.read_csv(tmp_path / "o.csv", sep=";", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(df.reset_index(drop=True), oracle)
