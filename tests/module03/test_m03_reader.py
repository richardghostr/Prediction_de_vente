"""M03-L02 — lecteur unifié et profilage adaptatif : non-régressions des défauts corrigés et règles du lot.

Données synthétiques uniquement ; espaces de travail isolés (`new_ws`) ; aucun accès réseau.
"""
from __future__ import annotations

import json
import uuid
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_synth import COMPANIES, csv_bytes, days, xlsx_bytes, zip_bytes

from src.data.load import DataValidationError
from src.ingestion import dates as dates_mod
from src.ingestion import numbers
from src.ingestion import reader
from src.ingestion.diagnostics import ReadError
from src.workspace import assemble as asm
from src.workspace import ingest as ing

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAP = {"date": "date", "product_id": "p", "quantity": "q"}


def _file(tmp_path, data: bytes, name: str = "f.csv"):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _scan(tmp_path, data: bytes, name: str = "f.csv", **kw):
    return reader.scan_csv(_file(tmp_path, data, name), **kw)


def _no_replacement(frame: pd.DataFrame) -> bool:
    texts = [str(c) for c in frame.columns] + [v for v in frame.to_numpy().ravel() if isinstance(v, str)]
    return not any("\ufffd" in t for t in texts)


# ---------------------------------------------------------------------------
# Encodages (ING-04, ING-22)
# ---------------------------------------------------------------------------
TEXT = "date;produit;qte\n2024-01-01;CAFÉ;1\n2024-01-02;THÉ VERT;2\n"


@pytest.mark.parametrize("encoding,bom,label", [
    ("utf-8", b"", "UTF-8"), ("utf-8", b"\xef\xbb\xbf", "UTF-8"), ("cp1252", b"", "Windows-1252"),
    ("utf-16-le", b"\xff\xfe", "UTF-16 LE"), ("utf-16-be", b"\xfe\xff", "UTF-16 BE"),
    ("utf-32-le", b"\xff\xfe\x00\x00", "UTF-32 LE"), ("utf-32-be", b"\x00\x00\xfe\xff", "UTF-32 BE"),
])
def test_unicode_encodings_are_read_with_their_real_headers(tmp_path, encoding, bom, label):
    profile, frame = _scan(tmp_path, bom + TEXT.encode(encoding))
    assert list(frame.columns) == ["date", "produit", "qte"]
    assert frame["produit"].tolist() == ["CAFÉ", "THÉ VERT"]
    assert profile.encoding["label"] == label
    assert profile.encoding["bom"] == (label if bom else None)
    assert _no_replacement(frame)


def test_unicode_encodings_utf16_without_bom_needs_a_clear_byte_layout(tmp_path):
    profile, frame = _scan(tmp_path, TEXT.encode("utf-16-le"))
    assert profile.encoding["label"] == "UTF-16 LE" and frame["produit"].tolist() == ["CAFÉ", "THÉ VERT"]
    assert "encoding.utf16_without_bom" in {a["code"] for a in profile.anomalies}
    with pytest.raises(ReadError) as err:                  # octets nuls épars : binaire, refus
        _scan(tmp_path, b"date,qte\n2024-01-01,1\x00\x00\x00\x01\x02\n", "bin.csv")
    assert err.value.diagnostic.code == "encoding.binary"


def _late_bytes_file(tmp_path, tail: bytes):
    head = "date,produit,qte\n" + "".join(f"{d},ART{i % 50},1\n" for i, d in enumerate(np.repeat(days(150), 30)))
    data = head.encode("ascii") + tail
    assert len(head) > 65536
    return _file(tmp_path, data), head.count("\n")


def test_late_invalid_byte_after_64k_is_read_exactly_when_the_whole_file_is_cp1252(tmp_path):
    path, _ = _late_bytes_file(tmp_path, "2024-06-01,CAFÉ,2\n".encode("cp1252"))
    frame, encoding = asm.read_csv_path(path, {"rows": 0, "cells": 0})
    assert encoding == "cp1252"
    assert frame["produit"].iloc[-1] == "CAFÉ" and _no_replacement(frame)


def test_late_invalid_byte_in_utf8_text_is_refused_with_its_position(tmp_path):
    path, lines = _late_bytes_file(tmp_path, "2024-06-01,THÉ,2\n".encode("utf-8") + "2024-06-02,CAFÉ,2\n".encode("cp1252"))
    with pytest.raises(ReadError) as err:
        reader.scan_csv(path)
    d = err.value.diagnostic
    assert d.code == "encoding.mixed" and d.line == lines + 2 and d.byte_offset > 65536
    assert "ligne" in str(err.value) and d.action


def test_late_invalid_byte_undefined_in_cp1252_is_refused(tmp_path):
    path, lines = _late_bytes_file(tmp_path, b"2024-06-01,CAF\x81,2\n")
    with pytest.raises(DataValidationError) as err:
        asm.read_csv_path(path, {"rows": 0, "cells": 0})
    assert err.value.diagnostic.code == "encoding.invalid" and err.value.diagnostic.line == lines + 1
    assert [a["encoding"] for a in err.value.diagnostic.details["attempts"]] == ["UTF-8", "Windows-1252"]


def test_late_invalid_byte_never_reaches_preview_as_a_replacement_character(tmp_path):
    from src.serve import web
    path, _ = _late_bytes_file(tmp_path, "2024-06-01,CAFÉ,2\n".encode("cp1252"))
    assert _no_replacement(web._read_csv(path, 200))


# ---------------------------------------------------------------------------
# Fichiers vides et dialectes (ING-31, ING-32)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("data", [b"", b"\xef\xbb\xbf", b"\n\n\n", b"   \r\n  \r\n"])
def test_empty_files_raise_a_french_validation_error(tmp_path, data):
    with pytest.raises(DataValidationError, match="vide"):
        _scan(tmp_path, data)


def test_empty_files_header_only_gives_an_empty_profiled_table(tmp_path):
    profile, frame = _scan(tmp_path, b"date,produit,qte\n")
    assert frame.shape == (0, 3) and profile.rows == 0 and profile.column_names == ["date", "produit", "qte"]


@pytest.mark.parametrize("data,lines", [
    (b"date,produit,qte\n2024-01-01,A,1,9,9\n2024-01-02,A,2\n", [2]),
    (b"date,produit,qte\n2024-01-01,A\n2024-01-02,A,2\n", [2]),
    (b"date,produit,qte\n2024-01-01,A,1\n2024-01-02,A,2,x\n2024-01-03,A\n", [3, 4]),
])
def test_irregular_rows_are_refused_with_their_line_numbers(tmp_path, data, lines):
    with pytest.raises(ReadError) as err:
        _scan(tmp_path, data)
    assert err.value.diagnostic.code == "row.width" and err.value.diagnostic.lines == lines
    assert err.value.diagnostic.count == len(lines)


def test_irregular_rows_trailing_empty_fields_are_tolerated_and_counted(tmp_path):
    profile, frame = _scan(tmp_path, b"a;b\n1;2;;\n3;4\n5;6;\n")
    assert frame.values.tolist() == [["1", "2"], ["3", "4"], ["5", "6"]]
    found = {a["code"]: a for a in profile.anomalies}
    assert found["row.trailing_empty_fields"]["count"] == 2


def test_irregular_rows_unclosed_quote_is_refused(tmp_path):
    with pytest.raises(ReadError) as err:
        _scan(tmp_path, b'a,b\n1,"2\n3,4\n')
    assert err.value.diagnostic.code == "csv.malformed"


def test_separator_is_chosen_over_several_records(tmp_path):
    profile, frame = _scan(tmp_path, b"date;prix\n2024-01-01;1,5\n2024-01-02;2,25\n2024-01-03;3\n")
    assert profile.dialect["delimiter"] == ";" and frame["prix"].tolist() == ["1,5", "2,25", "3"]


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_separator_quoted_multiline_fields_and_escaped_quotes(tmp_path, sep):
    body = f'nom{sep}note{sep}qte\r\n"Dupont ""fils"""{sep}"ligne 1\nligne 2"{sep}3\r\n"A{sep}B"{sep}x{sep}4\r\n'
    profile, frame = _scan(tmp_path, body.encode("utf-8"))
    assert profile.dialect["delimiter"] == sep
    assert frame.values.tolist() == [['Dupont "fils"', "ligne 1\nligne 2", "3"], [f"A{sep}B", "x", "4"]]


def test_separator_line_endings_do_not_change_the_table(tmp_path):
    lf = _scan(tmp_path, b"a,b\n1,2\n3,4\n", "lf.csv")[1]
    crlf = _scan(tmp_path, b"a,b\r\n1,2\r\n3,4\r\n", "crlf.csv")[1]
    pd.testing.assert_frame_equal(lf, crlf)


def test_header_after_blank_and_title_lines_is_found_and_reported(tmp_path):
    profile, frame = _scan(tmp_path, b"\n\nExport du 01/02/2024\n\ndate;produit;qte\n2024-01-01;A;1\n")
    assert list(frame.columns) == ["date", "produit", "qte"] and len(frame) == 1
    assert profile.header["line"] == 5
    codes = {a["code"] for a in profile.anomalies}
    assert {"header.blank_before", "header.preamble"} <= codes


def test_duplicate_and_empty_headers_are_renamed_visibly(tmp_path):
    profile, frame = _scan(tmp_path, b"qte,qte,,date\n1,2,3,2024-01-01\n")
    assert list(frame.columns) == ["qte", "qte_2", "colonne_3", "date"]
    found = {a["code"]: a for a in profile.anomalies}
    assert found["header.duplicate"]["column"] == "qte_2"
    assert found["header.empty"]["column"] == "colonne_3"
    assert [c["original_name"] for c in profile.columns][:2] == ["qte", "qte_2"] or \
        profile.header["original"] == ["qte", "qte", "", "date"]


def test_no_row_dropped_silently_and_no_implicit_index(tmp_path):
    profile, frame = _scan(tmp_path, b"a,b\n1,2\n\n3,4\n,\n")
    assert isinstance(frame.index, pd.RangeIndex) and list(frame.columns) == ["a", "b"]
    assert len(frame) == 3                                   # « , » = une ligne de deux cellules vides
    assert {a["code"]: a["count"] for a in profile.anomalies}["row.blank"] == 1


# ---------------------------------------------------------------------------
# Identifiants et marqueurs d'absence
# ---------------------------------------------------------------------------
IDS = ["00123", "123", "000123", "A-001", "000000000001", "12345678901234567890", "PRODUIT-ÉTÉ", "商品001",
       "منتج001", "NA", "NULL", "N/A", "None"]


def test_identifiers_are_kept_exactly_as_text(tmp_path):
    rows = [[d, code, 1] for d, code in zip(days(len(IDS)), IDS)]
    profile, frame = _scan(tmp_path, csv_bytes(["date", "code", "qte"], rows, ";"))
    assert frame["code"].tolist() == IDS
    code = next(c for c in profile.columns if c["name"] == "code")
    assert code["null_tokens"] == {"N/A": 1, "NA": 1, "NULL": 1, "None": 1}
    assert code["leading_zeros"] == 3


# ---------------------------------------------------------------------------
# Nombres (ING-09, ING-24, ING-30)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,value", [
    ("1234", "1234"), ("1234.56", "1234.56"), ("1234,56", "1234.56"), ("1 234,56", "1234.56"),
    ("1 234.56", "1234.56"), ("1.234,56", "1234.56"), ("1,234.56", "1234.56"), ("1'234.56", "1234.56"),
    ("-1234,56", "-1234.56"), ("(1 234,56)", "-1234.56"), ("1\u00a0234,56", "1234.56"),
    ("1\u202f234,56", "1234.56"), ("12,50 €", "12.50"), ("€12.50", "12.50"), ("1.234.567", "1234567"),
    ("1,234,567.5", "1234567.5"), ("0.125", "0.125"), ("−7", "-7"),
])
def test_number_formats_are_read_exactly(text, value):
    assert numbers.exact(text) == Decimal(value)
    assert numbers.to_float_series(pd.Series([text], dtype=object)).iloc[0] == pytest.approx(float(value))


def test_number_fast_path_matches_general_reading(monkeypatch):
    """Le raccourci des formes courantes rend exactement la lecture du cas général."""
    rng = np.random.default_rng(7)
    tokens = ["0", "-0", "007", "12", "-12", "1.5", "1,5", "0.125", "0,125", "1.234", "1,234", "-1.234",
              "1234.567", "12.345", "999,999", "1 234", "1 234,56", "1\u00a0234.5", "12 345 678", "1 23",
              "01.234", "1.2345", "-1 234,500"]
    tokens += [f"{rng.integers(0, 10**6)}{rng.choice(['.', ','])}{rng.integers(0, 1000):0{rng.integers(1, 4)}d}"
               for _ in range(300)]
    fast = [numbers.read(t) for t in tokens]
    monkeypatch.setattr(numbers, "_fast", lambda text: None)
    general = [numbers.read(t) for t in tokens]
    assert fast == general


@pytest.mark.parametrize("parse", [ing._to_number, asm._num], ids=["ingest", "assemble"])
def test_number_formats_single_parser_for_all_paths(parse):
    """ING-24 (partiel) : import d'un fichier seul et assemblage lisent les nombres de la même façon."""
    s = pd.Series(["1 234,56", "2,5", "", "abc", "inf"], dtype=object)
    expected = numbers.to_float_series(s)
    pd.testing.assert_series_equal(parse(s), expected, check_names=False)


def test_ambiguous_numbers_keep_raw_value_and_ask(tmp_path):
    profile, frame = _scan(tmp_path, b"p;q\nA;1.234\nB;2.500\nC;12\n")
    assert frame["q"].tolist() == ["1.234", "2.500", "12"]                 # valeur brute conservée
    (question,) = profile.ambiguities
    assert question["id"] == "number:q" and question["count"] == 2
    assert {o["value"] for o in question["options"]} == {"point", "comma"}
    assert "probab" not in json.dumps(question)                           # aucune probabilité inventée
    parsed = numbers.parse_series(frame["q"])
    assert parsed.values.isna().tolist() == [True, True, False] and parsed.unresolved == 2
    assert numbers.to_float_series(frame["q"], "comma").tolist() == [1234.0, 2500.0, 12.0]
    assert numbers.to_float_series(frame["q"], "point").tolist() == [1.234, 2.5, 12.0]


@pytest.mark.parametrize("values,convention", [
    (["1.234", "2.5"], "point"), (["1.234", "2,5"], "comma"), (["1.5", "2,5"], "mixed"),
    (["1,234", "1.234,5"], "comma"), (["1.234", "2.500"], None),
    (["12", "1 200"], "integer"), (["1.234", "1.234.567"], "comma"),
])
def test_ambiguous_numbers_resolved_only_by_column_evidence(values, convention):
    assert numbers.profile_series(pd.Series(values, dtype=object)).convention == convention


def test_ambiguous_numbers_convention_is_decided_on_the_whole_column_not_per_batch(tmp_path):
    rows = [["A", "1.5"]] * 3 + [["B", "1.234"]] * 3 + [["C", "2,5"]]
    for size in (1, 2, 3, 100):
        profile, _ = _scan(tmp_path, csv_bytes(["p", "q"], rows, ";"), batch_rows=size)
        q = next(c for c in profile.columns if c["name"] == "q")
        assert q["number"]["convention"] == "mixed"
        assert "number.mixed_conventions" in {a["code"] for a in profile.anomalies}


def test_ambiguous_numbers_large_integers_stay_exact():
    big = "12345678901234567893"
    assert numbers.exact(big) == Decimal(big)
    prof = numbers.profile_series(pd.Series([big, "9007199254740993"], dtype=object))
    assert prof.precision_loss == 2


def test_non_finite_values_are_counted_apart_from_absent_text_and_zero(tmp_path):
    profile, frame = _scan(tmp_path, b"p;q\nA;inf\nB;-Infinity\nC;NaN\nD;\nE;abc\nF;0\nG;3\n")
    q = next(c for c in profile.columns if c["name"] == "q")["number"]
    assert (q["non_finite"], q["absent"], q["non_numeric"], q["numbers"]) == (3, 1, 1, 2)
    values = numbers.to_float_series(frame["q"])
    assert values.tolist()[5:] == [0.0, 3.0] and values.iloc[:5].isna().all()
    assert "number.non_finite" in {a["code"] for a in profile.anomalies}
    json.loads(profile.to_json())                                          # aucun NaN/Infinity en JSON


def test_non_finite_quantities_are_reported_by_normalize():
    raw = pd.DataFrame({"date": days(200), "p": "A", "q": ["2"] * 150 + ["Infinity"] + ["2"] * 49})
    df, rep = ing.normalize_with(raw, MAP, {"quarantine.rows": "exclude"})     # ligne non finie : quarantaine
    assert np.isfinite(df["quantity"].dropna()).all()
    assert any("non finie" in n for n in rep["notes"])


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def _dates(values):
    return dates_mod.profile_series(pd.Series(values, dtype=object)).to_dict()


def test_dates_formats_and_orders_are_profiled_on_the_whole_column():
    assert _dates(["2024-03-05", "2024-02-29"])["formats"] == {"AAAA-MM-JJ": 2}
    assert _dates(["25/12/2024", "01/02/2024"])["orders"] == {"/4": "day_first"}
    assert _dates(["12/25/2024", "01/02/2024"])["orders"] == {"/4": "month_first"}
    assert _dates(["05.03.2024", "31.12.2024"])["orders"] == {".4": "day_first"}
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    # L04-A (D29 révisée) : une colonne triée ne prouve pas son ordre ; la succession n'est qu'un indice
    ordered = _dates(us)
    assert ordered["orders"] == {"/4": None} and ordered["order_hints"] == {"/4": "month_first"}
    assert ordered["needs_confirmation"]
    # … une colonne dans le désordre, sans aucun nombre > 12, reste une question
    ambiguous = _dates([us[(i * 37) % len(us)] for i in range(len(us))])
    assert ambiguous["needs_confirmation"] and ambiguous["orders"] == {"/4": None}


def test_dates_invalid_leap_days_and_time_zones_are_reported():
    prof = _dates(["29/02/2023", "29/02/2024", "2024-03-10T23:30:00-05:00", "2024-03-11 08:00", "x"])
    assert prof["unreadable"] == 2 and prof["offsets"] == 1 and prof["with_time"] == 2


@pytest.mark.parametrize("step,granularity", [(1, "jour"), (7, "semaine"), (None, "mois")])
def test_dates_granularity_is_identified(step, granularity):
    if step:
        values = list(pd.date_range("2024-01-01", periods=30, freq=f"{step}D").strftime("%Y-%m-%d"))
    else:
        values = list(pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%Y-%m-%d"))
    assert _dates(values)["granularity"] == granularity


def test_dates_granularity_waits_for_the_day_month_order_when_ambiguous():
    """« 01/02/2024 »… (toujours le 1er) : mensuel en JJ/MM, quotidien en MM/JJ — rien n'est supposé."""
    values = list(pd.date_range("2024-01-01", periods=12, freq="MS").strftime("%d/%m/%Y"))
    prof = dates_mod.profile_series(pd.Series(values, dtype=object))
    assert prof.needs_confirmation and prof.granularity() is None
    assert prof.granularity("day_first") == "mois" and prof.granularity("month_first") == "jour"


def test_dates_ambiguous_column_asks_and_the_confirmed_order_is_applied():
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    raw = pd.DataFrame({"date": us, "p": "A", "q": "1"})
    df, _ = ing.normalize(raw, MAP, date_orders={"date": "month_first"})
    assert str(df["date"].min().date()) == "2024-01-01" and pd.Timestamp("2024-01-02") in set(df["date"])
    assert pd.Timestamp("2024-02-01") in set(df["date"])                   # 02/01 = 1er février


# ---------------------------------------------------------------------------
# Profil : sérialisation, empreinte, lots, confirmations
# ---------------------------------------------------------------------------
def test_profile_round_trip_is_versioned_and_deterministic(tmp_path):
    profile, _ = _scan(tmp_path, TEXT.encode("cp1252"))
    again = reader.SourceProfile.from_dict(json.loads(profile.to_json()))
    assert again.to_json() == profile.to_json()
    assert profile.profile_version == reader.PROFILE_VERSION and profile.reader_version == reader.READER_VERSION
    assert len(profile.source["sha256"]) == 64
    with pytest.raises(ValueError):
        reader.SourceProfile.from_dict({**profile.to_dict(), "profile_version": "0.9"})


def test_profile_contains_no_cell_values(tmp_path):
    rows = [["2024-01-01", "Jean Dupont", "jean.dupont@example.org", "7.385"]]
    profile, _ = _scan(tmp_path, csv_bytes(["date", "client", "email", "q"], rows, ";"))
    blob = profile.to_json()
    assert profile.ambiguities                               # la question existe, avec un exemple synthétique
    for value in ("Jean Dupont", "jean.dupont", "7.385", "7,385"):
        assert value not in blob


def test_profile_batches_do_not_change_the_result(tmp_path):
    company = COMPANIES["A"]()
    data = next(iter(company.files.values()))
    reference_profile, reference = _scan(tmp_path, data)
    path = tmp_path / "f.csv"
    for size in (1, 7, 64, 10_000):
        profile, frame = reader.scan_csv(path, batch_rows=size)
        assert profile.to_dict() == reference_profile.to_dict()
        pd.testing.assert_frame_equal(frame, reference)
        batches = list(reader.iter_batches(path, reference_profile, batch_rows=size))
        assert all(len(b) <= size for b in batches)
        pd.testing.assert_frame_equal(pd.concat(batches), reference)


def test_profile_is_invalidated_when_the_file_changes(tmp_path):
    path = _file(tmp_path, b"date,q\n2024-01-01,1\n")
    profile, _ = reader.scan_csv(path)
    path.write_bytes(b"date,q\n2024-01-01,9\n")                           # même taille, contenu changé
    with pytest.raises(ReadError) as err:
        reader.read_with_profile(path, profile)
    assert err.value.diagnostic.code == "profile.source_changed"


def test_profile_confirmations_are_checked_against_the_server_profile(tmp_path):
    profile, _ = _scan(tmp_path, b"date;p;q\n2024-01-01;A;1.234\n2024-01-02;A;2.500\n")
    mapping = {"date": "date", "product_id": "p", "quantity": "q"}
    numbers_, orders, pending = reader.resolve_confirmations(profile, mapping, {})
    assert [q["id"] for q in pending] == ["number:q"] and not numbers_ and not orders
    numbers_, _, pending = reader.resolve_confirmations(profile, mapping, {"number:q": "comma"})
    assert numbers_ == {"q": "comma"} and not pending
    for bogus in ({"number:q": "hex"}, {"number:p": "comma"}, {"date:date": "day_first"}):
        with pytest.raises(ReadError):
            reader.resolve_confirmations(profile, mapping, bogus)
    _, _, pending = reader.resolve_confirmations(profile, {**mapping, "quantity": "p"}, {})
    assert not pending                                                     # colonne non utilisée : pas de question


# ---------------------------------------------------------------------------
# Aperçu = import (ING-03), import HTTP de bout en bout (fonctions de web.py)
# ---------------------------------------------------------------------------
def _pending(ws, data: bytes, name: str = "ventes.csv"):
    d = ws.path / "upload" / "_pending"
    d.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    path = d / f"{uid}__{name}"
    path.write_bytes(data)
    return uid, path


def _import(ws, uid, mapping, **kw):
    from src.serve import web
    body = web.ImportBody(upload_id=uid, mapping=mapping, holidays="none", **kw)
    return web._import_workspace(ws, ws.slug, body)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_preview_and_import_share_one_profile(tmp_path, encoding):
    from src.serve import web
    body = "Date;Article;Quantité vendue\n" + "".join(f"{d};CAFÉ;{i % 5 + 1}\n" for i, d in enumerate(days(200)))
    path = _file(tmp_path, body.encode(encoding), "aaaa__ventes.csv")
    profile, preview = web._preview_csv(path, 200)
    assert reader.profile_path(path).is_file()
    imported, stored = web._read_for_import(path)
    assert list(preview.columns) == list(imported.columns) == ["Date", "Article", "Quantité vendue"]
    assert stored.to_dict() == profile.to_dict() and len(imported) == profile.rows == 200
    pd.testing.assert_frame_equal(preview, imported.head(200))


def test_preview_and_import_share_one_profile_end_to_end_with_conservation(new_ws):
    ws = new_ws("L02 import")
    company = COMPANIES["A"]()
    (name, data), = company.files.items()
    uid, path = _pending(ws, data, name)
    from src.serve import web
    profile, preview = web._preview_csv(path, 200)
    mapping, _ = web._suggest(preview, {})
    result = _import(ws, uid, mapping)
    assert result["stats"]["rows_in"] == profile.rows
    train = pd.concat(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv") for s in ("train", "validation", "test"))
    assert train["quantity"].sum() == company.expected["qty_total"]
    assert not path.exists() and not reader.profile_path(path).exists()
    assert ws.meta["reading"]["source"]["sha256"] == profile.source["sha256"]


def test_import_asks_for_confirmation_then_uses_the_answer(new_ws):
    ws = new_ws("L02 confirmation")
    rows = [[d, "A", "1.250" if i % 2 else "2.500"] for i, d in enumerate(days(200))]
    uid, path = _pending(ws, csv_bytes(["date", "p", "q"], rows, ";"))
    from src.serve import web
    web._preview_csv(path, 200)
    with pytest.raises(HTTPException) as err:
        _import(ws, uid, MAP)
    assert err.value.status_code == 422 and err.value.detail["code"] == "confirmation_required"
    assert [q["id"] for q in err.value.detail["questions"]] == ["number:q"]
    assert path.exists()                                                    # dépôt conservé pour répondre
    _import(ws, uid, MAP, conventions={"number:q": "comma"})
    train = pd.concat(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv") for s in ("train", "validation", "test"))
    assert train["quantity"].sum() == 100 * 1250 + 100 * 2500
    assert ws.meta["reading"]["confirmations"] == {"number:q": "comma"}


def test_import_refuses_a_file_modified_after_preview_and_keeps_previous_data(new_ws):
    ws = new_ws("L02 modifie")
    good = csv_bytes(["date", "p", "q"], [[d, "A", 3] for d in days(200)])
    uid, path = _pending(ws, good)
    from src.serve import web
    web._preview_csv(path, 200)
    _import(ws, uid, MAP)
    before = (ws.path / "data" / "original" / "train.csv").read_bytes()
    uid2, path2 = _pending(ws, csv_bytes(["date", "p", "q"], [[d, "A", 5] for d in days(200)]))
    web._preview_csv(path2, 200)
    path2.write_bytes(csv_bytes(["date", "p", "q"], [[d, "A", 7] for d in days(200)]))
    with pytest.raises(HTTPException) as err:
        _import(ws, uid2, MAP)
    assert err.value.status_code == 422 and "changé" in str(err.value.detail)
    assert (ws.path / "data" / "original" / "train.csv").read_bytes() == before


def test_import_of_a_malformed_file_keeps_previous_data(new_ws):
    ws = new_ws("L02 echec")
    uid, path = _pending(ws, csv_bytes(["date", "p", "q"], [[d, "A", 3] for d in days(200)]))
    _import(ws, uid, MAP)
    before = (ws.path / "data" / "original" / "train.csv").read_bytes()
    bad = csv_bytes(["date", "p", "q"], [[d, "A", 3] for d in days(200)]).replace(b",A,3\n", b",A,3,9\n", 1)
    uid2, _ = _pending(ws, bad)
    with pytest.raises(HTTPException) as err:
        _import(ws, uid2, MAP)
    assert err.value.status_code == 422 and "ligne" in str(err.value.detail)
    assert (ws.path / "data" / "original" / "train.csv").read_bytes() == before


def test_profile_path_never_collides_with_pending_uploads(tmp_path):
    path = tmp_path / f"{'a' * 32}__ventes.csv"
    assert reader.profile_path(path).name == f"{'a' * 32}.profile.json"
    assert reader.profile_path(path).parent == path.parent
    assert not list(tmp_path.glob(f"{'a' * 32}__*.profile.json"))


# ---------------------------------------------------------------------------
# Entreprises A-J, Excel et ZIP
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", sorted(COMPANIES))
def test_companies_are_read_exactly_by_the_reader(tmp_path, key):
    company = COMPANIES[key]()
    files = []
    for name, data in company.files.items():
        p = tmp_path / name
        p.write_bytes(data)
        files.append((name, p))
    tables, notes = asm.read_tables(files)
    assert tables and not [n for n in notes if "illisible" in n]
    for t in tables:
        assert _no_replacement(t.df) and isinstance(t.df.index, pd.RangeIndex)
        assert t.reading is not None


def test_excel_every_sheet_is_reported_even_when_skipped(tmp_path):
    p = _file(tmp_path, xlsx_bytes({"Ventes": [["date", "produit", "qte"]] + [[d, "A", 1] for d in days(5)],
                                    "Vide": [], "Note": [["à lire"]]}), "classeur.xlsx")
    tables, notes = asm.read_tables([("classeur.xlsx", p)])
    assert len(tables) == 1
    assert any("« Vide »" in n and "« Note »" in n for n in notes)
    assert tables[0].reading["sheets"] == 3


def test_excel_duplicate_headers_and_display_zeros_are_signalled(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["date", "SKU", "SKU", "qte"])
    for d in days(5):
        ws.append([pd.Timestamp(d).to_pydatetime(), 42, "x", 1])
        ws.cell(row=ws.max_row, column=2).number_format = "00000"
    path = tmp_path / "zeros.xlsx"
    wb.save(path)
    tables, _ = asm.read_tables([("zeros.xlsx", path)])
    (t,) = tables
    assert list(t.df.columns) == ["date", "SKU", "SKU_2", "qte"]
    assert any("SKU_2" in n for n in t.notes)
    assert any("zéros initiaux" in n and "SKU" in n for n in t.notes)
    assert t.df["SKU"].tolist() == [42] * 5                                # valeur stockée, jamais réécrite


def test_excel_formulas_are_never_executed(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["date", "produit", "qte"])
    ws.append(["2024-01-01", "A", "=1+1"])
    ws.append(["2024-01-02", "A", 3])
    path = tmp_path / "formule.xlsx"
    wb.save(path)                                                           # aucune valeur en cache
    (t,), _ = asm.read_tables([("formule.xlsx", path)])
    assert pd.isna(t.df["qte"].iloc[0]) and t.df["qte"].iloc[1] == 3


def test_zip_with_several_sources_profiles_each_member(tmp_path):
    data = zip_bytes({"ventes.csv": csv_bytes(["date", "produit", "qte"], [[d, "A", 1] for d in days(10)]),
                      "magasins.csv": "code;nom\nS1;Église\n".encode("cp1252")})
    p = _file(tmp_path, data, "lot.zip")
    tables, _ = asm.read_tables([("lot.zip", p)])
    by_name = {t.name: t for t in tables}
    assert set(by_name) == {"magasins.csv", "ventes.csv"}
    assert by_name["magasins.csv"].reading["encoding"] == "Windows-1252"
    assert by_name["magasins.csv"].df["nom"].tolist() == ["Église"]


# ---------------------------------------------------------------------------
# Limites du module 02 et retour arrière
# ---------------------------------------------------------------------------
def test_import_limits_apply_in_the_reader(tmp_path, monkeypatch):
    path = _file(tmp_path, csv_bytes(["a", "b"], [[i, i] for i in range(20)]))
    monkeypatch.setattr(asm, "MAX_IMPORT_ROWS", 10)
    with pytest.raises(asm.ImportLimitError):
        reader.scan_csv(path)
    monkeypatch.setattr(asm, "MAX_IMPORT_ROWS", 1_000_000)
    monkeypatch.setattr(asm, "MAX_IMPORT_CELLS", 15)
    with pytest.raises(asm.ImportLimitError):
        reader.scan_csv(path)
    monkeypatch.setattr(asm, "MAX_IMPORT_CELLS", 5_000_000)
    monkeypatch.setattr(asm, "MAX_IMPORT_COLUMNS", 1)
    with pytest.raises(asm.ImportLimitError):
        reader.scan_csv(path)


def test_import_limits_cell_length_through_the_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(asm, "MAX_CELL_TEXT_CHARS", 50)
    with pytest.raises(asm.ImportLimitError):
        reader.scan_csv(_file(tmp_path, b"a,b\n1," + b"x" * 80 + b"\n"))


def test_legacy_flag_restores_the_previous_reader(tmp_path, monkeypatch):
    path = _file(tmp_path, "date;qte\n2024-01-01;1\n".encode("utf-8"))
    monkeypatch.setenv(reader.FLAG_ENV, "legacy")
    assert not reader.enabled()
    assert asm.read_csv_path(path, {"rows": 0, "cells": 0})[1] == "utf-8-sig"
    monkeypatch.setenv(reader.FLAG_ENV, "autre")
    with pytest.raises(RuntimeError):
        reader.enabled()
