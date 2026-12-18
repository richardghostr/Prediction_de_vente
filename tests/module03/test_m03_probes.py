"""Les 24 sondes de l'audit module 03 (P01-P13 avec P02a-d, C01-C08), converties en tests.

Sondes conformes → tests de non-régression (catégorie B).
Sondes en défaut → comportement attendu sous `known_defect` (catégorie C, xfail strict).
Source : docs/module_03/AUDIT_INGESTION_EXISTANTE.md §7 ; scripts d'origine hors dépôt, réécrits ici
pour s'exécuter depuis un clone propre.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_defects import known_defect
from m03_synth import days

from src.workspace import assemble as asm
from src.workspace import clean, colmatch
from src.workspace import ingest as ing

MAP = {"date": "date", "product_id": "p", "quantity": "q"}
pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _norm(raw, mapping=MAP, **kw):
    return ing.normalize(raw, mapping, **kw)


# --- P01 -------------------------------------------------------------------
def test_p01_distinct_codes_stay_distinct():
    """ING-01 corrigé (L04)."""
    codes = ["00123", "123", "1-2", "12", "AB-1", "AB1"]
    raw = pd.DataFrame({"date": np.repeat(days(150), len(codes)), "p": codes * 150, "q": [1, 2, 3, 4, 5, 6] * 150})
    df, _ = _norm(raw)
    assert sorted(df["product_id"].unique()) == sorted(codes)


# --- P02 -------------------------------------------------------------------
def _ecommerce_frame():
    return pd.DataFrame({"Order Date": days(300), "Product ID": ["FUR-10001"] * 300,
                         "Sales": [f"{x:.2f}" for x in np.random.default_rng(0).uniform(10, 900, 300)],
                         "Quantity": np.random.default_rng(1).integers(1, 9, 300).astype(str),
                         "Discount": ["0.2"] * 300, "Profit": ["12.5"] * 300})


def test_p02a_quantity_preferred_over_sales_by_content_matching():
    g, _ = asm.guess_columns_scored(_ecommerce_frame(), {})
    assert g.get("quantity") == "Quantity"


def test_p02b_quantity_preferred_over_sales_by_exact_names():
    assert ing.suggest_mapping(list(_ecommerce_frame().columns))["quantity"] == "Quantity"


def test_p02c_revenue_only_is_not_a_quantity():
    g, _ = asm.guess_columns_scored(_ecommerce_frame().drop(columns=["Quantity"]), {})
    assert g.get("quantity") != "Sales"


def test_p02d_french_amount_is_not_a_quantity():
    fr = pd.DataFrame({"Date": days(100), "Article": ["A1"] * 100, "Ventes (€)": ["12,50"] * 100,
                       "Montant ventes": ["99,90"] * 100})
    g, _ = asm.guess_columns_scored(fr, {})
    assert g.get("quantity") is None


# --- P03 / P04 -------------------------------------------------------------
def test_p03_cp1252_preview_matches_import(tmp_path):
    from src.serve import web
    p = tmp_path / "ventes_cp1252.csv"
    body = "Date;Article;Quantité vendue\n" + "".join(f"{d};CAFÉ;{i % 5 + 1}\n" for i, d in enumerate(days(200)))
    p.write_bytes(body.encode("cp1252"))
    preview = web._read_csv(p, 200)
    imported, _ = asm.read_csv_path(p, {"rows": 0, "cells": 0})
    assert list(preview.columns) == list(imported.columns)
    suggested, _ = web._suggest(preview, {})
    df, _ = ing.normalize(imported, suggested)       # ne doit pas lever
    assert df["quantity"].sum() > 0


def test_p04_late_non_utf8_bytes_are_not_silently_replaced(tmp_path):
    p = tmp_path / "ventes_mixte.csv"
    head = "date,produit,qte\n" + "".join(f"{d},ART{i % 50},1\n" for i, d in enumerate(np.repeat(days(150), 30)))
    tail = "".join(f"{d},CAFÉ,2\n" for d in days(150))
    p.write_bytes(head.encode("ascii") + tail.encode("cp1252"))
    try:
        frame, _ = asm.read_csv_path(p, {"rows": 0, "cells": 0})
    except Exception:            # noqa: BLE001 — un refus explicite est un comportement acceptable
        return
    accented = sorted(x for x in frame["produit"].unique() if not x.startswith("ART"))
    assert accented == ["CAFÉ"]


# --- P05 -------------------------------------------------------------------
def test_p05_dot_thousands_separator_not_read_as_decimal():
    s = pd.Series(["1.234", "2.500", "12", "3"], dtype=object)
    for f in (ing._to_number, asm._num):
        assert f(s).iloc[0] != pytest.approx(1.234)


# --- P06 / P07 / P08 -------------------------------------------------------
def test_p06_returns_semantics_independent_of_line_share():
    """ING-07 corrigé (L04) : même cible quelle que soit la part de lignes de retour."""
    base = pd.DataFrame({"date": days(200), "p": "A", "q": 10})
    few = pd.concat([base, pd.DataFrame({"date": [days(200)[50]], "p": ["A"], "q": [-4]})], ignore_index=True)
    many = pd.concat([base] + [pd.DataFrame({"date": days(200)[i:i + 1], "p": ["A"], "q": [-4]})
                               for i in range(0, 200, 10)], ignore_index=True)
    day = pd.Timestamp(days(200)[50])
    q_few = _norm(few)[0].set_index("date").loc[day, "quantity"]
    q_many = _norm(many)[0].set_index("date").loc[day, "quantity"]
    assert q_few == q_many


def test_p07_missing_days_keep_an_observation_status():
    """ING-08 corrigé (L04)."""
    sparse = pd.DataFrame({"date": days(200)[::3], "p": "A", "q": 5})
    df, _ = _norm(sparse)
    assert any("status" in c or "observ" in c or "imput" in c for c in df.columns)


def test_p08_isolated_real_sales_not_dropped_without_decision():
    """ING-10 corrigé (L04) : gardées par défaut ; écartées seulement sur décision."""
    early = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=5).strftime("%Y-%m-%d"), "p": "A", "q": 3})
    main = pd.DataFrame({"date": pd.date_range("2023-04-01", periods=400).strftime("%Y-%m-%d"), "p": "A", "q": 3})
    df, _ = _norm(pd.concat([early, main]))
    assert str(df["date"].min().date()) == "2023-01-01"
    out, rep = ing.normalize_with(pd.concat([early, main]), {"date": "date", "product_id": "p", "quantity": "q"},
                                  {"temporal.isolated_dates": "exclude"})
    assert str(out["date"].min().date()) == "2023-04-01" and rep["data_quality"]["counts"]["excluded"] == 5


# --- P09 / P10 -------------------------------------------------------------
def test_p09_duplicate_catalog_key_is_reported():
    """ING-11 (résolu L05) : un catalogue à clé en double n'est plus tranché en silence (ni ignoré) : le conflit
    est rapporté, aucun libellé n'est choisi d'office, les ventes ne changent pas."""
    sales = pd.DataFrame({"date": days(150), "code": "P1", "qte": "2"})
    cat = pd.DataFrame({"code": ["P1", "P1", "P2"], "libelle": ["Lait demi-écrémé", "Lait entier", "Beurre"]})
    _, rep = asm.assemble([asm.Table("t0", "ventes.csv", sales), asm.Table("t1", "articles.csv", cat)])
    texts = [f["text"].lower() for f in rep["findings"]]
    assert any("doublon" in t or "plusieurs" in t for t in texts)
    conflict = next(c for c in rep["conflicts"] if c["kind"] == "reference_duplicate")
    assert conflict["effective"] == "code" and not conflict["decided"]       # neutre : aucun nom choisi
    assert "P1" not in rep["labels"]["products"] and rep["rows"] == 150


def test_p10_low_overlap_files_keep_total_or_ask():
    """ING-12 (résolu L05) : deux fichiers au recouvrement faible — total conservé ET question obligatoire."""
    d = days(200)
    a = pd.DataFrame({"date": d, "produit": "P1", "qte": "5"})
    b = pd.DataFrame({"date": d[:30] + list(pd.date_range("2025-01-01", periods=170).strftime("%Y-%m-%d")),
                      "produit": "P1", "qte": "7"})
    out, rep = asm.assemble([asm.Table("t0", "boutique_nord.csv", a), asm.Table("t1", "boutique_sud.csv", b)])
    total_out = float(pd.to_numeric(out["quantity"]).sum())
    assert total_out == 5 * 200 + 7 * 200                                    # rien retiré sans décision
    assert any(q["id"].startswith("sales_overlap:") and q["blocking"] for q in rep["questions"])


# --- P11 / P12 -------------------------------------------------------------
HIST_MAP = {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"}


def _hist():
    return pd.DataFrame({"date": np.repeat(days(200), 2), "magasin": ["S1", "S2"] * 200, "produit": "P1",
                         "qte": [3, 4] * 200})


def test_p11_reimport_keeps_user_exclusions(new_ws):
    """ING-06, partie traitée en L05 (provisoire) : la série exclue existe encore → exclusion conservée."""
    ws = new_ws("Sonde reimport")
    ing.ingest(ws, _hist(), HIST_MAP, holidays="none")
    ing.set_exclusions(ws, ["S2 / P1"])
    before = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))["data"]["excluded_series"]
    ing.ingest(ws, _hist(), HIST_MAP, holidays="none")
    after = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))["data"]["excluded_series"]
    assert before and after == before


# P12 : ING-05 corrigé (PR #22) — désormais protégé, plus un défaut connu.
def test_p12_failed_ingest_leaves_previous_state_intact(new_ws, monkeypatch):
    ws = new_ws("Sonde atomicite")
    ing.ingest(ws, _hist(), HIST_MAP, holidays="none")
    train_before = (ws.path / "data" / "original" / "train.csv").read_bytes()
    shifted = _hist().assign(date=lambda f: (pd.to_datetime(f["date"]) + pd.Timedelta(days=400))
                             .dt.strftime("%Y-%m-%d"))

    def boom(*a, **k):
        raise OSError("panne simulée pendant la copie des sources")
    monkeypatch.setattr(ing, "import_sources", boom)
    with pytest.raises(OSError):
        ing.ingest(ws, shifted, HIST_MAP, holidays="none")
    assert (ws.path / "data" / "original" / "train.csv").read_bytes() == train_before


# --- P13 -------------------------------------------------------------------
def test_p13_memory_does_not_override_content():
    memo = {colmatch.norm("Valeur"): "quantity"}
    f = pd.DataFrame({"Date": days(100), "Article": ["A"] * 100, "Valeur": days(100)})
    g, _ = asm.guess_columns_scored(f, memo)
    assert g.get("quantity") != "Valeur"


# --- C01 … C08 -------------------------------------------------------------
def test_c01_joins_preserve_sales_rows_and_quantities():
    rng = np.random.default_rng(42)
    d = days(180)
    sales = pd.DataFrame({"date": np.repeat(d, 2), "magasin": ["S1", "S2"] * 180, "produit": "P1",
                          "qte": rng.integers(0, 9, 360).astype(str)})
    stock = pd.concat([pd.DataFrame({"date": d, "magasin": "S1", "produit": "P1", "stock": "5"})] * 2)
    prices = pd.concat([pd.DataFrame({"date": d[::30], "magasin": "S1", "produit": "P1", "prix": "2,5"})] * 3)
    promos = pd.concat([pd.DataFrame({"debut": ["2024-02-01"], "fin": ["2024-02-10"], "magasin": ["S1"],
                                      "produit": ["P1"], "promo": ["oui"]})] * 4)
    expected_qty = int(sum(int(x) for x in sales["qte"]))          # oracle : le générateur
    out, rep = asm.assemble([asm.Table("t0", "ventes.csv", sales), asm.Table("t1", "stock.csv", stock),
                             asm.Table("t2", "prix.csv", prices), asm.Table("t3", "promotions.csv", promos)])
    assert [t["role"] for t in rep["tables"]] == ["sales", "stock", "prices", "promotions"]
    assert len(out) == len(sales)
    assert float(pd.to_numeric(out["quantity"]).sum()) == expected_qty


def test_c02_wide_format_one_column_per_day():
    d = days(30)
    wide = pd.DataFrame({"Article": ["A", "B"], **{x: ["1", "2"] for x in d}})
    t = asm.Table("t0", "ventes_large.csv", wide)
    asm._unpivot_dates(t)
    out, _ = asm.assemble([t])
    assert len(out) == 60
    assert float(pd.to_numeric(out["quantity"]).sum()) == 90


def test_c03_excel_multisheet_with_title_rows(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Monthly export — store 12"])
    ws.append([None])
    ws.append(["Date", "SKU", "Units sold"])
    for i, d in enumerate(days(180)):
        ws.append([pd.Timestamp(d).to_pydatetime(), "00042", i % 4])
    ws2 = wb.create_sheet("Products")
    ws2.append(["SKU", "Product name"])
    ws2.append(["00042", "Green tea"])
    path = tmp_path / "export.xlsx"
    wb.save(path)
    tables, _ = asm.read_tables([("export.xlsx", path)])
    _, rep = asm.assemble(tables)
    assert len(tables) == 2
    assert [t["role"] for t in rep["tables"]][:2] == ["sales", "catalog"]
    assert list(tables[0].df.columns)[:3] == ["Date", "SKU", "Units sold"]


def test_c04_leading_zeros_between_excel_and_csv(tmp_path):
    """ING-20 (résolu L05) : 42 (cellule Excel numérique) et 00042 (code texte du catalogue). Le rapprochement est
    PROPOSÉ, jamais appliqué d'office ; confirmé, le catalogue se rattache. L'identifiant des ventes reste 42 et
    n'est jamais remplacé par le libellé (le libellé sert à l'affichage)."""
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["Date", "SKU", "Qty"])
    for d in days(180):
        ws.append([pd.Timestamp(d).to_pydatetime(), 42, 1])
    xlsx = tmp_path / "ventes_num.xlsx"
    wb.save(xlsx)
    cat = tmp_path / "catalogue.csv"
    cat.write_text("SKU;Libelle\n00042;Thé vert\n", encoding="utf-8")
    tables, _ = asm.read_tables([("ventes_num.xlsx", xlsx), ("catalogue.csv", cat)])
    out, rep = asm.assemble(tables)
    q = next(q for q in rep["questions"] if q["id"].startswith("id_link:"))
    assert q["details"]["pairs"] == [["00042", "42"]] and q["value"] is None and q["default"] == "keep_separate"
    assert rep["labels"]["products"] == {}                                   # rien relié sans décision
    out, rep = asm.assemble(tables, {"decisions": {q["id"]: "link"}})
    assert set(out["product_id"]) == {"42"} and rep["labels"]["products"] == {"42": "Thé vert"}


def test_c05_ambiguous_month_first_dates():
    """ING-21 (résolu L03, règle durcie en L04-A, D29) : des MM/JJ tous ≤ 12 ne sont jamais lus d'office.
    Sans réponse : inconnus et marqués « ? » (la question est posée en amont) ; avec la réponse : exacts."""
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    parsed, fmt = clean.parse_text_dates(pd.Series(us))
    assert parsed.iloc[1] is pd.NaT or pd.isna(parsed.iloc[1])           # jamais « 1er février » d'office
    assert (fmt[[u[:2] != u[3:5] for u in us]] == "?").all()
    parsed, _ = clean.parse_text_dates(pd.Series(us), order="month_first")
    assert str(parsed.iloc[1].date()) == "2024-01-02"


def test_c06_mixed_iso_and_french_dates_in_one_column():
    """Formats mêlés lus ligne à ligne. « 06/03/2024 » seul est ambigu (D29) : inconnu sans réponse, exact avec."""
    col = pd.Series(["2024-03-05", "06/03/2024", "2024-03-07", "08/03/2024"])
    parsed, fmt = clean.parse_text_dates(col)
    assert [str(x.date()) for x in parsed[[0, 2]]] == ["2024-03-05", "2024-03-07"] and list(fmt[[1, 3]]) == ["?", "?"]
    parsed, _ = clean.parse_text_dates(col, order="day_first")
    assert [str(x.date()) for x in parsed] == ["2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08"]


def test_c07_french_csv_with_decimal_comma_and_space_thousands(tmp_path):
    p = tmp_path / "fr.csv"
    p.write_text("Date;Article;Qté;Prix\n" + "".join(f"{d};A1;1 200;3,50\n" for d in days(180)), encoding="utf-8")
    df, _ = asm.read_csv_path(p, {"rows": 0, "cells": 0})
    assert list(df.columns) == ["Date", "Article", "Qté", "Prix"]
    assert asm._num(df["Qté"]).iloc[0] == 1200
    assert asm._num(df["Prix"]).iloc[0] == 3.5


def test_c08_utf16_text_export(tmp_path):
    p = tmp_path / "unicode.txt"
    p.write_bytes(("Date\tArticle\tQte\n" + "".join(f"{d}\tA1\t2\n" for d in days(180))).encode("utf-16"))
    try:
        df, _ = asm.read_csv_path(p, {"rows": 0, "cells": 0})
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"lecture UTF-16 impossible : {exc}") from exc
    assert list(df.columns)[:3] == ["Date", "Article", "Qte"]


def test_probe_inventory_is_complete():
    """Les 24 sondes de l'audit sont toutes présentes dans ce fichier (pas d'oubli silencieux)."""
    import re
    ids = sorted({m.group(1) for n in globals() if (m := re.match(r"test_([pc]\d\d[a-d]?)_", n))})
    expected = sorted(["p01", "p02a", "p02b", "p02c", "p02d"] + [f"p{i:02d}" for i in range(3, 14)]
                      + [f"c0{i}" for i in range(1, 9)])
    assert ids == expected, json.dumps(ids)
