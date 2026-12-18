"""L00 — identifiants, nombres et dates (couverture minimale §5 de la mission M03-L00/L01).

Catégories : [A] caractérisation de l'existant (comportement actuel, à faire évoluer par un lot nommé),
[B] non-régression d'un comportement correct, [C] comportement attendu d'un défaut connu (xfail strict).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from m03_synth import days

from src.workspace import assemble as asm
from src.workspace import clean
from src.workspace import ingest as ing

MAP = {"date": "date", "product_id": "p", "quantity": "q"}
PARSERS = [ing._to_number, clean.to_number, asm._num]


def _products(codes, n_days=150):
    raw = pd.DataFrame({"date": np.repeat(days(n_days), len(codes)), "p": list(codes) * n_days,
                        "q": list(range(1, len(codes) + 1)) * n_days})
    df, _ = ing.normalize(raw, MAP)
    return df


# ---------------------------------------------------------------------------
# Identifiants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("code", ["AB12X", "SKU-0042-B", "X" * 80, "9007199254740993", "0012345678905",
                                  "LAIT 1L", "CAFÉ-250", "Müsli", "日本茶"])
def test_b_single_identifier_is_preserved_exactly(code):
    """[B] Un identifiant seul (sans homonyme proche) ressort à l'identique : zéros, longueur, espaces
    internes, accents, écritures non latines, entiers au-delà de 2**53 (lus en texte)."""
    df = _products([code])
    assert df["product_id"].unique().tolist() == [code]


def test_b_identifier_quantities_are_kept_per_code():
    """[B] Des codes sans clé commune gardent chacun leurs quantités (oracle : générateur)."""
    df = _products(["P1", "P2", "P3"])
    per = df.groupby("product_id")["quantity"].sum().to_dict()
    assert per == {"P1": 150.0, "P2": 300.0, "P3": 450.0}


def test_a_surrounding_spaces_are_trimmed():
    """[A] Espaces de bord retirés (règle conservée par l'architecture cible : seuls les bords)."""
    assert _products([" P1 "])["product_id"].unique().tolist() == ["P1"]


@pytest.mark.parametrize("pair", [("00123", "123"), ("ab1", "AB1"), ("LAIT 1L", "LAIT1L"), ("CAFÉ", "CAFE"),
                                  ("Müsli", "Musli"), ("A-1", "A1")])
def test_b_distinct_identifiers_are_not_merged(pair):
    """ING-01 corrigé (L04) : deux écritures distinctes restent deux identifiants, rapprochement proposé."""
    assert sorted(_products(list(pair))["product_id"].unique()) == sorted(pair)


def test_b_non_latin_identifiers_are_not_collapsed():
    """ING-01 corrigé (L04) : codes sans caractère ASCII conservés, jamais réduits à une clé vide."""
    codes = ["日本茶", "緑茶", "Молоко", "Хлеб", "Γάλα"]
    assert _products(codes)["product_id"].nunique() == len(codes)


# ---------------------------------------------------------------------------
# Nombres
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("parse", PARSERS, ids=lambda f: f"{f.__module__.rsplit('.', 1)[1]}.{f.__name__}")
@pytest.mark.parametrize("text,value", [("1 234,56", 1234.56), ("1 234,56", 1234.56), ("-3", -3.0),
                                        ("0", 0.0), ("2,5", 2.5), ("2.5", 2.5), ("1 200", 1200.0)])
def test_b_numbers_read(parse, text, value):
    assert parse(pd.Series([text, "1"], dtype=object)).iloc[0] == pytest.approx(value)


@pytest.mark.parametrize("parse", PARSERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("text", ["", "abc", "NaN"])
def test_b_empty_or_unreadable_numbers_are_unknown_not_zero(parse, text):
    assert np.isnan(parse(pd.Series([text, "1"], dtype=object)).iloc[0])


@pytest.mark.parametrize("parse", PARSERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("text", ["1.234,56", "1,234.56"])
def test_c_numbers_with_both_separators(parse, text):
    assert parse(pd.Series([text, "1"], dtype=object)).iloc[0] == pytest.approx(1234.56)


@pytest.mark.parametrize("parse", PARSERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("text", ["inf", "-inf", "Infinity"])
def test_c_non_finite_numbers_are_rejected(parse, text):
    v = parse(pd.Series([text, "1"], dtype=object)).iloc[0]
    assert not np.isinf(v)


def test_c_non_finite_quantity_does_not_reach_normalized_history():
    """Quantité non finie : ligne en quarantaine (confirmation exigée), jour « invalid », rien d'infini."""
    raw = pd.DataFrame({"date": days(200), "p": "A", "q": ["2"] * 150 + ["inf"] + ["2"] * 49})
    with pytest.raises(ing.QualityDecisionRequired, match="quarantaine"):
        ing.normalize(raw, MAP)
    df, rep = ing.normalize_with(raw, MAP, {"quarantine.rows": "exclude"})
    assert np.isfinite(df["quantity"].dropna()).all()
    assert df.set_index("date").loc[pd.Timestamp(days(200)[150]), "day_status"] == "invalid"


def test_b_negative_daily_total_becomes_unknown_not_zero():
    """[B] Un jour au total négatif n'est ni gardé négatif ni mis à zéro : inconnu, et signalé.
    Lignes de corrections (L04) : l'utilisateur dit que ses lignes négatives corrigent les ventes du jour."""
    raw = pd.DataFrame({"date": days(150) + [days(150)[10]], "p": "A", "q": [5] * 150 + [-9]})
    df, rep = ing.normalize_with(raw, MAP, {"returns.negative_lines": "corrections"})
    q = df.set_index("date").loc[pd.Timestamp(days(150)[10]), "quantity"]
    assert np.isnan(q)
    assert any("négatif" in n for n in rep["notes"])


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,iso,order", [("2024-03-05", "2024-03-05", None), ("05/03/2024", "2024-03-05", "day_first"),
                                            ("05-03-24", "2024-03-05", "day_first"),
                                            ("05.03.2024", "2024-03-05", "day_first"),
                                            ("29/02/2024", "2024-02-29", None), ("2024-03-05 14:30", "2024-03-05", None)])
def test_b_dates_read(text, iso, order):
    """Formats lus. Une date ambiguë (jour et mois ≤ 12) n'est lue qu'avec l'ordre confirmé (D29, L04-A)."""
    parsed, fmt = clean.parse_text_dates(pd.Series([text]), order=order)
    assert str(parsed.iloc[0].date()) == iso
    if order:
        unanswered, fmt = clean.parse_text_dates(pd.Series([text]))
        assert pd.isna(unanswered.iloc[0]) and fmt.iloc[0] == "?"


def test_b_month_first_detected_when_a_day_exceeds_12():
    parsed, fmt = clean.parse_text_dates(pd.Series(["12/25/2024", "01/02/2024"]))
    assert [str(x.date()) for x in parsed] == ["2024-12-25", "2024-01-02"]


@pytest.mark.parametrize("text", ["31/02/2024", "29/02/2023", "2024-13-01", "00/01/2024", "pas une date"])
def test_b_impossible_dates_are_unreadable(text):
    parsed, fmt = clean.parse_text_dates(pd.Series([text]))
    assert pd.isna(parsed.iloc[0]) and fmt.iloc[0] == ""


def test_b_unreadable_dates_go_to_quarantine_and_wait_for_confirmation():
    """[B] Quelques dates illisibles (erreur localisable, L04) : quarantaine, jamais de perte silencieuse ni
    d'import partiel implicite ; l'exclusion confirmée, les comptes le disent."""
    raw = pd.DataFrame({"date": days(150) + ["32/13/2024"] * 5, "p": "A", "q": 1})
    with pytest.raises(ing.QualityDecisionRequired, match="quarantaine"):
        ing.normalize(raw, MAP)
    df, rep = ing.normalize_with(raw, MAP, {"quarantine.rows": "exclude"})
    c = rep["data_quality"]["counts"]
    assert (c["received"], c["quarantined"], c["accepted"] + c["excluded"]) == (155, 5, 150)


def test_b_too_many_unreadable_dates_refuse_the_import():
    """[B] Trop de dates illisibles (plus de 20 %) : erreur structurelle (BLOCKER), refus explicite."""
    from src.data.load import DataValidationError
    raw = pd.DataFrame({"date": days(150) + ["32/13/2024"] * 50, "p": "A", "q": 1})
    with pytest.raises(DataValidationError, match="dates illisibles"):
        ing.normalize(raw, MAP)


def test_a_offset_timestamps_keep_the_written_calendar_day():
    """[A] « 2024-03-10T23:30:00-05:00 » → 2024-03-10 : le jour écrit est retenu, sans conversion de fuseau.
    Conforme au contrat cible (jour civil local de l'entité) ; L02 devra le documenter dans le profil."""
    parsed, _ = clean.parse_text_dates(pd.Series(["2024-03-10T23:30:00-05:00"]))
    assert str(parsed.iloc[0].date()) == "2024-03-10"


def test_c_fully_ambiguous_dates_are_not_silently_day_first():
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    _, fmt = clean.parse_text_dates(pd.Series(us))
    assert set(fmt) != {"/4"}        # « /4 » = JJ/MM/AAAA choisi d'office


def test_b_single_yes_no_vocabulary_and_column_name_normalization():
    """ING-24 (partie qualité, M03-L04) : un seul vocabulaire oui/non et une seule normalisation des noms
    de colonnes entre lecture, nettoyage et assemblage (plus de copies qui divergent)."""
    from src.workspace import assemble as asm_mod
    from src.workspace import clean as clean_mod
    assert ing.TRUE_WORDS is clean_mod.TRUE_WORDS and ing.FALSE_WORDS is clean_mod.FALSE_WORDS
    assert asm_mod.TRUE_WORDS is clean_mod.TRUE_WORDS and asm_mod._norm is ing._norm
