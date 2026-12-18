"""Nettoyage des exports de caisse / ERP (src/workspace/clean.py) et pannes de magasin (quality)."""
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.quality import store_outages
from src.workspace import clean
from src.workspace.assemble import parse_dates
from src.workspace.ingest import QualityDecisionRequired, normalize, normalize_with


def test_mixed_date_formats_are_all_read():
    s = pd.Series(["2023-12-04 08:14:49", "14/03/2025 10:12", "15-09-24", "2024-01-02", None])
    got, fmt = clean.parse_text_dates(s)
    assert list(got[:4].dt.strftime("%Y-%m-%d")) == ["2023-12-04", "2025-03-14", "2024-09-15", "2024-01-02"]
    assert pd.isna(got[4]) and fmt[4] == ""
    # 2023-12-04 : jamais lu « 12 avril » (le jour en premier ne s'applique pas à AAAA-MM-JJ)
    assert got[0].month == 12
    # colonne reconnue comme date même si aucun format n'atteint 90 % à lui seul
    # (L04-A, D29) « 01/02/2025 » et « 02-09-24 » sont ambigus : inconnus sans l'ordre confirmé, lus avec
    col = pd.Series(["2024-01-%02d 10:00:00" % d for d in range(1, 9)] + ["01/02/2025 09:06", "02-09-24"])
    got = parse_dates(col)
    assert got[:8].notna().all() and got[8:].isna().all()
    assert parse_dates(col, "day_first").notna().all()


def test_month_first_is_detected_from_the_values():
    got, fmt = clean.parse_text_dates(pd.Series(["03/14/2025", "12/31/2024", "01/02/2025"]))
    assert list(got.dt.strftime("%Y-%m-%d")) == ["2025-03-14", "2024-12-31", "2025-01-02"]
    assert clean.describe_formats(fmt.value_counts().to_dict()) == "MM/JJ/AAAA"


def test_codes_written_differently_are_unified():
    s = pd.Series(["S01"] * 5 + ["s01", "S1", " S01 ", "S-01", "S02", None])
    out, changed, ex = clean.unify_codes(s)
    assert list(out[:9].unique()) == ["S01"] and out[9] == "S02" and pd.isna(out[10])
    assert changed == 4 and ex


def _erp():
    rows = [  # id, commande, magasin, sku, qte, statut, client
        (1, "S01-20240101-1", "S01", "P01", "1", "COMPLETED", "C1"),
        (2, "S01-20240101-1", "S01", "P01", "1", "COMPLETED", "C1"),
        (2, "S01-20240101-1", "S01", "P01", "1", "COMPLETED", "C1"),   # double export (même id)
        (3, "S02-20240101-2", "s02", "p-01", "2", "Annulé", "C2"),     # annulée
        (4, "TEST-0001", "S01", "P01", "1", "COMPLETED", "TEST"),      # test
        (5, "S02-20240102-3", None, "P01", "1", "VALIDE", "C3"),       # magasin dans le n° de commande
        (6, "S02-20240102-4", "S02 ", " P01", "1", "completed", "C4"),
    ]
    df = pd.DataFrame(rows, columns=["id_ligne", "num_commande", "magasin", "sku", "qte", "statut", "client"])
    df.insert(1, "date", "2024-01-01")
    return df.astype(str).replace({"None": np.nan})


def test_clean_lines_removes_exports_cancellations_tests_and_finds_store():
    df = _erp()
    out, notes = clean.clean_lines(df, {"date": "date", "store_id": "magasin", "product_id": "sku",
                                        "quantity": "qte"})
    assert list(out["id_ligne"]) == ["1", "2", "5", "6"]
    assert list(out["magasin"]) == ["S01", "S01", "S02", "S02"]
    assert set(out["sku"]) == {"P01"}
    text = " ".join(notes)
    assert "double" in text and "annulées" in text and "test" in text and "num_commande" in text


def test_identical_lines_are_kept_without_a_line_id():
    """Sans identifiant de ligne, deux ventes identiques le même jour sont légitimes."""
    df = pd.DataFrame({"date": ["2024-01-01"] * 3, "sku": ["A", "A", "B"], "qte": ["1", "1", "1"]})
    out, _ = clean.clean_lines(df, {"date": "date", "product_id": "sku", "quantity": "qte"})
    assert len(out) == 3


def test_discount_column_is_read_as_a_percentage_and_never_blocks():
    s = pd.Series(["10%", "0.15", "20", "-5", "150", "", None, "oui"])
    got, notes = clean.to_promo(s, "remise")
    assert list(got) == [10.0, 15.0, 20.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert len(notes) == 2
    got, notes = clean.to_promo(pd.Series(["0", "3", "-1"]), "onpromotion")    # nombre d'articles en promo
    assert list(got) == [0.0, 3.0, 0.0] and notes


def test_clean_values_flags_typos_not_big_legit_sales():
    n = 400
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 300, n), "D"),
                       "store_id": "S01", "product_id": "P01",
                       "quantity": rng.integers(1, 4, n).astype(float), "price": 10.0})
    df.loc[0, "quantity"] = 100.0      # faute de frappe (×100)
    df.loc[1, "quantity"] = 45.0       # grosse vente pro plausible
    df.loc[2, "quantity"] = -1.0       # retour
    df.loc[3, "date"] = pd.Timestamp("1970-01-01")
    df.loc[4, "price"] = 1000.0        # prix saisi en centimes
    out, notes = clean.clean_values(df, line_level=True)
    assert bool(out.loc[0, "_unknown"]) and not out.loc[1, "_unknown"] and out["_unknown"].sum() == 1
    assert 2 not in out.index and 3 not in out.index
    assert np.isnan(out.loc[4, "price"]) and out["price"].notna().sum() == len(out) - 1
    assert len(notes) == 4


def test_normalize_cleans_instead_of_refusing():
    """Avant : « Valeurs de promotion négatives » bloquait tout l'import. Depuis L04, les corrections qui
    touchent des ventes (codes réunis, date isolée écartée, quantité démesurée laissée inconnue) ne sont plus
    appliquées d'office : elles sont proposées, et appliquées sur décision ; le résultat est le même."""
    days = pd.date_range("2024-01-01", periods=200, freq="D")
    raw = pd.DataFrame({"id": range(400), "date": list(days.strftime("%Y-%m-%d")) * 2,
                        "mag": "S01", "sku": ["P01"] * 200 + ["p-01"] * 200, "qte": "2", "remise": "0"})
    raw.loc[5, "remise"] = "-10"
    raw.loc[6, "remise"] = "15%"
    raw.loc[7, "qte"] = "200"           # ×100
    raw.loc[8, "date"] = "1970-01-01"
    raw.loc[10:30, "date"] = pd.Series(days[10:31].strftime("%d/%m/%Y"), index=range(10, 31))
    mapping = {"date": "date", "product_id": "sku", "quantity": "qte", "store_id": "mag", "on_promo": "remise"}
    df0, rep0 = normalize(raw.astype(str), mapping)                     # sans décision : rien n'est retiré
    assert rep0["stats"]["n_series"] == 2 and rep0["stats"]["start"] == "1970-01-01"
    assert df0["quantity"].max() == 200.0
    df, rep = normalize_with(raw.astype(str), mapping, {"identifiers.similar_product_id": "merge",
                                                        "temporal.isolated_dates": "exclude",
                                                        "outliers.round_quantity": "unknown"})
    assert rep["stats"]["n_series"] == 1 and rep["stats"]["start"] == "2024-01-01"
    assert df["on_promo"].max() == 15.0 and (df["on_promo"] >= 0).all()
    assert df["quantity"].isna().sum() == 1 and df["quantity"].max() == 4.0


def test_store_outage_is_proposed_as_unreliable():
    cfg = load_config()
    days = pd.date_range("2024-01-01", periods=120, freq="D")
    rows = []
    for p in ("A", "B"):
        q = np.full(len(days), 6.0)
        q[50:55] = 0.0       # panne de 5 jours, tout le magasin
        q[115:] = 0.0        # fin d'historique : pas de retour à la normale, non signalé
        rows.append(pd.DataFrame({"date": days, "store_id": "S1", "product_id": p, "quantity": q}))
    train = pd.concat(rows, ignore_index=True)
    out = store_outages(train, cfg)
    assert {(o["product_id"], o["start"], o["end"]) for o in out} == {
        ("A", "2024-02-20", "2024-02-24"), ("B", "2024-02-20", "2024-02-24")}
