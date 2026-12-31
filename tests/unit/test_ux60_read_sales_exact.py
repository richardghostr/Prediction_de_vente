"""UX-60 (M06-L08-B, D-M06-82) : `delta.read_sales_csv` relit EXACTEMENT les mesures écrites par pandas.

Avant correction, `pd.to_numeric` relisait environ 14 % des flottants longs à 1 ulp près : un ajout pur de jours
était présenté comme une correction de valeurs inchangées (proposition « decision » au lieu de « append »).
La validation reste celle de `to_numeric` : aucun texte n'est accepté qui ne l'était pas avant."""
import numpy as np
import pandas as pd
import pytest

from src.analytics.sales import read_table
from src.ingestion import delta


def _table(n=2000, seed=6408):
    rng = np.random.default_rng(seed)
    q = rng.random(n) * 1000
    q[:6] = [5e-324, 1e-300, 1.7976931348623157e308, -3.25, 0.1, 2.3333333333333335]
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
        "store_id": ["00123", "Épicerie-Nord", "NA", "null", "0", "١٢٣"] * (n // 6) + ["00123"] * (n % 6),
        "product_id": ["000045", "Crème brûlée ☕", "N/A", "nan", "-", "x"] * (n // 6) + ["000045"] * (n % 6),
        "quantity": q, "price": rng.random(n) * 10,
        "on_promo": rng.integers(0, 2, n).astype(float),
        "stock": np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 10**15, n).astype(float)),
    })
    return df, df.to_csv(index=False).encode("utf-8")


def test_mesures_relues_exactement_et_identifiants_tels_quels():
    df, raw = _table()
    r = delta.read_sales_csv(raw)
    for c in ("quantity", "price", "on_promo", "stock"):
        a, b = r[c].to_numpy(), df[c].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b))
        assert (a[~np.isnan(a)] == b[~np.isnan(b)]).all(), c          # égalité EXACTE (aucune tolérance)
    assert r["store_id"].tolist() == df["store_id"].tolist()           # « 00123 », « NA », « null », Unicode
    assert r["product_id"].tolist() == df["product_id"].tolist()
    assert r["stock"].isna().sum() == df["stock"].isna().sum()         # cellule vide = manquant, jamais 0


def test_identique_a_read_table_des_analyses():
    _, raw = _table()
    a, b = delta.read_sales_csv(raw), read_table(raw)
    pd.testing.assert_frame_equal(a[sorted(a.columns)], b[sorted(b.columns)], check_exact=True)


def test_grands_entiers_et_textes_courts_inchanges_par_rapport_a_l_ancien_lecteur():
    """Pour les textes que l'ancien analyseur relisait déjà exactement, rien ne change."""
    raw = ("date,store_id,product_id,quantity,price\n2024-01-01,01,A,12,3.99\n2024-01-02,01,A,-4,0.5\n"
           "2024-01-03,01,A,9007199254740993,1e5\n2024-01-04,01,A,,\n").encode()
    r = delta.read_sales_csv(raw)
    old = pd.to_numeric(pd.Series(["12", "-4", "9007199254740993", np.nan]), errors="raise").astype("float64")
    assert np.array_equal(r["quantity"].to_numpy(), old.to_numpy(), equal_nan=True)
    assert r["price"].tolist()[:3] == [3.99, 0.5, 1e5] and np.isnan(r["price"].iloc[3])


@pytest.mark.parametrize("bad", ["abc", "1,5", "12 kg", "--1"])
def test_refus_inchanges(bad):
    raw = f"date,store_id,product_id,quantity\n2024-01-01,01,A,{bad}\n".encode()
    with pytest.raises((ValueError, TypeError)):
        delta.read_sales_csv(raw)


def test_ajout_pur_n_est_plus_presente_comme_une_correction():
    rng = np.random.default_rng(6408)
    n = 200
    df = pd.DataFrame({"store_id": ["00123"] * n, "product_id": ["NA"] * n,
                       "date": pd.date_range("2024-01-01", periods=n),
                       "quantity": rng.random(n) * 1000, "price": rng.random(n) * 10})
    raw = df.assign(date=df["date"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode()
    new = pd.DataFrame({"store_id": ["00123"] * 10, "product_id": ["NA"] * 10,
                        "date": pd.date_range("2024-07-19", periods=10),
                        "quantity": rng.random(10) * 1000, "price": rng.random(10) * 10})
    d = delta.compare(delta.read_sales_csv(raw), pd.concat([df, new], ignore_index=True))
    assert d.proposal == "append"
    assert d.counts["changed"] == 0 and d.counts["identical"] == n and d.counts["added"] == 10
    # empreintes série × mois : la table relue redonne celles de la table publiée
    assert delta.series_month_fingerprints(delta.read_sales_csv(raw)) == delta.series_month_fingerprints(df)
