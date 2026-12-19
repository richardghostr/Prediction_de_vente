"""M03-L08-B/C/D — lecture par blocs et calculs bornés : résultats EXACTEMENT identiques aux calculs complets.

Les implémentations de référence (avant L08) sont recopiées ici : chaque optimisation est comparée à elles,
octet pour octet, sur des jeux synthétiques choisis pour piéger les découpages (tailles de blocs qui divisent
mal le nombre de lignes, doublons répartis entre blocs, anomalie dans le dernier bloc, entiers > 2^53,
identifiants Unicode et zéros initiaux, décimaux ambigus, retours négatifs, jours inconnus/imputés/zéros).
"""
from __future__ import annotations

import hashlib
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.ingestion import delta, ids, reader
from src.ingestion.contract import PRIMARY_KEY

BIG = 2 ** 53


# ------------------------------------------------------------------ références (code d'avant L08)
def reference_exact_numbers(s: pd.Series) -> pd.Series:
    if pd.api.types.is_integer_dtype(s) and not s.isna().any():
        return pd.Series(s.to_numpy().astype(str), index=s.index, dtype=object)
    return s.astype(object).map(ids._exact_text)


def reference_fingerprint(df: pd.DataFrame, monkeypatch) -> str:
    with monkeypatch.context() as m:
        m.setattr(ids, "_exact_numbers", reference_exact_numbers)
        cols = sorted(map(str, df.columns))
        canon = pd.DataFrame({c: ids._canonical_v2(c, df[c]).astype(str) for c in cols}, index=range(len(df)))
    order = [c for c in PRIMARY_KEY if c in canon] + [c for c in cols if c not in PRIMARY_KEY]
    if order and len(canon):
        canon = canon.sort_values(order, kind="mergesort").reset_index(drop=True)
    h = hashlib.sha256()
    h.update(f"{ids.FINGERPRINT_VERSION};rows={len(canon)};cols={len(cols)}\n".encode("ascii"))
    for c in cols:
        s = canon[c]
        h.update(c.encode("utf-8") + b"\x00s")
        h.update(s.str.len().to_numpy(dtype="<i8").tobytes())
        h.update("".join(s.tolist()).encode("utf-8", errors="surrogatepass"))
    return h.hexdigest()


def sales(n_days=40, stores=("001", "1", "Épicerie ü"), products=("0042", "42", "Ω-7"), seed=3):
    rng = np.random.default_rng(seed)
    rows = [{"date": d, "store_id": s, "product_id": p, "quantity": float(rng.poisson(2)),
             "quantity_returned": float(-rng.integers(0, 2)), "price": rng.choice([1.1, 2.5, np.nan, 0.1 + 0.2]),
             "on_promo": float(rng.integers(0, 2)), "day_status": rng.choice(["observed", "imputed", "unknown"])}
            for d in pd.date_range("2024-01-01", periods=n_days) for s in stores for p in products]
    df = pd.DataFrame(rows)
    df.loc[df["day_status"].eq("unknown"), "quantity"] = np.nan
    df.loc[df["day_status"].eq("imputed"), "quantity"] = 0.0
    return df


FRAMES = {
    "ventes": lambda: sales(),
    "vide": lambda: sales().iloc[0:0],
    "une_ligne": lambda: sales().iloc[:1],
    "entiers_geants": lambda: pd.DataFrame({"store_id": ["a", "a", "b"], "product_id": ["p", "p", "p"],
                                            "date": ["2024-01-01", "2024-01-02", "2024-01-01"],
                                            "quantity": pd.array([BIG, BIG + 1, -BIG - 3], dtype="Int64")}),
    "objets_decimaux": lambda: pd.DataFrame({"store_id": ["a"] * 4, "product_id": ["p"] * 4,
                                             "date": ["2024-01-0%d" % i for i in range(1, 5)],
                                             "quantity": [Decimal("1.50"), 2, 3.25, Decimal("-0.0")]}),
    "textes_nul_et_manquants": lambda: pd.DataFrame({"store_id": ["a\x00", "a", None, ""],
                                                     "product_id": ["p", "p", "p", "p"],
                                                     "date": pd.to_datetime(["2024-01-01"] * 4),
                                                     "note": ["x", np.nan, "\ud800", "é"]}),
    "doublons_de_cles": lambda: pd.concat([sales(n_days=3)] * 3, ignore_index=True),
    "flottants_signes": lambda: pd.DataFrame({"store_id": ["s"] * 5, "product_id": ["p"] * 5,
                                              "date": ["2024-02-0%d" % i for i in range(1, 6)],
                                              "quantity": [0.0, -0.0, np.inf, 1e-7, 123456789.125]}),
}


@pytest.mark.parametrize("name", sorted(FRAMES))
def test_block_fingerprint_equals_full_reference(name, monkeypatch):
    df = FRAMES[name]()
    assert ids.canonical_fingerprint(df) == reference_fingerprint(df, monkeypatch)
    shuffled = df.sample(frac=1, random_state=5)[list(reversed(df.columns))]
    assert ids.canonical_fingerprint(shuffled) == ids.canonical_fingerprint(df)      # ordre indifférent


def test_fingerprint_chunking_is_invisible(monkeypatch):
    df = sales(n_days=30)
    expected = reference_fingerprint(df, monkeypatch)
    for chunk in (1, 7, 1000, 10 ** 6):                          # tailles qui divisent mal le nombre de lignes
        monkeypatch.setattr(ids, "HASH_CHUNK_ROWS", chunk)
        assert ids.canonical_fingerprint(df) == expected


def test_exact_numbers_by_distinct_value_match_per_cell_writing():
    for values in ([1.0, -0.0, 0.0, np.nan, 2.5, 1e16, 0.1 + 0.2, 1e-5], [BIG, BIG + 1, None]):
        s = pd.Series(values) if values[-1] is not None else pd.Series(values, dtype="Int64")
        assert ids._exact_numbers(s).tolist() == reference_exact_numbers(s).tolist()
    assert ids._exact_numbers(pd.Series([BIG + 1], dtype="Int64")).tolist() == [str(BIG + 1)]
    assert ids._exact_numbers(pd.Series([BIG, BIG + 1], dtype="Int64").astype("Int64")).nunique() == 2


@pytest.mark.parametrize("chunk", [1, 5, 13, 10 ** 6])
def test_series_month_fingerprints_by_series_blocks_equal_full(chunk):
    df = sales(n_days=70).sample(frac=1, random_state=2).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    assert delta.series_month_fingerprints(df, chunk_rows=chunk) == delta._series_month_fingerprints(df)


# ------------------------------------------------------------------ lecteur par blocs
def _csv(tmp_path, text: str, name="ventes.csv"):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return path


def _reference_read(path, profile, batch_rows):
    frames = list(reader.iter_batches(path, profile, batch_rows=batch_rows))
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _content(n=257):
    lines = ["Date;Magasin;Article;Quantité;Prix"]
    for i in range(n):
        store = ["007", "7", "Ünïcode", "0"][i % 4]
        qty = ["1", "-2", "", "9007199254740993", "1,5", "1.000"][i % 6]
        lines.append(f"2024-01-{1 + i % 28:02d};{store};{'00' + str(i % 9)};{qty};{['2,50', '', '3'][i % 3]}")
    lines += ["2024-01-01;007;001;1;2,50"] * 3                  # doublons exacts répartis en fin de fichier
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("batch", [1, 7, 50, 256, 257, 10_000])
def test_read_with_profile_is_identical_for_every_block_size(tmp_path, batch):
    path = _csv(tmp_path, _content())
    profile, _ = reader.scan_csv(path, collect=False)
    got = reader.read_with_profile(path, profile, batch_rows=batch)
    ref = _reference_read(path, profile, batch)
    pd.testing.assert_frame_equal(got, ref)
    assert got["Magasin"].tolist()[:4] == ["007", "7", "Ünïcode", "0"]          # textes exacts
    assert got["Quantité"].tolist()[3] == "9007199254740993"                   # aucune conversion


def test_scan_collect_is_identical_to_blockwise_concatenation(tmp_path):
    path = _csv(tmp_path, _content(1000))
    profile, frame = reader.scan_csv(path, collect=True, batch_rows=33)
    pd.testing.assert_frame_equal(frame, _reference_read(path, profile, 33))
    assert profile.rows == len(frame) == 1003


def test_shared_values_stop_beyond_the_bound_without_changing_values(tmp_path, monkeypatch):
    monkeypatch.setattr(reader, "MAX_SHARED_VALUES", 10)
    path = _csv(tmp_path, _content(500))
    profile, _ = reader.scan_csv(path, collect=False)
    pd.testing.assert_frame_equal(reader.read_with_profile(path, profile, batch_rows=17),
                                  _reference_read(path, profile, 17))


def test_anomaly_in_the_last_block_is_detected_like_in_the_first(tmp_path):
    good = _content(300)
    for text in (good + "2024-02-01;7;001;1\n",                 # ligne courte : DERNIÈRE ligne du fichier
                 good.replace("\n", "\n2024-02-01;7;001;1\n", 1)):   # même anomalie en tête
        path = _csv(tmp_path, text, name=f"f{len(text)}.csv")
        with pytest.raises(reader.ReadError) as err:
            reader.scan_csv(path, collect=True, batch_rows=64)
        assert err.value.diagnostic.code == "row.width"


def test_file_growing_after_preview_is_refused(tmp_path):
    path = _csv(tmp_path, _content(100))
    profile, _ = reader.scan_csv(path, collect=False)
    profile.rows -= 1                                            # l'aperçu avait vu une ligne de moins
    with pytest.raises(reader.ReadError) as err:
        reader.read_with_profile(path, profile, batch_rows=10)
    assert err.value.diagnostic.code == "profile.rows_changed"


def test_blockwise_read_gives_the_same_normalized_deposit(tmp_path):
    """De la lecture à la normalisation : même empreinte canonique, quelle que soit la taille des blocs."""
    from src.workspace.ingest import normalize
    lines = ["date,store,sku,qty"] + [f"2024-0{1 + i % 3}-{1 + i % 27:02d},S{i % 3},P{i % 5:03d},{i % 4}"
                                      for i in range(700)]
    path = _csv(tmp_path, "\n".join(lines) + "\n")
    profile, _ = reader.scan_csv(path, collect=False)
    mapping = {"date": "date", "store_id": "store", "product_id": "sku", "quantity": "qty", "price": None,
               "on_promo": None, "stock": None}
    prints = set()
    for batch in (1, 9, 700, 5000):
        raw = reader.read_with_profile(path, profile, batch_rows=batch)
        deposit = normalize(raw, mapping, "zero")[0]
        prints.add(ids.canonical_fingerprint(deposit))
    assert len(prints) == 1
