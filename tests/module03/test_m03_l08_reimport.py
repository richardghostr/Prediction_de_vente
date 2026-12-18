"""M03-L08 — réimport d'un dépôt identique à la version active : court-circuit sûr de la comparaison.

Le court-circuit n'est pris que si l'empreinte canonique RECALCULÉE du dépôt est égale à celle que Horizon a
enregistrée à la publication dans le manifeste de la version active, manifeste vérifié (empreinte attendue
par le pointeur, identité recalculée = identifiant de version). Aucun raccourci fondé sur l'empreinte du
fichier source : la normalisation dépend de l'historique actif (D63) et une source déjà vue peut redonner
d'autres ventes après une correction. Données exclusivement synthétiques ; une racine d'espaces par test.
"""
from __future__ import annotations

import json
import stat

import pandas as pd
import pytest
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)

from src.ingestion import delta as dmod
from src.ingestion.ids import canonical_fingerprint
from src.workspace import ingest as ingest_module
from src.workspace import versions

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}


def sales(start, end, stores=("M1", "007"), products=("A1", "00042"), bump=0) -> pd.DataFrame:
    rows = []
    for d in pd.date_range(start, end):
        for s in stores:
            for p in products:
                q = (d.dayofyear * 7 + sum(map(ord, s)) * 3 + sum(map(ord, p))) % 9 + 1 + bump
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Qte": str(q)})
    return pd.DataFrame(rows)


def do_import(ws, df, name="ventes.csv", **kw):
    kw.setdefault("missing_days", "zero")
    kw.setdefault("holidays", "none")
    return ingest_module.ingest(ws, df, MAPPING, upload_name=name,
                                upload_bytes=df.to_csv(index=False).encode("utf-8"), **kw)


@pytest.fixture(name="compare_calls")
def fixture_compare_calls(monkeypatch):
    calls = []
    real = dmod.compare

    def spy(parent, new, **kw):
        calls.append(bool(kw.get("identical")))
        return real(parent, new, **kw)
    monkeypatch.setattr(dmod, "compare", spy)
    return calls


def summary_doc(dl) -> str:
    return json.dumps(dmod.summary(dl), sort_keys=True, allow_nan=False)


def test_identical_flag_gives_exactly_the_full_comparison():
    parent = ingest_module.normalize(sales("2024-01-01", "2024-04-30"), MAPPING, "zero")[0]
    new = ingest_module.normalize(sales("2024-01-01", "2024-04-30").sample(frac=1, random_state=3),
                                  MAPPING, "zero")[0]
    assert canonical_fingerprint(parent) == canonical_fingerprint(new)
    fast, full = dmod.compare(parent, new, identical=True), dmod.compare_full(parent, new)
    assert fast.counts == full.counts and fast.proposal == full.proposal == "unchanged"
    assert summary_doc(fast) == summary_doc(full) == summary_doc(dmod.compare(parent, new))
    assert len(fast.merged) == 0                       # aucune jointure détaillée


def test_recorded_fingerprint_is_the_recomputed_fingerprint_of_the_active_table(new_ws):
    ws = new_ws("Empreinte enregistrée")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    current, parent, _ = ingest_module._active_table(ws)
    assert ingest_module._recorded_fingerprint(ws, current) == canonical_fingerprint(parent)


def test_reimport_of_the_active_data_takes_the_short_circuit_and_changes_nothing(new_ws, compare_calls):
    ws = new_ws("Réimport identique")
    df = sales("2024-01-01", "2024-06-30")
    v1 = do_import(ws, df)["dataset_version_id"]
    compare_calls.clear()
    again = do_import(ws, df.sample(frac=1, random_state=5)[["Qte", "Article", "Date", "Magasin"]],
                      name="copie.csv")
    assert compare_calls == [True]
    assert again["outcome"] == "unchanged" and again["dataset_version_id"] == v1
    assert versions.read_current(ws.path)["dataset_version_id"] == v1
    assert again["delta"]["counts"]["identical"] == len(df) and again["delta"]["counts"]["changed"] == 0


def test_any_difference_takes_the_full_comparison(new_ws, compare_calls):
    ws = new_ws("Réimport différent")
    df = sales("2024-01-01", "2024-06-30")
    do_import(ws, df)
    compare_calls.clear()
    changed = df.copy()
    changed.loc[changed.index[-1], "Qte"] = str(int(changed.iloc[-1]["Qte"]) + 1)   # une seule vente modifiée
    with pytest.raises(ingest_module.ImportDecisionRequired) as exc:
        do_import(ws, changed)
    assert compare_calls == [False]
    assert exc.value.payload["delta"]["counts"]["changed"] == 1


def test_old_source_after_a_correction_is_still_recognized_without_short_circuit(new_ws, compare_calls):
    ws = new_ws("Ancienne source")
    h1, h2 = sales("2024-01-01", "2024-06-30"), sales("2024-07-01", "2024-09-30")
    do_import(ws, h1)
    do_import(ws, h2)
    scope = {"start": "2024-08-01", "end": "2024-09-30", "stores": ["M1", "007"]}
    v3 = do_import(ws, sales("2024-08-01", "2024-09-30", bump=2), mode="correction", correction=scope,
                   confirm=True)["dataset_version_id"]
    compare_calls.clear()
    again = do_import(ws, h2, name="ancien.csv")
    assert compare_calls == [False]                    # la version active diffère de ce dépôt
    assert again["outcome"] == "already_imported" and again["dataset_version_id"] == v3


def test_an_altered_manifest_disables_the_short_circuit(new_ws, compare_calls):
    ws = new_ws("Manifeste altéré")
    df = sales("2024-01-01", "2024-06-30")
    do_import(ws, df)
    current = versions.read_current(ws.path)
    path = ws.path / versions.DATASETS_DIR / current["dataset_version_id"] / "manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["created_at_note"] = "altéré"                  # empreinte du manifeste ≠ celle du pointeur
    path.chmod(stat.S_IWRITE | stat.S_IREAD)           # copie synthétique : lecture seule levée pour le test
    path.write_bytes(json.dumps(doc).encode("utf-8"))
    assert ingest_module._recorded_fingerprint(ws, current) is None
    compare_calls.clear()
    again = do_import(ws, df)
    assert compare_calls == [False]                    # comparaison complète : même verdict, rien de supposé
    assert again["outcome"] == "unchanged"


def test_a_forged_recorded_fingerprint_is_rejected_by_the_identity_check(new_ws, monkeypatch):
    ws = new_ws("Identité")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    current = versions.read_current(ws.path)
    manifest = versions.load_manifest(ws.path, current["dataset_version_id"])
    manifest["identity"]["inputs"]["data"]["fingerprint"] = "0" * 64
    monkeypatch.setattr(versions, "load_manifest", lambda *_a, **_k: manifest)
    assert ingest_module._recorded_fingerprint(ws, current) is None
