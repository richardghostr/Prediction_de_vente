"""M03-L07-A — reproduction des quatre constats de l'audit du réimport (écrits AVANT correction).

Chaque test décrit le comportement attendu ; avant L07 il échouait (journal 120, voir RAPPORT_L07.md §4).
Données exclusivement synthétiques ; une racine d'espaces par test (fixture `ws_root`).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)

from src.workspace import settings as user_settings
from src.workspace import settings_guard, versions
from src.workspace.ingest import ingest, set_exclusions, upgrade_config

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}


def frame(start="2024-01-01", days=200, stores=("M1",), products=("A1", "A2"), seed=0) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d")
    parts = []
    for i, s in enumerate(stores):
        for j, p in enumerate(products):
            q = [str((k * 7 + i * 3 + j + seed) % 9 + 1) for k in range(days)]
            parts.append(pd.DataFrame({"Date": dates, "Magasin": s, "Article": p, "Qte": q}))
    return pd.concat(parts, ignore_index=True)


def do_import(ws, df, name="ventes.csv", **kw):
    data = df.to_csv(index=False).encode("utf-8")
    kw.setdefault("missing_days", "zero")
    kw.setdefault("holidays", "none")
    return ingest(ws, df, MAPPING, upload_name=name, upload_bytes=data, **kw)


# --------------------------------------------------------------------------- constat 1
def test_finding_1_upgrade_config_keeps_user_model_and_selection_choices(new_ws):
    """`upgrade_config()` réécrivait `models` et `selection` depuis les valeurs par défaut."""
    ws = new_ws("Constat 1")
    do_import(ws, frame())
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["selection"]["relative_tolerance"] = 0.05
    raw["selection"]["reference_margin"] = 0.4
    raw["models"]["weekday_mean"]["weeks"] = 6
    ws.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    upgrade_config(ws)
    after = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert after["selection"]["relative_tolerance"] == 0.05
    assert after["selection"]["reference_margin"] == 0.4
    assert after["models"]["weekday_mean"]["weeks"] == 6
    assert upgrade_config(ws) is False                                # idempotente


# --------------------------------------------------------------------------- constat 2
def test_finding_2_same_sales_reordered_is_not_a_new_version(new_ws):
    """L'identité de version incluait les sources brutes : les mêmes ventes, lignes réordonnées (octets
    différents), créaient une nouvelle version. L'identité métier des ventes doit primer."""
    ws = new_ws("Constat 2")
    df = frame()
    first = do_import(ws, df)
    reordered = df.iloc[::-1].reset_index(drop=True)[["Qte", "Article", "Magasin", "Date"]]
    assert reordered.to_csv(index=False) != df.to_csv(index=False)
    again = do_import(ws, reordered, name="ventes-export-2.csv")
    assert again["dataset_version_id"] == first["dataset_version_id"]
    assert len(versions.version_ids(ws.path)) == 1


# --------------------------------------------------------------------------- constat 3
@pytest.mark.parametrize("damage", ["yaml", "schema"])
def test_finding_3_unreadable_settings_block_instead_of_being_treated_as_empty(new_ws, damage):
    """`settings_guard._previous()` transformait une erreur de lecture en « aucun réglage » : le réimport
    publiait alors une configuration sans les exclusions de l'utilisateur."""
    ws = new_ws(f"Constat 3 {damage}")
    do_import(ws, frame())
    set_exclusions(ws, ["M1 / A2"])
    path = ws.path / user_settings.SETTINGS
    if damage == "yaml":
        path.write_text("excluded_series: [\n  - {store_id: M1", encoding="utf-8")
    else:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        doc["schema"] = "horizon.settings/9.9"
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    before = (ws.path / "datasets" / "current.json").read_bytes()
    with pytest.raises(Exception) as err:
        do_import(ws, frame(days=230), mode="replace", confirm=True)
    assert getattr(err.value, "code", "") == "settings_unreadable"
    assert (ws.path / "datasets" / "current.json").read_bytes() == before
    with pytest.raises(Exception) as err2:
        settings_guard._previous(ws)
    assert getattr(err2.value, "code", "") == "settings_unreadable"


# --------------------------------------------------------------------------- constat 4
def test_finding_4_single_store_to_other_single_store_is_not_proof_of_identity(new_ws):
    """Un magasin unique « M1 » remplacé par un autre magasin unique « M9 » : l'exclusion était reportée
    d'office sur M9. Deux magasins uniques différents ne prouvent pas qu'il s'agit du même magasin."""
    ws = new_ws("Constat 4")
    do_import(ws, frame(stores=("M1",)))
    set_exclusions(ws, ["M1 / A2"])
    with pytest.raises(settings_guard.ReimportRiskError) as err:
        do_import(ws, frame(stores=("M9",)), mode="replace", confirm=True)
    problem = err.value.problems[0]
    assert problem["series"] == "M1 / A2" and problem.get("proposal") == {"store_id": "M9", "product_id": "A2"}
    # la correspondance CONFIRMÉE par l'utilisateur est acceptée, et seulement elle
    res = do_import(ws, frame(stores=("M9",)), mode="replace", confirm=True,
                    identity_links={"stores": {"M1": "M9"}})
    kept = user_settings.read(ws.path)["excluded_series"]
    assert [(e["store_id"], e["product_id"]) for e in kept] == [("M9", "A2")]
    assert res["dataset_version_id"] != json.loads((ws.path / "datasets" / "current.json").read_text())["previous"]
