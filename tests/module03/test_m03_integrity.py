"""L00 — intégrité : conservation, réimport, pannes injectées, isolation, configuration personnalisée.

Les pannes sont injectées en remplaçant une fonction appelée par `ingest` (MemoryError, comme le plafond
mémoire du worker borné du module 02). L'état observé est celui que lirait l'entraînement
(`load_sales`, empreintes vérifiées) et celui qu'affiche l'interface (`workspace.json`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_synth import days

from src.config import load_config
from src.data import load as dload
from src.workspace import ingest as ing

MAP = {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"}


def _hist(qty=(3, 4), shift_days=0):
    d = pd.to_datetime(np.repeat(days(200), 2)) + pd.Timedelta(days=shift_days)
    return pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "magasin": ["S1", "S2"] * 200, "produit": "P1",
                         "qte": list(qty) * 200})


def _tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _training_view(ws):
    cfg = load_config(ws.config_path)
    sd = dload.load_sales(cfg, splits=("train", "validation"))
    return {"start": str(sd.df["date"].min().date()), "qty": float(sd.df["quantity"].sum())}


# --- Conservation -----------------------------------------------------------
def test_b_normalize_conserves_quantities_and_identifiers():
    raw = _hist()
    df, rep = ing.normalize(raw, MAP)
    assert df["quantity"].sum() == (3 + 4) * 200                       # oracle : générateur
    assert sorted(df["store_id"].unique()) == ["S1", "S2"]
    assert rep["stats"]["n_series"] == 2 and rep["stats"]["rows_out"] == 400


def test_b_daily_aggregation_conserves_revenue():
    """[B] Agrégation au jour : Σ prix × quantité conservée (prix moyen pondéré par les quantités)."""
    raw = pd.DataFrame({"date": np.repeat(days(150), 2), "produit": "P1", "qte": [1, 3] * 150,
                        "prix": ["2,00", "4,00"] * 150})
    df, _ = ing.normalize(raw, {"date": "date", "product_id": "produit", "quantity": "qte", "price": "prix"})
    expected = (1 * 2.0 + 3 * 4.0) * 150
    assert (df["price"] * df["quantity"]).sum() == pytest.approx(expected)


def test_b_ingest_splits_conserve_the_normalized_history(new_ws):
    ws = new_ws("Conservation")
    res = ing.ingest(ws, _hist(), MAP, holidays="none")
    parts = [pd.read_csv(ws.path / "data" / "original" / f"{s}.csv") for s in ("train", "validation", "test")]
    allrows = pd.concat(parts)
    assert len(allrows) == res["stats"]["rows_out"] == 400
    assert allrows["quantity"].sum() == 1400
    assert not allrows.duplicated(["store_id", "product_id", "date"]).any()


# --- Réimport ---------------------------------------------------------------
def test_b_reimport_of_identical_file_gives_identical_data(new_ws):
    ws = new_ws("Reimport identique")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    first = (ws.path / "data" / "sources" / "checksums.json").read_text(encoding="utf-8")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    assert (ws.path / "data" / "sources" / "checksums.json").read_text(encoding="utf-8") == first


def test_a_reimport_appends_and_replacement_is_explicit(new_ws):
    """[A] M03-L07 (ING-06, D07 révisée) : un dépôt d'une période suivante s'AJOUTE à l'historique ; le
    remplacement complet n'est plus jamais implicite, il est demandé et confirmé."""
    ws = new_ws("Remplacement")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    out = ing.ingest(ws, _hist(shift_days=200), MAP, holidays="none")
    assert out["mode"] == "append" and _training_view(ws)["start"] == days(1)[0]
    with pytest.raises(ing.ImportDecisionRequired):          # chevauchement différent : jamais en silence
        ing.ingest(ws, _hist(qty=(30, 40), shift_days=200), MAP, holidays="none")
    ing.ingest(ws, _hist(shift_days=200), MAP, holidays="none", mode="replace", confirm=True)
    assert _training_view(ws)["start"] == str((pd.Timestamp(days(1)[0]) + pd.Timedelta(days=200)).date())


def test_c_reimport_keeps_unreliable_periods(new_ws):
    """ING-06, partie traitée en L05 (provisoire) : une période non fiable générale est conservée au réimport."""
    ws = new_ws("Periodes")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    ing.set_unreliable(ws, [{"start": "2024-02-01", "end": "2024-02-10"}])
    ing.ingest(ws, _hist(), MAP, holidays="none")
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert raw["data"].get("unreliable_periods")


def test_c_custom_model_settings_survive_upgrade(new_ws):
    """ING-06 corrigé (L07) : migration de configuration versionnée, réglages personnalisés capturés."""
    ws = new_ws("Modeles")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["selection"]["tolerance"] = 0.123
    ws.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    ing.upgrade_config(ws)
    assert yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))["selection"].get("tolerance") == 0.123


# --- Pannes en cours d'import (ING-05, P0 : corrigé par la PR #22, publication journalisée) --
STEPS = ["build_config", "load_config", "import_sources", "validate_frame", "quality_report", "update_meta"]


def _fail_at(monkeypatch, ws, step):
    def boom(*a, **k):
        raise MemoryError(f"panne simulée dans {step}")
    if step == "update_meta":
        monkeypatch.setattr(type(ws), "update_meta", boom)
    else:
        monkeypatch.setattr(ing, step, boom)


@pytest.mark.parametrize("step", ["build_config"])
def test_b_failure_before_any_write_keeps_previous_state(new_ws, monkeypatch, step):
    """[B] Panne avant la première écriture de configuration : rien n'a changé (hors copie du dépôt)."""
    ws = new_ws(f"Panne {step}")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    ing.set_exclusions(ws, ["S2 / P1"])
    before = _training_view(ws)
    _fail_at(monkeypatch, ws, step)
    with pytest.raises(MemoryError):
        ing.ingest(ws, _hist(qty=(30, 40), shift_days=400), MAP, holidays="none")
    monkeypatch.undo()
    assert _training_view(ws) == before


@pytest.mark.parametrize("step", STEPS[1:])
def test_b_failure_at_any_step_keeps_previous_training_view(new_ws, monkeypatch, step):
    ws = new_ws(f"Panne {step}")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    ing.set_exclusions(ws, ["S2 / P1"])
    before, meta_before = _training_view(ws), ws.meta_path.read_text(encoding="utf-8")
    _fail_at(monkeypatch, ws, step)
    with pytest.raises(MemoryError):
        ing.ingest(ws, _hist(qty=(30, 40), shift_days=400), MAP, holidays="none")
    monkeypatch.undo()
    assert ws.meta_path.read_text(encoding="utf-8") == meta_before
    assert _training_view(ws) == before


def test_b_late_failure_does_not_publish_data_the_user_was_told_failed(new_ws, monkeypatch):
    ws = new_ws("Panne tardive")
    ing.ingest(ws, _hist(), MAP, holidays="none")
    shown_start = json.loads(ws.meta_path.read_text(encoding="utf-8"))["stats"]["start"]
    _fail_at(monkeypatch, ws, "quality_report")
    with pytest.raises(MemoryError):
        ing.ingest(ws, _hist(qty=(30, 40), shift_days=400), MAP, holidays="none")
    monkeypatch.undo()
    assert _training_view(ws)["start"] == shown_start


# --- Isolation entre espaces / organisations --------------------------------
def test_b_ingest_in_one_workspace_leaves_another_untouched(new_ws):
    """[B] Un import dans l'espace A ne modifie aucun octet de l'espace B (chaque organisation possède ses
    espaces ; l'autorisation HTTP inter-organisations est couverte par test_import_http_security)."""
    a, b = new_ws("Org A"), new_ws("Org B")
    ing.ingest(b, _hist(), MAP, holidays="none")
    digest = _tree_digest(b.path)
    ing.ingest(a, _hist(qty=(9, 9)), MAP, holidays="none")
    assert _tree_digest(b.path) == digest


def test_b_mapping_memory_is_per_workspace(new_ws):
    from src.serve import web
    a, b = new_ws("Mem A"), new_ws("Mem B")
    web._learn(a, [("Valeur", "quantity")])
    assert web._memory(a) and web._memory(b) == {}


def test_b_real_workspaces_dir_is_never_used(ws_root):
    from src.workspace.store import ROOT, workspaces_dir
    assert workspaces_dir() == ws_root
    assert ROOT / "workspaces" not in ws_root.parents and ws_root != ROOT / "workspaces"
