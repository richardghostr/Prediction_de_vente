"""M03-L04 — décisions de qualité à travers l'API d'import : le serveur décrit, l'utilisateur décide, rien
n'est publié avant ; une décision inventée par le client est refusée ; rapport et quarantaine publiés ensemble."""
from __future__ import annotations

import json
import types
import uuid

import pandas as pd
import pytest
from fastapi import HTTPException
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_synth import csv_bytes, days

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAP = {"date": "date", "product_id": "p", "quantity": "q"}


def _pending(ws, data: bytes, name: str = "ventes.csv"):
    d = ws.path / "upload" / "_pending"
    d.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    path = d / f"{uid}__{name}"
    path.write_bytes(data)
    return uid, path


def _import(ws, uid, **kw):
    from src.serve import web
    web._preview_csv(_path(ws, uid), 200)
    body = web.ImportBody(upload_id=uid, mapping=MAP, holidays="none", **kw)
    return web._import_workspace(ws, ws.slug, body)


def _path(ws, uid):
    return next((ws.path / "upload" / "_pending").glob(f"{uid}__*"))


def _with_bad_row(formula: str = "=HYPERLINK(\"http://x\")"):
    rows = [[d, "A", 3] for d in days(200)]
    rows[50] = ["pas une date", formula, 4]           # une ligne illisible : quarantaine, décision attendue
    return csv_bytes(["date", "p", "q"], rows)


def _published(ws) -> bool:
    return (ws.path / "data" / "original" / "train.csv").exists()


def test_quarantine_needs_a_decision_and_nothing_is_published_before(new_ws):
    ws = new_ws("L04 décision")
    uid, path = _pending(ws, _with_bad_row())
    with pytest.raises(HTTPException) as err:
        _import(ws, uid)
    detail = err.value.detail
    assert err.value.status_code == 422 and detail["code"] == "quality_decisions_required"
    rep = detail["report"]
    json.dumps(rep, allow_nan=False)                                  # JSON strict
    (pending,) = rep["pending"]
    assert pending.startswith("quarantine.rows:")
    assert rep["counts"]["received"] == 200 and rep["counts"]["quarantined"] == 1
    assert not _published(ws) and path.exists()                       # rien publié, dépôt conservé

    _import(ws, uid, quality_decisions={pending: "exclude"})
    assert _published(ws)
    doc = json.loads((ws.path / "data_quality.json").read_text(encoding="utf-8"))
    assert doc["counts"] == {**doc["counts"], "received": 200, "quarantined": 1}
    assert doc["policy"]["decisions"] == {pending: "exclude"} and doc["policy"]["missing_days"] == "unknown"
    assert doc["quarantine"]["by_rule"] == {"temporal.unreadable_date": 1}
    text = (ws.path / "quarantine.csv").read_text(encoding="utf-8-sig")
    assert "'=HYPERLINK" in text and "\n=HYPERLINK" not in text and ";=HYPERLINK" not in text
    assert ws.meta["quality_policy"]["decisions"] == {pending: "exclude"}


def test_a_decision_invented_by_the_client_is_refused(new_ws):
    ws = new_ws("L04 forge")
    uid, _ = _pending(ws, _with_bad_row())
    with pytest.raises(HTTPException) as err:
        _import(ws, uid, quality_decisions={"quarantine.rows:0123456789": "exclude"})
    assert err.value.status_code == 422 and err.value.detail["code"] == "invalid_quality_decision"
    assert not _published(ws)
    with pytest.raises(HTTPException) as err:
        _import(ws, uid, quality_decisions={"../../etc": "exclude"})
    assert err.value.status_code == 422 and not _published(ws)


def test_an_option_not_offered_is_refused(new_ws):
    ws = new_ws("L04 option")
    uid, _ = _pending(ws, _with_bad_row())
    with pytest.raises(HTTPException) as err:
        _import(ws, uid)
    (pending,) = err.value.detail["report"]["pending"]
    with pytest.raises(HTTPException) as err:
        _import(ws, uid, quality_decisions={pending: "keep"})        # la quarantaine ne se « garde » pas
    assert err.value.detail["code"] == "invalid_quality_decision" and not _published(ws)


def test_default_missing_days_is_unknown_through_the_api(new_ws):
    ws = new_ws("L04 inconnu")
    rows = [[d, "A", 3] for i, d in enumerate(days(200)) if i % 7 != 3]          # un jour sur sept absent
    uid, _ = _pending(ws, csv_bytes(["date", "p", "q"], rows))
    res = _import(ws, uid)
    assert res["stats"]["rows_in"] == len(rows)
    train = pd.concat(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv") for s in ("train", "validation", "test"))
    assert train["quantity"].sum() == 3 * len(rows)                    # aucune vente inventée
    assert ws.meta["quality_policy"]["missing_days"] == "unknown"


def test_report_and_quarantine_endpoints(new_ws, monkeypatch):
    from src.serve import web
    ws = new_ws("L04 points")
    ctx = types.SimpleNamespace(ws=ws)
    monkeypatch.setattr(web, "ctx_or_404", lambda space, **kw: ctx)
    with pytest.raises(HTTPException) as err:
        web.data_quality_report(ws.slug)
    assert err.value.status_code == 404
    with pytest.raises(HTTPException) as err:
        web.quarantine_csv(ws.slug)
    assert err.value.status_code == 404
    uid, _ = _pending(ws, _with_bad_row())
    with pytest.raises(HTTPException) as err:
        _import(ws, uid)
    _import(ws, uid, quality_decisions={err.value.detail["report"]["pending"][0]: "exclude"})
    doc = web.data_quality_report(ws.slug)
    assert doc["schema_version"] and doc["counts"]["received"] == 200
    resp = web.quarantine_csv(ws.slug)
    assert resp.media_type.startswith("text/csv") and b"'=HYPERLINK" in resp.body
    ctx.ws = None                                                     # espace de démonstration
    with pytest.raises(HTTPException) as err:
        web.quarantine_csv(ws.slug)
    assert err.value.status_code == 403
