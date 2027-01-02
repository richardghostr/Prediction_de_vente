"""M06-L10-F : filtres par classification par HTTP, sur l'espace entraîné et approvisionné des tests M05-L09.

Produits à suivre : filtre appliqué à la population COMPLÈTE avant pagination, dans l'ordre du moteur M05 (non
modifié) ; Prévisions : lignes, vue d'ensemble (aucune fourchette d'agrégat) et export filtrés ; lecteur autorisé,
autre organisation refusée, valeur trop longue refusée. Données synthétiques (graine des tests M05-L09)."""
import json
import uuid

import pytest

from tests.module05.test_m05_l09_api import PRODUCTS, STORES, _member, env, stocked  # noqa: F401

MAP = {"product_id": "Code", "label": "Libellé", "family": "Famille"}


@pytest.fixture(scope="module")
def classified(stocked):  # noqa: F811
    """Référentiel : 007 classé « Boissons » ; A2 absent (donc non classé)."""
    from src.catalog import query as Q
    from src.catalog import store as S
    from src.workspace.store import get_workspace
    ws = get_workspace(stocked["sid"])
    uid = uuid.uuid4().hex
    d = S.pending_dir(ws.path) / uid
    d.mkdir(parents=True)
    (d / "r.csv").write_text("Code;Libellé;Famille\n007;Jus;Boissons\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"name": "r.csv", "sha256": "x", "organization_id": stocked["org"]}),
                                 encoding="utf-8")
    pv = S.build_preview(ws, uid, MAP, "update", stocked["org"])
    S.publish(ws, uid, MAP, "update", pv["token"], organization_id=stocked["org"], actor="qa")
    Q.invalidate()
    return stocked


def _items(c, sid, **p):
    r = c.get(f"/api/spaces/{sid}/inventory/items", params=p)
    assert r.status_code == 200, r.text
    return r.json()


def test_queue_filter_applies_to_whole_population_before_pagination(classified):
    c, sid = classified["client"], classified["sid"]
    full = _items(c, sid, size=200)
    expected = [(r["store_id"], r["product_id"]) for r in full["rows"] if r["product_id"] == "007"]
    assert len(expected) == len(STORES)
    p1 = _items(c, sid, family="Boissons", size=1, page=1)
    p2 = _items(c, sid, family="Boissons", size=1, page=2)
    assert p1["total"] == len(expected) and p1["pages"] == len(expected)
    assert [(r["store_id"], r["product_id"]) for r in p1["rows"] + p2["rows"]] == expected   # ordre du moteur
    assert p1["classification"]["population"] == full["total"] and p1["classification"]["kept"] == len(expected)
    un = _items(c, sid, family="__non_classe__", size=200)
    assert {r["product_id"] for r in un["rows"]} == {"A2"} and un["total"] == len(STORES)
    both = _items(c, sid, family="Boissons", store=STORES[0], size=200)                       # magasin + famille
    assert [(r["store_id"], r["product_id"]) for r in both["rows"]] == [(STORES[0], "007")]
    fac = _items(c, sid, facets=1)["classification_facets"]["dimensions"]["family"]["values"]
    assert fac == [{"value": "Boissons", "count": 1}, {"value": "__non_classe__", "count": 1}]


def test_filter_never_changes_a_recommendation_level_or_row(classified):
    c, sid = classified["client"], classified["sid"]
    full = {(r["store_id"], r["product_id"]): r for r in _items(c, sid, size=200)["rows"]}
    for r in _items(c, sid, family="Boissons", size=200)["rows"]:
        assert r == full[(r["store_id"], r["product_id"])]


def test_rights_and_bounds(classified):
    c, sid = classified["client"], classified["sid"]
    assert c.get(f"/api/spaces/{sid}/inventory/items", params={"family": "x" * 201}).status_code == 422
    viewer = _member(classified["security"], classified["org"], "m06-l10-lecteur@example.invalid", "viewer")
    assert viewer.get(f"/api/spaces/{sid}/inventory/items", params={"family": "Boissons"}).status_code == 200
    other = _member(classified["security"], classified["other_org"], "m06-l10-autre@example.invalid", "org_admin")
    r = other.get(f"/api/spaces/{sid}/inventory/items", params={"family": "Boissons", "facets": 1})
    assert r.status_code in (403, 404) and "Boissons" not in r.text


def test_forecasts_rows_overview_and_export_are_filtered(classified):
    c, sid = classified["client"], classified["sid"]
    allr = c.get(f"/api/spaces/{sid}/forecasts", params={"horizon": 7}).json()["rows"]
    r = c.get(f"/api/spaces/{sid}/forecasts", params={"horizon": 7, "family": "Boissons", "facets": 1})
    assert r.status_code == 200, r.text
    d = r.json()
    assert {x["product"] for x in d["rows"]} == {"007"}
    assert d["rows"] == [x for x in allr if x["product"] == "007"]                             # lignes intactes
    assert d["classification"]["population"] == len(allr)
    o = c.get(f"/api/spaces/{sid}/forecasts/overview", params={"horizon": 7, "family": "Boissons"}).json()
    assert o["context"]["classification"]["kept_series"] == len(d["rows"])
    assert all(ch["band_source"] is None for ch in o["charts"].values())
    tot = sum(u["forecast"] for u in o["kpis"]["by_unit"])
    assert tot == pytest.approx(sum(x["forecast"] for x in d["rows"]), abs=1e-2)
    csv = c.get(f"/api/spaces/{sid}/forecasts.csv", params={"horizon": 7, "family": "Boissons"})
    assert csv.status_code == 200 and "_filtre" in csv.headers["content-disposition"]
    body = csv.text.splitlines()
    assert len(body) > 1 and all(";A2;" not in line for line in body[1:])
