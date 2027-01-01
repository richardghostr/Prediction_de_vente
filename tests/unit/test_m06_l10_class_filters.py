"""M06-L10-F : filtres descriptifs par classification (sélecteur du référentiel actif).

Cas calculés à la main ; données synthétiques. Le filtre est un filtre d'affichage : il retient des codes, il ne
modifie ni prévision ni seuil. Non classé = code absent du référentiel ou niveau non renseigné. Changement de version
du référentiel : le sélecteur suit la version active, l'empreinte change (clé de cache)."""
import json
import types
import uuid

import pytest

from src.catalog import contract as C
from src.catalog import query as Q
from src.catalog import store as S

MAP = {"product_id": "Code", "label": "Libellé", "aisle": "Rayon", "family": "Famille", "brand": "Marque"}
V1 = ("Code;Libellé;Rayon;Famille;Marque\n"
      "A;Yaourt;Crèmerie;Laitiers;Val\n"
      "B;Beurre;Crèmerie;;Val\n"
      "C;Café;Épicerie;Cafés;Kora\n")


@pytest.fixture
def ws(tmp_path):
    w = types.SimpleNamespace(path=tmp_path / "espace", slug="espace")
    w.path.mkdir()
    Q.invalidate()
    yield w
    Q.invalidate()


def _publish(ws, text, intent="update"):
    uid = uuid.uuid4().hex
    d = S.pending_dir(ws.path) / uid
    d.mkdir(parents=True)
    (d / "r.csv").write_text(text, encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"name": "r.csv", "sha256": "x", "organization_id": "org-1"}), encoding="utf-8")
    pv = S.build_preview(ws, uid, MAP, intent, "org-1")
    kw = {"confirm_replace": True} if intent == "replace" else {}
    return S.publish(ws, uid, MAP, intent, pv["token"], organization_id="org-1", actor="u1", **kw)


CODES = ["A", "B", "C", "Z"]          # Z : vendu, absent du référentiel


def test_filter_keeps_exact_codes_and_unclassified_is_explicit(ws):
    _publish(ws, V1)
    info, keep = Q.selector(ws, {"aisle": "Crèmerie"})
    assert [c for c, k in zip(CODES, keep(CODES)) if k] == ["A", "B"]
    _, keep = Q.selector(ws, {"family": C.UNCLASSIFIED})
    assert [c for c, k in zip(CODES, keep(CODES)) if k] == ["B", "Z"]       # niveau vide + absent du référentiel
    _, keep = Q.selector(ws, {"aisle": "Crèmerie", "family": "Laitiers"})   # combinaison = intersection
    assert [c for c, k in zip(CODES, keep(CODES)) if k] == ["A"]
    assert info["filters"][0]["label"] == "Rayon" and info["catalog_version"]["active"] is True


def test_no_catalog_means_everything_unclassified(ws):
    info, keep = Q.selector(ws, {"brand": C.UNCLASSIFIED})
    assert keep(CODES).all() and info["catalog_version"] is None
    _, keep = Q.selector(ws, {"brand": "Val"})
    assert not keep(CODES).any()                                              # jamais deviné par le libellé


def test_selector_follows_active_version_and_removed_products(ws):
    _publish(ws, V1)
    i1, _ = Q.selector(ws, {"aisle": "Crèmerie"})
    # remplacement : B retiré du référentiel, A change de rayon
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nA;Yaourt;Frais;Laitiers;Val\nC;Café;Épicerie;Cafés;Kora\n",
             intent="replace")
    Q.invalidate()
    i2, keep = Q.selector(ws, {"aisle": "Crèmerie"})
    assert not keep(CODES).any()
    assert i2["catalog_fingerprint"] != i1["catalog_fingerprint"]             # clé de cache différente
    _, keep = Q.selector(ws, {"aisle": C.UNCLASSIFIED})
    assert [c for c, k in zip(CODES, keep(CODES)) if k] == ["B", "Z"]        # retiré = non classé, jamais perdu


def test_parse_filters_rejects_unknown_dimension_and_ignores_empty():
    assert Q.parse_filters({"family": "", "brand": None, "aisle": "X"}) == {"aisle": "X"}
    with pytest.raises(C.CatalogError):
        Q.parse_filters({"label": "x"})
    with pytest.raises(C.CatalogError):
        Q.parse_filters({"family": "x" * 201})


def test_facet_values_count_the_page_population_with_unclassified_last(ws):
    _publish(ws, V1)
    f = Q.facet_values(ws, CODES)
    fam = f["dimensions"]["family"]["values"]
    assert fam == [{"value": "Cafés", "count": 1}, {"value": "Laitiers", "count": 1},
                   {"value": C.UNCLASSIFIED, "count": 2}]
    assert sum(v["count"] for v in f["dimensions"]["aisle"]["values"]) == len(CODES)


def test_cached_maps_follow_new_version_without_invalidation(ws):
    """M06-L10-H : les correspondances code → valeur sont mises en cache par (espace, version, empreinte). Une
    nouvelle version publiée est lue sans purge explicite du cache, et les facettes suivent."""
    _publish(ws, V1)
    _, keep = Q.selector(ws, {"aisle": "Crèmerie"})
    assert [c for c, k in zip(CODES, keep(CODES)) if k] == ["A", "B"]
    before = Q.facet_values(ws, CODES)["dimensions"]["aisle"]["values"]
    assert {"value": "Crèmerie", "count": 2} in before
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nA;Yaourt;Frais;Laitiers;Val\n", intent="replace")
    _, keep = Q.selector(ws, {"aisle": "Crèmerie"})
    assert not keep(CODES).any()
    after = Q.facet_values(ws, CODES)["dimensions"]["aisle"]["values"]
    assert after == [{"value": "Frais", "count": 1}, {"value": C.UNCLASSIFIED, "count": 3}]
