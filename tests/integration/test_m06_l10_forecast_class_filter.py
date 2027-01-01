"""M06-L10-F : vue d'ensemble Prévoir restreinte par classification (`forecast_view.overview(classes=…)`).

Sur le run entraîné de la suite : le total filtré est la somme bottom-up des prévisions ponctuelles des séries
retenues (aucune prévision modifiée) ; aucune fourchette d'agrégat n'est publiée pour une sélection ; la liste « à
examiner » ne contient que des produits retenus ; le filtre complémentaire partitionne le total."""
import json

import numpy as np
import pytest


@pytest.fixture
def svc(trained_run):
    from src.serve import service
    service.invalidate()
    return service


def _classes(products, label="famille X"):
    keep_set = set(map(str, products))
    info = {"filters": [{"dimension": "family", "label": "Famille", "value": label, "value_text": label}],
            "catalog_version": None, "catalog_fingerprint": "fp-" + "-".join(sorted(keep_set))}

    def keep(codes):
        return np.array([str(c) in keep_set for c in codes], dtype=bool)
    return ({"family": label}, info, keep)


def test_filtered_overview_is_bottom_up_without_band_and_partitions(svc):
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    pc = ctx.cfg.data.series_cols[-1]
    per, _, _ = svc.base_forecast(ctx, 7)
    prods = sorted(per[pc].astype(str).unique())
    if len(prods) < 2:
        pytest.skip("un seul produit")
    half = prods[: len(prods) // 2]
    rest = prods[len(prods) // 2:]
    full = fv.overview(ctx, 7)
    a = fv.overview(ctx, 7, classes=_classes(half, "A"))
    b = fv.overview(ctx, 7, classes=_classes(rest, "B"))
    json.dumps(a, allow_nan=False)
    exp = float(per[per[pc].astype(str).isin(half)]["pred"].sum())
    tot = lambda o: sum(u["forecast"] for u in o["kpis"]["by_unit"])        # noqa: E731
    assert tot(a) == pytest.approx(exp, abs=5e-3)
    assert tot(a) + tot(b) == pytest.approx(tot(full), abs=1e-2)           # partition exacte (arrondis près)
    assert a["kpis"]["series"]["forecast"] + b["kpis"]["series"]["forecast"] == full["kpis"]["series"]["forecast"]
    for ch in a["charts"].values():
        assert ch["band_source"] is None and "sélection de produits" in ch["band_motif"]
        assert all(p[2] is None and p[3] is None for p in ch["forecast"])    # jamais de quantiles additionnés
    for g in a["review"]["groups"]:
        assert all(str(i["product"]) in set(half) for i in g["items"]), g["id"]
    cl = a["context"]["classification"]
    assert cl["kept_series"] == a["kpis"]["series"]["forecast"] and cl["population_series"] >= cl["kept_series"]


def test_empty_selection_is_not_a_zero_forecast(svc):
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    o = fv.overview(ctx, 7, classes=_classes([], "vide"))
    json.dumps(o, allow_nan=False)
    assert o["kpis"]["series"]["forecast"] == 0 and o["kpis"]["by_unit"] == []   # aucune ligne, pas « 0 prévu »
    assert o["context"]["classification"]["kept_series"] == 0
