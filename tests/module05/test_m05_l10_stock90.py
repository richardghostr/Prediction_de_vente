"""M05-L10-A §3 — Retrait de `stock_90` des parcours utilisateurs (décision du propriétaire, 27/12/2026).

`stock_90` (quantile 90 % des ventes sur 7 jours, étalonnage commun) reste publié par l'API pour la compatibilité et
consultable en mode expert sous son nom exact ; il n'est plus jamais présenté comme un stock conseillé, une quantité à
commander ou un niveau de service. Ces tests interdisent le retour des formulations trompeuses.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "src" / "web" / "assets" / "js"
MISLEADING = re.compile(r"stock conseill|ventes hautes 7|9 fois sur 10|commandez|stock qui suffit|"
                        r"suffisant pour la semaine|niveau de service garanti par produit\b(?! ni)", re.I)


def _user_files():
    yield from JS.rglob("*.js")
    yield ROOT / "src" / "web" / "index.html"
    yield ROOT / "src" / "evaluation" / "tracking.py"
    yield ROOT / "src" / "serve" / "service.py"
    yield ROOT / "src" / "workspace" / "fill.py"


def test_no_misleading_stock_90_wording_anywhere():
    bad = []
    for f in _user_files():
        if not f.exists():
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            m = MISLEADING.search(line)
            if m and "ancien libellé" not in line and "jamais" not in line.lower():
                bad.append(f"{f.relative_to(ROOT)}:{n}: {m.group(0)}")
    assert not bad, bad


def test_stock_90_is_expert_only_in_every_view():
    series = (JS / "views" / "series.js").read_text(encoding="utf-8")
    assert "c.expert && wk.q90 != null" in series and "Quantile 90 % des ventes sur 7 jours" in series
    fc = (JS / "views" / "forecasts.js").read_text(encoding="utf-8")
    assert '(x.opt !== "stock" || (hasStock && c.expert))' in fc
    models = (JS / "views" / "models.js").read_text(encoding="utf-8")
    assert "const hasCov = ex &&" in models and 'data-testid="cov-90"' not in models


def test_api_keeps_stock_90_for_compatibility_with_its_meaning():
    from src.serve.service import STOCK_90_MEANING as M
    assert M["order_quantity"] is False and M["per_product_service_level"] is False
    assert M["display"] == "expert_seulement" and M["label"] == "quantile 90 % des ventes sur 7 jours"
    assert "inventory" in M["replaced_by"]


def test_fill_assistant_never_writes_an_order_column():
    from src.workspace import fill
    assert "Prévision de ventes" == fill.SALES_COL and "n'est pas" in fill.REFUSED_NOTE
