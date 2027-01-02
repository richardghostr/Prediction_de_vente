"""M05-L10-BIS — présentation : donnée du jour non utilisée expliquée (§6), six situations des promotions (§7),
bouton de carte jamais hors de sa carte à 320 px (L10-10, §8), libellé « stock conseillé » jamais affiché (§7)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.module05.test_m05_l09_api import EFF, env, stocked  # noqa: F401  (fixtures partagées)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
ROOT = Path(__file__).resolve().parents[2]
# M06-L05 : l'espace Approvisionner est réparti entre views/stocks.js (routeur) et views/stk/*.js ; ces gardes
# statiques lisent l'ensemble, sans changer ce qu'elles vérifient.
JS = "\n".join(f.read_text(encoding="utf-8") for f in [ROOT / "src/web/assets/js/views/stocks.js",
                                                         *sorted((ROOT / "src/web/assets/js/views/stk").glob("*.js"))])
CSS = (ROOT / "src" / "web" / "assets" / "app.css").read_text(encoding="utf-8")


def test_information_known_after_the_decision_is_explained_per_table(stocked):  # noqa: F811
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    c, sid = stocked["client"], stocked["sid"]
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={
        "table": "stock_snapshot", "reason": "relevé du matin", "values": {
            "effective_date": EFF, "store_id": "M1", "product_id": "007", "measure": "final", "quantity": "9",
            "unit": "piece"}})
    assert r.status_code == 200, r.text
    head = R.compute(get_workspace(sid), organization_id=stocked["org"], actor="test")
    k = head["known_after_decision"]
    assert k["total"] >= 1 and k["note"] == R.KNOWN_AFTER_NOTE
    snap = next(x for x in k["tables"] if x["table"] == "stock_snapshot")
    assert snap["rows"] >= 1 and snap["label"] and not re.search(r"_", snap["label"])     # libellé, jamais un code
    assert snap["latest_known_at"].endswith("+00:00")          # heure explicite en UTC, jamais une heure supposée
    assert k["decision_moment"]["mode"] == "debut_de_journee" and k["decision_moment"]["fuseau"] == "UTC"
    assert "pas encore utilisée" in R.KNOWN_AFTER_NOTE and "début de la journée" in R.KNOWN_AFTER_NOTE
    assert "data-known-after-tables" in JS and "pas encore utilisée" in JS


def test_promotions_six_situations_are_distinguished_and_never_optimised():
    block = JS[JS.index("function promoHtml"):JS.index("const levelBadge")]
    for label in ("Annoncées et connues au moment de la décision", "Détectées dans les ventes",
                  "Utilisées par la prévision", "Signalées seulement", "Lues par le modèle", "Effet sur la quantité"):
        assert label in block, label
    assert "non évalué" in block and "jamais : aucune promotion n'est déduite" in block
    shown = re.sub(r"^\s*//.*$", "", block, flags=re.M)          # le texte affiché, pas les commentaires du code
    assert not re.search(r"optimis|tient compte de la promotion|effet estimé", shown, re.I)


def test_card_buttons_wrap_inside_their_card_at_any_width():
    rule = re.search(r"#stk-body \.card \.btn:not\(\.icon\)[^{]*\{([^}]*)\}", CSS)
    assert rule, "règle L10-10 absente"
    body = rule.group(1)
    for decl in ("max-width: 100%", "white-space: normal", "height: auto"):
        assert decl in body, decl


def test_monitoring_reason_never_shows_the_confined_label():
    """Contrat textuel migré (RAPPORT_L10_BIS.md §7) : le libellé n'existe plus que dans un commentaire."""
    src = (ROOT / "src" / "evaluation" / "tracking.py").read_text(encoding="utf-8")
    code = [ln.split("#", 1)[0] for ln in src.splitlines()]
    assert not any("stock conseill" in ln for ln in code)
    assert "quantile nominal 90 %" in src


def test_drawer_never_wider_than_the_viewport_without_scrollbar():
    """Recette L10-BIS à 768 px : `100vw` inclut la barre de défilement et coupait le bord gauche du tiroir."""
    rule = re.search(r"\n\.drawer \{([^}]*)\}", CSS)
    assert rule and "width: min(920px, 100%)" in rule.group(1) and "100vw" not in rule.group(1)
