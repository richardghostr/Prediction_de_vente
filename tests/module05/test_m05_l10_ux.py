"""M05-L10-C — mode simple en langage métier, priorités du jour, unités et pluriels, graphiques accessibles, mobile."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.inventory import economics as EC
from src.inventory import eligibility as E
from src.inventory import followup as F
from src.inventory import journal as J
from src.inventory import recommend as R
from src.inventory import views as V
from tests.module05.test_m05_l09_api import computed, env, stocked  # noqa: F401  (fixtures partagées)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
ROOT = Path(__file__).resolve().parents[2]
# M06-L05 : l'espace Approvisionner est réparti entre views/stocks.js (routeur) et views/stk/*.js ; ces gardes
# statiques lisent l'ensemble, sans changer ce qu'elles vérifient.
JS = "\n".join(f.read_text(encoding="utf-8") for f in [ROOT / "src/web/assets/js/views/stocks.js",
                                                         *sorted((ROOT / "src/web/assets/js/views/stk").glob("*.js"))])
CSS = (ROOT / "src/web/assets/app.css").read_text(encoding="utf-8")
# jamais en mode simple : identifiants de lots, de défauts ou de décisions, règles internes, chemins de documents
INTERNAL = re.compile(r"\b(H_F\d|L\d{2}(-[A-Z]+)?|STK-\d+|ML-\d+|REEL-[A-Z0-9]+|ING-\d+|SEC-\d+|D-M0\d-\d+|Z1|C5-D)\b"
                      r"|\.md\b|docs/|\b[a-z]+_[a-z]+_[a-z_]+\b")


def _texts():
    for k, v in E.CATALOG.items():
        yield f"catalogue {k}", [t for t in v[1:] if isinstance(t, str)]
    yield "refus économiques", [t for t in EC.REFUSALS.values() if isinstance(t, str)]
    yield "situations", list(R.SITUATIONS.values())
    yield "niveaux", list(R.LEVEL_TEXT.values())
    yield "qualification simple", [R.QUALIFICATION_SIMPLE]
    yield "priorités", [x for r in V.PRIORITY_RULES for x in r[1:]]
    yield "suivi", [*J.STATUS_TEXT.values(), *J.MOTIF_TEXT.values(), J.NOTE_SUIVIE, F.INSUFFICIENT, F.NO_ALERT_NOTE]


def test_simple_mode_texts_carry_no_internal_identifier():
    bad = [(where, t) for where, ts in _texts() for t in ts if INTERNAL.search(t)]
    assert not bad, bad


def test_unknown_reason_code_never_becomes_the_text():
    r = R._reason("code_absent_du_catalogue")
    assert r["code"] == "code_absent_du_catalogue" and "code_absent" not in r["text"]


def test_api_texts_shown_in_simple_mode_are_business_language(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    s = c.get(f"/api/spaces/{sid}/inventory/summary").json()
    shown = [s["note"], s["recommendations"]["qualification_simple"]]
    for cat in s["priorities"]["categories"]:
        shown += [cat["title"], cat["rule"]]
    for r in computed["set"]["recommendations"]:
        shown += [r["situation_text"], r["level_text"]]
        for x in r["reasons"]:
            shown += [x["text"], x.get("missing") or "", x.get("action") or ""]
        shown += [w.get("message") or "" for w in r.get("warnings") or [] if isinstance(w, dict)]
        shown += [x for x in r.get("explanation") or [] if isinstance(x, str)]
    bad = [t for t in shown if INTERNAL.search(t)]
    assert not bad, bad[:5]


def test_priorities_count_each_product_once_with_fixed_rules():
    rows = [{"store_id": "M1", "product_id": "007", "level": "B", "flags": ["rupture", "retard", "a_examiner"]},
            {"store_id": "M1", "product_id": "008", "level": "C", "flags": ["donnees_manquantes"]},
            {"store_id": "M2", "product_id": "007", "level": "A", "flags": ["proposition"]}]
    p = V.priorities(rows)
    counts = {c["key"]: c["count"] for c in p["categories"]}
    assert counts["rupture"] == 1 and counts["retard"] == 0 and counts["a_examiner"] == 0      # aucun double compte
    assert counts["donnees_manquantes"] == 1 and p["total"] == 2
    first = next(c for c in p["categories"] if c["key"] == "rupture")["items"][0]
    assert first["product_id"] == "007" and first["also"] == ["retard", "a_examiner"]           # identifiant intact
    assert [c["key"] for c in p["categories"]] == [k for k, _, _ in V.PRIORITY_RULES]
    assert "aucun score" in p["note"]


def test_quantities_in_french_with_units_and_plurals():
    assert V.qty_text(1, "piece") == "1 pièce"
    assert V.qty_text(12, "piece") == "12 pièces"
    assert V.qty_text(2.5, "kg") == "2,5 kg"
    assert V.qty_text(3, "carton") == "3 cartons"
    assert V.qty_text(4, "barquette 6x") == "4 barquette 6x"            # unité inconnue reprise, jamais convertie
    assert V.qty_text(None, "piece") == "inconnue"
    assert V.qty_text(float("nan"), "piece") == "inconnue"
    assert "unitWord" in JS and '"pièces"' in JS


def test_chart_legend_without_color_and_text_alternative():
    # M06-L05 : légende en mots (relevé réel ≠ projection) et tableau équivalent complet « Voir en tableau »
    # (charts.chartAlt) ; un relevé négatif ou une case absente n'est jamais remplacé par 0
    assert "Relevé réel" in JS and "Stock projeté (prévision, pas une observation)" in JS
    charts = (ROOT / "src/web/assets/js/charts.js").read_text(encoding="utf-8")
    assert "chartAlt(el, {" in JS and "Voir en tableau" in charts and "jamais remplacé par 0" in JS
    assert 'label: { show: false }' in charts and '"Rupture projetée"' in charts       # repères non superposés
    # recette L10-F (320 px) : étiquettes des repères verticaux à droite du trait, jamais sur les graduations
    for name in ('"Décision"', '"Rupture projetée"', '"Réception"'):
        seg = charts[charts.index(name):charts.index(name) + 200]
        assert re.search(r'position: "inside(Start|Middle|End)Bottom"', seg), seg


def test_simple_mode_hides_codes_and_expert_mode_keeps_them():
    assert 'c.expert && w.code' in JS and "w.text || w.message || w.code" not in JS
    assert "Point d'attention technique" in JS


def test_mobile_secondary_filters_fold_and_limits_stay_visible():
    assert "stk-more-btn" in JS and "stk-secondary" in JS and "aria-expanded" in JS
    assert "form.toolbar:not(.show-more) .stk-secondary { display: none; }" in CSS
    assert ".banner details { display: none; }" not in CSS                      # limites visibles dans les deux modes


def test_background_compute_ui_shows_progress_and_cancel():
    assert "computeBackground" in JS and "cancelJob" in JS and "des étapes terminées" in JS
    assert "restent celles du calcul précédent" in JS


def test_readiness_names_tables_in_words_not_codes(stocked):  # noqa: F811
    """Recette L10-F : la préparation listait « purchase_order_line, stock_snapshot… » en mode simple."""
    r = stocked["client"].get(f"/api/spaces/{stocked['sid']}/inventory/readiness")
    assert r.status_code == 200, r.text
    txt = next(x["text"] for x in r.json()["checks"] if x["key"] == "inventaire")
    assert "stock_snapshot" not in txt and "Relevés de stock" in txt and not INTERNAL.search(txt), txt


def test_profile_filter_is_expert_only():
    """Recette L10-F : les classes de profil (« baisse_de_niveau ») apparaissaient dans le filtre en mode simple."""
    i = JS.index('name="profile" aria-label="Profil"')
    assert "c.expert ?" in JS[i - 120:i], JS[i - 120:i]


def test_decision_day_notes_are_plain_language():
    for t in (R.KNOWN_AFTER_NOTE, R.AFTER_DECISION_NOTE):
        assert not INTERNAL.search(t) and "known_at" not in t, t


def test_short_words_are_never_split_in_stock_tables():
    """Recette L10-F (capture 1 366 px) : « inconnue » coupé en « inconnu / e » par `overflow-wrap: anywhere`."""
    rule = re.search(r"\.stk-table td, #stk-item dd, #stk-item li \{([^}]*)\}", CSS).group(1)
    assert "break-word" in rule and "anywhere" not in rule, rule


def test_alert_rules_below_minimum_say_not_evaluated_verbatim():
    """§18 / recette L10-F : la formule exacte « Non évalué — historique insuffisant. » est affichée par règle."""
    assert F.INSUFFICIENT == "Non évalué — historique insuffisant."
    i = JS.index("function evalHtml")
    assert '"Non évalué — historique insuffisant."' in JS[i:i + 700] and "data-evaluations" in JS[i:i + 1200]
