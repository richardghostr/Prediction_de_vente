"""Consolidation métier : contrôles statiques de l'interface (la recette graphique reste facultative).

- Défaut mobile documenté (`RECETTE_E2E_L14.md` §4) : à 390 px, le titre « Comprendre ces prévisions » se coupait
  mot à mot à côté de ses badges. Sous 600 px, le titre d'une carte prend toute la largeur, badges dessous.
- Lot A (ML-55) : la page Données lit et écrit le calendrier d'activité par l'API, sans jamais confirmer seule une
  proposition ; la vue d'une série signale un jour fermé.
"""
from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[2] / "src" / "web" / "assets"


def _media_blocks(css: str, width: int):
    out = []
    head = re.compile(r"@media\s*\(max-width:\s*%dpx\)\s*\{" % width)
    for m in head.finditer(css):
        depth, j = 1, m.end()
        while depth and j < len(css):
            depth += {"{": 1, "}": -1}.get(css[j], 0)
            j += 1
        out.append(css[m.end():j - 1])

    return out


def test_card_title_takes_full_width_below_600px():
    css = (WEB / "app.css").read_text(encoding="utf-8")
    blocks = " ".join(_media_blocks(css, 600))
    assert re.search(r"\.card-head\s*\{[^}]*flex-wrap:\s*wrap", blocks)
    assert re.search(r"\.card-head\s*>\s*div:first-child\s*\{[^}]*flex:\s*1 1 100%", blocks)


def test_explain_card_keeps_title_and_badges_in_separate_blocks():
    js = (WEB / "js" / "views" / "models.js").read_text(encoding="utf-8")
    head = '<div class="card-head"><div><h2>${ex ? "Points d\'attention sur ce modèle" : "Comprendre ces prévisions"}</h2>'
    assert head in js


def test_data_view_uses_calendar_api_and_never_confirms_alone():
    api = (WEB / "js" / "api.js").read_text(encoding="utf-8")
    assert '"/calendar"' in api and "setCalendar" in api
    data = (WEB / "js" / "views" / "data.js").read_text(encoding="utf-8")
    assert "calendarCard(" in data and "api.setCalendar(" in data
    # une proposition n'est écrite qu'au clic sur « Confirmer », avec la date « connue depuis » choisie
    assert 'data-prop="${i}">Confirmer cette fermeture' in data and "known_since: since" in data
    assert "ne décide jamais seul d'une fermeture" in data


def test_series_view_marks_closed_days():
    js = (WEB / "js" / "views" / "series.js").read_text(encoding="utf-8")
    assert "r.closed ?" in js and ">fermé</span>" in js
