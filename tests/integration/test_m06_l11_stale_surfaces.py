"""M06-L11 §2.1 — Une proposition d'un jeu périmé ou historique n'est jamais lisible comme actuelle.

Défaut observé (galerie L10-BIS, captures 12 et 14) : la file affichait « YAOURT 138 pièces — À vérifier » alors que la
fiche présentait la même quantité comme périmée. Cause : `inventory/items` ne publiait pas l'état du jeu ; l'export CSV
remplissait la colonne de quantité ligne par ligne, la mention « JEU PÉRIMÉ » n'étant qu'en pied de fichier.
Toutes les surfaces lisent ici le même `R.staleness` ; la valeur historique reste publiée (traçabilité).
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests.module05.test_m05_l09_api import computed, env, stocked  # noqa: F401  (fixtures partagées)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

HEAD_OK = "Quantité proposée (niveau A seulement)"


def _export(c, sid):
    text = c.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": "recommandations"}).content.decode("utf-8-sig")
    lines = text.splitlines()
    return lines[0].split(";"), [x.split(";") for x in lines[1:-1]]


@pytest.mark.parametrize("lag,status", [(0, "actuelle"), (30, "historique")])
def test_list_item_and_export_share_the_set_state(computed, monkeypatch, lag, status):  # noqa: F811
    from src.inventory import recommend as R
    from tests.module05.test_m05_l09_api import LAST
    c, sid = computed["client"], computed["sid"]
    monkeypatch.setattr(R, "_today", lambda: (LAST + pd.Timedelta(days=1 + lag)).date())
    lst = c.get(f"/api/spaces/{sid}/inventory/items", params={"size": 200}).json()
    assert lst["stale"]["freshness"]["status"] == status
    row = lst["rows"][0]
    one = c.get(f"/api/spaces/{sid}/inventory/items/{row['store_id']}/{row['product_id']}").json()
    assert one["stale"]["freshness"]["status"] == status            # liste et fiche : un seul état
    head, rows = _export(c, sid)
    assert head[3] == "Niveau" and head[-1] == "État du jeu"          # colonnes historiques à leur place
    assert (head[6] == HEAD_OK) == (status == "actuelle")
    if status != "actuelle":
        assert "non utilisable" in head[6]
    assert rows and all(r[-1] == status for r in rows)
    assert any(r[6] for r in rows if r[3] == "A") or not any(r[3] == "A" for r in rows)   # valeur historique conservée


def test_stale_set_is_flagged_on_every_list_row_source(computed, monkeypatch):  # noqa: F811
    """Périmé (nouveau modèle simulé) : la liste publie l'état ; aucune réponse de liste sans état."""
    from src.inventory import recommend as R
    from tests.module05.test_m05_l09_api import LAST
    c, sid = computed["client"], computed["sid"]
    monkeypatch.setattr(R, "_today", lambda: (LAST + pd.Timedelta(days=1)).date())
    real = R._active_run
    monkeypatch.setattr(R, "_active_run", lambda ws: ("autre-run",) + tuple(real(ws)[1:]))
    lst = c.get(f"/api/spaces/{sid}/inventory/items").json()
    assert lst["stale"]["stale"] and lst["stale"]["freshness"]["status"] == "perimee"
    assert not lst["stale"]["freshness"]["actionable"]
    head, rows = _export(c, sid)
    assert "non utilisable" in head[6] and all(r[-1] == "perimee" for r in rows)
