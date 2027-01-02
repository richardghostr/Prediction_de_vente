"""M05-L10-A — Aucune valeur brute ni objet sérialisé n'atteint l'utilisateur ; une inconnue porte un motif.

Défaut reproduit (capture L09 `04-1366-04-fiche.png`, YAOURT) : « Quantités commandables : inconnues (pas de NaN) ».
Cause : le contrat de quantités publiait `step` = {"value", "source"} et `admissible` = {"down", "up", "min", "max"}
(objets) ; l'interface les formatait comme des nombres. Même famille : `question` (objet affiché tel quel) et le délai
(`protection.lead`, clé inexistante : « délai inconnu » affiché même quand le délai est connu).
"""
from __future__ import annotations

import json
import re

import pytest

from tests.module05.test_m05_l09_api import computed, env, stocked  # noqa: F401  (fixtures partagées)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

# jetons interdits dans un texte destiné à l'utilisateur (valeurs JSON de type chaîne, CSV)
FORBIDDEN = re.compile(r"\b(NaN|nan|Infinity|-Infinity|undefined|None|null)\b|\[object Object\]|<NA>|NaT")


def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def _assert_clean(payload, where):
    for path, s in _strings(payload):
        assert not FORBIDDEN.search(s), f"{where}{path} : {s[:160]!r}"


# ------------------------------------------------------------------------------------------------ reproduction
QC = {"version": 1, "unit": "piece", "unit_kind": "denombrable", "theoretical_need": 17.5,
      "step": {"value": 6.0, "source": "conditionnement"},
      "admissible": {"down": 12.0, "up": 18.0, "min": None, "max": None},
      "proposal": 18.0, "rule": "superieur", "excess": 0.5, "deficit": None, "orderable": False, "level": "B",
      "motif": "x", "question": {"code": "pas_de_commande_inconnu", "question": "Quel est le pas ?",
                                 "answers": ["denombrable", "divisible"], "lot": "L09"}}


def test_quantities_are_published_flat_numbers_or_none_with_a_reason():
    from src.inventory import recommend as R
    reasons = [{"code": "contraintes_fournisseur_inconnues", "level": "B", "text": "Contraintes inconnues"}]
    q = R.publish_quantities(QC, "B", reasons)
    for f in R.QTY_FIELDS:
        assert q[f] is None or (isinstance(q[f], float) and q[f] == q[f]), (f, q[f])
        if q[f] is None:
            assert isinstance(q["unknown"].get(f), str) and q["unknown"][f], f
    assert q["step"] == 6.0 and q["step_source"] == "conditionnement"
    assert (q["admissible_down"], q["admissible_up"]) == (12.0, 18.0)
    assert q["question"] == "Quel est le pas ?" and q["question_answers"] == ["denombrable", "divisible"]
    assert "lot" not in json.dumps(q)                     # référence interne jamais publiée
    # pas inconnu : None + motif métier, jamais 0
    q2 = R.publish_quantities({**QC, "step": {"value": None, "source": None}}, "B", reasons)
    assert q2["step"] is None and "conditionnement" in q2["unknown"]["step"]
    # valeurs non finies ou non numériques : None, jamais NaN ni un objet
    q3 = R.publish_quantities({**QC, "theoretical_need": float("nan"), "proposal": "18"}, "C", reasons)
    assert q3["theoretical_need"] is None and q3["proposal"] is None
    assert "Contraintes inconnues" in q3["unknown"]["proposal"]


def test_lead_is_published_with_value_source_or_reason():
    from src.inventory import recommend as R
    one = R.publish_lead({"leads": {3.0: 1.0}, "lead_source": "declare", "lead_unit": "jours_calendaires"})
    assert one["lead_days"] == 3.0 and one["lead_source"] == "declare" and one["lead_unknown"] is None
    many = R.publish_lead({"leads": {2.0: 0.5, 4.0: 0.5}, "lead_source": "mesure"})
    assert many["lead_days"] is None and many["lead_days_values"] == [2.0, 4.0]
    none = R.publish_lead({"durations": {}, "reasons": ["delai_inconnu"]})
    assert none["lead_days"] is None and none["lead_days_values"] == [] and "inconnu" in none["lead_unknown"]


def test_javascript_never_formats_an_object_as_a_number():
    """Garde statique : le formateur commun refuse objets et non-finis ; la fiche ne lit plus les objets."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "src" / "web" / "assets" / "js"
    ui = (root / "ui.js").read_text(encoding="utf-8")
    assert 'typeof v !== "number" || !Number.isFinite(v)' in ui
    st = "\n".join(f.read_text(encoding="utf-8") for f in [root / "views" / "stocks.js", *sorted((root / "views" / "stk").glob("*.js"))])
    assert "isNum(qn.step) ?" in st and "JSON.stringify(r.protection" not in st
    assert "qn.admissible.map" not in st and 'typeof qn.question === "string"' in st


# ------------------------------------------------------------------------------------------------ API complète
def test_no_raw_value_in_any_inventory_response(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    from src.inventory import recommend as R
    for rec in computed["set"]["recommendations"]:
        q = rec.get("quantities")
        if q:
            for f in R.QTY_FIELDS:
                assert q[f] is None or isinstance(q[f], float), (rec["series_key"], f, q[f])
        assert "lead" not in (rec.get("protection") or {})
    urls = ["summary", "items", "suppliers", "readiness", "schema", "settings", "imports", "recommendations"]
    for u in urls:
        r = c.get(f"/api/spaces/{sid}/inventory/{u}")
        assert r.status_code == 200, (u, r.text[:200])
        assert "NaN" not in r.text and "Infinity" not in r.text, u
        _assert_clean(r.json(), u)
    for it in c.get(f"/api/spaces/{sid}/inventory/items").json()["rows"]:
        r = c.get(f"/api/spaces/{sid}/inventory/items/{it['store_id']}/{it['product_id']}")
        assert r.status_code == 200
        _assert_clean(r.json(), f"item {it['store_id']}/{it['product_id']}")
    for kind in ("inventaire", "recommandations"):
        r = c.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": kind})
        assert r.status_code == 200
        assert not FORBIDDEN.search(r.text), (kind, FORBIDDEN.search(r.text))


# ------------------------------------------------------------------------------------------------ fraîcheur (L10-A §2)
def test_freshness_separates_current_historical_and_stale(computed, monkeypatch):  # noqa: F811
    """Dates distinctes publiées ; décision ancienne = consultation historique (refusée comme décision actuelle),
    sans changer le jeu ; changement de stock, de réglages, de modèle, de calendrier ou correction antidatée
    = périmé."""
    import pandas as pd

    from src.inventory import recommend as R
    from tests.module05.test_m05_l09_api import EFF, LAST
    c, sid, s = computed["client"], computed["sid"], computed["set"]
    r0 = s["recommendations"][0]
    body = {"set_id": s["set_id"], "series_key": r0["series_key"], "digest": r0["digest"]}
    assert s["last_sales_date"] == EFF and s["decision_date"] == str((LAST + pd.Timedelta(days=1)).date())
    assert s["latest_stock_date"] == EFF and s["computed_at"]
    day = (LAST + pd.Timedelta(days=1)).date()
    monkeypatch.setattr(R, "_today", lambda: day)
    f = c.get(f"/api/spaces/{sid}/inventory/summary").json()["recommendations"]["stale"]["freshness"]
    assert f["status"] == "actuelle" and f["actionable"]
    assert f["decision_lag_days"] == 0 and f["stock_age_days"] == 1
    assert c.post(f"/api/spaces/{sid}/inventory/recommendations/verify", json=body).status_code == 200
    # changement de date : même jeu, devenu historique (jamais présenté comme actuel)
    monkeypatch.setattr(R, "_today", lambda: day + pd.Timedelta(days=30).to_pytimedelta())
    f = c.get(f"/api/spaces/{sid}/inventory/summary").json()["recommendations"]["stale"]["freshness"]
    assert f["status"] == "historique" and not f["actionable"] and f["decision_lag_days"] == 30
    v = c.post(f"/api/spaces/{sid}/inventory/recommendations/verify", json=body)
    assert v.status_code == 409 and v.json()["detail"]["code"] == "consultation_historique"
    exp = c.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": "recommandations"}).text
    assert "CONSULTATION HISTORIQUE" in exp
    old = c.get(f"/api/spaces/{sid}/inventory/recommendations", params={"set_id": s["set_id"]}).json()
    assert old["set"]["fingerprint"] == s["fingerprint"]          # consultable, identifié, inchangé
    monkeypatch.setattr(R, "_today", lambda: day)
    # modèle différent (run actif simulé) : périmé
    real = R._active_run
    monkeypatch.setattr(R, "_active_run", lambda ws: ("autre-run",) + tuple(real(ws)[1:]))
    st = c.get(f"/api/spaces/{sid}/inventory/summary").json()["recommendations"]["stale"]
    assert st["stale"] and "nouveau modèle de prévision" in st["changes"] and st["freshness"]["status"] == "perimee"
    monkeypatch.setattr(R, "_active_run", real)


def test_settings_calendar_and_backdated_correction_make_set_stale(computed, monkeypatch):  # noqa: F811
    import pandas as pd

    from src.inventory import recommend as R
    from tests.module05.test_m05_l09_api import LAST, SETTINGS
    monkeypatch.setattr(R, "_today", lambda: (LAST + pd.Timedelta(days=1)).date())
    c, sid = computed["client"], computed["sid"]
    r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    assert r.status_code == 200, r.text
    head = r.json()
    summ = lambda: c.get(f"/api/spaces/{sid}/inventory/summary").json()["recommendations"]["stale"]  # noqa: E731
    assert summ()["freshness"]["status"] == "actuelle"
    # calendrier déclaré (nouvelle donnée d'inventaire) : périmé
    from tests.module05.test_m05_l09_api import _import
    cal = _import(c, sid, "calendar", [{"effective_date": "2024-07-20", "kind": "livraison", "store_id": "M1",
                                        "supplier_id": "F1", "day_status": "ferme"}],
                  known_at=pd.Timestamp.now().strftime("%Y-%m-%dT%H:%M:%S"))
    assert cal.status_code == 200 and cal.json()["status"] == "importe", cal.text
    assert "nouvelles données de stock" in summ()["changes"]
    # correction antidatée : connue maintenant, elle périme le jeu mais ne réécrit pas ce qui était connu
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    p = ws.path / "inventory" / "recommendations" / f"{head['set_id']}.json"
    before = p.read_bytes()
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={"table": "stock_snapshot", "values": {
        "effective_date": "2024-06-01", "store_id": "M2", "product_id": "007", "measure": "disponible",
        "quantity": "5", "unit": "piece"}})
    assert r.status_code == 200, r.text
    assert summ()["stale"] and p.read_bytes() == before
    # réglages modifiés : périmé
    assert c.put(f"/api/spaces/{sid}/inventory/settings", json={**SETTINGS, "refit_every_days": 35}).status_code == 200
    assert "réglages de stock modifiés" in summ()["changes"]
    assert c.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS).status_code == 200
