"""C00 / TRV-01 — deux calculs aux entrées métier différentes ne sont jamais confondus.

Données synthétiques de test (fixture M05-L09 : graine de test hors graines réservées). Cas A à O de la décision du
propriétaire du 02/01/2027. Chaque test rétablit l'état de départ de l'espace partagé.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.inventory import recommend as R
from src.inventory import recon_cache as RC
from tests.module05.test_m05_l09_api import EFF, LAST, SETTINGS, _member, env, stocked  # noqa: F401  (fixtures)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

WEEKLY = {"kind": "weekly_closed", "weekdays": [6], "known_since": "2023-01-01", "source": "test"}
NEXT = (LAST + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
CLOSED = {"kind": "closed", "start": NEXT, "end": NEXT, "known_since": "2023-01-01", "source": "inventaire annuel"}


def _ws(env):  # noqa: F811
    from src.workspace.store import get_workspace
    return get_workspace(env["sid"])


def _compute(env, **kw):  # noqa: F811
    return R.compute(_ws(env), organization_id=env["org"], actor="test", **kw)


def _doc(env, head):  # noqa: F811
    return R.load(_ws(env).path, head["set_id"])


def _stale(env, head):  # noqa: F811
    return R.staleness(_ws(env), _doc(env, head))


def _file(env, head) -> Path:  # noqa: F811
    return Path(_ws(env).path) / R.DIR / f"{head['set_id']}.json"


def _calendar(env, *entries):  # noqa: F811
    doc = {"version": 1, "entries": list(entries)} if entries else None
    r = env["client"].put(f"/api/spaces/{env['sid']}/calendar", json={"calendar": doc})
    assert r.status_code == 200, r.text


@pytest.fixture
def space(stocked):  # noqa: F811
    """Espace partagé, configuration et réglages rétablis à l'octet près après chaque test."""
    root = Path(_ws(stocked).path)
    saved = {n: (root / n).read_bytes() if (root / n).exists() else None
             for n in ("pipeline.yaml", "settings.yaml", "inventory/settings.json", "inventory/manifest.json")}
    yield stocked
    for n, b in saved.items():
        if b is None:
            (root / n).unlink(missing_ok=True)
        else:
            (root / n).write_bytes(b)


def _edit_config(env, change):  # noqa: F811
    p = Path(_ws(env).config_path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    change(raw)
    p.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _exclude(env):  # noqa: F811
    from src.workspace.ingest import set_exclusions
    set_exclusions(_ws(env), ["M2 / A2"])


def _unreliable(env):  # noqa: F811
    from src.workspace.ingest import set_unreliable
    set_unreliable(_ws(env), [{"start": "2024-03-01", "end": "2024-03-05"}])


CHANGES = {
    "A_fermeture_hebdomadaire": (lambda e: _calendar(e, WEEKLY), "calendrier d'activité"),
    "B_fermeture_exceptionnelle": (lambda e: _calendar(e, CLOSED), "calendrier d'activité"),
    "D_exclusion": (_exclude, "produits exclus"),
    "E_regle_Z1": (lambda e: _edit_config(e, lambda c: c.setdefault("forecasting", {}).update(zero_rule=False)),
                   "règle des produits sans vente"),
    "E2_periode_non_fiable": (_unreliable, "périodes de ventes non fiables"),
    "E3_reglage_du_modele": (lambda e: _edit_config(e, lambda c: c["models"]["weekday_mean"].update(weeks=6)),
                             "réglages du modèle"),
}


@pytest.mark.parametrize("name", list(CHANGES))
def test_setting_change_makes_the_set_stale_and_recompute_publishes_a_new_one(space, name):
    change, label = CHANGES[name]
    before = _compute(space)
    assert not _stale(space, before)["stale"]
    frozen = _file(space, before).read_bytes()
    change(space)
    st = _stale(space, before)
    assert st["stale"] and any(label in c for c in st["changes"]), st["changes"]
    assert st["freshness"]["status"] == "perimee" and not st["freshness"]["actionable"]
    after = _compute(space)
    assert after["set_id"] != before["set_id"] and R.current_id(_ws(space).path) == after["set_id"]
    assert not _stale(space, after)["stale"]
    assert _file(space, before).read_bytes() == frozen                 # historique jamais réécrit


def test_C_reopening_is_a_change_of_its_own(space):
    _calendar(space, WEEKLY)
    closed = _compute(space)
    sunday = (LAST + pd.Timedelta(days=(6 - LAST.dayofweek) % 7 or 7)).strftime("%Y-%m-%d")
    _calendar(space, WEEKLY, {"kind": "open", "start": sunday, "end": sunday, "known_since": "2023-01-01",
                              "source": "ouverture exceptionnelle"})
    assert _stale(space, closed)["stale"]
    assert _compute(space)["set_id"] != closed["set_id"]
    _calendar(space)                                                    # calendrier retiré : autre changement
    assert _stale(space, closed)["stale"]


def test_calendar_changes_the_published_projection(space):
    """La fermeture déclarée change réellement la consommation projetée ; le nouveau jeu la publie."""
    def sundays(doc):
        rec = next(r for r in doc["recommendations"] if (r["store_id"], r["product_id"]) == ("M1", "007"))
        return [d["consumption"] for d in rec["projection_days"] if pd.Timestamp(d["date"]).dayofweek == 6]
    before = _doc(space, _compute(space))
    _calendar(space, WEEKLY)
    after = _doc(space, _compute(space))
    assert sundays(before) and all(v > 0 for v in sundays(before))
    assert sundays(after) and all(v == 0 for v in sundays(after))


def test_F_stock_setting_and_G_promotion(space):
    before = _compute(space)
    c, sid = space["client"], space["sid"]
    assert c.put(f"/api/spaces/{sid}/inventory/settings", json={**SETTINGS, "review_weekday": 2}).status_code == 200
    assert "réglages de stock modifiés" in _stale(space, before)["changes"]
    middle = _compute(space)
    assert middle["set_id"] != before["set_id"]
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={"table": "promotion", "reason": "test", "values": {
        "effective_date": EFF, "promotion_id": "C00", "product_id": "007", "start_date": NEXT, "end_date": NEXT,
        "status": "prevue"}})
    assert r.status_code == 200, r.text
    assert "plan promotionnel modifié" in _stale(space, middle)["changes"]
    assert _compute(space)["set_id"] not in (before["set_id"], middle["set_id"])


def test_H_new_published_model_and_I_new_sales_version(space, monkeypatch):
    before = _compute(space)
    runs = Path(_ws(space).path) / "runs"
    src = runs / before["run_id"]
    new = runs / "29990101-000000"
    shutil.copytree(src, new)
    try:
        doc = json.loads((new / "run.json").read_text(encoding="utf-8"))
        (new / "run.json").write_text(json.dumps({**doc, "run_id": new.name}), encoding="utf-8")
        assert "nouveau modèle de prévision" in _stale(space, before)["changes"]
        after = _compute(space)
        assert after["run_id"] == new.name and after["set_id"] != before["set_id"]
    finally:
        shutil.rmtree(new)
    from src.workspace import versions as V
    real = V.read_current
    monkeypatch.setattr(V, "read_current", lambda p: {**(real(p) or {}), "dataset_version_id": "dsv-autre"})
    assert "nouvelle version des ventes" in _stale(space, before)["changes"]


def test_J_change_without_business_effect_keeps_the_same_set(space):
    _calendar(space, WEEKLY, CLOSED)
    before = _compute(space)
    p = Path(_ws(space).config_path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    raw["calendar"]["entries"] = [dict(e, source="texte reformulé") for e in reversed(raw["calendar"]["entries"])]
    shuffled = {k: raw[k] for k in reversed(list(raw))}
    shuffled.setdefault("forecasting", {})["zero_rule"] = True          # valeur par défaut écrite explicitement
    p.write_text("# commentaire ajouté\n" + yaml.safe_dump(shuffled, allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    s = Path(_ws(space).path) / "settings.yaml"
    doc = yaml.safe_load(s.read_text(encoding="utf-8"))
    doc["calendar"] = raw["calendar"]
    s.write_text("# commentaire\n" + yaml.safe_dump(doc, allow_unicode=True), encoding="utf-8")
    assert not _stale(space, before)["stale"], _stale(space, before)["changes"]
    assert _compute(space)["set_id"] == before["set_id"]


def test_K_identical_recompute_returns_the_published_set(space):
    first = _compute(space)
    frozen = _file(space, first).read_bytes()
    again = _compute(space)
    assert again["set_id"] == first["set_id"] and _file(space, first).read_bytes() == frozen
    stored = _doc(space, again)
    assert again["computed_at"] == stored["computed_at"]                # l'en-tête rendu est celui du jeu publié


def test_L_set_without_fingerprint_stays_readable_and_cautious(space):
    head = _compute(space)
    doc = _doc(space, head)
    doc.pop("configuration")
    st = R.staleness(_ws(space), doc)
    assert st["stale"] and st["freshness"]["status"] == "perimee"
    assert any("non vérifiable" in c for c in st["changes"])


def test_M_unreadable_configuration_is_never_presented_as_current(space):
    head = _compute(space)
    doc = _doc(space, head)
    for name in ("pipeline.yaml", "settings.yaml"):
        p = Path(_ws(space).path) / name
        good = p.read_bytes() if p.exists() else None
        p.write_text("calendar: [non fermé", encoding="utf-8")
        st = R.staleness(_ws(space), doc)
        assert st["stale"] and any("illisible" in c for c in st["changes"]), (name, st)
        with pytest.raises(R.RecommendationError) as exc:
            _compute(space)
        assert exc.value.code == "configuration_illisible"
        p.write_bytes(good) if good is not None else p.unlink()
    assert R.current_id(_ws(space).path) == head["set_id"]


@pytest.mark.parametrize("step", ["lecture_ventes", "emission_m04", "chaine_decision"])
def test_N_configuration_changed_during_the_computation_publishes_nothing(space, step):
    head = _compute(space)
    cache = Path(_ws(space).path) / RC.DIR
    shutil.rmtree(cache, ignore_errors=True)
    done = []

    def progress(name, part):
        if name == step and not done:
            done.append(name)
            _calendar(space, WEEKLY)
    with pytest.raises(R.RecommendationError) as exc:
        _compute(space, progress=progress)
    assert exc.value.code == "entrees_modifiees" and done
    assert R.current_id(_ws(space).path) == head["set_id"]
    # le cache ne garde jamais une reconstitution faite avec l'ancien réglage sous la clé du nouveau
    fresh = _compute(space)
    shutil.rmtree(cache, ignore_errors=True)
    clean = _doc(space, fresh)
    _file(space, fresh).unlink()
    assert _doc(space, _compute(space))["recommendations"] == clean["recommendations"]


def test_N2_stock_published_during_the_computation_is_not_claimed_as_read(space):
    _compute(space)

    def progress(name, part):
        if name == "declarations":
            r = space["client"].post(f"/api/spaces/{space['sid']}/inventory/entries", json={
                "table": "stock_snapshot", "reason": "recompte", "values": {
                    "effective_date": EFF, "store_id": "M1", "product_id": "007", "measure": "final",
                    "quantity": "17", "unit": "piece"}})
            assert r.status_code == 200, r.text
    with pytest.raises(R.RecommendationError) as exc:
        _compute(space, progress=progress)
    assert exc.value.code == "entrees_modifiees"


def test_settings_written_but_not_applied_are_applied_before_the_calculation(space):
    """Arrêt entre `settings.yaml` et `pipeline.yaml` : le calcul ne lit jamais l'ancien calendrier."""
    before = _compute(space)
    old_pipeline = Path(_ws(space).config_path).read_bytes()
    _calendar(space, WEEKLY)
    Path(_ws(space).config_path).write_bytes(old_pipeline)
    assert _stale(space, before)["stale"]
    after = _compute(space)
    assert after["set_id"] != before["set_id"] and not _stale(space, after)["stale"]


def test_different_content_never_shares_an_identifier(space):
    """Filet de sécurité : si une entrée non suivie changeait le résultat, l'ancien jeu ne serait pas resservi."""
    head = _compute(space)
    p = _file(space, head)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["recommendations"][0]["explanation"] = ["contenu différent"]
    p.write_text(json.dumps(doc), encoding="utf-8")
    frozen = p.read_bytes()
    again = _compute(space)
    assert again["set_id"] != head["set_id"] and p.read_bytes() == frozen
    assert _doc(space, again)["recommendations"][0]["explanation"] != ["contenu différent"]
    from src.inventory import journal as J
    assert J._SET.match(again["set_id"])                                # accepté par le journal des décisions
    assert _compute(space)["set_id"] == again["set_id"]                 # et stable d'un calcul à l'autre
    p.unlink()


@pytest.mark.parametrize("target", ["rec-", "current.json"])
def test_write_failure_keeps_the_previous_set(space, monkeypatch, target):
    before = _compute(space)
    _calendar(space, {**WEEKLY, "weekdays": [1 if target == "rec-" else 2]})     # jeu jamais calculé ailleurs
    real = R._atomic_write

    def failing(path, text):
        if Path(path).name.startswith(target):
            raise OSError(28, "No space left on device")
        return real(path, text)
    monkeypatch.setattr(R, "_atomic_write", failing)
    with pytest.raises(OSError):
        _compute(space)
    assert R.current_id(_ws(space).path) == before["set_id"]
    assert not list((Path(_ws(space).path) / R.DIR).glob(".tmp-*"))
    monkeypatch.setattr(R, "_atomic_write", real)
    after = _compute(space)                                             # reprise normale
    assert after["set_id"] != before["set_id"] and not _stale(space, after)["stale"]


def test_O_other_organization_is_isolated_and_nothing_sensitive_is_published(space):
    head = _compute(space)
    other = _member(space["security"], space["other_org"], "analyst-c00-trv01@example.invalid", "analyst")
    assert other.get(f"/api/spaces/{space['sid']}/inventory/recommendations").status_code == 404
    published = json.dumps(_doc(space, head)["configuration"])
    root = str(_ws(space).path)
    assert root not in published and "source" not in published and "test" not in published
    from src.inventory import effective_config as EC
    assert set(head["configuration"]) == {"version", "digest", "components"}
    assert set(head["configuration"]["components"]) == set(EC.LABELS)


def test_API_publishes_the_same_freshness_everywhere(space):
    c, sid = space["client"], space["sid"]
    assert c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}).status_code == 200
    _calendar(space, WEEKLY)
    for path in ("inventory/summary", "inventory/items", "inventory/recommendations"):
        body = c.get(f"/api/spaces/{sid}/{path}").json()
        assert "calendrier d'activité" in json.dumps(body, ensure_ascii=False), path


def test_inputs_are_read_while_no_publication_can_move_them(space, monkeypatch):
    """Revue Codex : une activation défaite remettrait le même identifiant de version après avoir montré d'autres
    ventes. Ventes et inventaire sont donc lus sous le verrou de publication."""
    from src.workspace.publish import publication_lock
    import threading
    free = []

    def probe():
        with publication_lock(_ws(space).path, blocking=False) as got:
            free.append(got)
    real = R.ST.read

    def read(path, kind):
        t = threading.Thread(target=probe)
        t.start()
        t.join()
        return real(path, kind)
    monkeypatch.setattr(R.ST, "read", read)
    _compute(space)
    assert free and not any(free)
    probe()
    assert free[-1]                                                     # verrou rendu


def test_settings_cannot_change_between_the_last_check_and_the_switch(space, monkeypatch):
    """Le contrôle final et la bascule forment une seule opération pour les réglages et l'inventaire."""
    real, seen = R._atomic_write, []

    def write(path, text):
        if Path(path).name == "current.json":
            seen.append(space["client"].put(f"/api/spaces/{space['sid']}/inventory/settings",
                                            json={**SETTINGS, "refit_every_days": 14}).status_code)
        return real(path, text)

    monkeypatch.setattr(R, "_atomic_write", write)
    head = _compute(space)
    assert seen == [409] and not _stale(space, head)["stale"]


def test_fallback_identifier_returns_the_stored_set(space):
    head = _compute(space)
    p = _file(space, head)
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["recommendations"][0]["explanation"] = ["contenu différent"]
    p.write_text(json.dumps(doc), encoding="utf-8")
    first = _compute(space)
    second = R.compute(_ws(space), organization_id=space["org"], actor="autre")
    assert second["set_id"] == first["set_id"] != head["set_id"]
    assert (second["computed_by"], second["computed_at"]) == (first["computed_by"], first["computed_at"])
    p.unlink()
