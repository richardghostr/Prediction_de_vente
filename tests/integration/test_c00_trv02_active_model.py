"""C00 / TRV-02 — une seule règle désigne le modèle en service, la même pour Prévisions, Stocks et Données.

Un entraînement lancé, validé, interrompu ou en échec ne remplace jamais un modèle publié, et n'est jamais présenté
comme tel quand rien n'est publié. Données synthétiques de test (fixture M05-L09).
"""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

import pytest

from src.inventory import recommend as R
from src.serve import service as S
from tests.module05.test_m05_l09_api import env, stocked  # noqa: F401  (fixtures)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
NEWER, NEWEST = "29990101-000000", "29990102-000000"
PKL = "model_production.pkl"


def _root(e) -> Path:
    from src.workspace.store import get_workspace
    return Path(get_workspace(e["sid"]).path)


@pytest.fixture
def space(stocked):  # noqa: F811
    """Espace partagé ; l'entraînement publié d'origine est rétabli après chaque test."""
    runs = _root(stocked) / "runs"
    backup = runs.with_name("runs-c00-copie")
    shutil.copytree(runs, backup)
    stocked["run"] = next(p.name for p in sorted(runs.iterdir()) if (p / PKL).exists())
    yield stocked
    S.invalidate(stocked["sid"])
    shutil.rmtree(runs)
    backup.rename(runs)


def _clone(e, name, *, stage="validated", pkl=False, run_json=True, drop=()):
    """Nouvel entraînement copié du modèle publié, arrêté à l'étape voulue."""
    runs = _root(e) / "runs"
    new = runs / name
    shutil.copytree(runs / e["run"], new)
    doc = {**json.loads((new / "run.json").read_text(encoding="utf-8")), "run_id": name, "stage": stage}
    for k in drop:
        doc.pop(k, None)
    if run_json:
        (new / "run.json").write_text(json.dumps(doc), encoding="utf-8")
    else:
        (new / "run.json").unlink()
    if not pkl:
        (new / PKL).unlink()
    return new


def _seen(e):
    """Modèle désigné par chaque service : (Prévisions, Tableau de bord, Fiabilité, Stocks, Données)."""
    from src.workspace.dataset_ops import model_status
    from src.workspace.store import get_workspace
    c, sid = e["client"], e["sid"]
    out = {"forecasts": c.get(f"/api/spaces/{sid}/forecasts/overview").json()["context"]["model"]["run_id"],
           "summary": c.get(f"/api/spaces/{sid}").json()["run"]["id"],
           "performance": c.get(f"/api/spaces/{sid}/performance").json()["run"]["id"],
           "explain": c.get(f"/api/spaces/{sid}/explain").json()["run"]["id"],
           "stocks": R._active_run(get_workspace(sid))[0],
           "donnees": model_status(_root(e)).get("run_id")}
    return out


def _agree(e, expected):
    seen = _seen(e)
    assert set(seen.values()) == {expected}, seen


CASES = {
    "entrainement_valide_non_publie": dict(stage="validated"),
    "arret_apres_le_modele_avant_la_publication": dict(stage="validated", pkl=True),
    "entrainement_en_cours": dict(run_json=False),
}


@pytest.mark.parametrize("name", list(CASES))
def test_unpublished_training_never_replaces_the_published_model(space, name):
    _agree(space, space["run"])
    _clone(space, NEWER, **CASES[name])
    _agree(space, space["run"])


def test_unreadable_training_without_model_is_ignored(space):
    (_clone(space, NEWER) / "run.json").write_text("{ tronqué", encoding="utf-8")
    _agree(space, space["run"])


def test_latest_published_wins_everywhere_even_if_the_last_job_says_otherwise(space):
    """Le dernier état de tâche (`jobs/`) ne fige plus le modèle lu par les stocks."""
    _clone(space, NEWER, stage="production", pkl=True)
    _clone(space, NEWEST, stage="validated")
    _agree(space, NEWER)


def test_old_format_without_stage_is_still_served(space):
    _clone(space, NEWER, pkl=True, drop=("stage",))
    _agree(space, NEWER)


def test_cache_follows_a_new_publication_and_a_restart(space):
    _agree(space, space["run"])                                          # caches remplis
    _clone(space, NEWER, stage="production", pkl=True)
    _agree(space, NEWER)
    with S._lock:
        S._cache.clear()                                                 # équivaut à un redémarrage du serveur
    _agree(space, NEWER)


def test_new_sales_version_keeps_the_model_and_says_so(space, monkeypatch):
    from src.workspace import versions as V
    from src.workspace.dataset_ops import model_status
    real = V.lineage
    monkeypatch.setattr(V, "lineage", lambda p: {**real(p), "dataset_version_id": "dsv-autre"})
    st = model_status(_root(space))
    assert st["state"] == "different" and st["run_id"] == space["run"]


@pytest.mark.parametrize("candidate", [False, True])
def test_no_published_model_is_said_and_no_candidate_is_served(space, candidate):
    from src.workspace.dataset_ops import model_status
    from src.workspace.store import get_workspace
    c, sid, runs = space["client"], space["sid"], _root(space) / "runs"
    if candidate:
        _clone(space, NEWER)
    shutil.rmtree(runs / space["run"])
    S.invalidate(sid)
    assert c.get(f"/api/spaces/{sid}").json()["run"] is None
    for path in ("forecasts/overview", "dashboard", "explain", "performance"):
        r = c.get(f"/api/spaces/{sid}/{path}")
        assert r.status_code == 409, (path, r.status_code, r.text)
        assert ("publi" in r.json()["detail"]) == candidate, r.text
    with pytest.raises(R.RecommendationError) as exc:
        R._active_run(get_workspace(sid))
    assert exc.value.code == "aucun_modele" and ("publi" in str(exc.value)) == candidate
    assert model_status(_root(space))["state"] == "no_model"
    if candidate:                                                        # consultation historique : explicite seulement
        r = c.get(f"/api/spaces/{sid}/explain", params={"run": NEWER})
        assert r.status_code in (200, 409) and (r.status_code == 409 or r.json()["run"]["id"] == NEWER)


DAMAGED = {"run_json_tronque": lambda d: (d / "run.json").write_text('{"run_id": "2999', encoding="utf-8"),
           "run_json_absent": lambda d: (d / "run.json").unlink(),
           "modele_absent": lambda d: (d / PKL).unlink(),
           "modele_illisible": lambda d: (d / PKL).write_bytes(b"\x80\x04 tronque")}


@pytest.mark.parametrize("name", list(DAMAGED))
def test_damaged_published_model_is_refused_not_silently_replaced(space, name):
    from src.workspace.store import get_workspace
    c, sid = space["client"], space["sid"]
    DAMAGED[name](_clone(space, NEWER, stage="production", pkl=True))
    S.invalidate(sid)
    r = c.get(f"/api/spaces/{sid}/dashboard")
    assert r.status_code == 409 and "illisible" in r.json()["detail"], (r.status_code, r.text)
    assert str(_root(space)) not in r.text
    if name == "modele_illisible":
        # les stocks reconstituent les prévisions avec la méthode retenue et ne chargent jamais ce fichier : même
        # entraînement désigné, jamais l'ancien
        assert R._active_run(get_workspace(sid))[0] == NEWER
    else:                                                                # détecté sans charger le modèle
        with pytest.raises(R.RecommendationError) as exc:
            R.compute(get_workspace(sid), organization_id=space["org"], actor="test")
        assert exc.value.code == "modele_illisible"
        from src.workspace.dataset_ops import model_status
        assert model_status(_root(space))["state"] == "unreadable"
        ready = c.get(f"/api/spaces/{sid}/inventory/readiness").json()
        assert "illisible" in next(k for k in ready["checks"] if k["key"] == "modele")["text"]
    assert c.get("/api/spaces").status_code == 200                       # les autres espaces restent accessibles


def test_reads_during_a_publication_see_the_old_or_the_new_model(space):
    from src.models.published import published_run
    from src.models.registry import load_json, save_json
    runs = _root(space) / "runs"
    new = _clone(space, NEWER, stage="validated", pkl=True)
    validated = load_json(new / "run.json")
    seen, errors, stop = set(), [], threading.Event()

    def read():
        while not stop.is_set():
            try:
                seen.add(published_run(runs)[0].name)
            except Exception as exc:                                     # noqa: BLE001 — tout échec est un défaut
                errors.append(repr(exc))
    threads = [threading.Thread(target=read) for _ in range(3)]
    [t.start() for t in threads]
    for i in range(30):
        save_json(new / "run.json", {**validated, "stage": "production" if i % 2 else "validated"})
    stop.set()
    [t.join() for t in threads]
    assert not errors and seen <= {space["run"], NEWER}
    assert published_run(runs)[0].name == NEWER


def test_interrupted_write_keeps_the_previous_files(tmp_path, monkeypatch):
    from src.models import registry as G
    p, m = tmp_path / "run.json", tmp_path / PKL
    G.save_json(p, {"stage": "validated"})
    G.save_model({"ok": 1}, m)
    good = m.read_bytes()

    def dump(obj, path):
        Path(path).write_bytes(b"debut")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(G.joblib, "dump", dump)
    with pytest.raises(OSError):
        G.save_model({"ok": 2}, m)
    monkeypatch.setattr("os.replace", lambda *a: (_ for _ in ()).throw(OSError(5, "I/O error")))
    with pytest.raises(OSError):
        G.save_json(p, {"stage": "production"})
    assert m.read_bytes() == good and G.load_json(p) == {"stage": "validated"}
    assert sorted(x.name for x in tmp_path.iterdir()) == [PKL, "run.json"]


def test_forecasts_and_stocks_read_the_same_model_at_the_same_time(space):
    _clone(space, NEWER, stage="production", pkl=True)
    out = []
    threads = [threading.Thread(target=lambda: out.append(_seen(space))) for _ in range(3)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(out) == 3 and {v for s in out for v in s.values()} == {NEWER}


def test_default_loading_never_uses_a_candidate(space):
    from src.config import load_config
    from src.inference.predict import load_forecaster
    cfg = load_config(_root(space) / "pipeline.yaml")
    _clone(space, NEWER)
    assert load_forecaster(cfg)[1]["run_id"] == space["run"]
    shutil.rmtree(_root(space) / "runs" / space["run"])
    with pytest.raises(FileNotFoundError):
        load_forecaster(cfg)


# ------------------------------------------------------------------------------ constats de la revue Codex (C00)
@pytest.mark.parametrize("path", ["forecasts/overview", "explain"])
def test_model_published_during_a_response_is_never_mixed(space, monkeypatch, path):
    """Quantités et identité d'une réponse viennent du même modèle, même si une publication tombe au milieu."""
    from src.serve import explain as ex
    from src.serve import forecast_view as FV
    calls = []
    module, name = (FV, "context") if path == "forecasts/overview" else (ex, "build")
    real = getattr(module, name)

    def publish_in_the_middle(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            _clone(space, NEWER, stage="production", pkl=True)
        return real(*a, **k)
    monkeypatch.setattr(module, name, publish_in_the_middle)
    r = space["client"].get(f"/api/spaces/{space['sid']}/{path}")
    assert r.status_code == 200 and len(calls) == 2                      # réponse jetée, lecture refaite
    got = r.json()["context"]["model"] if path == "forecasts/overview" else r.json()["run"]
    assert got.get("run_id", got.get("id")) == NEWER


def test_a_published_training_is_immutable(space, monkeypatch):
    """Relancer la publication du même entraînement ne réécrit ni le modèle ni ses métadonnées."""
    from src.config import load_config
    from src.models import train as T
    run = _root(space) / "runs" / space["run"]
    before = {n: (run / n).read_bytes() for n in ("run.json", PKL)}
    monkeypatch.setattr(T, "save_model", lambda *a: pytest.fail("modèle publié réécrit"))
    assert T.fit_production(load_config(_root(space) / "pipeline.yaml"), space["run"]) == run
    assert {n: (run / n).read_bytes() for n in before} == before


@pytest.mark.parametrize("name", [n for n in DAMAGED if n != "modele_illisible"])
def test_damaged_model_still_lets_the_user_prepare_again(space, name):
    """Le message conseille de relancer la préparation : l'espace doit donc rester lisible."""
    c, sid = space["client"], space["sid"]
    DAMAGED[name](_clone(space, NEWER, stage="production", pkl=True))
    S.invalidate(sid)
    r = c.get(f"/api/spaces/{sid}")
    assert r.status_code == 200, r.text
    assert r.json()["run"] is None and "illisible" in r.json()["model_error"]
    o = c.get(f"/api/spaces/{sid}/data/overview")
    assert o.status_code == 200 and o.json()["version"]["model"]["state"] == "unreadable", o.text
    assert c.get(f"/api/spaces/{sid}/forecasts/overview").status_code == 409      # aucune prévision pour autant
    shutil.rmtree(_root(space) / "runs" / NEWER)
    assert c.get(f"/api/spaces/{sid}").json()["model_error"] is None              # réparé : vu immédiatement


def test_issued_forecast_keeps_one_model_even_if_another_is_published_meanwhile(space, monkeypatch):
    """Le journal des prévisions émises n'est jamais réécrit : quantités et fourchettes viennent du même modèle."""
    real, used = S.day_quantiles, []

    def publish_then_read(ctx, *a, **k):
        if not (_root(space) / "runs" / NEWER).exists():
            _clone(space, NEWER, stage="production", pkl=True)
        used.append(S.run_dir_id(ctx))
        return real(ctx, *a, **k)

    monkeypatch.setattr(S, "day_quantiles", publish_then_read)
    S.invalidate(space["sid"])
    ctx = S.get_ctx(space["sid"])
    S.base_forecast(ctx, 5)
    assert used == [space["run"]]
    assert S.run_dir_id(ctx) == space["run"] and S.run_dir_id(S.get_ctx(space["sid"])) == NEWER


def test_forecast_is_not_journalled_if_the_sales_changed_meanwhile(space, monkeypatch):
    real = S.forecast

    def touch(*a, **k):
        import os
        out = real(*a, **k)
        os.utime(_root(space) / "workspace.json", ns=(1, 1))
        return out

    monkeypatch.setattr(S, "forecast", touch)
    S.invalidate(space["sid"])
    _, info, _ = S.base_forecast(S.get_ctx(space["sid"]), 4)
    assert info["journal"]["status"] == "non journalisé" and "pendant le calcul" in info["journal"]["motif"]
