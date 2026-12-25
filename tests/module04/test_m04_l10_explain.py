"""M04-L10 : fiche explicative du modèle (`src/serve/explain.py`, `GET /api/spaces/{space}/explain`).

Contrat (`docs/module_04/CONTRAT_EXPLICABILITE.md`) : chaque valeur vient d'un artefact du run, une pièce absente est
dite absente (jamais recalculée ni remplacée par un défaut), lecture métier sans jargon, importance ≠ causalité,
modèle actif ≠ modèle entraîné, alignement sur la version des données, JSON strict.
"""
import hashlib
import json
import shutil

import pytest

from src.models.registry import load_json
from src.serve import explain as ex

from m04_defects import known_defect

JARGON = ("WAPE", "MASE", "pinball", "quantile", "bias_pct", "NaN", "None", "null")


@pytest.fixture(scope="module")
def client(trained_run, authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


@pytest.fixture
def report(cfg, trained_run):
    return load_json(cfg.reports_dir / trained_run.name / "metrics_test.json")


def _build(run_dir, run, test=None, **kw):
    args = dict(test=test, active_id=run.get("run_id"), latest={"id": run.get("run_id"), "stage": run.get("stage")},
                current_version=None, current_status="non_versionne", data_end=None, uses_known_future=True)
    args.update(kw)
    doc = ex.build(run_dir, run, **args)
    json.dumps(doc, allow_nan=False)                 # JSON strict : aucun NaN ni Infinity
    return doc


def test_api_explain_is_strict_json_and_read_from_artifacts(client, trained_run, report):
    r = client.get("/api/spaces/demo/explain")
    assert r.status_code == 200, r.text
    assert "NaN" not in r.text and "Infinity" not in r.text
    doc = r.json()
    run = load_json(trained_run / "run.json")
    sel = load_json(trained_run / "selection.json")
    assert doc["selection"]["selected"] == run["selected"] and doc["selection"]["reason"] == sel["reason"]
    assert doc["performance"]["selected"]["weekly_WAPE"] == pytest.approx(
        report["results"][run["selected"]]["overall"]["weekly_WAPE"])
    assert doc["intervals"]["day"] == run["uncertainty"]["day"]
    assert doc["horizons"]["items"] and {i["horizon"] for i in doc["horizons"]["items"]} == {7, 14, 28, 90}
    assert {"run.json", "selection.json", "validation_metrics.json", "metrics_test.json"} <= set(doc["sources"])
    assert doc["methodology"]["status"] == "m04" and not doc["methodology"]["missing"]
    assert doc["target"]["meaning"] == run["target"]["target"]["meaning"]
    assert "pas la demande" in doc["target"]["sales_not_demand"]
    assert doc["run"]["is_active"] is True
    ids = [b["id"] for b in doc["business"]]
    assert len(ids) == len(set(ids)) and {"what", "why", "perf", "horizons", "intervals"} <= set(ids)
    for b in doc["business"]:
        assert b["title"] and b["text"] and b["level"] in ("info", "warning")


def test_business_view_has_no_expert_jargon(client):
    doc = client.get("/api/spaces/demo/explain").json()
    for b in doc["business"]:
        for word in JARGON:
            assert word not in b["text"] and word not in b["title"], (word, b)


def test_explain_unknown_run_is_404_and_bad_id_422(client):
    assert client.get("/api/spaces/demo/explain?run=19990101-000000").status_code == 404
    assert client.get("/api/spaces/demo/explain?run=../../etc").status_code == 422


def _digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_old_run_is_explained_without_recalculation(tmp_path, trained_run):
    """Run antérieur à M04 : pièces absentes dites absentes, aucun fichier écrit, aucune valeur inventée."""
    old = tmp_path / "20240101-000000"
    shutil.copytree(trained_run, old, ignore=shutil.ignore_patterns("*.pkl", "candidates", "*.csv"))
    run = load_json(old / "run.json")
    for k in ("protocol", "horizons", "uncertainty", "units", "target", "selection_engine", "feature_contract",
              "dataset_version_id"):
        run.pop(k, None)
    (old / "run.json").write_text(json.dumps(run), encoding="utf-8")
    for f in ("selection.json", "quantiles.json", "units.json", "series_profiles.json"):
        (old / f).unlink()
    before = _digest(old)
    doc = _build(old, run)
    assert _digest(old) == before                                     # lecture seule
    assert doc["methodology"]["status"] == "ancienne"
    assert {m["lot"] for m in doc["methodology"]["missing"]} >= {"L01", "L02", "L08", "L09"}
    assert all("non recalculé" in m["motif"] for m in doc["methodology"]["missing"])
    assert doc["horizons"]["status"] == "non qualifié" and "M04-L08" in doc["horizons"]["motif"]
    assert doc["intervals"]["status"] == "non conforme" and doc["intervals"]["day"] is None
    assert doc["performance"]["status"] == "non mesuré"
    assert doc["selection"]["reason"] is None and "selection.json absent" in doc["selection"]["motif"]
    assert doc["units"]["status"] == "inconnue" and "M04-L09" in doc["units"]["motif"]
    assert doc["data"]["profiles"] is None
    ids = {b["id"] for b in doc["business"]}
    assert {"methodology", "intervals", "horizons", "perf"} <= ids


def test_test_report_before_l02_is_flagged_as_oracle(trained_run, report):
    run = load_json(trained_run / "run.json")
    old = {k: v for k, v in report.items() if k != "information_scenario"}
    doc = _build(trained_run, run, test=old)
    assert any(m["element"] == "test_scenario" and "oracle" in m["motif"] for m in doc["methodology"]["missing"])
    assert doc["performance"]["scenario"].startswith("oracle")


@pytest.mark.parametrize("run_v,cur,status,through,end,expected", [
    ("v1", "v1", "ok", "2024-01-31", "2024-01-31", "aligne"),
    ("v1", "v2", "ok", "2024-01-31", "2024-01-31", "desaligne"),        # correction ou retour arrière : même date
    ("v1", "v1", "ok", "2024-01-31", "2024-02-29", "desaligne"),        # ventes plus récentes
    (None, None, "non_versionne", "2024-01-31", "2024-01-31", "non_versionne"),
    ("v1", None, "illisible", "2024-01-31", "2024-01-31", "inconnu"),
])
def test_alignment_with_published_dataset_version(run_v, cur, status, through, end, expected):
    run = {"dataset_version_id": run_v, "production_trained_through": through}
    al = ex.alignment(run, cur, status, end)
    assert al["status"] == expected
    assert (al["motif"] is None) == (expected == "aligne")


def test_trained_but_not_active_model_is_distinguished(trained_run):
    run = load_json(trained_run / "run.json")
    doc = _build(trained_run, run, active_id="20000101-000000")
    assert doc["run"]["is_active"] is False and doc["business"][0]["id"] == "active"
    newer = {"id": "29991231-235959", "stage": "validated"}
    doc = _build(trained_run, run, latest=newer)
    assert doc["run"]["newer_not_active"] == newer
    assert any(b["id"] == "active" and "pas été mis en service" in b["text"] for b in doc["business"])


def test_model_ignoring_promotions_keeps_the_warning(trained_run):
    run = load_json(trained_run / "run.json")
    doc = _build(trained_run, run, uses_known_future=False)
    assert doc["promotions"]["status"] == "ignorees"
    assert any(b["id"] == "promo" and b["level"] == "warning" for b in doc["business"])
    assert "pas une estimation causale" in doc["promotions"]["note"]


def test_feature_importance_is_published_as_association_not_cause():
    val = {"lightgbm": {"model": {"feature_importance": [["lag_7", 120.0], ["on_promo", 30.0]], "params": {"a": 1}}}}
    f = ex.features(val, "lightgbm")
    assert f["importance"][0] == ["lag_7", 120.0] and "pas une cause" in f["causality_note"]
    assert ex.features({"naive": {"model": {}}}, "naive")["causality_note"] is None


def test_abstentions_and_undeclared_methods_are_not_called_fallbacks(trained_run):
    run = load_json(trained_run / "run.json")
    val = {run["selected"]: {"coverage": {"rows_with_truth": 100, "abstentions": 7, "fallback_rows": 100,
                                          "methods": {"non_declare": 93}}}}
    fb = ex.fallbacks(run, val, None)
    assert fb["validation"]["methods"][0]["label"].startswith("méthode non déclarée")
    doc = _build(trained_run, run)
    doc["fallbacks"] = fb
    texts = {b["id"]: b["text"] for b in ex.business(doc)}
    assert "7 prévision(s)" in texts["fallback"] and "jamais remplacées par zéro" in texts["fallback"]


def test_uncalibrated_interval_is_never_presented(trained_run, report):
    run = load_json(trained_run / "run.json")
    run = {**run, "uncertainty": {**run["uncertainty"], "day": {"status": "non étalonné", "levels": [],
                                                                "motifs": {"0.1": "12 prévisions, au moins 20"}}}}
    doc = _build(trained_run, run, test=report)
    iv = next(b for b in doc["business"] if b["id"] == "intervals")
    assert iv["title"] == "Fourchettes indisponibles" and "aucune n'est affichée" in iv["text"]


@pytest.mark.parametrize("units,needle", [
    ({"status": "plusieurs", "units": ["kg", "piece"], "currencies": ["EUR"]}, "plusieurs unités"),
    ({"status": "unique", "units": ["kg"], "currencies": []}, "une seule unité (kg)"),
    ({"status": "inconnue", "units": [], "currencies": [], "motif": "x"}, "unité non précisée"),
])
def test_units_are_described_without_claiming_homogeneity(trained_run, units, needle):
    run = {**load_json(trained_run / "run.json"), "units": units}
    what = next(b for b in _build(trained_run, run)["business"] if b["id"] == "what")
    assert needle in what["text"]


def test_interrupted_training_never_replaces_the_active_model(client, trained_run):
    """Partie D (L10) : un entraînement interrompu (dossier de run sans modèle de production) laisse le modèle en
    service intact ; la fiche le distingue, sans rien recalculer ni réécrire."""
    from src.serve import service
    run = load_json(trained_run / "run.json")
    broken = trained_run.parent / "29991231-235959"
    broken.mkdir()
    try:
        (broken / "run.json").write_text(json.dumps({**run, "run_id": broken.name, "stage": "running"}),
                                         encoding="utf-8")
        service.invalidate()
        doc = client.get("/api/spaces/demo/explain").json()
        assert doc["run"]["id"] == run["run_id"] and doc["run"]["is_active"] is True
        assert doc["run"]["newer_not_active"] == {"id": broken.name, "stage": "running"}
        other = client.get(f"/api/spaces/demo/explain?run={broken.name}")
        assert other.status_code == 200 and other.json()["run"]["is_active"] is False
        assert other.json()["business"][0]["id"] == "active"
        assert client.get("/api/spaces/demo/dashboard").status_code == 200
    finally:
        shutil.rmtree(broken)
        service.invalidate()


@known_defect("ML-44", "gain de la fiche calculé sur la semaine, lecture simple sur le jour")
def test_ml44_business_gain_matches_the_simple_view(trained_run, report):
    """La lecture simple (models.js) compare la WAPE jour du modèle retenu à celle de seasonal_naive : la fiche doit
    annoncer le même gain sous le même libellé, et nommer à part le gain par semaine."""
    run = load_json(trained_run / "run.json")
    res = report["results"]
    sel, ref = res[run["selected"]]["overall"], res["seasonal_naive"]["overall"]
    day = 1 - sel["WAPE"] / ref["WAPE"]
    doc = _build(trained_run, run, test=report)
    assert doc["performance"].get("gain_vs_seasonal_naive_day") == pytest.approx(day)
    perf = next(b for b in doc["business"] if b["id"] == "perf")
    if day > 0:
        assert ex._pct(day) in perf["text"] and "jour par jour" in perf["text"]
