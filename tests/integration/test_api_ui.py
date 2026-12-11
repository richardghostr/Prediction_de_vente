"""API (FastAPI TestClient) et interface (Streamlit AppTest) sur le run de test."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(trained_run):
    from src.serve.api import app
    return TestClient(app)


@pytest.fixture(scope="module")
def records(panel):
    df = panel[panel.date >= "2023-11-01"][["date", "store_id", "product_id", "quantity", "price", "on_promo"]]
    df = df.assign(date=df.date.dt.strftime("%Y-%m-%d"))
    return df.astype(object).where(df.notna(), None).to_dict("records")


def test_health_and_model_info(client, trained_run):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["run_id"] == trained_run.name
    mi = client.get("/model-info").json()
    assert mi["validation"]["WAPE"] > 0 and mi["test"]["WAPE"] > 0 and mi["selection"]["selected"] == mi["model"]
    m = client.get("/metrics").json()
    assert set(m["candidates"]) >= {"naive", "lightgbm"}


def test_predict(client, records):
    r = client.post("/predict", json={"records": records, "horizon": 7})
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["total"]) == 7 and len(j["per_series"]) == 7 * 4
    assert all(row["quantity_pred"] >= 0 for row in j["per_series"])


def test_predict_accepts_legacy_value_alias(client, records):
    legacy = [{**{k: v for k, v in r.items() if k != "quantity"}, "value": r["quantity"]} for r in records]
    assert client.post("/predict", json={"records": legacy}).status_code == 200


@pytest.mark.parametrize("patch", [{"quantity": -3}, {"price": 0}, {"date": "pas une date"}])
def test_predict_rejects_invalid_records(client, records, patch):
    bad = [dict(records[0], **patch)] + records[1:]
    assert client.post("/predict", json={"records": bad}).status_code == 422


def test_predict_rejects_duplicates(client, records):
    r = client.post("/predict", json={"records": records + records[:1]})
    assert r.status_code == 422 and "doublon" in r.json()["detail"]


def test_ui_renders_and_forecasts(trained_run):
    from streamlit.testing.v1 import AppTest
    from src.config import ROOT
    at = AppTest.from_file(str(ROOT / "src" / "ui" / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["1. Données", "2. Entraînement", "3. Résultats", "4. Prévision"]
    [b for b in at.button if b.label == "Prévoir"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.label == "Unités prévues" for m in at.metric)
