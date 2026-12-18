"""M03-L07 — scénario H entièrement par HTTP, et contrats de l'API d'import incrémental.

Scénario H : (1) import janvier–juin ; (2) ajout juillet–décembre ; (3) correction explicite octobre–décembre ;
(4) réimport de l'ancienne source juillet–décembre, renommée et réordonnée. Attendu : trois versions, aucun
doublon, pas de quatrième version, correction non annulée, empreintes mensuelles hors oct.–déc. inchangées.
Valeurs attendues calculées ici (fonction `qty`), jamais par le moteur. Données synthétiques uniquement.
"""
from __future__ import annotations

import io
import json

import pandas as pd
import pytest
import yaml

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def qty(day: pd.Timestamp, store: str, product: str, bump: int = 0) -> int:
    return (day.dayofyear * 5 + sum(map(ord, store)) + 2 * sum(map(ord, product))) % 7 + 1 + bump


def sales(start, end, bump=0) -> pd.DataFrame:
    return pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": qty(d, s, p, bump)}
                         for d in pd.date_range(start, end) for s in ("M1", "M2") for p in ("A1", "A2")])


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _space(client, org, name):
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _upload(client, sid, name, data, mime="text/csv"):
    up = client.post(f"/api/spaces/{sid}/upload", files={"file": (name, data, mime)})
    assert up.status_code == 200, up.text
    u = up.json()
    return {"upload_id": u["upload_id"], "mapping": u["mapping"], "missing_days": "zero", "holidays": "none"}


def _import(client, sid, body):
    return client.post(f"/api/spaces/{sid}/import", json=body)


def _versions(client, sid):
    r = client.get(f"/api/spaces/{sid}/versions")
    assert r.status_code == 200
    return r.json()


def _total(client, sid) -> float:
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    return float(sum(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")["quantity"].sum()
                     for s in ("train", "validation", "test")))


def test_company_h_scenario_over_http(client, security_account):
    sid = _space(client, security_account["organization_id"], "L07 scenario H")
    h1, h2 = sales("2024-01-01", "2024-06-30"), sales("2024-07-01", "2024-12-31")
    fix = sales("2024-10-01", "2024-12-31", bump=2)
    # (1) janvier–juin
    r1 = _import(client, sid, _upload(client, sid, "janvier-juin.csv", _csv(h1)))
    assert r1.status_code == 200, r1.text
    assert r1.json()["outcome"] == "initial" and r1.json()["dataset_version_id"]
    # (2) juillet–décembre : ajout automatique
    r2 = _import(client, sid, _upload(client, sid, "juillet-decembre.csv", _csv(h2)))
    assert r2.status_code == 200, r2.text
    assert r2.json()["mode"] == "append"
    months = {m["month"]: m["status"] for m in r2.json()["delta"]["months"]}
    assert set(months.values()) == {"new"} and len(months) == 6
    # (3) correction octobre–décembre : aperçu, puis confirmation explicite sur le plan reçu
    body = _upload(client, sid, "correction-oct-dec.csv", _csv(fix))
    pre = _import(client, sid, body)
    assert pre.status_code == 409 and pre.json()["detail"]["code"] == "import_mode_required"
    d = pre.json()["detail"]
    assert d["allowed_modes"] == ["correction", "replace"]
    assert {m["month"] for m in d["delta"]["months"] if m["status"] == "corrected"} == \
        {"2024-10", "2024-11", "2024-12"}
    oct_ = next(m for m in d["delta"]["months"] if m["month"] == "2024-10")
    assert oct_["quantity_after"] - oct_["quantity_before"] == 2 * 31 * 4             # avant/après exacts
    nope = _import(client, sid, {**body, "mode": "correction"})                       # sans confirmation
    assert nope.status_code == 422 and nope.json()["detail"]["code"] == "plan_required"
    r3 = _import(client, sid, {**body, "mode": "correction", "confirm": True, "plan": d["plan"],
                               "correction": d["proposed_scope"]})
    assert r3.status_code == 200, r3.text
    assert r3.json()["mode"] == "correction" and r3.json()["applied"]["replaced"] == len(fix)
    # (4) ancienne source juillet–décembre, renommée et réordonnée
    old = h2.sample(frac=1, random_state=4)[["Quantité", "Article", "Magasin", "Date"]]
    r4 = _import(client, sid, _upload(client, sid, "ancien export (2).csv", _csv(old)))
    assert r4.status_code == 200, r4.text
    assert r4.json()["outcome"] == "already_imported"
    doc = _versions(client, sid)
    vids = [v["dataset_version_id"] for v in doc["versions"]]
    assert len(vids) == 3 and doc["current"] == r3.json()["dataset_version_id"]       # pas de 4e version
    expected = float(h1["Quantité"].sum() + h2["Quantité"].sum() + 2 * len(fix))
    assert _total(client, sid) == expected                                           # correction conservée
    # empreintes mensuelles : seules oct.–déc. diffèrent entre v2 et v3
    # (4 séries × mois) : l'ajout garde les 24 séries-mois de janv.–juin et en crée 24 ; la correction n'en
    # change que 4 × 3 (oct.–déc.) et laisse les 36 autres identiques
    assert r2.json()["fingerprints"] == {"identical": 24, "changed": 0, "new": 24, "removed": 0}
    assert r3.json()["fingerprints"] == {"identical": 36, "changed": 12, "new": 0, "removed": 0}
    text = json.dumps([r1.json(), r2.json(), r3.json(), r4.json(), d], ensure_ascii=False)
    assert "workspaces" not in text and ":\\\\" not in text                           # aucun chemin interne


def test_reimport_risk_offers_a_confirmable_correspondence_over_http(client, security_account):
    sid = _space(client, security_account["organization_id"], "L07 correspondance")
    base = pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Article": p, "Quantité": 3}
                         for d in pd.date_range("2024-01-01", "2024-06-30") for p in ("A1", "A2")])
    r = _import(client, sid, _upload(client, sid, "seul.csv", _csv(base)))
    assert r.status_code == 200, r.text
    ex = client.put(f"/api/spaces/{sid}/exclusions", json={"keys": ["__single__ / A1"]})
    assert ex.status_code == 200, ex.text
    renamed = base.assign(Magasin="Centre")
    body = _upload(client, sid, "magasin.csv", _csv(renamed))
    pre = _import(client, sid, body)
    assert pre.status_code == 409 and pre.json()["detail"]["code"] == "series_unrelated"
    plan = pre.json()["detail"]["plan"]
    risk = _import(client, sid, {**body, "mode": "replace", "confirm": True, "plan": plan})
    assert risk.status_code == 409 and risk.json()["detail"]["code"] == "reimport_risk"
    p = risk.json()["detail"]["problems"][0]
    assert p["from"] == {"store_id": "__single__", "product_id": "A1"}
    assert p["proposal"] == {"store_id": "Centre", "product_id": "A1"}
    ok = _import(client, sid, {**body, "mode": "replace", "confirm": True, "plan": plan,
                               "identity_links": {"stores": {"__single__": "Centre"}}})
    assert ok.status_code == 200, ok.text
    from src.workspace.store import get_workspace
    cfg = yaml.safe_load(get_workspace(sid).config_path.read_text(encoding="utf-8"))["data"]
    assert [(e["store_id"], e["product_id"]) for e in cfg["excluded_series"]] == [("Centre", "A1")]


def test_csv_then_xlsx_with_the_same_facts_over_http(client, security_account):
    sid = _space(client, security_account["organization_id"], "L07 CSV XLSX")
    df = sales("2024-01-01", "2024-06-30")
    r = _import(client, sid, _upload(client, sid, "ventes.csv", _csv(df)))
    assert r.status_code == 200, r.text
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    x = _import(client, sid, _upload(client, sid, "ventes.xlsx", buf.getvalue(),
                                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))
    assert x.status_code == 200, x.text
    assert x.json()["outcome"] == "unchanged" and len(_versions(client, sid)["versions"]) == 1
