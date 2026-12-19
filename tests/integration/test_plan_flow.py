"""Plan futur de bout en bout, par l'API : dépôt, effet sur les prévisions, alertes, retrait.

Espace créé et importé par l'API ; le modèle est le candidat LightGBM du run de la session
(entraîné sur le même processus synthétique, effet promotion connu : × 1,5). On ne réentraîne pas :
ce test porte sur l'application du plan, pas sur la sélection du modèle."""
import json
import shutil

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def client(trained_run, authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _sales_csv(panel_factory, seed=5):
    p = panel_factory(seed=seed)
    return pd.DataFrame({"Date": p["date"].dt.strftime("%Y-%m-%d"), "Magasin": p["store_id"],
                         "Article": p["product_id"], "Quantite": p["quantity"].astype(int),
                         "Prix": p["price"], "Promo": p["on_promo"].astype(int)}).to_csv(index=False).encode()


@pytest.fixture(scope="module")
def space(client, trained_run, cfg, panel_factory):
    from src.models.registry import load_json
    from src.workspace.ingest import set_exclusions
    from src.workspace.store import get_workspace
    sid = client.post("/api/spaces", json={"name": "Plan promos"}).json()["id"]
    u = client.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes.csv", _sales_csv(panel_factory), "text/csv")})
    assert u.status_code == 200, u.text
    u = u.json()
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                         "missing_days": "zero", "holidays": "none"})
    assert imp.status_code == 200, imp.text
    ws = get_workspace(sid)
    set_exclusions(ws, ["S2 / P2"])               # comme le run de la session
    wcfg = ws.config()
    dst = wcfg.runs_dir / trained_run.name
    shutil.copytree(trained_run, dst)
    shutil.copy2(dst / "candidates" / "lightgbm.pkl", dst / "model_production.pkl")
    run = load_json(dst / "run.json")
    run["selected"] = "lightgbm"
    (dst / "run.json").write_text(json.dumps(run), encoding="utf-8")
    shutil.copytree(cfg.reports_dir / trained_run.name, wcfg.reports_dir / trained_run.name)
    # mesure « sans plan » du modèle désormais en service (LightGBM), comme le ferait evaluate_test
    from src.data.load import load_sales
    from src.evaluation.report import without_plan
    from src.features.build import FeatureSpec
    from src.models.registry import load_model, save_json
    mpath = wcfg.reports_dir / trained_run.name / "metrics_test.json"
    m = load_json(mpath)
    tp = pd.read_csv(wcfg.reports_dir / trained_run.name / "test_predictions.csv", parse_dates=["date", "origin"],
                     dtype={"store_id": str, "product_id": str})
    data = load_sales(cfg)
    m["analysis"]["without_plan"] = without_plan(
        load_model(dst / "model_production.pkl"), data.df, [pd.Timestamp(o) for o in run["test_origins"]],
        data.boundaries["test"][1], FeatureSpec(**run["spec"]),
        tp[tp["model"] == "lightgbm"].drop(columns=["model", "dayofweek"]), 7)
    save_json(mpath, m)
    from src.serve import service
    service.invalidate(sid)
    return sid


PLAN = "produit;magasin;debut;fin;promotion\nP1;;03/01/2024;05/01/2024;oui\nP2;S1;04/01/2024;04/01/2024;oui\n"
# « 03/01/2024 » seul se lit 3 janvier ou 1er mars, tous deux dans les 90 jours : refusé (D32) ; ISO ici
PLAN_PRICE = "produit;debut;fin;promotion;prix\nP1;2024-01-03;2024-01-03;oui;9\n"
PLAN_AMBIGUOUS = "produit;debut;fin;promotion;prix\nP1;03/01/2024;03/01/2024;oui;9\n"


def _fc(client, sid):
    rows = client.get(f"/api/spaces/{sid}/forecasts?horizon=7").json()["rows"]
    return {r["key"]: r for r in rows}


def _daily(client, sid, store, product):
    d = client.get(f"/api/spaces/{sid}/series?store={store}&product={product}&horizon=7").json()
    return d, {f["date"]: f for f in d["forecast"]}


def test_plan_applied_changes_only_planned_days(client, space):
    sid = space
    p0 = client.get(f"/api/spaces/{sid}/plan").json()
    # prix lus dans les tickets (non planifiables, cf. phase 1) : seules les promotions le sont
    assert p0["applied"] is None and p0["plannable"] == ["on_promo"] and p0["model_uses_plan"]
    before = _fc(client, sid)
    base = {k: _daily(client, sid, r["store"], r["product"])[1] for k, r in before.items()}
    m = p0["measured"]
    assert m["with_plan"]["WAPE"] < m["without_plan"]["WAPE"]               # promo apprise : sans plan, pire
    assert m["promo_days"]["without_plan"]["bias_pct"] < m["promo_days"]["with_plan"]["bias_pct"]  # trop bas
    alerts0 = client.get(f"/api/spaces/{sid}/dashboard?horizon=7").json()["alerts"]
    gap = m["without_plan"]["weekly_WAPE"] > 1.1 * m["with_plan"]["weekly_WAPE"]
    assert any(("moins justes" in a["title"] if gap else "sans promotion" in a["title"])
               and "Promotions et prix à venir" in a["detail"] for a in alerts0)

    r = client.post(f"/api/spaces/{sid}/plan", files={"files": ("promos janvier.csv", PLAN.encode(), "text/csv")})
    assert r.status_code == 200, r.text
    src = r.json()["source"]
    assert src["stats"]["promo_days"] == 3 * 3 + 1            # P1 dans 3 magasins × 3 jours + P2 à S1
    assert r.json()["plan"]["applied"]["period"] == ["2024-01-03", "2024-01-05"]

    after = _fc(client, sid)
    assert after["S1 / P1"]["plan_promo_days"] == 3 and after["S1 / P2"]["plan_promo_days"] == 1
    assert after["S3 / P1"]["plan_promo_days"] == 3 and after["S2 / P1"]["plan_promo_days"] == 3
    planned = {("S1 / P1", d) for d in ("2024-01-03", "2024-01-04", "2024-01-05")} | {("S1 / P2", "2024-01-04")}
    lifts = []
    for k, r0 in before.items():
        d, days = _daily(client, sid, r0["store"], r0["product"])
        for day, f in days.items():
            if (k, day) in planned:
                assert f["promo"] == 1
                lifts.append(f["y"] / base[k][day]["y"])
            elif k not in {x for x, _ in planned} and not k.endswith("/ P1"):
                # séries hors plan : inchangées. (Les autres jours d'une série en promotion peuvent bouger :
                # le modèle a appris l'effet d'une semaine avec promotion, variable on_promo_next.)
                assert f["y"] == pytest.approx(base[k][day]["y"], rel=1e-12)
    assert min(lifts) > 1.1                                       # promo apprise : prévision relevée
    d, _ = _daily(client, sid, "S1", "P1")
    assert d["plan_days"] == 3
    csv = client.get(f"/api/spaces/{sid}/forecasts.csv?horizon=7").text
    assert "S1;P1;3;" in csv.replace("\r", "")
    alerts = client.get(f"/api/spaces/{sid}/dashboard?horizon=7").json()["alerts"]
    assert any(a["title"] == "Votre plan est appliqué" for a in alerts)
    assert not any("sans promotion" in a["title"] for a in alerts)


def test_remove_plan_restores_forecasts(client, space):
    sid = space
    plan = client.get(f"/api/spaces/{sid}/plan").json()
    assert plan["sources"]
    r = client.delete(f"/api/spaces/{sid}/plan/{plan['sources'][0]['id']}")
    assert r.status_code == 200 and r.json()["applied"] is None
    assert client.delete(f"/api/spaces/{sid}/plan/inconnu").status_code == 404
    after = _fc(client, sid)
    assert all(r["plan_promo_days"] == 0 for r in after.values())
    d, days = _daily(client, sid, "S1", "P1")
    assert d["plan_days"] == 0 and all(f["promo"] == 0 for f in days.values())


def test_model_without_promotions_is_announced(client, space, monkeypatch):
    from src.serve import service
    sid = space
    client.post(f"/api/spaces/{sid}/plan", files={"files": ("p.csv", PLAN.encode(), "text/csv")})
    monkeypatch.setattr(service, "uses_known_future", lambda model: False)   # ex. ETS en service
    service.invalidate(sid)
    assert client.get(f"/api/spaces/{sid}/plan").json()["model_uses_plan"] is False
    alerts = client.get(f"/api/spaces/{sid}/dashboard?horizon=7").json()["alerts"]
    assert any(a["title"] == "Votre plan n'est pas pris en compte" for a in alerts)
    client.delete(f"/api/spaces/{sid}/plan")


def test_bad_plans_and_read_only_demo(client, space):
    sid = space
    bad = b"produit;debut;fin\nZZ;03/01/2024;05/01/2024\n"
    r = client.post(f"/api/spaces/{sid}/plan", files={"files": ("p.csv", bad)})
    assert r.status_code == 422 and "Aucun jour" in r.json()["detail"]
    r = client.post(f"/api/spaces/{sid}/plan", files={"files": ("v.csv", b"date;produit;quantite\n03/01/2024;P1;4\n")})
    assert r.status_code == 422
    r = client.post(f"/api/spaces/{sid}/plan", files={"files": ("pa.csv", PLAN_AMBIGUOUS.encode())})
    assert r.status_code == 422 and "AAAA-MM-JJ" in r.json()["detail"]      # aucune lecture choisie d'office
    r = client.post(f"/api/spaces/{sid}/plan", files={"files": ("pp.csv", PLAN_PRICE.encode())})
    assert r.status_code == 200 and r.json()["source"]["stats"]["price_days"] == 0
    assert any("Prix ignorés" in f["text"] for f in r.json()["source"]["findings"])
    client.delete(f"/api/spaces/{sid}/plan")
    assert client.post("/api/spaces/demo/plan", files={"files": ("p.csv", PLAN.encode())}).status_code == 404
    tpl = client.get(f"/api/spaces/{sid}/plan/modele.csv")
    assert tpl.status_code == 200 and tpl.text.lstrip("\ufeff").startswith("produit;magasin;debut;fin;promotion\n")


def test_fill_my_file_through_api(client, space):
    """L'entreprise dépose sa liste (colonne de quantités vide) et récupère le même fichier rempli :
    les quantités sont celles de la page Prévisions, sommées sur la période de chaque ligne."""
    import io
    import math
    sid = space
    client.delete(f"/api/spaces/{sid}/plan")
    fc = _fc(client, sid)
    s1p1 = fc["S1 / P1"]["forecast"]
    p1_all = sum(r["forecast"] for k, r in fc.items() if k.endswith("/ P1"))
    up = "Produit;Magasin;Quantité prévue\nP1;S1;\np1;;\nZZ;S1;\n".encode("cp1252")
    r = client.post(f"/api/spaces/{sid}/fill?horizon=7", files={"files": ("commande.csv", up)})
    assert r.status_code == 200, r.text
    rep = r.json()
    f = rep["files"][0]
    assert f["filled"] == 2 and f["unknown_products"] == 1 and rep["outputs"] == ["commande_previsions.csv"]
    d = client.get(f"/api/spaces/{sid}/fill/{rep['id']}/download")
    assert d.status_code == 200
    out = pd.read_csv(io.StringIO(d.content.decode("utf-8-sig")), sep=";", dtype=str, keep_default_na=False)

    def rounded(x):
        return str(int(math.floor(x + 0.5))) if x >= 1 else f"{round(x, 1):g}".replace(".", ",")
    assert out["Quantité prévue"].tolist() == [rounded(s1p1), rounded(p1_all), ""]
    assert "absent" in out["Remarque prévision"][2]
    from src.workspace.store import get_workspace
    kept = list((get_workspace(sid).path / "fills" / rep["id"] / "original").iterdir())
    assert len(kept) == 1 and kept[0].read_bytes() == up                    # dépôt conservé tel quel
    assert client.get(f"/api/spaces/{sid}/fill/{'0' * 32}/download").status_code == 404
    assert client.get(f"/api/spaces/{sid}/fill/..%2F..%2Fx/download").status_code == 404
    bad = client.post(f"/api/spaces/{sid}/fill", files={"files": ("x.csv", b"foo;bar\n1;2\n")})
    assert bad.status_code == 422 and "produits" in bad.json()["detail"]
    tpl = client.get(f"/api/spaces/{sid}/fill/modele.csv?horizon=7")
    assert tpl.status_code == 200 and tpl.text.lstrip("\ufeff").startswith("Magasin;Produit;Du;Au;Quantité prévue")


def test_future_promotions_in_imported_files_become_a_plan(client, panel_factory):
    """Ventes + calendrier de promotions (passées ET à venir) déposés ensemble : les promotions
    passées servent à l'apprentissage, celles à venir deviennent le plan."""
    p = panel_factory(seed=7)
    sales = pd.DataFrame({"Date": p["date"].dt.strftime("%Y-%m-%d"), "Magasin": p["store_id"],
                          "Article": p["product_id"], "Quantité": p["quantity"].astype(int)})
    promos = p[p["on_promo"] > 0][["date", "store_id", "product_id"]].head(200)
    promos = pd.concat([promos, pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                                              "store_id": ["S1", "S1"], "product_id": ["P1", "P1"]})])
    promos = pd.DataFrame({"Date": promos["date"].dt.strftime("%d/%m/%Y"), "Magasin": promos["store_id"],
                           "Article": promos["product_id"], "Promotion": "oui"})
    files = [("files", ("ventes.csv", sales.to_csv(index=False).encode(), "text/csv")),
             ("files", ("promotions.csv", promos.to_csv(index=False).encode(), "text/csv"))]
    sid = client.post("/api/spaces", json={"name": "Promos importees"}).json()["id"]
    u = client.post(f"/api/spaces/{sid}/upload", files=files).json()
    assert {t["role"] for t in u["assembly"]["tables"]} == {"sales", "promotions"}
    assert any("appliqués aux prévisions" in f["text"] for f in u["assembly"]["findings"])
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                         "missing_days": "zero", "holidays": "none"})
    assert imp.status_code == 200, imp.text
    fp = imp.json()["future_plan"]
    assert fp and fp["stats"]["promo_days"] == 2 and fp["stats"]["period"] == ["2024-01-02", "2024-01-03"]
    plan = client.get(f"/api/spaces/{sid}/plan").json()
    assert [s["origin"] for s in plan["sources"]] == ["repris de l'import des ventes"]
