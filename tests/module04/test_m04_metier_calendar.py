"""Consolidation métier, lot A (ML-55) : calendrier d'activité déclaré (`PROTOCOLE_CONSOLIDATION_METIER.md` §1).

Scénarios A1 à A11 du protocole, sur données synthétiques en mémoire (graine fixe). Une fermeture n'est jamais
devinée : seule une entrée déclarée (calendrier) ou un statut `closed` publié par le module 03 compte.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.evaluation import tracking
from src.evaluation.backtest import backtest
from src.evaluation.metrics import closed_days, summarize, with_closed_truth
from src.features.build import FeatureSpec
from src.forecasting import calendar as cal
from src.forecasting.target import CLOSED, prepare
from src.models import uncertainty
from src.models.registry import make_model

START = pd.Timestamp("2024-01-01")          # lundi
SAT = 5
ORIGINS = [pd.Timestamp("2024-04-07") + pd.Timedelta(days=7 * k) for k in range(4)]     # dimanches


def weekly_s1(known_since="2024-01-01", **extra):
    return {"kind": "weekly_closed", "weekdays": [SAT], "store_id": "S1", "known_since": known_since,
            "source": "test : déclaré par l'utilisateur", **extra}


def _cfg(entries=None):
    cfg = load_config()
    raw = {k: v for k, v in cfg.raw.items() if k != "calendar"}
    if entries is not None:
        raw["calendar"] = {"version": 1, "entries": entries}
    data = dataclasses.replace(cfg.data, excluded_series=[], unreliable_periods=[], carried_forward=[])
    return dataclasses.replace(cfg, raw=raw, data=data)


def _panel(days: int = 140, seed: int = 7) -> pd.DataFrame:
    """S1 : aucune transaction le samedi (jour inconnu) ; S2 : ouvert tous les jours."""
    rng = np.random.default_rng(seed)
    parts = []
    for store in ("S1", "S2"):
        for p in ("P1", "P2"):
            d = pd.date_range(START, periods=days)
            q = rng.poisson(10, days).astype(float)
            if store == "S1":
                q[d.dayofweek == SAT] = np.nan
            parts.append(pd.DataFrame({"date": d, "store_id": store, "product_id": p, "quantity": q,
                                       "price": 10.0, "on_promo": 0.0}))
    return pd.concat(parts, ignore_index=True)


def _run_backtest(cfg, panel, origins=ORIGINS, model_name="weekday_mean"):
    prepared, report = prepare(panel, cfg, split_col=None)
    spec = FeatureSpec.from_config(cfg)
    model = make_model(model_name, cfg)
    model.fit(prepared[prepared["date"] <= origins[0]])
    return backtest(model, prepared, origins, 7, prepared["date"].max(), spec), report, prepared


def _sat(p, store):
    return (p["date"].dt.dayofweek == SAT) & (p["store_id"] == store)


# --------------------------------------------------------------------------------------------- A1, A2
def test_a1_a2_confirmed_weekly_closure_is_zero_measurable_and_store_specific():
    preds, report, prepared = _run_backtest(_cfg([weekly_s1()]), _panel())
    s1, s2 = _sat(preds, "S1"), _sat(preds, "S2")
    assert s1.any() and s2.any()
    assert (preds.loc[s1, "y_pred"] == 0).all() and set(preds.loc[s1, "fallback_method"]) == {cal.METHOD}
    assert (preds.loc[s2, "y_pred"] > 0).all() and cal.METHOD not in set(preds.loc[s2, "fallback_method"])
    assert preds.loc[s1, "closed"].all() and not preds.loc[~s1, "closed"].any()
    # vérité : jour inconnu devenu « fermé » (calendrier), compté dans le rapport de la cible
    assert report["closed_days"]["calendar"]["converted"] == {"unknown": int(_sat(prepared, "S1").sum())}
    assert (prepared.loc[_sat(prepared, "S1"), "_closed"]).all()
    # A1 : chaque semaine des 4 séries est mesurable (jours fermés = réel nul, prévision 0)
    wk = uncertainty.weekly(preds)
    assert len(wk) == 4 * len(ORIGINS)
    m = summarize(preds)
    assert m["weekly_WAPE"] is not None and m["closed_days"]["forecast_positive"] == 0
    assert m["closed_days"]["rows"] == int(s1.sum())


def test_a1_closed_day_has_zero_quantiles_in_service(monkeypatch):
    from src.serve import service as svc
    rng = np.random.default_rng(3)
    calib = pd.DataFrame({"series_key": "S / P", "origin": np.repeat(np.arange(60), 7), "h": np.tile(range(1, 8), 60),
                          "y_pred": 5.0, "y_true": rng.poisson(5.0, 420).astype(float)})
    table = uncertainty.fit_tables(calib)
    monkeypatch.setattr(svc, "extras", lambda ctx: {"quantiles": table, "profiles": None})
    pred = np.array([5.0, 5.0])
    free = svc.day_quantiles(None, pred)
    assert free and all(v[0] > 0 for v in free.values())           # sans fermeture : fourchette au-dessus de 0
    q = svc.day_quantiles(None, pred, closed=np.array([True, False]))
    assert all(v[0] == 0.0 for v in q.values())
    assert all(v[1] == free[a][1] for a, v in q.items())


# --------------------------------------------------------------------------------------------- A3
def test_a3_exceptional_opening_declared_and_undeclared():
    panel = _panel()
    declared, undeclared = pd.Timestamp("2024-04-13"), pd.Timestamp("2024-04-20")     # deux samedis
    for d in (declared, undeclared):
        panel.loc[(panel["store_id"] == "S1") & (panel["date"] == d), "quantity"] = 15.0
    opening = {"kind": "open", "store_id": "S1", "start": str(declared.date()), "end": str(declared.date()),
               "known_since": "2024-04-01", "source": "test : ouverture exceptionnelle annoncée"}
    preds, report, _ = _run_backtest(_cfg([weekly_s1(), opening]), panel)
    od = preds[(preds["store_id"] == "S1") & (preds["date"] == declared)]
    assert (od["y_pred"] > 0).all() and not od["closed"].any() and (od["y_true"] == 15.0).all()
    ud = preds[(preds["store_id"] == "S1") & (preds["date"] == undeclared)]
    # fermeture connue, ouverture non déclarée : 0 prévu, vente conservée (jamais effacée) et mesurée
    assert (ud["y_pred"] == 0).all() and (ud["y_true"] == 15.0).all() and not ud["closed"].any()
    assert report["closed_days"]["calendar"]["sales_on_closed_days"] == 2      # P1 et P2 le samedi non déclaré


# --------------------------------------------------------------------------------------------- A4
@pytest.mark.parametrize("known_since,zeroed", [("2024-04-16", False), ("2024-04-10", True)])
def test_a4_temporary_closure_respects_availability(known_since, zeroed):
    closure = {"kind": "closed", "store_id": "S2", "start": "2024-04-15", "end": "2024-04-17",
               "known_since": known_since, "source": "test : travaux"}
    panel = _panel()                                                   # magasin fermé : aucun ticket ces jours-là
    panel.loc[(panel["store_id"] == "S2") & panel["date"].between("2024-04-15", "2024-04-17"), "quantity"] = np.nan
    preds, _, _ = _run_backtest(_cfg([closure]), panel)
    days = preds[(preds["store_id"] == "S2") & preds["date"].between("2024-04-15", "2024-04-17")]
    assert len(days) == 6 and days["closed"].all() and days["y_true"].isna().all()      # vérité : fermé
    if zeroed:
        assert (days["y_pred"] == 0).all() and set(days["fallback_method"]) == {cal.METHOD}
    else:                       # inconnue à l'origine 2024-04-14 : la prévision émise reste celle du modèle
        assert (days["y_pred"] > 0).all()
        m = summarize(preds)
        assert m["closed_days"]["forecast_positive"] == 6               # erreur visible, jamais effacée
    wk = uncertainty.weekly(preds)
    assert len(wk) == 4 * len(ORIGINS) - 2 * len(ORIGINS)              # S1 (samedis inconnus) incomplet


# --------------------------------------------------------------------------------------------- A5
def test_a5_absent_transactions_only_produce_a_proposal():
    cfg = _cfg()
    preds, report, prepared = _run_backtest(cfg, _panel())
    assert "closed" not in preds.columns and "_closed" not in prepared.columns and "closed_days" not in report
    assert (preds.loc[_sat(preds, "S1"), "y_pred"] > 0).all()
    wk = uncertainty.weekly(preds)
    assert set(wk["series_key"]) == {"S2 / P1", "S2 / P2"}             # S1 : semaines incomplètes (inconnu)
    props = cal.proposals(_panel(), "date", ["store_id", "product_id"], "quantity")
    assert [(p["store_id"], p["weekdays"]) for p in props] == [("S1", [SAT])]
    assert props[0]["status"] == "à confirmer" and "pas une preuve" in props[0]["evidence"]
    # une proposition déjà déclarée n'est pas répétée
    assert cal.proposals(_panel(), "date", ["store_id", "product_id"], "quantity",
                         cal.validate({"entries": [weekly_s1()]}, ["store_id", "product_id"])) == []


def test_a5_published_m03_closure_is_cited_as_evidence():
    p = _panel()
    p["day_status"] = np.where(p["quantity"].isna(), "closed", "observed")
    props = cal.proposals(p, "date", ["store_id", "product_id"], "quantity")
    assert props and "module 03" in props[0]["evidence"]


# --------------------------------------------------------------------------------------------- A6
def test_a6_unknown_day_keeps_the_week_incomplete_even_with_a_closure():
    panel = _panel()
    hole = pd.Timestamp("2024-04-10")                                  # mercredi, S1 / P1 seulement
    panel.loc[(panel["store_id"] == "S1") & (panel["product_id"] == "P1") & (panel["date"] == hole),
              "quantity"] = np.nan
    preds, _, _ = _run_backtest(_cfg([weekly_s1()]), panel)
    wk = uncertainty.weekly(preds)
    o = pd.Timestamp("2024-04-07")
    got = set(wk.loc[wk["origin"] == o, "series_key"])
    assert "S1 / P1" not in got and {"S1 / P2", "S2 / P1", "S2 / P2"} <= got


# --------------------------------------------------------------------------------------------- A7, A10
def _forecast(tmp_path, entries, run_calendar):
    from conftest import write_config
    from src.inference.predict import forecast
    from src.models.baselines import WeekdayMeanForecaster
    cfg = load_config(write_config(tmp_path, **({"calendar": {"version": 1, "entries": entries}} if entries else {})))
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, excluded_series=[]))
    hist = _panel()
    spec = FeatureSpec.from_config(cfg)
    model = WeekdayMeanForecaster(spec).fit(prepare(hist, cfg, split_col=None)[0])
    run = {"run_id": "metier", "selected": "weekday_mean", "spec": {"horizon": 7, "lags": [7], "windows": [7]},
           "periods": {"validation": ["2024-01-01", "2024-04-29"]}}
    if run_calendar is not False:
        run["calendar"] = run_calendar
    return forecast(hist, 7, cfg=cfg, model=model, run=run)


def test_a7_a10_production_applies_current_calendar_flags_change_and_aggregates(tmp_path):
    old = cal.record(cal.validate({"entries": [weekly_s1(known_since="2023-12-01")]}, ["store_id", "product_id"]))
    res = _forecast(tmp_path, [weekly_s1()], old)
    per = res.per_series
    sat = (per["date"].dt.dayofweek == SAT)
    s1 = sat & (per["store_id"] == "S1")
    assert (per.loc[s1, "quantity_pred"] == 0).all() and set(per.loc[s1, "fallback_method"]) == {cal.METHOD}
    assert (per.loc[sat & (per["store_id"] == "S2"), "quantity_pred"] > 0).all()
    info = res.model_info
    assert info["calendar"]["changed_since_training"] is True and info["calendar"]["closed_rows"] == 2
    assert any("calendrier d'activité a changé" in w for w in res.warnings)
    assert any("calendrier d'activité" in w and "fermé" in w for w in res.warnings)
    assert info["fallback"].get(cal.METHOD) == 2 and not any("repli" in w for w in info["fallback_warnings"])
    # A10 : total du samedi = magasin ouvert seul ; aucune abstention, total complet
    tot = res.total.set_index("date")["quantity_pred"]
    d = per.loc[sat, "date"].iloc[0]
    assert tot[d] == pytest.approx(per.loc[sat & (per["store_id"] == "S2"), "quantity_pred"].sum())
    assert not info["totals"]["partial"]


def test_a7_same_calendar_is_silent_and_runs_without_record_stay_silent(tmp_path):
    doc = cal.validate({"entries": [weekly_s1()]}, ["store_id", "product_id"])
    same = _forecast(tmp_path, [weekly_s1()], cal.record(doc))
    assert same.model_info["calendar"]["changed_since_training"] is False
    legacy = _forecast(tmp_path, None, False)                 # run antérieur, aucun calendrier : rien ne change
    assert legacy.model_info["calendar"] == {"sha256": None, "closed_rows": 0, "trained_with": None,
                                             "changed_since_training": False}
    assert not any("calendrier" in w for w in legacy.warnings)


def test_a10_closed_rows_count_as_zero_in_aggregates():
    preds, _, _ = _run_backtest(_cfg([weekly_s1()]), _panel())
    agg = uncertainty.aggregate_errors(preds, "magasin_jour", ["store_id", "product_id"])
    s1_sat = agg[(agg["store_id"] == "S1") & (pd.to_datetime(agg["date"]).dt.dayofweek == SAT)]
    assert len(s1_sat) and (s1_sat["y_true"] == 0).all() and (s1_sat["y_pred"] == 0).all()


# --------------------------------------------------------------------------------------------- A8
def test_a8_without_calendar_nothing_changes():
    cfg = _cfg()
    panel = _panel()
    panel["quantity"] = panel["quantity"].fillna(3.0)
    prepared, report = prepare(panel, cfg, split_col=None)
    assert "_closed" not in prepared.columns and "closed_days" not in report
    preds, _, _ = _run_backtest(cfg, panel)
    assert "closed" not in preds.columns
    m = summarize(preds)
    assert "closed_days" not in m and closed_days(preds) is None
    assert with_closed_truth(preds) is preds
    rows = tracking.per_origin(preds.assign(date=preds["date"]))
    assert all("closed_days" not in r for r in rows)


# --------------------------------------------------------------------------------------------- A11
def _week_frame():
    rows = []
    for o in range(4):
        for h in range(1, 8):
            closed = h == 6
            rows.append({"series_key": "S1 / P1", "origin": o, "h": h, "y_true": np.nan if closed else 10.0,
                         "y_pred": 0.0 if closed else 11.0, "closed": closed})
    return pd.DataFrame(rows)


def test_a11_structural_zeros_never_improve_metrics_and_closed_forecasts_are_errors():
    base = _week_frame()
    ref = summarize(base)
    # 1 000 jours fermés supplémentaires prévus à 0 (semaines entièrement fermées) : aucune métrique ne bouge
    extra = pd.DataFrame({"series_key": "S9 / P9", "origin": np.repeat(np.arange(1000 // 7 + 1), 7)[:1000] + 100,
                          "h": np.tile(range(1, 8), 1000 // 7 + 1)[:1000], "y_true": np.nan, "y_pred": 0.0,
                          "closed": True})
    more = summarize(pd.concat([base, extra], ignore_index=True))
    for k in ("MAE", "WAPE", "bias_pct", "weekly_WAPE", "n"):
        assert more[k] == pytest.approx(ref[k])
    # prévoir 10 un jour fermé : erreur quotidienne inchangée, semaine dégradée, volume publié
    bad = base.copy()
    bad.loc[bad["closed"], "y_pred"] = 10.0
    worse = summarize(bad)
    assert worse["MAE"] == pytest.approx(ref["MAE"]) and worse["weekly_WAPE"] > ref["weekly_WAPE"]
    assert worse["closed_days"]["forecast_positive"] == 4 and worse["closed_days"]["forecast_volume"] == 40.0


def test_a11_tracking_excludes_closed_days_from_daily_error_but_counts_them_in_bias():
    p = _week_frame().assign(date=lambda d: pd.Timestamp("2024-04-07") + pd.to_timedelta(d["h"], unit="D"))
    p.loc[p["closed"], "y_pred"] = 10.0
    rows = tracking.per_origin(p)
    r = rows[0]
    assert r["WAPE"] == pytest.approx(6 / 60)                         # 6 jours ouverts, écart 1 chacun
    assert r["forecast"] == pytest.approx(76.0) and r["actual"] == pytest.approx(60.0)
    assert r["weekly_WAPE"] == pytest.approx(16 / 60)
    assert r["closed_days"]["forecast_positive"] == 1


# --------------------------------------------------------------------------------------------- validation
@pytest.mark.parametrize("entry,msg", [
    ({"kind": "weekly_closed", "weekdays": [7], "known_since": "2024-01-01", "source": "x"}, "weekdays"),
    ({"kind": "weekly_closed", "weekdays": [5], "source": "x"}, "known_since"),
    ({"kind": "weekly_closed", "weekdays": [5], "known_since": "2024-01-01"}, "source"),
    ({"kind": "closed", "start": "2024-01-03", "known_since": "2024-01-01", "source": "x"}, "end"),
    ({"kind": "closed", "start": "2024-01-03", "end": "2024-01-02", "known_since": "2024-01-01", "source": "x"},
     "début"),
    ({"kind": "open", "weekdays": [1], "start": "2024-01-03", "end": "2024-01-03", "known_since": "2024-01-01",
      "source": "x"}, "weekdays"),
    ({"kind": "ferme", "known_since": "2024-01-01", "source": "x"}, "type"),
    ({"kind": "weekly_closed", "weekdays": [5], "known_since": "2024-01-01", "source": "x", "rayon": "A"},
     "inconnue"),
    ({"kind": "weekly_closed", "weekdays": [5], "known_since": "01/01/2024", "source": "x"}, "invalide"),
])
def test_invalid_calendars_are_refused_with_a_reason(entry, msg):
    with pytest.raises(cal.CalendarError, match=msg):
        cal.validate({"version": 1, "entries": [entry]}, ["store_id", "product_id"])


def test_empty_calendar_is_none_and_fingerprint_is_stable():
    assert cal.validate(None, ["s"]) is None and cal.validate({"entries": []}, ["s"]) is None
    a = cal.validate({"entries": [weekly_s1()]}, ["store_id", "product_id"])
    b = cal.validate({"version": 1, "entries": [{**weekly_s1(), "weekdays": [SAT, SAT]}]}, ["store_id", "product_id"])
    assert a == b and cal.fingerprint(a) == cal.fingerprint(b)


def test_open_beats_closed_only_when_both_are_known():
    df = pd.DataFrame({"date": [pd.Timestamp("2024-04-13")], "store_id": ["S1"], "product_id": ["P1"]})
    doc = cal.validate({"entries": [weekly_s1(), {"kind": "open", "store_id": "S1", "start": "2024-04-13",
                                                  "end": "2024-04-13", "known_since": "2024-04-12",
                                                  "source": "x"}]}, ["store_id", "product_id"])
    assert cal.closed_mask(doc, df, "date", ["store_id", "product_id"], as_of="2024-04-11").all()
    assert not cal.closed_mask(doc, df, "date", ["store_id", "product_id"], as_of="2024-04-12").any()
    assert not cal.closed_mask(doc, df, "date", ["store_id", "product_id"]).any()


def test_prepare_keeps_stockouts_and_counts_converted_statuses():
    p = _panel().head(14).copy()
    p["day_status"] = "observed"
    p.loc[p["quantity"].isna(), "day_status"] = "unknown"
    p.loc[p.index[0], ["quantity", "day_status"]] = [0.0, "explicit_zero"]
    p.loc[p.index[1], "day_status"] = "stockout"
    entries = [{"kind": "closed", "store_id": "S1", "start": "2024-01-01", "end": "2024-01-02",
                "known_since": "2023-12-01", "source": "test"}]
    out, rep = prepare(p, _cfg(entries), split_col=None)
    st = rep["status_counts"]
    assert st.get(CLOSED) == 1 and st.get("stockout") == 1
    assert rep["closed_days"]["calendar"]["converted"] == {"explicit_zero": 1}


# --------------------------------------------------------------------------------------------- réglages
def test_settings_round_trip_schema_1_2_and_old_files_stay_readable(tmp_path):
    import yaml
    from src.workspace import settings as us
    (tmp_path / us.SETTINGS).write_text(yaml.safe_dump({"schema": "horizon.settings/1.1", "excluded_series": [],
                                                       "unreliable_periods": []}), encoding="utf-8")
    assert us.read(tmp_path)[us.CALENDAR] is None
    doc = {"version": 1, "entries": [weekly_s1()]}
    text = us.document({us.CALENDAR: doc}, "test")
    assert "horizon.settings/1.2" in text
    (tmp_path / us.SETTINGS).write_text(text, encoding="utf-8")
    assert us.read(tmp_path)[us.CALENDAR] == doc
    raw = us.apply({"data": {}}, {us.CALENDAR: doc})
    assert raw["calendar"] == doc
    assert "calendar" not in us.apply(raw, {us.CALENDAR: None})
    assert "calendar" not in us.document({}, "t")                    # sans calendrier : document inchangé


def test_unreadable_calendar_in_settings_is_refused(tmp_path):
    import yaml
    from src.workspace import settings as us
    (tmp_path / us.SETTINGS).write_text(yaml.safe_dump({"schema": "horizon.settings/1.2", "calendar": [1, 2]}),
                                        encoding="utf-8")
    with pytest.raises(us.SettingsUnreadable):
        us.read(tmp_path)


# --------------------------------------------------------------------------------------------- A9 : API
def _member(security_account, org, email, role):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    token, _ = auth.create_invitation(admin, org, email, role)
    auth.accept_invitation(token, f"Membre {role}", "member passphrase for calendar tests")
    browser = TestClient(app)
    r = browser.post("/api/auth/login", json={"email": email, "password": "member passphrase for calendar tests"})
    assert r.status_code == 200, r.text
    browser.headers.update({"X-CSRF-Token": browser.cookies.get("horizon_csrf")})
    return browser


def test_a9_calendar_api_roles_tenants_validation_and_persistence(authenticated_client_factory, security_account):
    import yaml
    from src.security import auth
    from src.serve import service
    from src.serve.api import app
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.store import get_workspace
    service.invalidate()
    client = authenticated_client_factory(app)
    org = security_account["organization_id"]
    r = client.post("/api/spaces", json={"name": "Calendrier métier", "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    p = _panel(days=168)
    p = p[p["quantity"].notna()]                         # export de tickets : samedis de S1 absents
    raw = pd.DataFrame({"Date": p["date"].dt.strftime("%Y-%m-%d"), "Magasin": p["store_id"],
                        "Article": p["product_id"], "Qte": p["quantity"].astype(int).astype(str)})
    ws = get_workspace(sid)
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Article", quantity="Qte")
    ingest(ws, raw, m, missing_days="unknown", holidays="none")
    service.invalidate()

    got = client.get(f"/api/spaces/{sid}/calendar")
    assert got.status_code == 200, got.text
    doc = got.json()
    assert doc["calendar"] is None and doc["editable"] is True
    assert [(x["store_id"], x["weekdays"], x["status"]) for x in doc["proposals"]] == [("S1", [SAT], "à confirmer")]

    invalid = {"calendar": {"entries": [{"kind": "weekly_closed", "weekdays": [SAT]}]}}   # ni date ni source
    bad = client.put(f"/api/spaces/{sid}/calendar", json=invalid)
    assert bad.status_code == 422 and bad.json()["detail"]["code"] == "calendar_invalid"

    body = {"calendar": {"version": 1, "entries": [weekly_s1()]}}
    viewer = _member(security_account, org, "calendar-viewer@example.invalid", "viewer")
    assert viewer.get(f"/api/spaces/{sid}/calendar").status_code == 200
    assert viewer.put(f"/api/spaces/{sid}/calendar", json=body).status_code == 403
    other = auth.create_organization("Synthetic Calendar Tenant B")
    stranger = _member(security_account, other, "calendar-stranger@example.invalid", "org_admin")
    assert stranger.get(f"/api/spaces/{sid}/calendar").status_code == 404
    assert stranger.put(f"/api/spaces/{sid}/calendar", json=body).status_code == 404
    no_csrf = authenticated_client_factory(app)
    no_csrf.headers.pop("X-CSRF-Token", None)
    assert no_csrf.put(f"/api/spaces/{sid}/calendar", json=body).status_code == 403

    ok = client.put(f"/api/spaces/{sid}/calendar", json=body)
    assert ok.status_code == 200, ok.text
    assert ok.json()["calendar"]["entries"][0]["store_id"] == "S1" and ok.json()["proposals"] == []
    settings = yaml.safe_load((ws.path / "settings.yaml").read_text(encoding="utf-8"))
    assert settings["schema"] == "horizon.settings/1.2" and settings["calendar"]["entries"][0]["weekdays"] == [SAT]
    effective = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert effective["calendar"] == settings["calendar"]
    assert "workspaces" not in ok.text and ":\\\\" not in ok.text           # aucun chemin interne

    cleared = client.put(f"/api/spaces/{sid}/calendar", json={"calendar": None})
    assert cleared.status_code == 200 and cleared.json()["calendar"] is None
    assert "calendar" not in yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert client.put("/api/spaces/demo/calendar", json=body).status_code in (403, 404)


def test_ensemble_keeps_the_closure_label_of_its_members():
    from src.models.ensemble import combine
    preds, _, _ = _run_backtest(_cfg([weekly_s1()]), _panel())
    a, b = preds.assign(model="a"), preds.assign(model="b", y_pred=preds["y_pred"] * 1.1)
    ens = combine([a, b])
    s1 = _sat(ens, "S1")
    assert set(ens.loc[s1, "fallback_method"]) == {cal.METHOD} and (ens.loc[s1, "y_pred"] == 0).all()
    assert "closed" in ens.columns and ens.loc[s1, "closed"].all()
