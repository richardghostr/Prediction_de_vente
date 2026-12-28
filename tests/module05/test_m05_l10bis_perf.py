"""M05-L10-BIS (STK-23) — les optimisations ne changent aucun résultat ; le cache de reconstitution ne sert qu'à
l'identique et s'invalide pour chacune de ses dépendances.

Chaque optimisation est comparée à une implémentation de référence (le code L10, recopié ici) sur des données
synthétiques déterministes (graine 20261227) comprenant trous, valeurs inconnues, groupes incomplets, jours absents,
fermés et en rupture. L'équivalence du document publié complet à 100, 500 et 1 000 références est mesurée par
`tests/performance/equivalence_m05_l10bis.py` (rapport `docs/module_05/RAPPORT_PERFORMANCE_STK23.md`).
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.forecasting import backcast as BC
from src.inventory import recon_cache as RC

SEED = 20261227


# ------------------------------------------------------------------------------------------- baselines
def _old_week_values(model, history, future, k):
    """Code L10 : index de TOUT l'historique à chaque appel."""
    from src.models.baselines import _history_series
    hist = _history_series(model, history)
    days = future[model.spec.date_col] - pd.to_timedelta(7 * k, unit="D")
    idx = pd.MultiIndex.from_arrays([model._key(future), days])
    return hist.reindex(idx).to_numpy(dtype=float)


def _panel(rng, n_series=7, days=200):
    d = pd.date_range("2024-01-01", periods=days)
    rows = []
    for i in range(n_series):
        start = int(rng.integers(0, 40))
        for j, day in enumerate(d[start:]):
            if rng.random() < 0.08:                        # jour sans ligne
                continue
            y = float(rng.poisson(5)) if rng.random() > 0.1 else np.nan   # valeur inconnue
            rows.append({"date": day, "store_id": f"M{i % 3}", "product_id": f"P{i}", "quantity": y})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("name", ["seasonal_naive", "weekday_mean"])
def test_week_lookup_equals_full_history_indexing(cfg, name):
    from src.models import baselines as B
    from src.models.registry import make_model
    rng = np.random.default_rng(SEED)
    panel = _panel(rng)
    model = make_model(name, cfg)
    assert (model.spec.date_col, model.spec.target, list(model.spec.series_cols)) == (
        "date", "quantity", ["store_id", "product_id"])
    for o in pd.to_datetime(["2024-03-01", "2024-05-15", "2024-07-10"]):
        past = panel[panel["date"] <= o]
        fut = panel[["date", "store_id", "product_id"]].drop_duplicates(["store_id", "product_id"]).copy()
        fut = fut.loc[fut.index.repeat(30)].reset_index(drop=True)
        fut["date"] = o + pd.to_timedelta(np.tile(np.arange(1, 31), len(fut) // 30), unit="D")
        k0 = B._weeks_back(model, fut, o)
        ks = [k0 + j for j in range(5)]
        new = B._week_lookup(model, past, fut, ks)
        for k, v in zip(ks, new):
            np.testing.assert_array_equal(v, _old_week_values(model, past, fut, k))
    empty = B._week_lookup(model, panel.iloc[:0], panel.iloc[:0][["date", "store_id", "product_id"]], [np.array([])])
    assert len(empty[0]) == 0


# ------------------------------------------------------------------------------------------- sélection
def _ct(rng, n_series=6, n_origins=40):
    """Candidats h = 1 … 7 joints à la vérité, triés par origine ; trous, NaN et groupes incomplets."""
    origins = pd.date_range("2024-01-07", periods=n_origins, freq="7D")
    rows = []
    for o in origins:
        for s in range(n_series):
            for h in range(1, 8):
                if rng.random() < 0.04:                    # ligne manquante : groupe incomplet (reach < 7 possible)
                    continue
                yt = float(rng.poisson(4)) if rng.random() > 0.1 else np.nan
                yp = float(rng.gamma(2, 2)) if rng.random() > 0.03 else np.nan
                rows.append({"series_key": f"M / P{s}", "origin": o, "h": h, "date": o + pd.Timedelta(days=h),
                             "model": "weekday_mean", "y_pred": yp, "y_true": yt})
    return BC._by_origin(pd.DataFrame(rows))


def test_single_select_equals_select():
    rng = np.random.default_rng(SEED)
    for proc in (BC.Procedure(candidates=("weekday_mean",)),
                 BC.Procedure(candidates=("weekday_mean",), selection_days=56, min_selection_origins=3)):
        ct = _ct(rng)
        fast = BC._SingleSelect(ct, proc)
        for o in pd.date_range("2024-01-01", "2024-12-31", freq="5D"):
            assert fast(o) == BC.select(ct, o, proc, sorted_by_origin=True), o
    zero = _ct(rng)
    zero["y_true"] = 0.0                                   # vérité nulle : score indéfini, sélection par défaut
    proc = BC.Procedure(candidates=("weekday_mean",), min_selection_origins=2)
    o = pd.Timestamp("2024-09-01")
    assert BC._SingleSelect(zero, proc)(o) == BC.select(zero, o, proc, sorted_by_origin=True)
    with pytest.raises(ValueError):
        BC._SingleSelect(ct, BC.Procedure(candidates=("naive", "weekday_mean")))


def test_shared_strings_keep_values_and_types():
    pool = {}
    s = pd.Series(["a / 1", "b / 2", "a / 1"] * 3, dtype=object)
    out = BC._shared(s, pool)
    assert out.tolist() == s.tolist() and out.dtype == object
    assert out.iloc[0] is out.iloc[2]                      # une seule chaîne par valeur
    with_na = pd.Series(["x", None, np.nan], dtype=object)
    assert BC._shared(with_na, pool) is with_na            # colonne non entièrement textuelle : rendue telle quelle


def test_candidate_by_blocks_equals_single_call(cfg, panel, monkeypatch):
    from src.features.build import FeatureSpec
    spec = FeatureSpec.from_config(cfg)
    proc = BC.Procedure(horizon=14)
    through = pd.Timestamp("2023-08-27")
    ors = BC.origins(panel, spec, proc, through)
    ext = BC._extended(panel[panel[spec.date_col] <= through + pd.Timedelta(days=14)], spec, 14)
    monkeypatch.setattr(BC, "ORIGIN_BLOCK", 10 ** 6)
    one = BC._candidate(cfg, ext, spec, "weekday_mean", ors, 14, proc)
    monkeypatch.setattr(BC, "ORIGIN_BLOCK", 5)
    blocks = BC._candidate(cfg, ext, spec, "weekday_mean", ors, 14, proc)
    pd.testing.assert_frame_equal(one, blocks)


# ------------------------------------------------------------------------------------------- étalonnage
def _old_calibration(rows, hist_all, h_cal):
    """Code L10 : une jointure par série."""
    parts = []
    for k, g in rows.groupby("series_key"):
        s, p = str(k).split(" / ", 1)
        dates, y, st = hist_all[(s, p)] if (s, p) in hist_all else (None, None, None)
        if dates is None:
            continue
        truth = pd.DataFrame({"date": dates, "y_true": y, "status": st})
        g = g.merge(truth, on="date", how="inner")
        g = g[g["status"] != "absent"]
        closed = (g["status"] == "closed").to_numpy()
        parts.append(pd.DataFrame({"series_key": k, "origin": g["origin"].to_numpy(), "h": g["h"].to_numpy(),
                                   "y_true": g["y_true"].to_numpy(float),
                                   "y_pred": np.where(closed, 0.0, g["y_pred"].to_numpy(float)),
                                   "censored": (g["status"] == "stockout").to_numpy(), "closed": closed}))
    calib = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["series_key", "origin", "h", "y_true", "y_pred", "censored", "closed"])
    return calib[calib["h"] <= h_cal].reset_index(drop=True)


def test_calibration_rows_equal_per_series_join():
    from src.inventory import recommend as R
    from src.inventory import sim_deciders as D
    rng = np.random.default_rng(SEED)
    keys = [("M1", "P1"), ("M1", "P2"), ("M2", "P1"), ("M3", "P9")]
    hist_all = {}
    for s, p in keys[:3]:                                  # (M3, P9) : aucune vérité connue
        d = pd.date_range("2024-01-01", periods=120)
        st = rng.choice(["observed", "absent", "closed", "stockout", "explicit_zero"], len(d),
                        p=[.7, .1, .08, .07, .05])
        hist_all[(s, p)] = (d, rng.poisson(3, len(d)).astype(float), st)
    rows = []
    for o in pd.date_range("2024-01-10", periods=12, freq="7D"):
        for s, p in reversed(keys):                       # ordre des séries ≠ ordre trié
            for h in range(1, 43):
                rows.append({"series_key": f"{s} / {p}", "origin": o, "h": h, "date": o + pd.Timedelta(days=h),
                             "model": "weekday_mean", "y_pred": float(rng.gamma(2, 2)), "selection": "x"})
    rows = pd.DataFrame(rows)
    new = R._calibration_rows(rows, hist_all)
    old = _old_calibration(rows, hist_all, D.H_CAL)
    pd.testing.assert_frame_equal(new.reset_index(drop=True), old, check_dtype=False)
    assert [str(t) for t in new.dtypes] == [str(t) for t in old.dtypes]
    assert len(R._calibration_rows(rows.iloc[:0], hist_all)) == 0


def test_projection_days_index_equals_filter():
    from src.inventory import recommend as R
    days = pd.DataFrame({"store_id": ["M1", "M2", "M1", "M1", "M2"], "product_id": ["A", "A", "B", "A", "A"],
                         "date": pd.date_range("2025-01-01", periods=5), "sellable_start": [1., 2, 3, 4, 5],
                         "sellable_end": 1.0, "receipts_confirmed": 0.0, "receipts_planned": 0.0, "consumption": 1.0,
                         "shortfall": 0.0, "stockout": False})

    class P:
        pass
    pr = P()
    pr.days = days
    for s, p in (("M1", "A"), ("M2", "A"), ("M1", "B"), ("M9", "A")):
        d = days[(days["store_id"] == s) & (days["product_id"] == p)]
        cols = ["date", "sellable_start", "sellable_end", "receipts_confirmed", "receipts_planned", "consumption",
                "shortfall", "stockout"]
        assert R._days(pr, s, p) == [{k: r.get(k) for k in cols} for r in d[cols].to_dict("records")]


# ------------------------------------------------------------------------------------------- cache disque
def _frames():
    rows = pd.DataFrame({"series_key": ["a / 1", "b / 2", "a / 1"], "origin": pd.to_datetime(["2025-01-05"] * 3),
                         "h": np.array([1, 2, 35], np.int64), "date": pd.to_datetime(["2025-01-06", "2025-01-07",
                                                                                     "2025-02-09"]),
                         "y_pred": [0.1, 1 / 3, 2.0]})
    em = pd.DataFrame({"series_key": ["a / 1"], "origin": pd.to_datetime(["2025-01-05"]), "h": [1],
                       "date": pd.to_datetime(["2025-01-06 13:30"]), "model": ["weekday_mean"], "y_pred": [np.nan],
                       "fallback_method": [None], "selection": ["selection_glissante"], "provenance": ["emise"],
                       "other": [np.nan]}).astype({"other": object})
    return rows, em


def _key(tmp_path, **over):
    base = dict(organization_id="o", workspace="w", dataset_version_id="v1", run_id="r1",
                run={"selected": "weekday_mean"}, config_path=tmp_path / "pipeline.yaml",
                settings_path=tmp_path / "settings.yaml", procedure={"horizon": 42}, origin=pd.Timestamp("2025-01-05"),
                h_cal=35, engine_version=2, backcast_version=2, panel=pd.DataFrame({"a": [1, 2]}))
    base.update(over)
    return RC.key(**base)


def test_cache_roundtrip_is_exact(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("a: 1", encoding="utf-8")
    rows, em = _frames()
    k = _key(tmp_path)
    assert RC.save(tmp_path, k, rows, em, {"model": "weekday_mean"}, {"origines_calculees": 3})
    (r2, e2, sel, info), why = RC.load(tmp_path, k)
    assert why == "reutilise" and sel == {"model": "weekday_mean"} and info == {"origines_calculees": 3}
    pd.testing.assert_frame_equal(r2, rows)
    pd.testing.assert_frame_equal(e2, em)
    assert e2["fallback_method"].iloc[0] is None and e2["other"].iloc[0] != e2["other"].iloc[0]   # None ≠ NaN
    with np.load(io.BytesIO((tmp_path / RC.DATA).read_bytes()), allow_pickle=False) as z:
        assert all(z[n].dtype != object for n in z.files)  # aucun objet Python sérialisé


@pytest.mark.parametrize("component,change", [
    ("dataset_version_id", {"dataset_version_id": "v2"}), ("run_id", {"run_id": "r2"}),
    ("procedure", {"procedure": {"horizon": 42, "refit_every_days": 28}}), ("origin", {"origin": pd.Timestamp(
        "2025-01-06")}), ("panel_sha256", {"panel": pd.DataFrame({"a": [1, 3]})}),
    ("organization_id", {"organization_id": "o2"}), ("h_cal", {"h_cal": 28}),
    ("engine_version", {"engine_version": 3})])
def test_cache_is_invalidated_by_each_dependency(tmp_path, component, change):
    rows, em = _frames()
    k = _key(tmp_path)
    RC.save(tmp_path, k, rows, em, {}, {})
    k2 = _key(tmp_path, **change)
    hit, why = RC.load(tmp_path, k2)
    assert hit is None and why == "cle_differente"
    assert component in RC.changed_components(tmp_path, k2)


def test_cache_invalidated_by_settings_or_config_file_and_detects_tampering(tmp_path):
    rows, em = _frames()
    (tmp_path / "settings.yaml").write_text("calendar: []", encoding="utf-8")
    k = _key(tmp_path)
    RC.save(tmp_path, k, rows, em, {}, {})
    (tmp_path / "settings.yaml").write_text("calendar: [{closed: '2025-01-07'}]", encoding="utf-8")
    assert RC.changed_components(tmp_path, _key(tmp_path)) == ["settings_sha256"]
    (tmp_path / "pipeline.yaml").write_text("target: {imputed: include}", encoding="utf-8")
    assert "config_sha256" in RC.changed_components(tmp_path, _key(tmp_path))
    # données altérées : jamais lues
    raw = bytearray((tmp_path / RC.DATA).read_bytes())
    raw[-10] ^= 0xFF
    (tmp_path / RC.DATA).write_bytes(bytes(raw))
    k3 = _key(tmp_path)
    idx = json.loads((tmp_path / RC.INDEX).read_text(encoding="utf-8"))
    idx["key"] = k3
    (tmp_path / RC.INDEX).write_text(json.dumps(idx, default=str), encoding="utf-8")
    assert RC.load(tmp_path, k3) == (None, "donnees_alterees")


def test_cache_key_covers_code_and_panel_columns():
    a = pd.DataFrame({"d": pd.to_datetime(["2025-01-01"]), "y": [1.0], "promo": [0]})
    b = a.assign(promo=[1])                                # colonne hors cible : le panel complet est couvert
    assert RC.panel_digest(a) != RC.panel_digest(b)
    assert RC.panel_digest(a) != RC.panel_digest(a.astype({"y": "float32"}))
    assert len(RC.code_digest()) == 64


# ------------------------------------------------------------------------------------------- de bout en bout
from tests.module05.test_m05_l09_api import EFF, env, stocked  # noqa: E402,F401  (fixtures partagées)


def test_compute_reuses_reconstitution_only_when_identical(stocked):  # noqa: F811
    """Second calcul compatible : reconstitution relue, décisions identiques ; nouveau relevé de stock : relue,
    nouveau jeu ; calendrier d'activité modifié : recalcul complet, composante publiée."""
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    c, sid = stocked["client"], stocked["sid"]
    ws = get_workspace(sid)
    cache_dir = Path(ws.path) / RC.DIR
    if cache_dir.exists():
        for f in cache_dir.iterdir():
            f.unlink()
    org = stocked["org"]
    h1 = R.compute(ws, organization_id=org, actor="test")
    assert h1["cache_reconstitution"]["statut"] == "calcule" and h1["cache_reconstitution"]["enregistre"]
    d1 = R.load(ws.path, h1["set_id"])
    (Path(ws.path) / R.DIR / f"{h1['set_id']}.json").unlink()   # le jeu sera réellement recalculé
    h2 = R.compute(ws, organization_id=org, actor="test")
    assert h2["cache_reconstitution"]["statut"] == "reutilise" and h2["set_id"] == h1["set_id"]
    d2 = R.load(ws.path, h2["set_id"])
    skip = {"computed_at", "duration_s", "etapes_s", "cache_reconstitution"}
    assert {k: v for k, v in d1.items() if k not in skip} == {k: v for k, v in d2.items() if k not in skip}
    # nouveau relevé (information de stock) : la reconstitution ne le lit pas
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={
        "table": "stock_snapshot", "reason": "recompte", "values": {
            "effective_date": EFF, "store_id": "M1", "product_id": "007", "measure": "final", "quantity": "11",
            "unit": "piece"}})
    assert r.status_code == 200, r.text
    h3 = R.compute(ws, organization_id=org, actor="test")
    assert h3["cache_reconstitution"]["statut"] == "reutilise" and h3["set_id"] != h1["set_id"]
    # calendrier d'activité M04 déclaré (settings.yaml) : il change les prévisions reconstituées → recalcul complet
    body = {"calendar": {"version": 1, "entries": [{"kind": "weekly_closed", "weekdays": [6], "store_id": "M1",
                                                    "known_since": "2023-01-01",
                                                    "source": "test : déclaré par l'utilisateur"}]}}
    r = c.put(f"/api/spaces/{sid}/calendar", json=body)
    assert r.status_code == 200, r.text
    h4 = R.compute(ws, organization_id=org, actor="test")
    assert h4["cache_reconstitution"]["statut"] == "calcule"
    assert "settings_sha256" in h4["cache_reconstitution"]["composantes_modifiees"]
    assert c.put(f"/api/spaces/{sid}/calendar", json={"calendar": None}).status_code == 200


@pytest.mark.parametrize("after", ["reconstitution_m04", "emission_m04"])
def test_cancel_after_cached_reconstitution_is_a_clean_cancel(stocked, after):  # noqa: F811
    """Recette L10-BIS : une annulation demandée alors que la reconstitution est relue du cache doit lever
    `calcul_annule` (jamais une erreur interne) et ne rien publier."""
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    ws = get_workspace(stocked["sid"])
    first = R.compute(ws, organization_id=stocked["org"], actor="test")
    assert first["cache_reconstitution"]["statut"] in ("calcule", "reutilise")     # fixture partagée
    flag = {"on": False}

    def progress(step, part):
        flag["on"] = flag["on"] or step == after

    with pytest.raises(R.RecommendationError) as exc:
        R.compute(ws, organization_id=stocked["org"], actor="test", progress=progress, cancel=lambda: flag["on"])
    assert exc.value.code == R.CANCELLED
    assert R.current_id(Path(ws.path)) == first["set_id"]


def test_job_state_write_and_read_survive_a_concurrent_reader(tmp_path, monkeypatch):
    """STK-24 : sous Windows, `os.replace` et la lecture sont refusés pendant une lecture/un remplacement concurrents ;
    l'état du calcul est réécrit ou relu après une courte attente, jamais transformé en échec ni en « interrompu »."""
    import types

    from src.inventory import compute_job as J
    ws = types.SimpleNamespace(path=str(tmp_path), slug="s")
    real_replace, real_read = os.replace, Path.read_text
    fails = {"replace": 3, "read": 3}

    def flaky_replace(a, b):
        if str(b).endswith("job.json") and fails["replace"]:
            fails["replace"] -= 1
            raise PermissionError(13, "Accès refusé")
        return real_replace(a, b)

    def flaky_read(self, *a, **k):
        if self.name == "job.json" and fails["read"]:
            fails["read"] -= 1
            raise PermissionError(13, "Accès refusé")
        return real_read(self, *a, **k)
    monkeypatch.setattr(J, "PAUSE_S", 0.0)
    monkeypatch.setattr(os, "replace", flaky_replace)
    J._write(ws, {"state": J.DONE, "job_id": "x"})
    monkeypatch.setattr(Path, "read_text", flaky_read)
    st = J.status(ws)
    assert st["state"] == J.DONE and fails == {"replace": 0, "read": 0}
    assert [p.name for p in (tmp_path / J.R.DIR).iterdir()] == ["job.json"]       # aucun temporaire laissé
    fails["replace"] = J.RETRIES
    with pytest.raises(PermissionError):                                              # obstacle durable : signalé
        J._write(ws, {"state": J.DONE})
    assert [p.name for p in (tmp_path / J.R.DIR).iterdir()] == ["job.json"]


def test_cache_code_digest_covers_every_module_of_the_reconstitution():
    """Un changement de n'importe quel module de prévision, de modèle, de caractéristique ou de données invalide
    le cache (aucune reconstitution périmée relue après une mise à jour du code)."""
    src = set(RC._SOURCES)
    for rel in ("src/forecasting/backcast.py", "src/evaluation/backtest.py", "src/models/baselines.py",
                "src/models/global_gbm.py", "src/models/ensemble.py", "src/features/contract.py",
                "src/data/load.py", "src/forecasting/target.py", "src/inventory/recommend.py"):
        assert rel in src, rel
    assert all(not s.startswith(("src/serve", "src/security", "src/web")) for s in src)
    assert len(src) == len(RC._SOURCES)
