"""M04-L02 : protocole temporel, disponibilité des covariables (ML-02), anti-fuite ; consolidation L01.

Principe des tests anti-fuite : on modifie une information POSTÉRIEURE à l'origine (ventes, promotions
réelles, prix observés) et l'on vérifie que les prévisions faites à cette origine sont identiques au bit près.
Données synthétiques (`conftest.make_panel`), dossier temporaire.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel
from m04_defects import known_defect

ORIGIN = pd.Timestamp("2023-09-10")


@pytest.fixture(scope="module")
def setup(cfg):
    from src.data.load import load_sales
    from src.features.build import FeatureSpec
    from src.models.global_gbm import GlobalGBMForecaster
    data = load_sales(cfg, splits=("train", "validation"))
    spec = FeatureSpec.from_config(cfg)
    model = GlobalGBMForecaster(spec, {"params": {"n_estimators": 40, "num_leaves": 7}}, inner_holdout_days=28)
    model.fit(data.period("train"))
    return data, spec, model


def _bt(model, panel, spec, data, **kw):
    from src.evaluation.backtest import backtest
    return backtest(model, panel, [ORIGIN], 7, data.boundaries["validation"][1], spec, **kw)


def _perturb(panel, col, fn):
    out = panel.copy()
    after = out["date"] > ORIGIN
    out.loc[after, col] = fn(out.loc[after, col])
    return out


# --- ML-02 : xfail strict au commit 7f8ff1d, résolu en L02 (non-régressions) ---------------------------------------------------------------

def test_future_real_promotions_ignored_without_plan(setup):
    data, spec, model = setup
    a = _bt(model, data.df, spec, data)
    b = _bt(model, _perturb(data.df, "on_promo", lambda s: 1.0 - s), spec, data)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


class _Spy:
    """Modèle espion : enregistre le futur que le backtest lui transmet (indépendant de tout modèle)."""
    name = "spy"

    def __init__(self):
        self.futures, self.histories = [], []

    def predict(self, history, future):
        self.histories.append(history.copy())
        self.futures.append(future.copy())
        return pd.Series(0.0, index=future.index)


def _last_price_at_origin(panel):
    h = panel[panel["date"] <= ORIGIN].dropna(subset=["price"]).sort_values("date")
    return h.groupby(["store_id", "product_id"])["price"].last()


def test_future_observed_prices_not_transmitted(setup):
    data, spec, _ = setup
    spy = _Spy()
    _bt(spy, data.df, spec, data)
    fut = spy.futures[0]
    last = _last_price_at_origin(data.df)
    expected = last.reindex(pd.MultiIndex.from_frame(fut[["store_id", "product_id"]])).to_numpy()
    assert np.array_equal(fut["price"].to_numpy(), expected)


def test_future_promotions_not_transmitted_without_plan(setup):
    data, spec, _ = setup
    spy = _Spy()
    _bt(spy, data.df, spec, data)
    assert (spy.futures[0]["on_promo"] == 0).all()
    assert (data.df.loc[data.df["date"] > ORIGIN, "on_promo"] > 0).any()       # des promotions ont bien eu lieu


# --- Invariants (vrais avant et après) ---------------------------------------------------------------------

def test_future_sales_never_seen(setup):
    data, spec, model = setup
    a = _bt(model, data.df, spec, data)
    b = _perturb(_perturb(data.df, "quantity", lambda s: s * 3 + 7), "_eval_target", lambda s: s * 3 + 7)
    b = _bt(model, b, spec, data)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())
    assert not np.array_equal(a["y_true"].to_numpy(), b["y_true"].to_numpy())   # la vérité, elle, change


def test_backtest_is_reproducible(setup):
    data, spec, model = setup
    pd.testing.assert_frame_equal(_bt(model, data.df, spec, data), _bt(model, data.df, spec, data))


def test_panel_seed_changes_data():
    assert not make_panel(0)["quantity"].equals(make_panel(1)["quantity"])


# --- Consolidation L01 : ML-13 et ML-14 résolus en L02 (non-régressions) ---------------------------------------------------

def _net_env(tmp_path, returned):
    from conftest import write_config, write_dataset
    from src.config import load_config
    from src.data.load import import_sources
    df = make_panel()
    df["day_status"] = np.where(df["quantity"] > 0, "observed", "explicit_zero")
    df["quantity_returned"] = 0.0
    m = (df["store_id"] == "S1") & (df["product_id"] == "P1") & (df["date"] == pd.Timestamp("2023-03-06"))
    df.loc[m, ["quantity", "quantity_returned"]] = [5.0, returned]
    write_dataset(tmp_path, df)
    cfg = load_config(write_config(tmp_path, target={"kind": "net"}))
    import_sources(cfg)
    return cfg


def _net_row(cfg):
    from src.data.load import load_sales
    df = load_sales(cfg).df
    m = (df["store_id"] == "S1") & (df["product_id"] == "P1") & (df["date"] == pd.Timestamp("2023-03-06"))
    return df.loc[m].iloc[0]


def test_net_unknown_returns_not_zero(tmp_path):
    row = _net_row(_net_env(tmp_path, np.nan))
    assert np.isnan(row["quantity"]) and np.isnan(row["_eval_target"])


def test_net_invalid_returns_not_admitted(tmp_path):
    row = _net_row(_net_env(tmp_path, -2.0))
    assert np.isnan(row["quantity"])


def test_tampered_policy_refused():
    from src.forecasting.target import TargetPolicy, policy_of_run
    good = TargetPolicy(kind="gross", imputed="train_only")
    pol = good.to_dict()
    pol["kind"] = "net"                                   # politique modifiée, empreinte d'origine conservée
    refused = False
    try:
        policy_of_run({"target": {"policy": pol, "policy_sha256": good.fingerprint()}})
    except Exception:  # noqa: BLE001
        refused = True
    assert refused


def test_unknown_policy_version_refused():
    from src.forecasting.target import TargetPolicy, policy_of_run
    pol = TargetPolicy().to_dict()
    pol["version"] = 99
    refused = False
    try:
        policy_of_run({"target": {"policy": pol, "policy_sha256": "0" * 64}})
    except Exception:  # noqa: BLE001
        refused = True
    assert refused


# --- ML-02 : scénario d'information (L02) -----------------------------------------------------------------

def _spy_future(data, spec, **kw):
    spy = _Spy()
    out = _bt(spy, data.df, spec, data, **kw)
    return spy.futures[0], out.attrs["availability"]


def _plan(fut, known_since, value=1.0, **cols):
    p = fut[["date", "store_id", "product_id"]].copy()
    p["on_promo"] = value
    for c, v in cols.items():
        p[c] = v
    if known_since is not None:
        p["known_since"] = pd.Timestamp(known_since)
    return p


def test_plan_available_at_origin_is_used(setup):
    data, spec, _ = setup
    fut0, _ = _spy_future(data, spec)
    fut, info = _spy_future(data, spec, scenario="plan", plan=_plan(fut0, ORIGIN - pd.Timedelta(days=3)))
    assert (fut["on_promo"] == 1.0).all()
    assert info["planned_from_plan"]["on_promo"] == len(fut) and info["planned_default_zero"]["on_promo"] == 0


def test_plan_known_after_origin_is_ignored(setup):
    """Un plan connu après l'origine n'est pas « planifié » à l'origine."""
    data, spec, _ = setup
    fut0, _ = _spy_future(data, spec)
    fut, info = _spy_future(data, spec, scenario="plan", plan=_plan(fut0, ORIGIN + pd.Timedelta(days=1)))
    assert (fut["on_promo"] == 0).all()
    assert info["plan_rows_after_origin"] == len(fut0) and info["planned_default_zero"]["on_promo"] == len(fut)


def test_plan_without_availability_date_refused(setup):
    from src.forecasting.availability import LeakError
    data, spec, _ = setup
    fut0, _ = _spy_future(data, spec)
    with pytest.raises(LeakError, match="known_since"):
        _spy_future(data, spec, scenario="plan", plan=_plan(fut0, None))


def test_plan_cannot_set_price(setup):
    """Le prix est reporté (dernière valeur connue) : un prix « planifié » n'est pas lu."""
    data, spec, _ = setup
    fut0, _ = _spy_future(data, spec)
    fut, _ = _spy_future(data, spec, scenario="plan", plan=_plan(fut0, ORIGIN, price=999.0))
    assert not (fut["price"] == 999.0).any()


def test_real_plan_changes_gbm_predictions(setup):
    """Contrôle de sensibilité : le modèle lit bien un plan disponible (sinon les tests d'invariance seraient vides)."""
    data, spec, model = setup
    fut0, _ = _spy_future(data, spec)
    a = _bt(model, data.df, spec, data)
    b = _bt(model, data.df, spec, data, scenario="plan", plan=_plan(fut0, ORIGIN))
    assert not np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


def test_negative_oracle_leak_is_detected(setup):
    """Test négatif : dans le scénario « oracle » (promotions réelles des jours prévus), la même perturbation
    des promotions futures CHANGE les prévisions — le garde-fou d'invariance détecte donc une fuite réelle."""
    data, spec, model = setup
    a = _bt(model, data.df, spec, data, scenario="oracle")
    b = _bt(model, _perturb(data.df, "on_promo", lambda s: 1.0 - s), spec, data, scenario="oracle")
    assert not np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


def test_future_prices_perturbation_invariant(setup):
    data, spec, model = setup
    a = _bt(model, data.df, spec, data)
    b = _bt(model, _perturb(data.df, "price", lambda s: s * 1.7), spec, data)
    assert np.array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


def test_history_after_origin_refused(setup):
    from src.forecasting.availability import LeakError, future_frame
    data, spec, _ = setup
    keys = data.df.loc[data.df["date"] == ORIGIN + pd.Timedelta(days=1), ["date", "store_id", "product_id"]]
    with pytest.raises(LeakError):
        future_frame(data.df[data.df["date"] <= ORIGIN + pd.Timedelta(days=1)], keys, spec, ORIGIN)


def test_oracle_only_with_real_values():
    from types import SimpleNamespace
    from src.forecasting.availability import future_frame
    spec = SimpleNamespace(date_col="date", series_cols=["s"], target="y", known_future=["on_promo"],
                           carried_forward=[])
    keys = pd.DataFrame({"date": [pd.Timestamp("2023-01-02")], "s": ["a"]})
    hist = pd.DataFrame({"date": [pd.Timestamp("2023-01-01")], "s": ["a"], "y": [1.0], "on_promo": [1.0]})
    with pytest.raises(ValueError):
        future_frame(hist, keys, spec, "2023-01-01", "sans_plan", oracle=keys)
    with pytest.raises(ValueError):
        future_frame(hist, keys, spec, "2023-01-01", "oracle")


def test_unknown_price_stays_unknown(setup):
    """Série sans prix connu à l'origine : prix laissé inconnu (NaN) et compté, jamais inventé."""
    data, spec, _ = setup
    df = data.df.copy()
    df.loc[(df["store_id"] == "S1") & (df["product_id"] == "P1"), "price"] = np.nan
    spy = _Spy()
    out = _bt(spy, df, spec, data)
    fut = spy.futures[0]
    m = (fut["store_id"] == "S1") & (fut["product_id"] == "P1")
    assert fut.loc[m, "price"].isna().all() and fut.loc[~m, "price"].notna().all()
    assert out.attrs["availability"]["carried_unknown"]["price"] == int(m.sum())


@pytest.mark.parametrize("with_plan", [False, True])
def test_backtest_inference_parity(setup, cfg, with_plan):
    """Même information pour les jours prévus au backtest (origine o) et en production (données jusqu'à o)."""
    from src.inference.predict import _future_frame
    data, spec, _ = setup
    fut0, _ = _spy_future(data, spec)
    plan = _plan(fut0, ORIGIN) if with_plan else None
    bt, _ = _spy_future(data, spec, **({"scenario": "plan", "plan": plan} if with_plan else {}))
    hist = data.df[data.df["date"] <= ORIGIN].drop(columns=["_eval_target", "split"], errors="ignore")
    inf = _future_frame(hist, 7, plan.drop(columns="known_since") if with_plan else None, cfg, [])
    key = ["date", "store_id", "product_id"]
    m = bt.merge(inf, on=key, suffixes=("_bt", "_inf"), validate="one_to_one")
    assert len(m) == len(bt)
    for c in ("price", "on_promo"):
        np.testing.assert_array_equal(m[f"{c}_bt"].to_numpy(float), m[f"{c}_inf"].to_numpy(float))


def test_gbm_fit_reproducible(setup):
    from src.models.global_gbm import GlobalGBMForecaster
    data, spec, model = setup
    other = GlobalGBMForecaster(spec, {"params": {"n_estimators": 40, "num_leaves": 7}}, inner_holdout_days=28)
    other.fit(data.period("train"))
    np.testing.assert_array_equal(_bt(model, data.df, spec, data)["y_pred"].to_numpy(),
                                  _bt(other, data.df, spec, data)["y_pred"].to_numpy())


def test_legacy_gbm_keeps_its_carried_rule(setup):
    """Modèle enregistré avant L02 (sans `carried`) : règle de son entraînement, colonnes inchangées."""
    import copy
    data, spec, model = setup
    old = copy.deepcopy(model)
    del old.carried
    assert old._carried_cols() == [c for c in spec.carried_forward if c in spec.known_future]
    assert "price" in model._carried_cols() and "price_t_rel" not in model.columns


# --- Protocole temporel -----------------------------------------------------------------------------------

@pytest.mark.parametrize("n,sel,cal", [(2, 2, 0), (3, 2, 1), (9, 6, 3), (13, 9, 4)])
def test_split_origins_blocks(n, sel, cal):
    from src.evaluation.protocol import split_origins
    o = list(pd.date_range("2023-09-01", periods=n, freq="7D"))
    b = split_origins(list(reversed(o)))
    assert len(b["selection"]) == sel and len(b["calibration"]) == cal
    assert b["selection"] + b["calibration"] == o                       # chronologique, sans tirage
    if cal:
        assert max(b["selection"]) < min(b["calibration"]) and b["calibration_status"] == "évalué"
    else:
        assert "non évalué" in b["calibration_status"]
    assert split_origins(o) == b                                        # reproductible


@pytest.mark.parametrize("n", [0, 1])
def test_too_short_history_not_evaluated(n):
    from src.evaluation.protocol import ProtocolError, split_origins
    with pytest.raises(ProtocolError, match="non évalué"):
        split_origins(list(pd.date_range("2023-09-01", periods=n, freq="7D")))


def test_protocol_fingerprint_reproducible():
    from src.evaluation.protocol import describe, split_origins
    o = list(pd.date_range("2023-09-01", periods=9, freq="7D"))
    bnd = {"train": (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-08-31")),
           "validation": (pd.Timestamp("2023-09-01"), pd.Timestamp("2023-10-31"))}
    a, b = describe(split_origins(o), bnd, 7, 7, 28, "sans_plan"), describe(split_origins(o), bnd, 7, 7, 28, "sans_plan")
    assert a == b and len(a["sha256"]) == 64
    assert describe(split_origins(o), bnd, 7, 7, 56, "sans_plan")["sha256"] != a["sha256"]


def test_long_horizon_windows_stay_in_period(setup):
    from src.models.baselines import NaiveForecaster
    data, spec, _ = setup
    from src.evaluation.backtest import backtest
    v_end = data.boundaries["validation"][1]
    o = [v_end - pd.Timedelta(days=10)]
    p = backtest(NaiveForecaster(spec), data.df, o, 14, v_end, spec)
    assert p["h"].max() == 10 and p["date"].max() == v_end              # tronqué à la période, jamais le test


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from conftest import build_env
    from src.evaluation.report import evaluate_test
    from src.models import train as train_mod
    calls = []
    orig = train_mod.load_sales

    def spy(*a, **k):
        calls.append(tuple(k.get("splits", ("train", "validation", "test"))))
        return orig(*a, **k)
    train_mod.load_sales = spy
    try:
        cfg = build_env(tmp_path_factory.mktemp("l02run"))
        run_dir = train_mod.run_training(cfg, models=["naive", "seasonal_naive", "weekday_mean"])
    finally:
        train_mod.load_sales = orig
    out_dir = evaluate_test(cfg, run_dir.name)
    return cfg, run_dir, out_dir, calls


def test_training_never_loads_test(trained):
    _, _, _, calls = trained
    assert calls and all("test" not in c for c in calls)


def test_run_publishes_protocol_and_blocks(trained):
    import json
    from src.evaluation.metrics import summarize
    cfg, run_dir, out_dir, _ = trained
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    pr = run["protocol"]
    assert pr["information_scenario"] == "sans_plan" and len(pr["sha256"]) == 64
    sel, cal = pr["selection_origins"], pr["calibration_origins"]
    assert sel and cal and max(sel) < min(cal) and sel + cal == run["validation_origins"]
    assert set(pr["settings_provenance"]) >= {"selection.reference_margin", "global_gbm.SCALING"}
    assert run["availability"]["scenario"] == "sans_plan" and run["availability"]["planned_default_zero"]["on_promo"] > 0
    vp = pd.read_csv(run_dir / "validation_predictions.csv", parse_dates=["date", "origin"])
    assert set(vp["block"]) == {"selection", "etalonnage"}
    vm = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    for name, r in vm.items():                                           # la sélection ne lit que son bloc
        s = vp[(vp["model"] == name) & (vp["block"] == "selection")]
        assert r["overall"]["WAPE"] == pytest.approx(summarize(s, run["mase_scales"])["WAPE"])
    q = json.loads((run_dir / "quantiles.json").read_text(encoding="utf-8"))
    assert "bloc d'étalonnage" in q["source"]


def test_final_test_disjoint_from_validation(trained):
    import json
    cfg, run_dir, out_dir, _ = trained
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    vp = pd.read_csv(run_dir / "validation_predictions.csv", parse_dates=["date", "origin"])
    tp = pd.read_csv(out_dir / "test_predictions.csv", parse_dates=["date", "origin"])
    v_end = pd.Timestamp(run["periods"]["validation"][1])
    assert vp["date"].max() <= v_end < tp["date"].min()
    assert set(vp["origin"]).isdisjoint(set(tp["origin"]))
    m = json.loads((out_dir / "metrics_test.json").read_text(encoding="utf-8"))
    assert m["information_scenario"] == "sans_plan"


def test_check_disjoint_guard():
    from src.evaluation.protocol import ProtocolError, check_disjoint
    pr = {"selection_origins": ["2023-09-03"], "calibration_origins": ["2023-09-03"],
          "periods": {"validation": ["2023-09-01", "2023-10-31"]}}
    with pytest.raises(ProtocolError):
        check_disjoint(pr, [pd.Timestamp("2023-10-31")], 7)
    pr["calibration_origins"] = ["2023-09-10"]
    with pytest.raises(ProtocolError):
        check_disjoint(pr, [pd.Timestamp("2023-10-20")], 7)
    check_disjoint(pr, [pd.Timestamp("2023-10-31")], 7)


def _short_env(root, val_days):
    from src.config import load_config
    from src.data.load import import_sources
    from conftest import write_config
    df = make_panel()
    (root / "original").mkdir(parents=True, exist_ok=True)
    v0 = pd.Timestamp("2023-09-01")
    v1 = v0 + pd.Timedelta(days=val_days - 1)
    for split, (a, b) in {"train": ("2023-01-01", "2023-08-31"), "validation": (v0, v1),
                          "test": (v1 + pd.Timedelta(days=1), pd.Timestamp("2023-12-31"))}.items():
        part = df[(df["date"] >= pd.Timestamp(a)) & (df["date"] <= pd.Timestamp(b))]
        part.assign(date=part["date"].dt.strftime("%Y-%m-%d")).to_csv(root / "original" / f"{split}.csv", index=False)
    cfg = load_config(write_config(root))
    import_sources(cfg)
    return cfg


def test_short_validation_abstains_from_calibration(tmp_path):
    import json
    from src.models.train import run_training
    run_dir = run_training(_short_env(tmp_path, 9), models=["naive", "seasonal_naive"])
    q = json.loads((run_dir / "quantiles.json").read_text(encoding="utf-8"))
    assert q["day"] is None and q["week"] is None and "non évalué" in q["status"]
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["protocol"]["calibration_origins"] == [] and len(run["protocol"]["selection_origins"]) == 2


def test_too_short_validation_refused(tmp_path):
    from src.evaluation.protocol import ProtocolError
    from src.models.train import run_training
    with pytest.raises(ProtocolError, match="non évalué"):
        run_training(_short_env(tmp_path, 5), models=["naive"])


def test_final_seeds_unreachable_from_dev_scripts():
    """Jeu final scellé : aucun script de banc ou de sonde (hors générateur) ne cite ses graines."""
    import sys
    from pathlib import Path
    perf = Path(__file__).resolve().parents[1] / "performance"
    sys.path.insert(0, str(perf))
    import m04_synth
    scripts = [p for p in sorted(perf.glob("*.py")) if p.name != "m04_synth.py"]
    assert any(p.name.startswith("probe_m04") for p in scripts)
    for p in scripts:
        src = p.read_text(encoding="utf-8")
        assert "FINAL_SEEDS" not in src, p.name
        assert not [s for s in m04_synth.FINAL_SEEDS if str(s) in src], p.name


@known_defect("ML-01", "réglages hérités décidés sur le test ou un jeu externe (provenance publiée, re-décision L06/L07)")
def test_no_inherited_setting_decided_on_test():
    from src.evaluation.protocol import SETTINGS_PROVENANCE
    assert not [k for k, v in SETTINGS_PROVENANCE.items() if "test" in v["provenance"] or "externe" in v["provenance"]]
