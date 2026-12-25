"""Sonde M04-L02 : scénario d'information (ML-02) et protocole temporel, données synthétiques de développement.

Pour les deux entreprises du banc L00 (graine de développement, jamais les graines du jeu final) :

1. **Validation** : chaque candidat appris sur le train, backtest de validation dans les scénarios
   `sans_plan` (ce que fait la production sans plan) et `oracle` (promotions réellement observées, ancien
   comportement du backtest). Un modèle qui n'utilise aucune variable planifiable donne les mêmes
   prévisions dans les deux scénarios (vérifié sur un modèle, puis réutilisé).
2. **Sélection avant / après** : règle du moteur (`train.select_model`, configuration `configs/pipeline.yaml`)
   appliquée (a) comme avant L02 — toutes les origines, scénario oracle — et (b) comme après L02 — bloc de
   sélection, scénario sans plan.
3. **Test de développement** (période de test de la graine de développement, déjà lue en L00 ; le jeu final
   reste scellé) : modèles ré-entraînés sur train + validation ; métriques sans plan, oracle et « plan exact
   connu à l'origine » (scénario `plan`, `known_since` = origine), qui doit égaler l'oracle.
4. **Reproductibilité** : découpage des origines et empreinte du protocole recalculés ; LightGBM appris deux
   fois avec la même graine → prévisions identiques.

Aucun réglage n'est modifié ; aucune amélioration n'est recherchée.

    python -X utf8 tests/performance/probe_m04_l02_scenario.py [--quick] [--save f.json]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_m04_reference import MIN_FREE_GIB, MODELS, free_gib, load, make, peak_rss_mib, spec_for  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data.split import rolling_origins  # noqa: E402
from src.evaluation import protocol as proto  # noqa: E402
from src.evaluation.backtest import backtest  # noqa: E402
from src.evaluation.metrics import mase_scales, summarize  # noqa: E402
from src.models.registry import uses_known_future  # noqa: E402
from src.models.train import select_model  # noqa: E402
from src.utils.jsonsafe import dumps_strict  # noqa: E402

KEEP = ("n", "WAPE", "weekly_WAPE", "bias_pct", "MASE")


def _m(p, scales):
    s = summarize(p, scales)
    return {k: (None if s.get(k) is None or (isinstance(s[k], float) and not np.isfinite(s[k])) else
                round(float(s[k]), 4) if k != "n" else int(s[k])) for k in KEEP}


def _plan_from_truth(df, origins, horizon):
    """Plan exact (promotions réelles) connu à chaque origine : une ligne par jour prévu et par origine."""
    parts = []
    for o in origins:
        w = df[(df["date"] > o) & (df["date"] <= o + pd.Timedelta(days=horizon))]
        parts.append(w[["date", "store_id", "product_id", "on_promo"]].assign(known_since=o))
    return parts


def company(name: str, quick: bool) -> dict:
    df, _, sp = load(name, quick)
    spec = spec_for(sp)
    (_, tr1), (v0, v1), (t0, t1) = sp["train"], sp["validation"], sp["test"]
    train, trval = df[df["date"] <= tr1], df[df["date"] <= v1]
    v_orig, t_orig = rolling_origins(v0, v1, 7), rolling_origins(t0, t1, 7)
    blocks = proto.split_origins(v_orig)
    sel = set(blocks["selection"])
    scales = mase_scales(train, spec.series_cols, spec.date_col, spec.target)
    scales_t = mase_scales(trval, spec.series_cols, spec.date_col, spec.target)
    out = {"profile": sp["profile"], "validation_origins": len(v_orig),
           "selection_origins": len(blocks["selection"]), "calibration_origins": len(blocks["calibration"]),
           "test_origins": len(t_orig), "models": {}}
    before, after = {}, {}
    for m_name in MODELS:
        t = time.perf_counter()
        model = make(m_name, spec, sp).fit(train)
        uses = uses_known_future(model)
        p_np = backtest(model, trval, v_orig, 7, v1, spec, scenario="sans_plan")
        p_or = backtest(model, trval, v_orig, 7, v1, spec, scenario="oracle") if uses or m_name == "naive" else p_np
        if m_name == "naive":
            assert np.array_equal(p_np["y_pred"].to_numpy(), p_or["y_pred"].to_numpy()), "naive dépend du scénario"
        before[m_name] = {"overall": summarize(p_or, scales)}                       # protocole L01
        after[m_name] = {"overall": summarize(p_np[p_np["origin"].isin(sel)], scales)}  # protocole L02
        rec = {"uses_known_future": bool(uses),
               "validation": {"oracle_all_origins": _m(p_or, scales),
                              "sans_plan_selection_block": _m(p_np[p_np["origin"].isin(sel)], scales),
                              "sans_plan_all_origins": _m(p_np, scales)}}
        m2 = model.refit(trval)
        pt = backtest(m2, df, t_orig, 7, t1, spec, scenario="sans_plan")
        rec["test_dev"] = {"sans_plan": _m(pt, scales_t)}
        if uses:
            po = backtest(m2, df, t_orig, 7, t1, spec, scenario="oracle")
            rec["test_dev"]["oracle"] = _m(po, scales_t)
            plans = _plan_from_truth(df, t_orig, 7)
            pp = pd.concat([backtest(m2, df, [o], 7, t1, spec, scenario="plan", plan=pl)
                            for o, pl in zip(t_orig, plans)], ignore_index=True)
            rec["test_dev"]["plan_exact_connu_a_l_origine"] = _m(pp, scales_t)
            rec["plan_equals_oracle"] = bool(np.allclose(pp["y_pred"].to_numpy(), po["y_pred"].to_numpy()))
            on = (po["on_promo"].fillna(0) > 0)
            if on.any():
                rec["test_dev"]["promo_days"] = {"share_rows": round(float(on.mean()), 4),
                                                 "sans_plan": _m(pt[on.to_numpy()], scales_t),
                                                 "oracle": _m(po[on.to_numpy()], scales_t)}
        if m_name == "lightgbm":
            again = make(m_name, spec, sp).fit(train)
            q = backtest(again, trval, v_orig, 7, v1, spec, scenario="sans_plan")
            rec["reproducible_fit_and_predictions"] = bool(np.array_equal(q["y_pred"].to_numpy(),
                                                                          p_np["y_pred"].to_numpy()))
        rec["seconds"] = round(time.perf_counter() - t, 1)
        out["models"][m_name] = rec
        print(f"{name:5s} {m_name:15s} {rec['seconds']:7.1f} s", flush=True)
    cfg = load_config(ROOT / "configs" / "pipeline.yaml")
    sb, sa = select_model(before, cfg), select_model(after, cfg)
    out["selection"] = {"avant_L02 (oracle, toutes origines)": {"selected": sb["selected"], "reason": sb["reason"]},
                        "apres_L02 (sans plan, bloc de sélection)": {"selected": sa["selected"], "reason": sa["reason"]}}
    bnd = {"train": sp["train"], "validation": sp["validation"]}
    d1 = proto.describe(proto.split_origins(v_orig), bnd, 7, 7, 56, "sans_plan")
    d2 = proto.describe(proto.split_origins(list(reversed(v_orig))), bnd, 7, 7, 56, "sans_plan")
    out["protocol_reproducible"] = d1["sha256"] == d2["sha256"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="une série par profil (contrôle rapide)")
    ap.add_argument("--save", type=Path)
    a = ap.parse_args(argv)
    if free_gib() < MIN_FREE_GIB:
        print(f"Mémoire libre insuffisante (< {MIN_FREE_GIB} Gio) : sonde non lancée.")
        return 2
    t = time.perf_counter()
    res = {"probe": "M04-L02 scénario d'information et protocole", "seed": "DEV_SEED (développement)",
           "quick": a.quick, "companies": {c: company(c, a.quick) for c in ("long", "court")}}
    res["seconds"] = round(time.perf_counter() - t, 1)
    res["peak_rss_mib"] = peak_rss_mib()
    text = dumps_strict(res, indent=2)
    if a.save:
        a.save.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
