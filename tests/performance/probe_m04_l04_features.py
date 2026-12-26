"""Sonde M04-L04 : effet du contrat de caractéristiques v2 sur la VALIDATION (horizon 7), données de développement.

Pour les deux entreprises du banc L00 (graine de développement ; jamais les graines du jeu final ; le test n'est pas
lu) : LightGBM avec les paramètres du moteur (`configs/pipeline.yaml`), appris sur le train, une fois avec les
caractéristiques v1 (avant L04 : `feature_version = 1`) et une fois avec la v2, puis backtest de validation en
scénario `sans_plan`. Contrôle de non-dégradation seulement : aucun réglage n'est modifié ni choisi d'après ces
chiffres ; la précision aux horizons > 7 n'est pas mesurée ici (L08).

    python -X utf8 tests/performance/probe_m04_l04_features.py [--quick] [--save f.json]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_m04_reference import MIN_FREE_GIB, free_gib, load, make, peak_rss_mib, spec_for  # noqa: E402
from src.data.split import rolling_origins  # noqa: E402
from src.evaluation.backtest import backtest  # noqa: E402
from src.evaluation.metrics import mase_scales, summarize  # noqa: E402
from src.utils.jsonsafe import dumps_strict  # noqa: E402

KEEP = ("n", "WAPE", "weekly_WAPE", "bias_pct", "MASE")


def _m(p, scales):
    s = summarize(p, scales)
    return {k: (None if s.get(k) is None or (isinstance(s[k], float) and not np.isfinite(s[k])) else
                round(float(s[k]), 4) if k != "n" else int(s[k])) for k in KEEP}


def company(name: str, quick: bool) -> dict:
    df, _, sp = load(name, quick)
    spec = spec_for(sp)
    (_, tr1), (v0, v1) = sp["train"], sp["validation"]
    train = df[df["date"] <= tr1]
    origins = rolling_origins(v0, v1, 7)
    scales = mase_scales(train, spec.series_cols, spec.date_col, spec.target)
    out = {"profile": sp["profile"], "validation_origins": len(origins), "versions": {}}
    for v in (1, 2):
        t = time.perf_counter()
        model = make("lightgbm", spec, sp)
        model.feature_version = v
        model.fit(train)
        fit_s = time.perf_counter() - t
        p = backtest(model, df, origins, spec.horizon, v1, spec)
        out["versions"][f"v{v}"] = {"validation_sans_plan": _m(p, scales), "fit_s": round(fit_s, 1),
                                    "best_iteration": model.best_iteration, "rows": model.info.get("rows"),
                                    "features": len(model.columns)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    if free_gib() < MIN_FREE_GIB:
        print(dumps_strict({"status": "non mesuré", "motif": "mémoire libre insuffisante"}))
        return 0
    doc = {"lot": "M04-L04", "horizon": 7, "scenario": "sans_plan", "split": "validation (développement)",
           "companies": {c: company(c, a.quick) for c in ("long", "court")}, "peak_rss_mib": peak_rss_mib()}
    text = dumps_strict(doc, indent=1)
    print(text)
    if a.save:
        Path(a.save).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
