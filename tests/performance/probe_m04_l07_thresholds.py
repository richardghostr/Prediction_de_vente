"""Sonde M04-L07 : requalification ciblée des seuils de repli et d'ETS (PROTOCOLE_L07 §6).

Lit les prévisions produites par `experiment_m04_l07.py produce` (bloc de SÉLECTION, développement) :

- seuil d'admissibilité ETS : sur les lignes où ETS (56 jours observés) s'est replié, ETS à 28 jours observés
  (seule alternative pré-enregistrée) est mesuré sur les mêmes lignes, entreprises « long » et « large » ;
- seuil du repli (7 jours observés sur 56) : nombre de lignes dont le niveau de repli repose sur 7 à 13 jours
  observés (les seules qu'un seuil à 14 changerait).

    python -X utf8 tests/performance/probe_m04_l07_thresholds.py --work DIR [--save f.json]
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiment_m04_l07 import HORIZON, load, metrics, selection_origins  # noqa: E402
from benchmark_m04_reference import make, peak_rss_mib, spec_for  # noqa: E402

KEYS = ["origin", "series_key", "h"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    from src.evaluation.backtest import backtest
    from src.models import baselines
    out = {"lot": "M04-L07", "probe": "seuils", "companies": {}}
    for c in ("long", "large"):
        with open(Path(a.work) / f"{c}.pkl", "rb") as fh:
            r = pickle.load(fh)
        e56 = r["preds"]["ets"]
        hit = e56[(e56["fallback_method"] != "modele") & e56["y_true"].notna()]
        df, _, sp = load(c)
        spec = spec_for(sp)
        baselines.ETS_MIN_OBSERVED = 28             # alternative pré-enregistrée, ce processus seulement
        try:
            model = make("ets", spec, sp).fit(df[df["date"] <= sp["train"][1]])
            e28 = backtest(model, df, selection_origins(sp), HORIZON, sp["validation"][1], spec)
        finally:
            baselines.ETS_MIN_OBSERVED = 56
        idx = pd.MultiIndex.from_frame(hit[KEYS])
        sub28 = e28[pd.MultiIndex.from_frame(e28[KEYS]).isin(idx)]
        both = sub28[sub28["y_pred"].notna()]
        ok = pd.MultiIndex.from_frame(both[KEYS])
        sub56 = hit[pd.MultiIndex.from_frame(hit[KEYS]).isin(ok)]
        # repli : niveau calculé sur n jours observés (source « moyenne de n jour(s) observé(s) »)
        levels = {}
        for name, p in r["preds"].items():
            src = p.loc[p["fallback_method"].isin(["historique_serie"]), "fallback_source"].dropna().astype(str)
            n = src.map(lambda s: int(g.group(1)) if (g := re.match(r"moyenne de (\d+) jour", s)) else None).dropna()
            levels[name] = {"rows": int(len(n)), "rows_7_to_13_days": int(((n >= 7) & (n < 14)).sum())}
        out["companies"][c] = {
            "ets56_fallback_rows": int(len(hit)),
            "ets56_fallback_motifs": {str(k): int(v) for k, v in hit["fallback_method"].value_counts().items()},
            "ets28_fitted_rows": int((sub28["fallback_method"] == "modele").sum()),
            "compared_rows": int(len(both)),
            "ets56_on_rows": metrics(sub56), "ets28_on_rows": metrics(both),
            "fallback_levels": levels}
    out["peak_rss_mib"] = peak_rss_mib()
    text = json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False)
    if a.save:
        Path(a.save).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
