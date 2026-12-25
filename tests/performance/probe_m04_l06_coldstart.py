"""Sonde réduite de démarrage à froid (M04-L06, décision L05) — données synthétiques de développement.

Entreprise réduite : 3 séries établies (profils stable, saison_tendance, promotions ; graine de développement), plus
trois séries « froides » qui existent à l'origine sans historique suffisant :

- `meme_produit_autre_magasin` : produit établi (profil stable) ouvert dans un nouveau magasin S9 ; 10 jours
  connus mais non observés avant l'origine ; vérité future tirée de la même loi que le produit établi ;
- `produit_nouveau` : produit inconnu ailleurs, 10 jours non observés avant l'origine ; vérité future Poisson(5) ;
- `donnees_insuffisantes` : produit inconnu ailleurs, 3 jours observés seulement avant l'origine (Poisson(8)) ;
  vérité future de même loi.

Chaque modèle candidat est appris sur le train (séries établies), puis le backtest est lancé à 4 origines du bloc
de sélection ; on publie, par cas : méthodes de repli, abstentions, erreur sur les lignes prévues (WAPE jour et
semaine). Aucun réglage n'en est tiré (seuils requalifiés en L07).

    python -X utf8 tests/performance/probe_m04_l06_coldstart.py [--save f.json]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import m04_synth  # noqa: E402
from benchmark_m04_reference import make, spec_for  # noqa: E402

MODELS = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm")
CASES = ("meme_produit_autre_magasin", "produit_nouveau", "donnees_insuffisantes")


def company():
    raw, truth = m04_synth.company(m04_synth.DEV_SEED, days=730, series_per_profile=1,
                                   profiles=("stable", "saison_tendance", "promotions"))
    df = m04_synth.engine_view(raw)
    sp = m04_synth.splits(raw)
    return df, truth, sp


def with_cold(df: pd.DataFrame, truth: dict, origin: pd.Timestamp, rng) -> tuple:
    """Ajoute les trois séries froides autour de `origin` (existence connue avant, vérité après)."""
    end = df["date"].max()
    after = pd.date_range(origin + pd.Timedelta(days=1), end)
    before10 = pd.date_range(origin - pd.Timedelta(days=9), origin)
    stable = next(k for k, v in truth.items() if v == "stable")
    s_store, s_prod = stable.split(" / ")
    week = lambda d: 1 + 0.35 * np.isin(d.dayofweek, (4, 5)) - 0.3 * (d.dayofweek == 6)  # noqa: E731
    rows = []

    def add(store, product, dates, q, case):
        rows.append(pd.DataFrame({"date": dates, "store_id": store, "product_id": product, "quantity": q,
                                  "price": 10.0, "on_promo": 0.0}))
        truth[f"{store} / {product}"] = case

    add("S9", s_prod, before10, np.nan, CASES[0])
    add("S9", s_prod, after, rng.poisson(40 * week(after)).astype(float), CASES[0])
    add(s_store, "PNEW", before10, np.nan, CASES[1])
    add(s_store, "PNEW", after, rng.poisson(5, len(after)).astype(float), CASES[1])
    q = np.full(len(before10), np.nan)
    q[-3:] = rng.poisson(8, 3)
    add(s_store, "PSHORT", before10, q, CASES[2])
    add(s_store, "PSHORT", after, rng.poisson(8, len(after)).astype(float), CASES[2])
    return pd.concat([df, *rows], ignore_index=True), truth


def main(argv=None):
    from src.data.split import rolling_origins
    from src.evaluation.backtest import backtest
    from src.evaluation.protocol import split_origins
    from src.utils.jsonsafe import dumps_strict
    ap = argparse.ArgumentParser()
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    df, truth, sp = company()
    spec = spec_for(sp)
    v0, v1 = sp["validation"]
    origins = split_origins(rolling_origins(v0, v1, 7), 7)["selection"][:4]
    train = df[df["date"] <= sp["train"][1]]
    out = {"lot": "M04-L06", "description": __doc__.split("\n\n")[0], "origins": [str(o.date()) for o in origins],
           "cases": {c: {} for c in CASES}}
    models = {m: make(m, spec, sp).fit(train) for m in MODELS}
    for i, o in enumerate(origins):
        panel, tr = with_cold(df, dict(truth), o, np.random.default_rng(1000 + i))
        for name, model in models.items():
            p = backtest(model, panel, [o], 7, v1, spec)
            p["case"] = p["series_key"].map(tr)
            for case in CASES:
                g = p[p["case"] == case]
                acc = out["cases"][case].setdefault(
                    name, {"rows": 0, "methods": {}, "abs_err": 0.0, "volume": 0.0, "predicted": 0})
                acc["rows"] += int(len(g))
                for k, v in g["fallback_method"].value_counts().items():
                    acc["methods"][k] = acc["methods"].get(k, 0) + int(v)
                ok = g[g["y_pred"].notna() & g["y_true"].notna()]
                acc["predicted"] += int(len(ok))
                acc["abs_err"] += float((ok["y_pred"] - ok["y_true"]).abs().sum())
                acc["volume"] += float(ok["y_true"].sum())
    for case in CASES:
        for name, acc in out["cases"][case].items():
            vol = acc.pop("volume")
            err = acc.pop("abs_err")
            acc["WAPE_lignes_prevues"] = round(err / vol, 4) if vol > 0 else None
            acc["abstentions"] = acc["methods"].get("abstention", 0)
    text = dumps_strict(out, indent=1)
    print(text)
    if a.save:
        Path(a.save).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
