"""Sonde M05-L00 : que vaut « le stock conseillé couvre la semaine 9 fois sur 10 » pour UN produit ?

Caractérisation seulement, aucun moteur nouveau. Le stock conseillé (`stock_90`) est le quantile 90 % de la table
hebdomadaire `quantiles.json["week"]`. Cette table est étalonnée sur TOUTES les séries d'un espace mises en commun
(`src/models/uncertainty.py`, méthode RATIO_V2). La sonde reproduit ce calcul sur des entreprises synthétiques
mélangeant des profils de produits. La prévision est la vraie moyenne de la demande (cas le plus favorable : aucune
erreur de modèle). On mesure la couverture du quantile 90 % sur des semaines de contrôle tirées indépendamment
de l'étalonnage, globalement et par profil.

Données synthétiques, graine fixe 50501 (plage de développement M05, distincte des graines finales et de vérification M04). Aucun entraînement.

    python -X utf8 tests/performance/sonde_m05_l00_couverture.py \
        [--out docs/module_05/benchmark/m05_l00_couverture.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import uncertainty  # noqa: E402

SEED = 50501
N_CAL, N_TEST = 26, 26          # origines hebdomadaires d'étalonnage puis de contrôle (indépendantes)

# profil -> (nombre de séries, générateur de la demande journalière, moyenne journalière vraie)
PROFILES = {
    "reguliere": (40, lambda r, n: r.poisson(20.0, n), 20.0),
    "faible_volume": (30, lambda r, n: r.poisson(0.5, n), 0.5),
    # commandes rares et grosses (grossiste, détaillant) : 3 % des jours, 40 unités
    "commandes_rares": (20, lambda r, n: (r.random(n) < 0.03) * 40, 0.03 * 40),
    # série prévue à 0 par Z1 (56 jours sans vente observés) qui recommande : réassort de 30 unités 1 semaine sur 10
    "z1_reprise": (10, lambda r, n: ((r.random(n) < 0.1 / 7) * 30), None),
}


def panel(rng: np.random.Generator, origins: range) -> pd.DataFrame:
    rows = []
    for prof, (k, gen, mu) in PROFILES.items():
        for s in range(k):
            for o in origins:
                y = gen(rng, 7).astype(float)
                pred = 0.0 if mu is None else mu
                for h in range(1, 8):
                    rows.append((f"{prof}#{s}", prof, pd.Timestamp("2026-01-04") + pd.Timedelta(weeks=o), h,
                                 y[h - 1], pred))
    return pd.DataFrame(rows, columns=["series_key", "profile", "origin", "h", "y_true", "y_pred"])


def run() -> dict:
    rng = np.random.default_rng(SEED)
    cal = panel(rng, range(N_CAL))
    test = panel(rng, range(N_CAL, N_CAL + N_TEST))
    tables = uncertainty.fit_tables(cal, source="sonde M05-L00")
    wk = uncertainty.weekly(test).merge(test[["series_key", "profile"]].drop_duplicates(), on="series_key")
    q90 = uncertainty.quantile(tables["week"], wk["y_pred"].to_numpy(float), 0.9)
    wk = wk.assign(q90=q90, ok=wk["y_true"].to_numpy(float) <= q90)
    out = {"seed": SEED, "origines_etalonnage": N_CAL, "origines_controle": N_TEST,
           "table_week_n": tables["week"]["n"], "table_week_zeros": tables["week"]["zeros"],
           "global": {"couverture_q90": round(float(wk["ok"].mean()), 4), "semaines": int(len(wk)),
                      "satisfaction_quantites": round(float(np.minimum(wk["y_true"], wk["q90"]).sum()
                                                            / wk["y_true"].sum()), 4)},
           "par_profil": {}}
    for prof, g in wk.groupby("profile", sort=False):
        miss = g.loc[~g["ok"], "y_true"] - g.loc[~g["ok"], "q90"]
        out["par_profil"][prof] = {
            "series": int(g["series_key"].nunique()), "semaines": int(len(g)),
            "stock_conseille_q90_median": round(float(g["q90"].median()), 3),
            "couverture_q90": round(float(g["ok"].mean()), 4),
            # taux de satisfaction des quantités : part des unités vendues qu'un stock égal au q90 aurait servies
            "satisfaction_quantites": (round(float(np.minimum(g["y_true"], g["q90"]).sum() / g["y_true"].sum()), 4)
                                       if g["y_true"].sum() > 0 else None),
            "demande_hebdo_moyenne": round(float(g["y_true"].mean()), 2),
            "unites_manquantes_moyennes_si_insuffisant": round(float(miss.mean()), 2) if len(miss) else 0.0}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    res = run()
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    print(txt)
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt + "\n", encoding="utf-8")
