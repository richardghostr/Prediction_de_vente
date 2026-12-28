"""M05-L08-A-BIS §7 (STK-21) : pourquoi « fournisseur variable » est entièrement C (`etalonnage_heterogene`) ?

Diagnostic (graine 50591, moteur simplifié, H_F0) par contrefactuels sur la MÊME entreprise et les mêmes tirages de
demande :
- V : délais réels variables (3 à 9 jours) et historique de 26 délais variables (tel que défini depuis L07) ;
- V_fixe : délai réel et historique fixés à 5 jours (seule la variabilité du délai change) ;
- V_hist_fixe : délais réels variables mais historique déclaré fixe (variation non connue à la décision).
Publié par variante : niveaux, motifs principaux, délais exclus (commandes non reçues ou reportées, biais « reçues
seulement »), G1 (mélange des délais connus à t), effectifs de contrôle, couverture par série dans le groupe (écart
au groupe). Aucune hypothèse n'est adoptée ici : une hypothèse nouvelle serait pré-enregistrée avant mesure.

    python -X utf8 tests/performance/experiment_m05_l08a_bis_stk21.py [--days 84] [--save]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "performance"), str(ROOT)]

import experiment_m05_l07 as X7  # noqa: E402
import experiment_m05_l08a as X  # noqa: E402
from src.inventory import simulate as S  # noqa: E402

SEED = 50591
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a_bis" / str(SEED) / "stk21_fournisseur_variable.json"


def variant(name: str, days: int):
    env = X7.env_for("fournisseur_variable", SEED, days)
    if name in ("V_fixe",):
        for s in env.series:
            s.lead = np.full(len(s.lead), 5)
            s.history_leads = [5] * len(s.history_leads or [])
    elif name == "V_hist_fixe":
        for s in env.series:
            s.history_leads = [5] * len(s.history_leads or [])
    return env


def _coverage_by_series(dec) -> dict:
    """Couverture observée en contrôle par série (dernière table de la plus courte durée), à partir des fenêtres de
    contrôle du décideur : part des fenêtres où la demande cumulée ≤ cible étalonnée de groupe (lecture seule)."""
    ctx = getattr(dec, "_ctx", {}) or {}
    w = (ctx.get("windows") or {})
    if not w:
        return {}
    d = min(w)
    win = w[d]
    if win is None or not len(win):
        return {}
    cols = [c for c in ("series_key", "y_true", "y_pred") if c in win.columns]
    if len(cols) < 3:
        return {"colonnes": list(win.columns)}
    g = win.assign(err=win["y_true"] - win["y_pred"]).groupby("series_key")["err"]
    return {"duree": int(d), "par_serie": {k: {"n": int(v.size), "erreur_moyenne": float(v.mean()),
                                               "erreur_ecart_type": float(v.std(ddof=1)) if v.size > 1 else None}
                                           for k, v in g}}


def run(name: str, days: int) -> dict:
    env = variant(name, days)
    dec = X.make(env, "H_F0")
    t0 = time.time()
    res = S.run(env, dec, eval_start=0)
    ch = X7.chain_log(dec)
    out = {"duree_s": round(time.time() - t0, 1), "decisions_chaine": int(len(ch)),
           "niveaux": ch["d_chain_level"].value_counts().to_dict() if len(ch) else {},
           "motifs": ch["d_primary"].value_counts().to_dict() if len(ch) else {},
           "leads_exclus_total": int(pd.to_numeric(ch.get("d_leads_exclus"), errors="coerce").fillna(0).sum())
           if len(ch) else 0,
           "g1": int(ch["d_g1"].astype(bool).sum()) if "d_g1" in ch else 0,
           "durees_distinctes": ch["d_durations"].value_counts().to_dict() if "d_durations" in ch else {},
           "portee": ch["d_scope"].value_counts(dropna=False).astype(int).rename(str).to_dict()
           if "d_scope" in ch else {},
           "effectif_controle": pd.to_numeric(ch["d_control_n"], errors="coerce").describe().round(1)
           .where(lambda v: v.notna(), None).to_dict() if "d_control_n" in ch else {},
           "erreurs_etalonnage": _coverage_by_series(dec),
           "conservation": len(res.conservation)}
    print(f"{name}: {out['niveaux']} {out['duree_s']} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=84)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    X7.ram_guard()
    out = {"protocole": "docs/module_05/PROTOCOLE_L08_A_BIS.md §7", "graine": SEED, "jours": a.days,
           "variantes": {n: run(n, a.days) for n in ("V", "V_fixe", "V_hist_fixe")}}
    if a.save:
        X7.save(OUT, out)


if __name__ == "__main__":
    main()
