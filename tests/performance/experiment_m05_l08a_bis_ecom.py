"""M05-L08-A-BIS §6 : diagnostic e-commerce (PROTOCOLE_L08_A_BIS.md §6), moteur simplifié, données de développement.

Scénarios réalisés :
- E2 : promotions exceptionnelles non annoncées (entreprise « ecommerce » telle que définie depuis L07) ;
- E0 : mêmes tirages, sans promotion (`m05_sim_companies.build(..., promotions=False)`).
Scénarios E1 (promotions annoncées à l'origine) et E3 (calendrier incomplet ou modifié) : **reportés** (aucun plan de
promotions n'existe dans le simulateur ni dans la chaîne ; les construire dépasse le budget du lot). D3 n'est donc
pas évaluée ; aucun critère n'est abaissé.

Stratégies : repli F0 seul, H_F0_pas1 (Horizon + repli, pas d'une unité déclaré, addendum L08-A §12). Mesures :
satisfaction, cycles sans rupture (service par cycle), fiabilité des cycles après une décision A, ventes perdues /
attente, stock moyen et maximal, coûts, besoins sans réponse, décisions exécutées ; par profil (promotions, corrélé,
régulier). Un gain du repli n'est jamais attribué à Horizon.

Critères pré-enregistrés (§6) : D1 = E0 : fiabilité des cycles A ≥ τ − 5 pts (au moins 20 cycles) ; D2 = E2 : < τ − 5.
Graines : 50589 (diagnostic), 50590 (vérification de D1 et D2).

    python -X utf8 tests/performance/experiment_m05_l08a_bis_ecom.py --seed 50589 [--days 210] [--save]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "performance"), str(ROOT)]

import experiment_m05_l07 as X7  # noqa: E402
import experiment_m05_l08a as X  # noqa: E402
import m05_sim_companies as CO  # noqa: E402
from src.inventory import sim_metrics as M  # noqa: E402
from src.inventory import simulate as S  # noqa: E402

SEEDS = (50589, 50590)
TAU = 0.90
VARIANTS = ("repli_F0", "H_F0_pas1")
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a_bis"


def env_for(seed: int, days: int, promotions: bool):
    env = CO.build("ecommerce", seed, promotions=promotions)
    if days < env.n_days:
        env.n_days = days
        for s in env.series:
            for a in ("demand", "store_open", "delivery_open", "lead", "partial_share", "remainder_delay",
                      "cancel_remainder", "shrink"):
                v = getattr(s, a)
                if v is not None:
                    setattr(s, a, v[:days])
    return env


def a_cycles(res, env, keys=None) -> dict:
    """Fiabilité des cycles après une commande A exécutée (toutes tranches d'effectif réunies), éventuellement
    restreinte à des séries : même calcul que L07-L08-A (`experiment_m05_l07.cycles_after_A`)."""
    from types import SimpleNamespace
    r = res
    if keys is not None:
        r = SimpleNamespace(decisions=res.decisions[res.decisions["key"].isin(keys)], lines=res.lines, days=res.days)
    b = X7.cycles_after_A(r, env)
    num = sum(v["numerateur"] for v in b.values())
    den = sum(v["denominateur"] for v in b.values())
    return M.ratio(num, den, unit="part des cycles sans rupture après une commande A", reason_if_none="aucun_cycle")


def run(seed: int, days: int, scenario: str) -> dict:
    out = {}
    for name in VARIANTS:
        env = env_for(seed, days, promotions=(scenario == "E2"))
        if "pas1" in name:
            env.constraints = {**env.constraints, "order_multiple": 1}
        dec = X.make(env, name)
        t0 = time.time()
        res = S.run(env, dec, eval_start=CO.BURN_IN)
        chain = X7.chain_log(dec) if name.startswith("H") else None
        needs = M.order_needs(env, res, review=env.labels["revision"])
        blk = {"duree_s": round(time.time() - t0, 1), "conservation": len(res.conservation),
               "metriques": X7.metrics_block(env, res), "couts": M.costs(res.days, res.lines, env.costs),
               "comptes": X.counts(res, chain if chain is not None else X7.chain_log(dec)),
               "besoins": M.needs_summary(needs, chain if chain is not None and len(chain) else None)}
        if chain is not None:
            blk["fiabilite_A_cycles"] = a_cycles(res, env)
        prof = {}
        for pf in sorted({s.labels.get("profil") for s in env.series}):
            keys = [s.key for s in env.series if s.labels.get("profil") == pf]
            nd = needs[needs["key"].isin(keys)]
            ch = chain[chain["key"].isin(keys)] if chain is not None and len(chain) else None
            prof[pf] = {"series": len(keys), "metriques": X7.metrics_block(env, res, keys),
                        "besoins": M.needs_summary(nd, ch)}
            if chain is not None:
                prof[pf]["fiabilite_A_cycles"] = a_cycles(res, env, keys)
        blk["par_profil"] = prof
        out[name] = blk
        print(f"{seed} {scenario} {name}: {blk['duree_s']} s", flush=True)
    return out


def verdicts(res: dict) -> dict:
    """D1 / D2 sur la fiabilité des cycles après une décision A de H_F0_pas1 (au moins 20 cycles)."""
    def cyc(scn):
        f = res[scn]["H_F0_pas1"].get("fiabilite_A_cycles") or {}
        return f.get("valeur"), f.get("denominateur")
    v0, n0 = cyc("E0")
    v2, n2 = cyc("E2")
    lim = TAU - 0.05
    d1 = None if v0 is None or (n0 or 0) < 20 else bool(v0 >= lim)
    d2 = None if v2 is None or (n2 or 0) < 20 else bool(v2 < lim)
    return {"seuil": lim, "E0": {"fiabilite": v0, "cycles": n0}, "E2": {"fiabilite": v2, "cycles": n2},
            "D1_E0_fiable": d1, "D2_E2_non_fiable": d2, "D3": "non évaluée (E1 reporté)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, choices=SEEDS)
    ap.add_argument("--days", type=int, default=CO.N_SIM)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    X7.ram_guard()
    res = {scn: run(a.seed, a.days, scn) for scn in ("E0", "E2")}
    out = {"protocole": "docs/module_05/PROTOCOLE_L08_A_BIS.md §6", "graine": a.seed, "jours": a.days,
           "role": "diagnostic" if a.seed == 50589 else "verification", "scenarios": res,
           "reportes": {"E1": "plan de promotions annoncé absent du simulateur et de la chaîne",
                        "E3": "idem (calendrier de promotions incomplet ou modifié)"},
           "criteres": verdicts(res)}
    print(json.dumps(out["criteres"], ensure_ascii=False))
    if a.save:
        X7.save(OUT / str(a.seed) / "ecommerce_E0_E2.json", out)


if __name__ == "__main__":
    main()
