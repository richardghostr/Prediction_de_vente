"""M05-L08-A — audit causal (STK-14) et comparaisons pré-enregistrées (`PROTOCOLE_L08_A.md`).

Usage (un processus lourd à la fois, un processus par entreprise) :

    python -X utf8 tests/performance/experiment_m05_l08a.py campagne --seed 50583 --company ecommerce \\
        --tag avant --variants repli_F0,H_F0
    python -X utf8 tests/performance/experiment_m05_l08a.py synthese --seed 50583

Variantes : `repli_Fk` (secours seul) ; `H_Fk` (Horizon + secours Fk) ; suffixes `_humain` (humain simulé), `_R15`
(règle de censure alternative), `_P1` (durée de vie déclarée et plafond de péremption). Fk : F0 hebdomadaire
(référence L07), F1 quotidien, F2 sur risque.
Sorties : `docs/module_05/benchmark/l08a/<graine>/<tag>_<entreprise>.json`.
Graines : `PROTOCOLE_L08_A.md` §2 (aucune graine de sélection ni finale).
"""
from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "performance"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import experiment_m05_l07 as X7  # noqa: E402
import m05_sim_companies as CO  # noqa: E402
from src.inventory import eligibility as E  # noqa: E402
from src.inventory import protection as PR  # noqa: E402
from src.inventory import sim_deciders as D  # noqa: E402
from src.inventory import sim_metrics as M  # noqa: E402
from src.inventory import simulate as S  # noqa: E402
from src.inventory.policies import rules as RU  # noqa: E402

PROTOCOL = "docs/module_05/PROTOCOLE_L08_A.md"
SEEDS = {"mise_au_point": (50584,), "ajustement": (50583,), "verification": (50585,)}
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a"
LEVEL = 0.90
COMPANIES = ("ecommerce", "fournisseur_variable", "perissables", "supermarche", "reseau")
SHELF_LIFE_DECLARED = 6                        # « périssables » : durée de vie réelle 6 jours (variante P1)


def parse(name: str):
    parts = name.split("_")
    kind, fb = parts[0], parts[1]
    flags = set(parts[2:])
    if kind not in ("repli", "H") or fb not in ("F0", "F1", "F2") or not flags <= {"humain", "R15", "P1"}:
        raise SystemExit(f"Variante inconnue : {name}")
    return kind, fb, flags


def fallback(fb: str, flags):
    mode = {"F0": "hebdomadaire", "F1": getattr(D, "FB_DAILY", None), "F2": getattr(D, "FB_RISK", None)}[fb]
    if mode is None:
        raise SystemExit("Secours F1/F2 indisponibles dans ce code.")
    kw = {"shelf_cap": True} if "P1" in flags else {}
    return D.Fallback(mode=mode, **kw) if (mode != "hebdomadaire" or kw) else D.Fallback()


def make(env, name: str):
    kind, fb, flags = parse(name)
    if env.labels["revision"] == "periodique" and fb != "F0":
        raise SystemExit("F1/F2 : révision continue seulement (protocole §4).")
    f = fallback(fb, flags)
    if kind == "repli":
        return f
    kw = {"fallback": f}
    if "humain" in flags:
        kw["strategy"] = D.HORIZON_PLUS_HUMAN
    if "R15" in flags:
        kw["thresholds"] = PR.Thresholds(censure_rule="qualite_fenetres")
    if "P1" in flags:
        kw["shelf_cap"] = True
    if env.labels["revision"] == "periodique":
        pp = {"service_level": LEVEL, "review_days": 7, "review_anchor": str(env.start.date())}
        return D.HorizonDecider(RU.PERIODIC, pp, review=PR.PERIODIC, **kw)
    return D.HorizonDecider(RU.MIN_MAX, {"service_level": LEVEL, "unit": env.unit}, review=PR.CONTINUOUS, **kw)


def environment(company: str, seed: int, days, flags):
    env = X7.env_for(company, seed, days)
    if "P1" in flags:
        env.shelf_life_declared = SHELF_LIFE_DECLARED
        env.lots_known = True
    return env


def counts(res, chain) -> dict:
    d = res.decisions
    pos = d[d["quantity"] > 0] if len(d) else d
    out = {"commandes_executees": {str(k): int(v) for k, v in pos["source"].value_counts().items()} if len(pos) else {},
           "unites_executees": ({str(k): float(g["quantity"].sum()) for k, g in pos.groupby("source")}
                                if len(pos) else {})}
    if len(chain):
        a = chain[chain["d_chain_level"] == E.A]
        st = a["d_proposed_status"] if "d_proposed_status" in a else pd.Series(dtype=object)
        out["chaine"] = {
            "decisions": int(len(chain)),
            "A_commande_positive": int((st == "commande").sum()),
            "A_sans_commande": int((st != "commande").sum()),
            "A_commande_executable": int(((st == "commande") & a["executable"].astype(bool)).sum()),
            "B": int((chain["d_chain_level"] == E.B).sum()), "C": int((chain["d_chain_level"] == E.C).sum()),
            "part_intervention_humaine": M.ratio(int((chain["d_chain_level"] != E.A).sum()), len(chain),
                                                 unit="part des décisions de la chaîne non A (B ou C)")}
    return out


def fallback_block(decider) -> dict:
    fb = decider if isinstance(decider, D.Fallback) else getattr(decider, "fallback", None)
    alerts = getattr(fb, "alerts", []) if fb is not None else []
    trig = getattr(fb, "triggers", {}) if fb is not None else {}
    return {"alertes_revue_humaine": len(alerts),
            "motifs_alertes": dict(pd.Series([a["reason"] for a in alerts]).value_counts()) if alerts else {},
            "declenchements": dict(trig)}


def newly_a_r15(res, chain, env) -> dict:
    """Décisions A sous la règle R15 alors que la référence aurait donné B `censure_partielle` ; cycles réalisés des
    commandes A correspondantes (protocole §6)."""
    if not len(chain) or "d_censure_ref_B" not in chain:
        return {}
    newly = chain[(chain["d_chain_level"] == E.A) & chain["d_censure_ref_B"].fillna(False).astype(bool)]
    keyset = set(zip(newly["day"], newly["key"]))
    d = res.decisions
    sub = S.SimResult(res.organization_id, res.days, res.lines,
                      d[[(a, b) in keyset for a, b in zip(d["day"], d["key"])]] if len(d) else d, [], {}, {})
    return {"decisions_nouvellement_A": int(len(newly)),
            "commandes_nouvellement_A": int(((newly["d_proposed_status"] == "commande")
                                             & newly["executable"].astype(bool)).sum()),
            "cycles": X7.cycles_after_A(sub, env)}


def campagne(company: str, seed: int, days, variants, tag: str) -> dict:
    X7.ram_guard()
    t_all = time.time()
    tracemalloc.start()
    base = X7.env_for(company, seed, days)
    review = base.labels["revision"]
    out = {"protocole": PROTOCOL, "graine": seed, "entreprise": company, "etiquette": tag, "revision": review,
           "mode": base.mode, "series": len(base.series), "jours": base.n_days,
           "fenetre_evaluation": [CO.BURN_IN, base.n_days], "strategies": {}}
    ref_exo = None
    for name in variants:
        kind, fb, flags = parse(name)
        env = environment(company, seed, days, flags)
        decider = make(env, name)
        t0 = time.time()
        res = S.run(env, decider, eval_start=CO.BURN_IN)
        el = time.time() - t0
        chain = X7.chain_log(decider) if kind == "H" else pd.DataFrame()
        exo = res.days[["key", "day", "demand", "open"]].reset_index(drop=True)
        ref_exo = exo if ref_exo is None else ref_exo
        needs = M.order_needs(env, res, review=review)
        blk = {"duree_s": round(el, 1), "ecarts_conservation": len(res.conservation),
               "exogene_identique": bool(exo.equals(ref_exo)), "metriques": X7.metrics_block(env, res),
               "couts": M.costs(res.days, res.lines, env.costs), "decisions": X7.decisions_block(res, chain),
               "comptes": counts(res, chain), "besoins": M.needs_summary(needs, chain if len(chain) else None),
               "secours": fallback_block(decider)}
        if kind == "H":
            blk["fiabilite_A_cycles"] = X7.cycles_after_A(res, env)
            blk["G1"] = X7.g1_block(chain)
            if "R15" in flags:
                blk["R15"] = newly_a_r15(res, chain, env)
        prof = {}
        for pf in sorted({s.labels.get("profil") for s in env.series}):
            keys = [s.key for s in env.series if s.labels.get("profil") == pf]
            nd = needs[needs["key"].isin(keys)]
            ch = chain[chain["key"].isin(keys)] if len(chain) else None
            prof[pf] = {"series": len(keys),
                        "satisfaction": X7.metrics_block(env, res, keys)["taux_satisfaction_quantites"],
                        "besoins": M.needs_summary(nd, ch if ch is not None and len(ch) else None)}
        blk["par_profil"] = prof
        out["strategies"][name] = blk
        print(f"{tag} {company} {name}: {el:.1f} s, conservation {len(res.conservation)}", flush=True)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["duree_totale_s"] = round(time.time() - t_all, 1)
    out["memoire_pic_python_mio"] = round(peak / 2 ** 20, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("campagne",))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--company", choices=COMPANIES, required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--tag", required=True, choices=("avant", "apres", "verification"))
    ap.add_argument("--days", type=int)
    ap.add_argument("--out", help="fichier de sortie (mise au point, hors dépôt)")
    a = ap.parse_args()
    if a.seed not in {s for v in SEEDS.values() for s in v}:
        raise SystemExit(f"Graine hors du protocole L08-A : {a.seed}.")
    res = campagne(a.company, a.seed, a.days, a.variants.split(","), a.tag)
    path = Path(a.out) if a.out else OUT / str(a.seed) / f"{a.tag}_{a.company}.json"
    X7.save(path, res)
    print("écrit :", path)


if __name__ == "__main__":
    main()
