"""M05-L09-A : vérification du transfert de H_F0 vers le véritable M04 (`docs/module_05/PROTOCOLE_TRANSFERT_L09.md`).

T0 = secours F0 seul ; T1 = H_F0, moteur simplifié ; T2 = H_F0, chaîne réelle M03 → M04 → M05 (sélection glissante
parmi les candidats sans état déployés) ; T2[m] = diagnostic, candidat imposé (cadence déclarée de 91 jours pour les
modèles à état). Même environnement, mêmes trajectoires exogènes. Graines de DÉVELOPPEMENT seulement.

    python -X utf8 tests/performance/transfer_m05_l09.py campagne
    python -X utf8 tests/performance/transfer_m05_l09.py unite --graine 50594 --configs T0,T1,T2 [--modele m] --out f
    python -X utf8 tests/performance/transfer_m05_l09.py mise-au-point --out <hors dépôt>   (50598, 30 jours)
    python -X utf8 tests/performance/transfer_m05_l09.py analyse
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "performance", ROOT / "tests" / "e2e"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PROTOCOL = "docs/module_05/PROTOCOLE_TRANSFERT_L09.md"
RUNNER = "tests/performance/transfer_m05_l09.py"
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l09" / "transfert"
COMPANY = "supermarche"
DAYS = 210
MEASURE_SEEDS = (50594, 50595, 50596)
MODEL_SEED = 50594
TUNING_SEED, TUNING_DAYS = 50598, 30
STATELESS = ("naive", "seasonal_naive", "weekday_mean", "ets")
STATEFUL = ("lightgbm", "ensemble")
REFIT_DAYS = 91
SAT_MIN, VETO, D_SAT, D_FREQ, D_DUR, CYCLE_MIN, MIN_CYCLES = 0.95, -0.02, -0.005, 0.005, 0.5, 0.85, 20


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def guard(seed: int, out: Path, tuning: bool) -> None:
    if tuning:
        if seed != TUNING_SEED or ROOT in out.resolve().parents:
            raise SystemExit("Mise au point : graine 50598 seulement, sortie hors dépôt.")
        return
    if seed not in MEASURE_SEEDS:
        raise SystemExit(f"Graine {seed} refusée : mesure sur {MEASURE_SEEDS} seulement (protocole §3).")
    for f in (PROTOCOL, RUNNER):
        if not _git("log", "-1", "--format=%H", "--", f):
            raise SystemExit(f"{f} non commité : protocole non gelé.")
        if _git("status", "--porcelain", "--", f):
            raise SystemExit(f"{f} modifié depuis son commit : mesure refusée.")
    if "Statut : **gelé**" not in (ROOT / PROTOCOL).read_text(encoding="utf-8"):
        raise SystemExit("Protocole non marqué « gelé ».")


# ------------------------------------------------------------------------------------------------ unité
def _exo_digest(res) -> str:
    exo = res.days[["key", "day", "demand", "open"]].reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(exo, index=False).values.tobytes()).hexdigest()[:16]


def _leads(res) -> dict:
    L = res.lines
    if not len(L):
        return {}
    ok = L["first_receipt"].notna()
    out = {}
    for src, g in L[ok].groupby("source"):
        d = (g["first_receipt"].astype(float) - g["placed"].astype(float)).to_numpy()
        out[str(src)] = {"n": int(len(d)), "moyenne": float(d.mean()), "min": float(d.min()), "max": float(d.max())}
    out["sans_reception"] = int((~ok).sum())
    return out


def _t2_decider(env, m4, model):
    import recette_m05_l08a_bis as RB
    from src.forecasting import backcast as BC
    from src.inventory import protection as PR
    from src.inventory import sim_deciders as D
    from src.inventory.policies import rules as RU
    import experiment_m05_l08a as X8

    class Traced(RB.BisDecider):
        def _refresh(self, view):
            fresh = self.bundles.get("t") != view.t
            super()._refresh(view)
            if fresh:
                sel = self.trace.get("derniere_selection") or {}
                self.trace.setdefault("modeles", collections.Counter())[str(sel.get("model"))] += 1
                self.trace.setdefault("selections", collections.Counter())[str(sel.get("selection"))] += 1
                meth = collections.Counter(self.bundles["bundle"].methods.values())
                self.trace.setdefault("methodes_series", collections.Counter()).update(meth)

    pp = {"service_level": X8.LEVEL, "review_days": 7, "review_anchor": str(env.start.date())}
    dec = Traced(RU.PERIODIC, pp, review=PR.PERIODIC, m4=m4, fallback=D.Fallback())
    if model:
        dec.proc = BC.Procedure(candidates=(model,), horizon=RB.H,
                                refit_every_days=REFIT_DAYS if model in STATEFUL else None)
    return dec


def unit(seed: int, configs, model, days: int, path: Path) -> None:
    import experiment_m05_l07 as X7
    import experiment_m05_l08a as X8
    import experiment_m05_l08b as XB
    import m05_sim_companies as CO
    import qa_owned
    from src.forecasting import backcast as BC
    from src.inventory import protection as PR
    from src.inventory import simulate as S
    if path.exists():
        raise SystemExit(f"{path} existe déjà : résultat conservé, aucun recalcul.")
    X7.ram_guard()
    work = qa_owned.owned_dir("horizon-qa-m05-l09-transfert-")
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "workspaces" / ".horizon-security.sqlite")
    t_all = time.time()
    out = {"protocole": PROTOCOL, "graine": seed, "entreprise": COMPANY, "jours": days, "modele_impose": model,
           "fenetre_evaluation": [CO.BURN_IN, days], "configurations": {}}
    try:
        ref = None
        for cfg in configs:
            env = X8.environment(COMPANY, seed, days, set())
            t0 = time.time()
            m4 = None
            if cfg == "T0":
                dec, name = X8.make(env, "repli_F0"), "repli_F0"
            elif cfg == "T1":
                dec, name = X8.make(env, "H_F0"), "H_F0"
            else:
                import recette_m05_l08a_bis as RB
                models = tuple(dict.fromkeys([*BC.DEFAULT_CANDIDATES, model])) if model else None
                m4 = RB.m03_m04(env, COMPANY, models=models)
                if m4.get("job") != "done":
                    out["configurations"][cfg] = {"refus": m4.get("refus_m03") or m4.get("job_error"),
                                                  "job": m4.get("job")}
                    continue
                dec, name = _t2_decider(env, m4, model), "H_F0_M04"
            res = S.run(env, dec, eval_start=CO.BURN_IN)
            chain = X7.chain_log(dec) if cfg != "T0" else pd.DataFrame()
            dig = _exo_digest(res)
            ref = ref or dig
            blk = XB.config_block(env, res, dec, chain, dig == ref, name if cfg != "T0" else "repli_F0")
            blk["delais_observes"] = _leads(res)
            blk["duree_s"] = round(time.time() - t0, 1)
            if m4 is not None:
                tr = dec.trace
                blk["admissibilite"]["par_construction"]["prevision_incompatible"] = (
                    "contrat M04 → M05 appliqué par série ; B/C du contrat jamais transformé en A")
                blk["chaine_reelle"] = {
                    "version_donnees": m4.get("dataset_version_id"), "version_du_run": m4.get("run_version"),
                    "version_rattachee": m4.get("dataset_version_id") == m4.get("run_version"),
                    "refus_sans_autorisation": m4.get("refus_sans_autorisation"),
                    "run_id": m4.get("run_id"), "modele_actif_du_run": m4.get("selected"),
                    "unites": sorted(set((m4.get("units") or {}).values())) or None,
                    "horizons_mesures": {str(k): v for k, v in sorted((m4.get("horizons") or {}).items())},
                    "procedure": dec.proc.as_dict(),
                    "modeles_par_emission": dict(tr.get("modeles") or {}),
                    "selections": dict(tr.get("selections") or {}),
                    "methodes_par_serie_et_emission": dict(tr.get("methodes_series") or {}),
                    "emissions": tr["emissions"], "cache": pd.Series([c["cache"] for c in tr["cache"]])
                    .value_counts().to_dict() if tr["cache"] else {},
                    "reentrainements": [{k: (str(v) if k == "date" else v) for k, v in f.items()}
                                        for f in (dec.cache.fits if dec.cache is not None else [])][:40],
                    "plafonnes_par_contrat": tr["plafonnes"],
                    "motifs_contrat": pd.Series([m for v in dec.contract.values() for m in v["reasons"]])
                    .value_counts().to_dict() if dec.contract else {},
                    "calendrier": "aucun déclaré (inconnu, jamais supposé)",
                    "promotions": "aucune dans le fichier importé (scénario sans plan)",
                    "censure": PR.Thresholds().censure_rule, "z1": _z1(m4),
                    "contraintes": {k: v for k, v in env.constraints.items() if k != "unknown_fields"},
                    "duree_m03_m04_s": m4.get("duree_s")}
            out["configurations"][cfg] = blk
    finally:
        qa_owned.remove_owned(work)
    out["duree_totale_s"] = round(time.time() - t_all, 1)
    out["memoire_pic_processus_mio"] = XB.peak_mib()
    X7.save(path, out)


def _z1(m4):
    try:
        from src.forecasting import zero_rule
        z = zero_rule.from_config(m4["cfg"])
        if not z:
            return "désactivée"
        return {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in dict(z).items()}
    except Exception as exc:                         # publié, jamais supposé
        return f"non lisible : {exc}"


# ------------------------------------------------------------------------------------------------ campagne
def units():
    out = [(s, "T0,T1,T2", None, OUT / str(s) / "T0_T1_T2.json") for s in MEASURE_SEEDS]
    out += [(MODEL_SEED, "T0,T2", m, OUT / str(MODEL_SEED) / f"modele_{m}.json") for m in STATELESS + STATEFUL]
    return out


def journal(event: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "journal.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}, ensure_ascii=False) + "\n")


def campagne() -> int:
    journal({"evenement": "debut"})
    incidents = 0
    for seed, cfgs, model, path in units():
        if path.exists():
            print(f"{path.name} ({seed}) : déjà présent", flush=True)
            continue
        t0 = time.time()
        cmd = [sys.executable, "-X", "utf8", __file__, "unite", "--graine", str(seed), "--configs", cfgs,
               "--out", str(path)] + (["--modele", model] if model else [])
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        err = None if r.returncode == 0 else (r.stderr or "")[-1500:]
        incidents += int(err is not None)
        journal({"evenement": "unite", "graine": seed, "configurations": cfgs, "modele": model,
                 "duree_s": round(time.time() - t0, 1), "code": r.returncode, "erreur": err})
        print(f"{seed} {model or cfgs}: code {r.returncode} {round(time.time() - t0)} s", flush=True)
    journal({"evenement": "fin", "incidents": incidents})
    return 0


# ------------------------------------------------------------------------------------------------ analyse
def _sat(b):
    v = b["metriques"]["taux_satisfaction_quantites"]
    return v.get("valeur") if isinstance(v, dict) else v


def _m(b, k):
    v = b["metriques"].get(k)
    return v.get("valeur") if isinstance(v, dict) else v


def _a_pos(b):
    return int((b["comptes"]["commandes_executees"] or {}).get("horizon_A", 0))


def analyse() -> int:
    import experiment_m05_l07 as X7
    seeds, rej, ok = {}, [], True
    for s in MEASURE_SEEDS:
        j = json.loads((OUT / str(s) / "T0_T1_T2.json").read_text(encoding="utf-8"))
        c = j["configurations"]
        t0, t1, t2 = c["T0"], c["T1"], c.get("T2")
        if t2 is None or "refus" in t2:
            seeds[s] = {"T2": "non exécuté", "detail": t2}
            rej.append(f"{s} : T2 non exécuté")
            continue
        adm = all(x["admissibilite"]["admissible"] for x in (t0, t1, t2))
        ds, df = _sat(t2) - _sat(t1), _m(t2, "frequence_rupture") - _m(t1, "frequence_rupture")
        dd = (_m(t2, "duree_moyenne_rupture") or 0.0) - (_m(t1, "duree_moyenne_rupture") or 0.0)
        cyc = t2.get("cycles") or {}
        r = {"satisfaction": {"T0": _sat(t0), "T1": _sat(t1), "T2": _sat(t2)},
             "frequence_rupture": {"T0": _m(t0, "frequence_rupture"), "T1": _m(t1, "frequence_rupture"),
                                   "T2": _m(t2, "frequence_rupture")},
             "stock_moyen": {k: _m(c[k], "stock_moyen") for k in ("T0", "T1", "T2")},
             "A_positives_executees": {"T1": _a_pos(t1), "T2": _a_pos(t2)},
             "cycles_T2": {"complets": cyc.get("complets"), "part_sans_rupture": cyc.get("part_sans_rupture")},
             "d_sat_T2_T1": ds, "d_freq_T2_T1": df, "d_duree_T2_T1": dd, "admissible": adm,
             "d_sat_T2_T0": _sat(t2) - _sat(t0)}
        r["regles"] = {"1_admissibilite": adm, "2_seuil": _sat(t2) >= SAT_MIN, "3_veto": ds >= VETO,
                       "4_non_regression": ds >= D_SAT and df <= D_FREQ and dd <= D_DUR,
                       "5_activite": _a_pos(t2) > 0,
                       "6_cycles": ("donnees_insuffisantes" if (cyc.get("complets") or 0) < MIN_CYCLES
                                    else cyc["part_sans_rupture"] >= CYCLE_MIN)}
        if not (adm and r["regles"]["2_seuil"] and r["regles"]["3_veto"]):
            rej.append(f"{s} : règle 1, 2 ou 3")
        ok &= r["regles"]["4_non_regression"] and r["regles"]["5_activite"]
        seeds[s] = r
    verdict = ("transfert_rejete" if rej else "transfert_observe_en_developpement" if ok
               else "transfert_non_demontre")
    models = {}
    for p in sorted((OUT / str(MODEL_SEED)).glob("modele_*.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        t2 = j["configurations"].get("T2") or {}
        if "refus" in t2 or not t2:
            models[j["modele_impose"]] = {"statut": "non exécuté", "detail": t2}
            continue
        ch = t2.get("decisions", {}).get("chaine") or {}
        models[j["modele_impose"]] = {
            "satisfaction": _sat(t2), "T0": _sat(j["configurations"]["T0"]),
            "A_positives_executees": _a_pos(t2), "admissible": t2["admissibilite"]["admissible"],
            "niveaux_chaine": ch.get("niveaux") or ch, "motifs_contrat": t2["chaine_reelle"]["motifs_contrat"],
            "reentrainements": len(t2["chaine_reelle"]["reentrainements"]), "duree_s": t2["duree_s"],
            "memoire_pic_mio": j["memoire_pic_processus_mio"]}
    out = {"protocole": PROTOCOL, "verdict": verdict, "rejets": rej, "graines": seeds,
           "diagnostic_par_modele": models,
           "portee": "développement, 3 graines, supermarché : jamais une validation finale"}
    X7.save(OUT / "analyse.json", out)
    print(json.dumps({"verdict": verdict, "rejets": rej}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unite")
    u.add_argument("--graine", type=int, required=True)
    u.add_argument("--configs", default="T0,T1,T2")
    u.add_argument("--modele")
    u.add_argument("--out", required=True)
    u.add_argument("--jours", type=int, default=DAYS)
    mp = sub.add_parser("mise-au-point")
    mp.add_argument("--out", required=True)
    mp.add_argument("--modele")
    sub.add_parser("campagne")
    sub.add_parser("analyse")
    a = ap.parse_args(argv)
    if a.cmd == "unite":
        if a.modele and a.modele not in STATELESS + STATEFUL:
            raise SystemExit(f"Modèle inconnu : {a.modele}")
        guard(a.graine, Path(a.out), tuning=False)
        unit(a.graine, a.configs.split(","), a.modele, a.jours, Path(a.out))
        return 0
    if a.cmd == "mise-au-point":
        guard(TUNING_SEED, Path(a.out), tuning=True)
        unit(TUNING_SEED, ["T0", "T1", "T2"], a.modele, TUNING_DAYS, Path(a.out))
        return 0
    if a.cmd == "campagne":
        for f in (PROTOCOL, RUNNER):
            if _git("status", "--porcelain", "--", f):
                raise SystemExit(f"{f} modifié : protocole non gelé.")
        return campagne()
    return analyse()


if __name__ == "__main__":
    raise SystemExit(main())
