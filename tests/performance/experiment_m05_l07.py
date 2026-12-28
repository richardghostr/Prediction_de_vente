"""M05-L07 — campagne du simulateur chronologique et expérience M2 confirmatoire (protocole `PROTOCOLE_L07.md`).

Usage (un processus lourd à la fois ; un processus par entreprise) :

    python -X utf8 tests/performance/experiment_m05_l07.py campagne --seed 50577 --company supermarche [--days N]
    python -X utf8 tests/performance/experiment_m05_l07.py m2_fige --seed 50580
    python -X utf8 tests/performance/experiment_m05_l07.py m2_boucle --seed 50582 --company ecommerce
    python -X utf8 tests/performance/experiment_m05_l07.py synthese --seed 50577

Sorties : `docs/module_05/benchmark/l07/<graine>/…json` (JSON strict, `null` jamais NaN). Graine 50576 : mise au
point seulement (résultats non probants, jamais publiés comme mesure).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "performance"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m05_sim_companies as CO  # noqa: E402
from src.inventory import eligibility as E  # noqa: E402
from src.inventory import protection as PR  # noqa: E402
from src.inventory import sim_deciders as D  # noqa: E402
from src.inventory import sim_metrics as M  # noqa: E402
from src.inventory import simulate as S  # noqa: E402
from src.inventory.policies import rules as RU  # noqa: E402
from src.utils import memory as MEM  # noqa: E402

PROTOCOL = "docs/module_05/PROTOCOLE_L07.md"
SEEDS = {"developpement": (50576,), "campagne": (50577,), "m2_fige": (50580, 50581), "m2_boucle": (50582,)}
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l07"
LEVEL = 0.90
BREAKS = {"supermarche": {"S1|P6": 100}, "reseau": {"S3|R2": 90}}
SQ_COMPANIES = ("perissables",)
M2_LOOP_COMPANIES = ("supermarche", "reseau", "saisonnier", "historique_court", "ventes_seules", "perissables")


def ram_guard(min_gib: float = 1.5) -> None:
    a = MEM.available_bytes()
    if a is not None and a < min_gib * 2 ** 30:
        raise SystemExit(f"RAM libre insuffisante ({a / 2 ** 30:.2f} Gio < {min_gib} Gio) : mesure non lancée.")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return o


def save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def env_for(company: str, seed: int, days: int | None):
    env = CO.build(company, seed)
    if days is not None and days < env.n_days:
        env.n_days = days
        for s in env.series:
            for a in ("demand", "store_open", "delivery_open", "lead", "partial_share", "remainder_delay",
                      "cancel_remainder", "shrink"):
                v = getattr(s, a)
                if v is not None:
                    setattr(s, a, v[:days])
    return env


def strategies(env):
    rev = env.labels["revision"]
    out = [("repli_seul", lambda: D.Fallback()), ("reference_stock90", lambda: D.Stock90())]
    if rev == "periodique":
        pp = {"service_level": LEVEL, "review_days": 7, "review_anchor": str(env.start.date())}
        out += [("RS|horizon_plus_repli", lambda: D.HorizonDecider(RU.PERIODIC, pp, review=PR.PERIODIC)),
                ("RS|horizon_plus_B",
                 lambda: D.HorizonDecider(RU.PERIODIC, pp, review=PR.PERIODIC, strategy=D.HORIZON_PLUS_B))]
        if env.labels["entreprise"] in BREAKS:
            out.append(("RS|horizon_plus_repli|R1b_desactivee",
                        lambda: D.HorizonDecider(RU.PERIODIC, pp, review=PR.PERIODIC, r1b=False)))
    else:
        cp = {"service_level": LEVEL, "unit": env.unit}
        if env.labels["entreprise"] in SQ_COMPANIES:          # addendum §11 : (s, Q) chez « périssables » seulement
            out.append(("sQ|horizon_plus_repli",
                        lambda: D.HorizonDecider(RU.REORDER_POINT, cp, review=PR.CONTINUOUS)))
        out += [("sS|horizon_plus_repli", lambda: D.HorizonDecider(RU.MIN_MAX, cp, review=PR.CONTINUOUS)),
                ("sS|horizon_plus_B",
                 lambda: D.HorizonDecider(RU.MIN_MAX, cp, review=PR.CONTINUOUS, strategy=D.HORIZON_PLUS_B))]
    return out


def coverage_days(env) -> int:
    lead = env.planned_lead if env.planned_lead is not None else 7
    return 2 * (env.review_days + lead) if env.labels["revision"] == "periodique" else 2 * (lead + 7)


# --------------------------------------------------------------------------------------------- analyses
def metrics_block(env, res, keys=None):
    days, lines = res.days, res.lines
    if keys is not None:
        days, lines = days[days["key"].isin(keys)], lines[lines["key"].isin(keys)]
    return M.series_metrics(days, lines, coverage_days=coverage_days(env), n_days=env.n_days, unit=env.unit)


def cycles_after_A(res, env):
    """Commandes exécutées par Horizon en A (quantité > 0) : cycle réalisé = de leur première réception à la première
    réception suivante de la série ; rupture dans le cycle ? Par tranche d'effectif de contrôle (< 60, ≥ 60)."""
    d = res.decisions
    if d.empty or "d_control_n" not in d.columns:
        return {}
    a = d[(d["source"] == S.HORIZON_A) & (d["quantity"] > 0) & d["order_id"].notna()]
    lines = res.lines.set_index("order_id")
    flags = res.days.assign(_s=(res.days["lost"] + res.days["backlog_new"]) > 0)
    out = {"<60": [0, 0], ">=60": [0, 0], "inconnu": [0, 0]}
    for row in a.itertuples():
        ln = lines.loc[row.order_id]
        if pd.isna(ln["first_receipt"]):
            continue
        r0 = int(ln["first_receipt"])
        nxt = res.lines[(res.lines["key"] == row.key) & res.lines["first_receipt"].notna() &
                        (res.lines["first_receipt"] > r0)]["first_receipt"]
        if nxt.empty:
            continue
        r1 = int(nxt.min())
        g = flags[(flags["key"] == row.key) & (flags["day"] >= r0) & (flags["day"] < r1)]
        if not g["in_eval"].all():
            continue
        n = getattr(row, "d_control_n", None)
        b = "inconnu" if n is None or pd.isna(n) else "<60" if n < 60 else ">=60"
        out[b][0] += 1
        out[b][1] += int(not g["_s"].any())
    return {k: M.ratio(v[1], v[0], unit="part des cycles après une commande A", reason_if_none="aucun_cycle")
            for k, v in out.items()}


def r1b_block(env, res, chain, breaks):
    d = chain
    if d.empty or "d_regime" not in d.columns:
        return {}
    out = {"series": {}}
    others = d[~d["key"].isin(breaks) & d["d_chain_level"].notna()]
    reg = others["d_regime"].astype(object)
    out["fausses_alertes"] = M.ratio(int((reg == True).sum()), int(reg.notna().sum()),  # noqa: E712
                                     unit="part des décisions évaluables sans rupture de niveau")
    for k, b in breaks.items():
        g = d[(d["key"] == k) & d["d_chain_level"].notna()]
        before = g[(g["day"] < b) & (g["d_regime"] == True)]  # noqa: E712
        after = g[(g["day"] >= b) & (g["day"] < b + 56) & (g["d_regime"] == True)]  # noqa: E712
        win = res.days[(res.days["key"] == k) & (res.days["day"] >= b) & (res.days["day"] < b + 56)]
        op = win[win["open"]]
        gl = g[(g["day"] >= b) & (g["day"] < b + 56)]
        out["series"][k] = {
            "rupture_jour": b, "alertes_avant_rupture": int(len(before)),
            "detection": bool(len(after)), "delai_jours": (int(after["day"].min() - b) if len(after) else None),
            "A_apres_rupture_56j": M.ratio(int((gl["d_chain_level"] == E.A).sum()), len(gl), unit="part"),
            "frequence_rupture_56j": M.ratio(int(((op["lost"] + op["backlog_new"]) > 0).sum()), len(op),
                                             unit="part des jours ouverts"),
            "stock_moyen_56j": M.value(float(win["physical_end"].mean()) if len(win) else None, unit=env.unit)}
    return out


def z1_block(env, res, chain):
    d = chain
    out = {"series": {}}
    for s in env.series:
        pf = s.labels.get("profil", "")
        if not (pf.startswith("z1") or pf == "tres_rare"):
            continue
        g = res.days[res.days["key"] == s.key]
        rep = (s.labels.get("evenements") or {}).get("reprise")
        dk = d[d["key"] == s.key] if not d.empty else d
        z1d = dk[dk.get("d_z1", pd.Series(False, index=dk.index)).fillna(False).astype(bool)] if len(dk) else dk
        last_z1 = int(z1d["day"].max()) if len(z1d) else None
        a_after = dk[(dk["d_chain_level"] == E.A) & (dk["day"] > last_z1) & (dk["day"] <= last_z1 + 56)] \
            if last_z1 is not None and "d_chain_level" in dk.columns else dk[:0]
        out["series"][s.key] = {
            "profil": pf,
            "decisions_z1": int(len(z1d)),
            "A_sur_decision_Z1": int((z1d["d_chain_level"] == E.A).sum()) if len(z1d) and
            "d_chain_level" in z1d.columns else 0,
            "A_dans_les_56j_apres_le_dernier_Z1": int(len(a_after)),
            "unites_manquees_reprise": (float((g[g["day"] >= rep]["lost"] + g[g["day"] >= rep]["backlog_new"]).sum())
                                        if rep is not None else None),
            "stock_moyen": float(g[g["in_eval"]]["physical_end"].mean()),
            "unites_commandees": float(res.lines[res.lines["key"] == s.key]["quantity"].sum())}
    return out


def g1_block(chain):
    d = chain
    if d.empty or "d_durations" not in d.columns:
        return {}
    ch = d[d["d_chain_level"].notna()]
    mix = ch[ch["d_durations"] > 1]
    return {"decisions_melange": int(len(mix)), "controle_G1_utilise": int(mix["d_g1"].fillna(False).sum()),
            "A_sur_melange": M.ratio(int((mix["d_chain_level"] == E.A).sum()), len(mix), unit="part"),
            "motifs_melange_non_A": {str(k): int(v) for k, v in
                                     mix.loc[mix["d_chain_level"] != E.A, "d_primary"].value_counts().head(6).items()}}


def by_profile(env, res, chain):
    prof = {}
    for s in env.series:
        prof.setdefault(s.labels.get("profil", "?"), []).append(s.key)
    out = {}
    for p, keys in prof.items():
        m = metrics_block(env, res, keys)
        dd = chain[chain["key"].isin(keys)] if not chain.empty else chain
        out[p] = {"series": len(keys), "satisfaction": m["taux_satisfaction_quantites"],
                  "frequence_rupture": m["frequence_rupture"], "stock_moyen": m["stock_moyen"],
                  "service_par_cycle": m["service_par_cycle"],
                  "abc": M.decisions_summary(dd).get("chaine") if not dd.empty else None}
    return out


# --------------------------------------------------------------------------------------------- campagne
def campagne(company: str, seed: int, days: int | None):
    ram_guard()
    t_all = time.time()
    tracemalloc.start()
    base = env_for(company, seed, days)
    res_all, out = {}, {"protocole": PROTOCOL, "graine": seed, "entreprise": company,
                        "revision": base.labels["revision"], "mode": base.mode, "series": len(base.series),
                        "jours": base.n_days, "fenetre_evaluation": [CO.BURN_IN, base.n_days],
                        "surstock_N_jours": coverage_days(base), "strategies": {}}
    demand_ref = None
    for name, make in strategies(base):
        env = env_for(company, seed, days)
        t0 = time.time()
        decider = make()
        res = S.run(env, decider, eval_start=CO.BURN_IN)
        el = time.time() - t0
        chain = chain_log(decider)
        dm = res.days[["key", "day", "demand", "demand_closed_ignored", "open"]].reset_index(drop=True)
        if demand_ref is None:
            demand_ref = dm
        exo_same = bool(dm.equals(demand_ref))
        res_all[name] = res
        blk = {"duree_s": round(el, 1), "ecarts_conservation": len(res.conservation),
               "exogene_identique": exo_same, "metriques": metrics_block(env, res),
               "couts": M.costs(res.days, res.lines, env.costs),
               "decisions": decisions_block(res, chain), "par_profil": by_profile(env, res, chain),
               "final": {"stock_physique": int(sum(v["physical"] for v in res.terminal.values())),
                         "commandes_ouvertes": int(sum(v["open_orders"] for v in res.terminal.values())),
                         "attente": int(sum(v["backlog"] for v in res.terminal.values()))}}
        if name not in ("repli_seul", "reference_stock90"):
            blk["fiabilite_A_cycles"] = cycles_after_A(res, env)
            blk["G1"] = g1_block(chain)
            if company in BREAKS:
                blk["R1b"] = r1b_block(env, res, chain, BREAKS[company])
            if company == "pieces":
                blk["Z1"] = z1_block(env, res, chain)
            ex = res.decisions[res.decisions["source"].isin([S.HORIZON_A, S.SCENARIO_B])]["key"].unique() \
                if not res.decisions.empty else []
            silent = [k for k in env_keys(env) if k not in set(ex)]
            ref = res_all["repli_seul"].days
            same = all(res.days[res.days["key"] == k].reset_index(drop=True).equals(
                ref[ref["key"] == k].reset_index(drop=True)) for k in silent)
            blk["series_sans_decision_horizon"] = {"n": len(silent), "trajectoire_identique_au_repli": same}
            blk["gain_vs_repli"] = gains(blk["metriques"], out["strategies"]["repli_seul"]["metriques"],
                                         blk["couts"], out["strategies"]["repli_seul"]["couts"])
        out["strategies"][name] = blk
        print(f"{company} {name}: {el:.1f} s, conservation {len(res.conservation)}", flush=True)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out["duree_totale_s"] = round(time.time() - t_all, 1)
    out["memoire_pic_python_mio"] = round(peak / 2 ** 20, 1)
    return out


def chain_log(decider) -> pd.DataFrame:
    """Journal complet de la chaîne Horizon (une ligne par série et jour de décision, action ou non)."""
    log = getattr(decider, "log", None)
    if not log:
        return pd.DataFrame(columns=["day", "key", "executable", "d_chain_level"])
    return pd.DataFrame(log).assign(d_executable=lambda f: f["executable"])


def decisions_block(res, chain):
    """Actions passées au moteur (par source) et qualification de la chaîne (journal complet)."""
    out = M.decisions_summary(res.decisions)
    out.pop("chaine", None)
    if not chain.empty:
        ch = M.decisions_summary(chain.assign(source="chaine", quantity=0))
        out["chaine"] = ch.get("chaine")
        out["chaine"]["note"] = ("toutes les décisions de la chaîne, "
                                 "y compris celles qui n'ont donné lieu à aucune action")
    return out


def env_keys(env):
    return [s.key for s in env.series]


def gains(m, ref, c, cref):
    def diff(a, b):
        return None if a is None or b is None else a - b
    return {"satisfaction_points": diff(m["taux_satisfaction_quantites"]["valeur"],
                                        ref["taux_satisfaction_quantites"]["valeur"]),
            "frequence_rupture_points": diff(m["frequence_rupture"]["valeur"], ref["frequence_rupture"]["valeur"]),
            "stock_moyen": diff(m["stock_moyen"]["valeur"], ref["stock_moyen"]["valeur"]),
            "cout_total_comparable": diff((c.get("total_comparable") or {}).get("valeur"),
                                          (cref.get("total_comparable") or {}).get("valeur")),
            "note": "écart avec le repli seul sur la même entreprise ; une série sans décision exécutée par Horizon "
                    "a une trajectoire identique au repli (contrôlé) et ne contribue pas"}


# --------------------------------------------------------------------------------------------- M2
def m2_fige(seed: int):
    """Volet figé : protocole et code L06 inchangés, τ = 0,90 seulement."""
    import experiment_m05_l06 as X6
    X6.LEVELS = (LEVEL,)
    res = X6.principal(seed)
    res["pre_enregistrement"] = "PROTOCOLE_L07.md §8 (commit 51d3692)"
    out = {"graine": seed, "configurations": {}}
    for cfg, v in res["configurations"].items():
        m2 = v["M2"]
        newly = m2.get("nouveaux_A") or {}
        prof = (newly.get("verification") or {}).get("par_profil") or {}
        c7 = all(p["couverture"] >= LEVEL - 0.10 for p in prof.values() if p["series"] >= 3)
        crit = dict(m2["criteres"], C5=m2.get("C5_motifs_hors_etalonnage_identiques"), C7=c7)
        out["configurations"][cfg] = {"A_M0": sum(v["M0"]["A_par_profil"].values()),
                                      "A_M2": sum(m2["A_par_profil"].values()), "criteres": crit,
                                      "nouveaux_A": newly, "A_perdus": m2.get("A_perdus"),
                                      "verification_A": m2["verification_A"], "abc": m2["abc"]}
    out["brut"] = res
    return out


def m2_boucle(company: str, seed: int, days: int | None):
    """Volet boucle fermée : M0 et M2 (portée injectée, code L06) sur la même entreprise et les mêmes trajectoires
    exogènes ; décisions « nouvellement A » = A avec M2 alors que la portée M0 n'est pas qualifiée."""
    import experiment_m05_l06 as X6
    from src.inventory import grouping as GR
    ram_guard()
    base = env_for(company, seed, days)
    rev = base.labels["revision"]
    if rev == "periodique":
        pol, params, review = RU.PERIODIC, {"service_level": LEVEL, "review_days": 7,
                                            "review_anchor": str(base.start.date())}, PR.PERIODIC
    else:
        pol, params, review = RU.MIN_MAX, {"service_level": LEVEL, "unit": base.unit}, PR.CONTINUOUS
    th = PR.Thresholds()
    lead = base.planned_lead or 7
    d_group = (7 + lead) if review == PR.PERIODIC else lead

    def groups_fn(ctx):
        ctx["groups_m0"] = dict(ctx["groups"])
        hist = {k: (v[0], v[1], v[2]) for k, v in ctx["hist"].items()}
        w = PR.disjoint(PR.windows(ctx["preds"], d_group), d_group)
        return GR.mapping(GR.homogeneous_groups(hist, w, ctx["cal_end"]))

    def scope_fn(key, g, tb, ct, d, ctx):
        cache = ctx.setdefault("m2", {})
        if d not in cache:
            w = ctx["windows"][d]
            tb0 = PR.calibrate(w, LEVEL, ctx["date"], groups=ctx["groups_m0"], calibration_end=ctx["cal_end"],
                               thresholds=th)
            ct0 = PR.control(tb0, w, ctx["date"], groups=ctx["groups_m0"], thresholds=th)
            cache[d] = (X6.m2_tables(tb, w, ctx["groups"], LEVEL, th), tb0, ct0)
        m2, tb0, ct0 = cache[d]
        s0 = PR.select_scope(key, ctx["groups_m0"].get(key), tb0, ct0)
        alt = ctx.setdefault("alt", {})
        alt[key] = bool(alt.get(key, True) and s0[0] is not None)
        if ctx.get("n_durations", 1) > 1:
            return s0          # addendum §12 : M2 (un quantile rétréci) ne définit pas de mélange → portée M0
        return X6.scope_for("M2", key, g, tb, ct, m2)

    out = {"protocole": PROTOCOL + " §8", "graine": seed, "entreprise": company, "politique": pol, "methodes": {}}
    for meth in ("M0", "M2"):
        env = env_for(company, seed, days)
        kw = {"scope_fn": scope_fn, "groups_fn": groups_fn} if meth == "M2" else {}
        dec = D.HorizonDecider(pol, params, review=review, **kw)
        t0 = time.time()
        res = S.run(env, dec, eval_start=CO.BURN_IN)
        blk = {"duree_s": round(time.time() - t0, 1), "ecarts_conservation": len(res.conservation),
               "metriques": metrics_block(env, res), "decisions": M.decisions_summary(res.decisions)}
        chain = chain_log(dec)
        blk["decisions"] = decisions_block(res, chain)
        if meth == "M2" and not chain.empty and "d_m0_qualified" in chain.columns:
            newly = chain[(chain["d_chain_level"] == E.A) & (chain["d_m0_qualified"] == False)]  # noqa: E712
            blk["decisions_nouvellement_A"] = int(len(newly))
            dd = res.decisions
            keyset = set(zip(newly["day"], newly["key"]))
            sub = S.SimResult(res.organization_id, res.days, res.lines,
                              dd[[(d_, k_) in keyset for d_, k_ in zip(dd["day"], dd["key"])]], [], {}, {})
            blk["cycles_nouvellement_A"] = cycles_after_A(sub, env)
        out["methodes"][meth] = blk
        print(f"M2 boucle {company} {meth}: {blk['duree_s']} s", flush=True)
    return out


# --------------------------------------------------------------------------------------------- synthèse
def synthese(seed: int):
    rows = {}
    for f in sorted((OUT / str(seed)).glob("*.json")):
        if f.name.startswith("synthese"):
            continue
        rows[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    out = {"graine": seed, "entreprises": {}}
    for c, r in rows.items():
        if "strategies" not in r:
            continue
        out["entreprises"][c] = {
            n: {"satisfaction": b["metriques"]["taux_satisfaction_quantites"]["valeur"],
                "service_par_cycle": b["metriques"]["service_par_cycle"]["valeur"],
                "frequence_rupture": b["metriques"]["frequence_rupture"]["valeur"],
                "stock_moyen": b["metriques"]["stock_moyen"]["valeur"],
                "surstock_part": b["metriques"]["surstock_part_des_jours"]["valeur"],
                "cout_total": (b["couts"].get("total_comparable") or {}).get("valeur"),
                "A": ((b["decisions"].get("chaine") or {}).get("repartition") or {}).get("A", {}).get("valeur"),
                "executables": ((b["decisions"].get("chaine") or {}).get("executables") or {}).get("valeur"),
                "conservation": b["ecarts_conservation"], "exogene_identique": b["exogene_identique"],
                "duree_s": b["duree_s"]}
            for n, b in r["strategies"].items()}
    return out


def m2_verdict() -> dict:
    """Verdict pré-enregistré (PROTOCOLE_L07 §8) calculé à partir des fichiers publiés, sans nouvelle mesure."""
    base = OUT / "m2"
    fige = {sd: json.loads((base / f"fige_{sd}.json").read_text(encoding="utf-8")) for sd in SEEDS["m2_fige"]}
    confs = sorted({c for f in fige.values() for c in f["configurations"]})
    c6 = {}
    for conf in confs:
        blocs = [f["configurations"][conf] for f in fige.values()]
        concernee = all(b["verification_A"]["series"] >= 5 for b in blocs)
        ok = all(all(b["criteres"][k] for k in ("C1", "C2", "C3", "C4", "C5")) for b in blocs)
        c6[conf] = {"concernee": concernee, "satisfait": (ok if concernee else None),
                    "C7": all(b["criteres"]["C7"] for b in blocs),
                    "criteres_par_graine": {str(sd): f["configurations"][conf]["criteres"] for sd, f in fige.items()}}
    loop = {}
    num = {"M0": [0.0, 0.0], "M2": [0.0, 0.0]}
    stock = {"M0": 0.0, "M2": 0.0}
    cyc_n, cyc_ok = 0, 0
    for c in M2_LOOP_COMPANIES:
        r = json.loads((base / f"boucle_{SEEDS['m2_boucle'][0]}_{c}.json").read_text(encoding="utf-8"))
        m = {k: r["methodes"][k]["metriques"] for k in ("M0", "M2")}
        for k in ("M0", "M2"):
            sat = m[k]["taux_satisfaction_quantites"]
            num[k][0] += sat["numerateur"]
            num[k][1] += sat["denominateur"]
            stock[k] += m[k]["stock_moyen"]["valeur"] * m[k]["series"]
        cy = r["methodes"]["M2"].get("cycles_nouvellement_A") or {}
        cyc_n += int(sum((v or {}).get("denominateur") or 0 for v in cy.values()))
        cyc_ok += int(sum((v or {}).get("numerateur") or 0 for v in cy.values()))
        s0, s2 = (m[k]["taux_satisfaction_quantites"]["valeur"] for k in ("M0", "M2"))
        loop[c] = {"satisfaction_M0": s0, "satisfaction_M2": s2, "Q1": bool(s2 >= s0 - 0.01),
                   "nouvellement_A": r["methodes"]["M2"].get("decisions_nouvellement_A"),
                   "ecarts_conservation": [r["methodes"][k]["ecarts_conservation"] for k in ("M0", "M2")]}
    s0, s2 = num["M0"][0] / num["M0"][1], num["M2"][0] / num["M2"][1]
    q1 = bool(s2 >= s0 - 0.01 and all(v["Q1"] for v in loop.values()))
    q2 = bool(stock["M2"] <= 1.10 * stock["M0"])
    q3 = None if cyc_n < 20 else bool(cyc_ok / cyc_n >= 0.90 - 0.05)
    crit = {"C6": all(v["satisfait"] is not False for v in c6.values()),
            "C7": all(v["C7"] for v in c6.values()), "Q1": q1, "Q2": q2, "Q3": bool(q3)}
    loop_out = {"entreprises": loop, "satisfaction_ensemble": {"M0": s0, "M2": s2},
                "stock_total_rapport_M2_M0": stock["M2"] / stock["M0"],
                "cycles_nouvellement_A": {"n": cyc_n, "sans_rupture": cyc_ok,
                                          "statut": "non_concluant" if q3 is None else "mesure"}}
    return {"protocole": PROTOCOL + " §8 et §12", "volet_fige": c6, "boucle_fermee": loop_out, "criteres": crit,
            "decision": "candidate_L08" if all(crit.values()) else "rejetee_reference_M0_conservee"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("campagne", "m2_fige", "m2_boucle", "synthese", "m2_verdict"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--company", choices=CO.COMPANIES)
    ap.add_argument("--days", type=int)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--out", help="fichier de sortie (mise au point, hors dépôt)")
    a = ap.parse_args()
    allowed = {s for v in SEEDS.values() for s in v}
    if a.seed not in allowed:
        raise SystemExit(f"Graine hors du protocole L07 : {a.seed}.")
    if a.cmd == "campagne":
        res = campagne(a.company, a.seed, a.days)
        path = OUT / str(a.seed) / f"{a.company}.json"
    elif a.cmd == "m2_fige":
        res = m2_fige(a.seed)
        path = OUT / "m2" / f"fige_{a.seed}.json"
    elif a.cmd == "m2_boucle":
        if a.company not in M2_LOOP_COMPANIES:
            raise SystemExit(f"Entreprise hors du volet M2 en boucle fermée (addendum §11) : {a.company}.")
        res = m2_boucle(a.company, a.seed, a.days)
        path = OUT / "m2" / f"boucle_{a.seed}_{a.company}.json"
    elif a.cmd == "m2_verdict":
        res = m2_verdict()
        path = OUT / "m2" / "verdict.json"
    else:
        res = synthese(a.seed)
        path = OUT / str(a.seed) / "synthese.json"
    if a.out:
        save(Path(a.out), res)
        print("écrit :", a.out)
    elif not a.no_save:
        save(path, res)
        print("écrit :", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
