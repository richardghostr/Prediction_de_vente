"""M05-L08-B — sélection des politiques de stock (`docs/module_05/PROTOCOLE_L08_B.md`).

Usage (un seul processus lourd à la fois ; chaque couple graine × entreprise tourne dans son propre processus) :

    python -X utf8 tests/performance/experiment_m05_l08b.py campagne --seeds 52001-52020
    python -X utf8 tests/performance/experiment_m05_l08b.py campagne --seeds 50593 --days 70 --out <dossier>
    python -X utf8 tests/performance/experiment_m05_l08b.py analyse [--out <dossier>]

- Graines : sélection 52001-52020 seulement si le protocole et ce script sont commités et non modifiés (§3) ;
  développement 50501-50599 seulement avec `--out` hors du dossier des résultats de sélection.
- Reprise : un résultat existant n'est JAMAIS recalculé ni écrasé (écriture atomique) ; relancer la même commande
  reprend où la campagne s'est arrêtée. Un processus en échec est journalisé (incident), jamais relancé en silence.
- Arrêt anticipé (§8) : seulement pour la candidate R15 d'une entreprise, sur un rejet irréversible ; la référence et
  le repli seul continuent sur toutes les graines.
- Mémoire : pic du processus (PeakWorkingSetSize), sans tracemalloc.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests" / "performance"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PROTOCOL = "docs/module_05/PROTOCOLE_L08_B.md"
SELECTION = tuple(range(52001, 52021))
DEV = range(50501, 50600)
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08b" / "selection"
LEVEL = 0.90
# seuils absolus de satisfaction des quantités (exigences expérimentales du projet, pas des normes du secteur)
COMPANIES = {"supermarche": 0.95, "ecommerce": 0.95, "reseau": 0.95, "fournisseur_variable": 0.95,
             "perissables": 0.95, "pieces": 0.90}
HUMAN_REVIEW = ("pieces",)
REFERENCE, CANDIDATE, FALLBACK_ONLY = "H_F0", "H_F0_R15", "repli_F0"
CONFIGS = (FALLBACK_ONLY, REFERENCE, CANDIDATE)
MIN_CYCLES = 20                 # cycles complets évaluables par entreprise et graine
CYCLE_MIN_SHARE = 0.85          # τ = 0,90 : part minimale expérimentale de cycles sans rupture
MIN_SEEDS = 18                  # graines conformes exigées (non-régression, cycles évaluables, stabilité du seuil)


# ----------------------------------------------------------------------------------------------- garde des graines
def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def guard(seeds, out: Path) -> None:
    sel = [s for s in seeds if s in SELECTION]
    dev = [s for s in seeds if s in DEV]
    if len(sel) + len(dev) != len(seeds) or (sel and dev):
        raise SystemExit("Graines refusées : sélection 52001-52020 OU développement 50501-50599, jamais d'autres.")
    if dev and out.resolve() == OUT.resolve():
        raise SystemExit("Graines de développement : --out obligatoire, distinct du dossier de sélection.")
    if sel:
        if out.resolve() != OUT.resolve():
            raise SystemExit("Graines de sélection : résultats dans le dossier versionné seulement.")
        files = [PROTOCOL, "tests/performance/experiment_m05_l08b.py"]
        for f in files:
            if not _git("log", "-1", "--format=%H", "--", f):
                raise SystemExit(f"{f} non commité : protocole non gelé, graines de sélection refusées.")
            if _git("status", "--porcelain", "--", f):
                raise SystemExit(f"{f} modifié depuis son commit : graines de sélection refusées.")
        if "Statut : **gelé**" not in (ROOT / PROTOCOL).read_text(encoding="utf-8"):
            raise SystemExit("Protocole non marqué « gelé ».")


def parse_seeds(text: str):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


# ------------------------------------------------------------------------------------------------ mesures (unité)
def peak_mib():
    from equivalence_m05_l08a_bis import peak_mib as pk
    return pk()


def has_constraint(env) -> bool:
    return any(v is not None for k, v in env.constraints.items() if k != "unknown_fields")


def variant(env, name: str) -> str:
    """§4 : une entreprise sans contrainte déclarée déclare un pas d'une unité (scénario L08-A §12), pour TOUTES les
    configurations de l'entreprise."""
    return name if has_constraint(env) else f"{name}_pas1"


def admissibility(env, res, chain, exo_same: bool) -> dict:
    """§5.1 : écarts mesurés sur le résultat (0 attendu partout)."""
    from src.inventory import eligibility as E
    from src.inventory import simulate as S
    d = res.decisions
    pos = d[d["quantity"] > 0] if len(d) else d
    c = env.constraints
    viol = 0
    for q in (res.lines["quantity"] if len(res.lines) else []):
        q = float(q)
        if c.get("order_multiple") and q % c["order_multiple"]:
            viol += 1
        elif c.get("min_order_quantity") and q < c["min_order_quantity"]:
            viol += 1
        elif c.get("max_order_quantity") and q > c["max_order_quantity"]:
            viol += 1
    bc_as_a = 0
    if len(chain) and len(pos):
        a = pos[pos["source"] == S.HORIZON_A][["day", "key"]]
        lv = chain[["day", "key", "d_chain_level"]]
        m = a.merge(lv, on=["day", "key"], how="left")
        bc_as_a = int((m["d_chain_level"] != E.A).sum())
    double = int(pos.duplicated(["day", "key"]).sum()) if len(pos) else 0
    frac = int((np.asarray(res.lines["quantity"], float) % 1 != 0).sum()) if len(res.lines) else 0
    out = {"conservation": len(res.conservation), "exogene_different": int(not exo_same),
           "contrainte_violee": viol, "B_ou_C_execute_comme_A": bc_as_a, "double_commande": double,
           "quantite_non_entiere": frac}
    out["admissible"] = all(v == 0 for v in out.values())
    out["par_construction"] = {
        "information_future": "simulateur InfoView (tests module05 : aucune lecture après t)",
        "melange_unites": "une unité déclarée par entreprise ; nature d'unité contrôlée par CS.executable",
        "prevision_incompatible": "moteur simplifié interne (aucune prévision M04 dans la sélection)",
        "attribution_secours": "sources séparées (horizon_A, repli, humain_simule) dans chaque compte"}
    return out


def cycles(res, env) -> dict:
    """§6 : cycle = de la première réception d'une commande A positive exécutée à la première réception suivante de la
    même série (toute source). Exclus et comptés : sans réception suivante (fin de simulation), hors fenêtre
    d'évaluation. Chevauchement : autre commande de la série en cours à l'ouverture du cycle (compté, cycle gardé).
    Cycle clos par une réception du secours : gardé, attribué à la commande A d'origine, compté à part."""
    from src.inventory import simulate as S
    d = res.decisions
    out = {"complets": 0, "sans_rupture": 0, "incomplets_fin": 0, "hors_fenetre": 0, "chevauchements": 0,
           "clos_par_secours": 0, "sans_reception": 0}
    if d.empty:
        return out
    a = d[(d["source"] == S.HORIZON_A) & (d["quantity"] > 0) & d["order_id"].notna()]
    L = res.lines
    lines = L.set_index("order_id")
    flags = res.days.assign(_s=(res.days["lost"] + res.days["backlog_new"]) > 0)
    for row in a.itertuples():
        ln = lines.loc[row.order_id]
        if pd.isna(ln["first_receipt"]):
            out["sans_reception"] += 1
            continue
        r0 = int(ln["first_receipt"])
        same = L[(L["key"] == row.key) & L["first_receipt"].notna()]
        nxt = same[same["first_receipt"] > r0]
        if nxt.empty:
            out["incomplets_fin"] += 1
            continue
        r1 = int(nxt["first_receipt"].min())
        g = flags[(flags["key"] == row.key) & (flags["day"] >= r0) & (flags["day"] < r1)]
        if not g["in_eval"].all():
            out["hors_fenetre"] += 1
            continue
        out["complets"] += 1
        out["sans_rupture"] += int(not g["_s"].any())
        closer = nxt.sort_values("first_receipt").iloc[0]
        out["clos_par_secours"] += int(closer["source"] == S.FALLBACK)
        other = L[(L["key"] == row.key) & (L["order_id"] != row.order_id) & (L["placed"] <= r0)
                  & ((L["first_receipt"].isna()) | (L["first_receipt"] > r0))]
        out["chevauchements"] += int(len(other) > 0)
    out["part_sans_rupture"] = (out["sans_rupture"] / out["complets"]) if out["complets"] else None
    out["evaluable"] = out["complets"] >= MIN_CYCLES
    return out


def config_block(env, res, decider, chain, exo_same: bool, name: str) -> dict:
    import experiment_m05_l07 as X7
    import experiment_m05_l08a as X8
    from src.inventory import sim_metrics as M
    review = env.labels["revision"]
    needs = M.order_needs(env, res, review=review)
    blk = {"admissibilite": admissibility(env, res, chain, exo_same), "metriques": X7.metrics_block(env, res),
           "couts": M.costs(res.days, res.lines, env.costs), "decisions": X7.decisions_block(res, chain),
           "comptes": X8.counts(res, chain), "besoins": M.needs_summary(needs, chain if len(chain) else None),
           "secours": X8.fallback_block(decider), "niveau_nominal": LEVEL if name.startswith("H") else None}
    if name.startswith("H"):
        blk["cycles"] = cycles(res, env)
        a = chain[chain["d_chain_level"] == "A"] if len(chain) else chain
        cov = a["d_control_coverage"].dropna().astype(float) if len(a) and "d_control_coverage" in a else []
        blk["couverture_controle"] = {"decisions_A": int(len(a)), "moyenne": float(np.mean(cov)) if len(cov) else None,
                                      "mediane": float(np.median(cov)) if len(cov) else None}
        if "R15" in name:
            blk["R15"] = X8.newly_a_r15(res, chain, env)
    return blk


def unit(seed: int, company: str, configs, days, path: Path) -> None:
    import experiment_m05_l07 as X7
    import experiment_m05_l08a as X8
    import m05_sim_companies as CO
    from src.inventory import simulate as S
    X7.ram_guard()
    t_all = time.time()
    base = X7.env_for(company, seed, days)
    out = {"protocole": PROTOCOL, "graine": seed, "entreprise": company, "revision": base.labels["revision"],
           "mode": base.mode, "series": len(base.series), "jours": base.n_days, "niveau": LEVEL,
           "fenetre_evaluation": [CO.BURN_IN, base.n_days], "pas1": not has_constraint(base), "configurations": {}}
    ref_exo = None
    for cfg in configs:
        name = variant(base, cfg)
        kind, fb, flags = X8.parse(name)
        env = X8.environment(company, seed, days, flags)
        decider = X8.make(env, name)
        t0 = time.time()
        res = S.run(env, decider, eval_start=CO.BURN_IN)
        el = time.time() - t0
        chain = X7.chain_log(decider) if kind == "H" else pd.DataFrame()
        exo = res.days[["key", "day", "demand", "open"]].reset_index(drop=True)
        ref_exo = exo if ref_exo is None else ref_exo
        blk = config_block(env, res, decider, chain, bool(exo.equals(ref_exo)), name)
        blk["variante"], blk["duree_s"] = name, round(el, 1)
        out["configurations"][cfg] = blk
    out["duree_totale_s"] = round(time.time() - t_all, 1)
    out["memoire_pic_processus_mio"] = peak_mib()
    if path.exists():                                     # jamais écrasé
        raise SystemExit(f"{path} existe déjà : résultat conservé, aucun recalcul.")
    X7.save(path, out)


# ---------------------------------------------------------------------------------------------------- analyse
def _sat(blk):
    v = blk["metriques"]["taux_satisfaction_quantites"]
    return v.get("valeur") if isinstance(v, dict) else v


def _m(blk, key):
    v = blk["metriques"].get(key)
    return v.get("valeur") if isinstance(v, dict) else v


def _cov(blk):
    return (blk["besoins"].get("couverture_besoins") or {}).get("valeur")


def joint(c, r) -> dict:
    """§5.3 : non-régression conjointe d'une graine (points = 0,01)."""
    ds = _sat(c) - _sat(r)
    dc = (_cov(c) - _cov(r)) if _cov(c) is not None and _cov(r) is not None else None
    df = _m(c, "frequence_rupture") - _m(r, "frequence_rupture")
    # aucune rupture = durée moyenne 0 jour (motif « aucune_rupture » du simulateur)
    dd = (_m(c, "duree_moyenne_rupture") or 0.0) - (_m(r, "duree_moyenne_rupture") or 0.0)
    ok = ds >= -0.005 and (dc is None or dc >= -0.01) and df <= 0.005 and dd <= 0.5
    return {"d_sat": ds, "d_couverture": dc, "d_freq_rupture": df, "d_duree_rupture": dd, "conforme": ok,
            "couverture_non_mesurable": dc is None}


def early_stop(results) -> dict | None:
    """§8 : rejet irréversible de la candidate (admissibilité, veto, plus de 2 graines non conformes)."""
    bad = 0
    for seed, o in sorted(results.items()):
        cf = o["configurations"]
        if CANDIDATE not in cf:
            continue
        c, r = cf[CANDIDATE], cf[REFERENCE]
        if not c["admissibilite"]["admissible"]:
            return {"motif": "admissibilite", "graine": seed}
        j = joint(c, r)
        if j["d_sat"] < -0.02:
            return {"motif": "veto_individuel", "graine": seed}
        bad += int(not j["conforme"])
        if bad > len(SELECTION) - MIN_SEEDS:
            return {"motif": "plus_de_2_graines_non_conformes", "graine": seed}
    return None


def load(out: Path, company: str) -> dict:
    res = {}
    for d in sorted(out.glob("*")):
        f = d / f"{company}.json"
        if d.is_dir() and f.exists():
            res[int(d.name)] = json.loads(f.read_text(encoding="utf-8"))
    return res


def _stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    a = np.asarray(xs, float)
    return {"n": len(a), "moyenne": float(a.mean()), "mediane": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max()), "iqr": float(np.percentile(a, 75) - np.percentile(a, 25))}


def service_ok(blks, thr) -> dict:
    """§5.5 : moyenne ET médiane ≥ seuil, et au moins 18 graines ≥ seuil − 1 point."""
    s = [_sat(b) for b in blks]
    st = _stats(s)
    stable = sum(x >= thr - 0.01 for x in s)
    return {**st, "seuil": thr, "graines_au_dessus_seuil_moins_1pt": stable,
            "conforme": bool(st["n"] and st["moyenne"] >= thr and st["mediane"] >= thr and stable >= MIN_SEEDS)}


def cycles_ok(blks) -> dict:
    """§5.6 : ≥ 18 graines évaluables (≥ 20 cycles complets) ; moyenne ET médiane des parts ≥ 0,85."""
    ev = [b["cycles"] for b in blks if b.get("cycles", {}).get("evaluable")]
    sh = [c["part_sans_rupture"] for c in ev]
    st = _stats(sh)
    pos_a = sum((b["comptes"].get("chaine") or {}).get("A_commande_executable", 0) for b in blks)
    if len(ev) < MIN_SEEDS:
        return {**st, "graines_evaluables": len(ev), "A_positives_executees": pos_a, "statut": "donnees_insuffisantes",
                "conforme": False}
    ok = st["moyenne"] >= CYCLE_MIN_SHARE and st["mediane"] >= CYCLE_MIN_SHARE and pos_a > 0
    return {**st, "graines_evaluables": len(ev), "A_positives_executees": pos_a,
            "statut": "conforme" if ok else "sous_le_minimum", "conforme": ok}


def economy(c_blks, r_blks, company) -> dict:
    """§5.7 : différence économique seulement si même signe sur ≥ 15 graines sur 20 (test des signes, 5 %) ET
    |médiane relative| ≥ 2 % ; sinon équivalence → configuration la plus simple (référence)."""
    def rel(key_fn):
        vals = []
        for c, r in zip(c_blks, r_blks):
            a, b = key_fn(c), key_fn(r)
            vals.append(None if a is None or b in (None, 0) else (a - b) / abs(b))
        return vals

    def verdict(vals):
        v = [x for x in vals if x is not None]
        if len(v) < MIN_SEEDS:
            return {"statut": "inconnu", "n": len(v)}
        lower, higher = sum(x < 0 for x in v), sum(x > 0 for x in v)
        med = float(np.median(v))
        if lower >= 15 and med <= -0.02:
            s = "inferieur"
        elif higher >= 15 and med >= 0.02:
            s = "superieur"
        else:
            s = "equivalent"
        return {"statut": s, "n": len(v), "graines_inferieures": lower, "graines_superieures": higher,
                "mediane_relative": med}

    def cost(b):
        c = b["couts"]
        t = c.get("total_comparable")
        return (t.get("valeur") if isinstance(t, dict) else t) if c.get("statut") != "inconnu" else None
    out = {"cout_comparable": verdict(rel(cost)), "stock_moyen": verdict(rel(lambda b: _m(b, "stock_moyen"))),
           "commandes": verdict(rel(lambda b: _m(b, "commandes")))}
    if company == "perissables":
        w = [(_m(c, "perimes") or 0) - (_m(r, "perimes") or 0) for c, r in zip(c_blks, r_blks)]
        st = _stats(w)
        out["gaspillage"] = {**st, "hausse": bool(st["n"] and (st["moyenne"] > 0 or st["mediane"] > 0))}
    return out


def analyse_company(out: Path, company: str) -> dict:
    res = load(out, company)
    seeds = sorted(res)
    thr = COMPANIES[company]
    stop = early_stop(res)
    blk = {k: [res[s]["configurations"].get(k) for s in seeds] for k in CONFIGS}
    rep = {"graines": seeds, "seuil": thr, "arret_anticipe_R15": stop}
    for k in CONFIGS:
        bs = [b for b in blk[k] if b is not None]
        rep[k] = {"graines": len(bs), "admissible": all(b["admissibilite"]["admissible"] for b in bs) if bs else None,
                  "service": service_ok(bs, thr) if bs else None,
                  "cycles": cycles_ok(bs) if bs and k != FALLBACK_ONLY else None,
                  "satisfaction": _stats([_sat(b) for b in bs])}
    # paires
    pairs = [(c, r) for c, r in zip(blk[CANDIDATE], blk[REFERENCE]) if c is not None and r is not None]
    js = [joint(c, r) for c, r in pairs]
    rep["R15_contre_reference"] = {
        "paires": len(js), "graines_conformes": sum(j["conforme"] for j in js),
        "veto": any(j["d_sat"] < -0.02 for j in js), "d_sat": _stats([j["d_sat"] for j in js]),
        "d_couverture": _stats([j["d_couverture"] for j in js]), "d_freq_rupture": _stats([j["d_freq_rupture"]
                                                                                           for j in js]),
        "d_duree_rupture": _stats([j["d_duree_rupture"] for j in js])}
    vf = [joint(r, f) for r, f in zip(blk[REFERENCE], blk[FALLBACK_ONLY]) if r is not None and f is not None]
    rep["reference_contre_repli_seul"] = {"d_sat": _stats([j["d_sat"] for j in vf]),
                                          "d_freq_rupture": _stats([j["d_freq_rupture"] for j in vf]),
                                          "economie": economy([b for b in blk[REFERENCE] if b],
                                                              [b for b in blk[FALLBACK_ONLY] if b], company)}
    rep["verdict"] = verdict_company(rep, company, len(seeds), pairs)
    return rep


def verdict_company(rep, company, n_seeds, pairs) -> dict:
    """§5 et §9 : ordre des règles ; aucune conclusion positive d'une campagne incomplète."""
    notes = []
    if n_seeds < len(SELECTION):
        return {"verdict": "donnees_insuffisantes", "motif": f"{n_seeds} graines sur {len(SELECTION)}"}
    ref, cand = rep[REFERENCE], rep[CANDIDATE]
    ref_ok = bool(ref["admissible"] and ref["service"]["conforme"] and ref["cycles"]["conforme"])
    # R15
    r15 = "rejetee"
    if rep["arret_anticipe_R15"]:
        notes.append(f"R15 rejetée par arrêt anticipé : {rep['arret_anticipe_R15']}")
    elif not cand["admissible"]:
        notes.append("R15 inadmissible")
    elif rep["R15_contre_reference"]["veto"]:
        notes.append("R15 : veto individuel (> 2 points perdus sur une graine)")
    elif rep["R15_contre_reference"]["graines_conformes"] < MIN_SEEDS:
        notes.append("R15 : non-régression conjointe < 18/20")
    elif min(rep["R15_contre_reference"]["d_sat"]["moyenne"], rep["R15_contre_reference"]["d_sat"]["mediane"]) < -0.01:
        notes.append("R15 : agrégation Δsat < −1 point")
    elif not cand["service"]["conforme"]:
        notes.append("R15 : seuil absolu de service non atteint")
    elif not cand["cycles"]["conforme"]:
        notes.append(f"R15 : cycles {cand['cycles']['statut']}")
    else:
        eco = economy([c for c, _ in pairs], [r for _, r in pairs], company)
        rep["R15_economie"] = eco
        if company == "perissables" and eco["gaspillage"]["hausse"]:
            notes.append("R15 : hausse du gaspillage")
        elif any(eco[k]["statut"] == "inferieur" for k in ("cout_comparable", "stock_moyen")) and not any(
                eco[k]["statut"] == "superieur" for k in ("cout_comparable", "stock_moyen")):
            r15 = "retenue"
        else:
            r15 = "equivalente"
            notes.append("R15 équivalente à la référence : la plus simple (référence) est conservée")
    vs_fb = rep["reference_contre_repli_seul"]["d_sat"]
    if r15 == "retenue":
        v = "candidate_retenue_experimentalement"
    elif ref_ok:
        v = "reference_conservee"
    elif ref["cycles"]["A_positives_executees"] == 0:          # §5.6 : jamais recommandable sans A positive
        v = "aucune_politique_recommandable"
        notes.append("aucune commande A positive exécutée par Horizon")
    elif ref["cycles"]["statut"] == "donnees_insuffisantes" and ref["admissible"] and ref["service"]["conforme"]:
        v = "donnees_insuffisantes"
    else:
        v = "aucune_politique_recommandable"
    if v in ("candidate_retenue_experimentalement", "reference_conservee") and vs_fb.get("mediane") is not None \
            and vs_fb["mediane"] < -0.01:
        notes.append("Horizon sert moins bien que le repli seul (médiane Δsat < −1 point)")
        v = "simulation_conditionnelle_seulement"
    if company in HUMAN_REVIEW:
        notes.append("revue humaine obligatoire (pièces intermittentes)")
    return {"verdict": v, "R15": r15, "reference_recommandable": ref_ok, "notes": notes,
            "revue_humaine_obligatoire": company in HUMAN_REVIEW}


def analyse(out: Path) -> dict:
    rep = {"protocole": PROTOCOL, "moteur": "simplifié (sélection) ; transfert M04 réel non démontré",
           "entreprises": {c: analyse_company(out, c) for c in COMPANIES}}
    vs = [r["verdict"]["verdict"] for r in rep["entreprises"].values()]
    rep["recommandation_globale"] = ("R15 retenue pour toutes les entreprises" if all(
        v == "candidate_retenue_experimentalement" for v in vs) else
        "aucune recommandation globale : verdicts par entreprise seulement")
    return rep


# ---------------------------------------------------------------------------------------------------- campagne
def journal(out: Path, **kw) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": pd.Timestamp.now().isoformat(timespec="seconds"), **kw}, ensure_ascii=False) + "\n")


def campagne(seeds, companies, days, out: Path) -> int:
    guard(seeds, out)
    journal(out, evenement="debut", graines=[seeds[0], seeds[-1]], entreprises=list(companies), jours=days)
    incidents = 0
    for seed in seeds:
        for company in companies:
            path = out / str(seed) / f"{company}.json"
            if path.exists():
                journal(out, evenement="deja_present", graine=seed, entreprise=company)
                continue
            stop = early_stop(load(out, company))
            configs = [c for c in CONFIGS if not (stop and c == CANDIDATE)]
            cmd = [sys.executable, "-X", "utf8", __file__, "unite", "--seed", str(seed), "--company", company,
                   "--configs", ",".join(configs), "--path", str(path)] + (["--days", str(days)] if days else [])
            t0 = time.time()
            r = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               encoding="utf-8", errors="backslashreplace")
            ok = r.returncode == 0 and path.exists()
            incidents += int(not ok)
            journal(out, evenement="unite" if ok else "incident", graine=seed, entreprise=company,
                    configurations=configs, duree_s=round(time.time() - t0, 1), code=r.returncode,
                    arret_R15=stop, erreur=None if ok else r.stderr[-1500:])
            print(f"{seed} {company}: {'ok' if ok else 'INCIDENT'} {time.time() - t0:.0f} s", flush=True)
    journal(out, evenement="fin", incidents=incidents)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("campagne", "unite", "analyse"))
    ap.add_argument("--seeds")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--company")
    ap.add_argument("--companies", default=",".join(COMPANIES))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--days", type=int)
    ap.add_argument("--path")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    if a.cmd == "unite":
        if a.company not in COMPANIES:
            raise SystemExit("Entreprise hors protocole.")
        unit(a.seed, a.company, a.configs.split(","), a.days, Path(a.path))
        return 0
    if a.cmd == "campagne":
        companies = [c for c in a.companies.split(",") if c in COMPANIES]
        return campagne(parse_seeds(a.seeds), companies, a.days, out)
    import experiment_m05_l07 as X7
    rep = analyse(out)
    X7.save(out / "analyse.json", rep)
    for c, r in rep["entreprises"].items():
        print(c, r["verdict"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
