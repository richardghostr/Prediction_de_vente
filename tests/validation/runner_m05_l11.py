"""Runner de la validation finale du module 05 (`docs/module_05/PROTOCOLE_L11.md`). Préparé en L10-BIS ; **jamais
exécuté sur les graines finales sans autorisation datée du propriétaire**.

Deux populations, jamais mélangées (§2) :
- P-SIMPLIFIÉ : six entreprises synthétiques, configurations `repli_F0` et `H_F0`, unité de L08-B
  (`experiment_m05_l08b.unit`, inchangée) ;
- P-RÉEL : supermarché, T0 / T1 / T2, unité de L09-A (`transfer_m05_l09.unit`, inchangée).

    # essai technique (seul usage autorisé avant le gel) : graine 50586, 30 jours, sortie HORS dépôt
    python -X utf8 tests/validation/runner_m05_l11.py essai --out %LOCALAPPDATA%/Horizon-QA/<dossier possédé>

    # ouverture unique, après gel et autorisation datée (refusée sinon)
    set HORIZON_M05_L11_AUTORISE=1
    python -X utf8 tests/validation/runner_m05_l11.py ouverture --autorisation "<AAAA-MM-JJ … SHA>" \
        --sha-gel <sha> --ci-evidence <sha>:<run-id>:success [--reprise]
    python -X utf8 tests/validation/runner_m05_l11.py analyse [--out <dossier>]

Garanties : refus sans autorisation datée, sur un autre SHA, sur un arbre modifié, avec un protocole non gelé, sans
preuve de CI verte sur ce SHA, ou si le sceau d'ouverture existe déjà (sauf `--reprise` au même SHA et à la même
empreinte de configuration). Le sceau est écrit AVANT la première unité. Chaque unité est écrite une seule fois
(atomique) et jamais recalculée ; une unité en incident n'est jamais relancée (résultat absent → « non concluant »).
Les verdicts sont appliqués mécaniquement par des fonctions pures (`verdict_simplifie`, `verdict_transfert`,
`recommandation_globale`), testées sur des résultats fictifs (`tests/module05/test_m05_l11_runner.py`).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PERF = ROOT / "tests" / "performance"
RUNNER = "tests/validation/runner_m05_l11.py"
PROTOCOL = "docs/module_05/PROTOCOLE_L11.md"
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l11"
SEAL_NAME = "ouverture.json"
AUTH_ENV = "HORIZON_M05_L11_AUTORISE"
FROZEN_MARK = "Statut : **gelé**"

# Graines (§2). Les graines finales ne sont citées qu'ici (contrôle : test_m05_l11_seeds_sealed).
FINAL_SEEDS = tuple(range(95001, 95011))
TRIAL_SEED, TRIAL_DAYS = 50586, 30

# Paramètres repris de L08-B et L09-A, jamais modifiés ici (§3, §4).
COMPANIES = {"supermarche": 0.95, "ecommerce": 0.95, "reseau": 0.95, "fournisseur_variable": 0.95,
             "perissables": 0.95, "pieces": 0.90}
HUMAN_REVIEW = ("pieces",)
REFERENCE, FALLBACK_ONLY = "H_F0", "repli_F0"
SIMPLE_CONFIGS = (FALLBACK_ONLY, REFERENCE)
REAL_COMPANY, REAL_CONFIGS = "supermarche", ("T0", "T1", "T2")
MIN_SEEDS = 9                    # proportion de 18/20 (L08-B) à 10 graines : stabilité du seuil, graines évaluables
MIN_CYCLES = 20                  # cycles complets pour qu'une graine soit évaluable
CYCLE_MIN_SHARE = 0.85
STABILITY_MARGIN = 0.01          # seuil − 1 point
VS_FALLBACK = -0.01              # médiane Δsat(H_F0 − repli) < −1 point → simulation conditionnelle
T_SAT_MIN, T_VETO, T_D_SAT, T_D_FREQ, T_D_DUR = 0.95, -0.02, -0.005, 0.005, 0.5     # L09-A §5
MIN_FREE_GIB = 2.0
UNIT_TIMEOUT_S = 3600

# Empreinte de configuration : tout ce qui détermine un résultat d'unité ou un verdict.
CONFIG_FILES = (PROTOCOL, RUNNER, "docs/module_05/PROTOCOLE_L08_B.md", "docs/module_05/PROTOCOLE_TRANSFERT_L09.md",
                "tests/performance/experiment_m05_l08b.py", "tests/performance/experiment_m05_l08a.py",
                "tests/performance/experiment_m05_l07.py", "tests/performance/transfer_m05_l09.py",
                "tests/performance/m05_sim_companies.py", "tests/e2e/recette_m05_l08a_bis.py")


class Refus(SystemExit):
    """Refus explicite d'ouvrir ou de reprendre (jamais une erreur silencieuse)."""


# ------------------------------------------------------------------------------------------------- utilitaires
def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def save_once(path: Path, obj) -> None:
    """Écriture atomique ; un résultat existant n'est jamais écrasé."""
    if path.exists():
        raise Refus(f"{path.name} existe déjà : résultat conservé, aucun recalcul.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    if path.exists():
        tmp.unlink()
        raise Refus(f"{path.name} apparu pendant l'écriture : résultat conservé.")
    os.replace(tmp, path)


def journal(out: Path, **kw) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": datetime.datetime.now().isoformat(timespec="seconds"), **kw},
                           ensure_ascii=False) + "\n")


def read_journal(out: Path) -> List[dict]:
    p = out / "journal.jsonl"
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def config_digest(root: Path = ROOT) -> Dict[str, str]:
    files = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in CONFIG_FILES}
    files["_ensemble"] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return files


def free_gib() -> Optional[float]:
    sys.path.insert(0, str(ROOT))
    from src.utils import memory as MEM
    a = MEM.available_bytes()
    return None if a is None else a / 2 ** 30


# ----------------------------------------------------------------------------------------- refus d'ouverture
def check_authorization(text: Optional[str], head: str, env: Optional[dict] = None) -> str:
    """Autorisation datée (AAAA-MM-JJ, date réelle) nommant le SHA exécuté, et variable d'environnement explicite."""
    env = os.environ if env is None else env
    if env.get(AUTH_ENV) != "1":
        raise Refus(f"ouverture refusée : {AUTH_ENV}=1 absente.")
    if not text:
        raise Refus("ouverture refusée : autorisation absente (--autorisation).")
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    try:
        day = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except ValueError:
        day = None
    if day is None:
        raise Refus("ouverture refusée : autorisation non datée (AAAA-MM-JJ attendu).")
    if day > datetime.date.today():
        raise Refus("ouverture refusée : autorisation datée dans le futur.")
    shas = re.findall(r"\b[0-9a-f]{7,40}\b", text)
    if not any(head.startswith(s) for s in shas):
        raise Refus(f"ouverture refusée : l'autorisation ne nomme pas le SHA exécuté ({head[:7]}).")
    return day.isoformat()


def check_ci(evidence: Optional[str], head: str, verify: Optional[Callable[[str], dict]] = None) -> dict:
    """Preuve « <sha>:<run-id>:success » sur le SHA EXACT ; recoupée par `gh run view` quand `verify` est fourni."""
    if not evidence:
        raise Refus("ouverture refusée : aucune preuve de CI (--ci-evidence <sha>:<run-id>:success).")
    parts = evidence.split(":")
    if len(parts) != 3 or len(parts[0]) < 7 or not parts[1]:
        raise Refus("ouverture refusée : preuve de CI au format <sha>:<run-id>:<conclusion> attendue.")
    sha, run_id, concl = parts
    if not head.startswith(sha):
        raise Refus(f"ouverture refusée : CI d'un autre SHA ({sha[:7]} ≠ {head[:7]}).")
    if concl != "success":
        raise Refus(f"ouverture refusée : CI « {concl} ».")
    out = {"sha": sha, "run_id": run_id, "conclusion": concl, "recoupee": False}
    if verify is not None:
        v = verify(run_id)
        if v.get("headSha") != head or v.get("conclusion") != "success":
            raise Refus(f"ouverture refusée : la CI {run_id} ne confirme pas un succès sur {head[:7]}.")
        out["recoupee"] = True
    return out


def gh_verify(run_id: str) -> dict:
    r = subprocess.run(["gh", "run", "view", run_id, "--json", "headSha,conclusion"], cwd=ROOT,
                       capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise Refus(f"ouverture refusée : CI {run_id} non vérifiable ({r.stderr.strip()[:200]}).")
    return json.loads(r.stdout)


def check_tree(head: str, sha_gel: Optional[str], dirty: str, protocol_text: str) -> None:
    if not sha_gel or not head.startswith(sha_gel) or len(sha_gel) < 7:
        raise Refus(f"ouverture refusée : SHA exécuté {head[:7]} différent du SHA de gel {sha_gel}.")
    if dirty:
        raise Refus("ouverture refusée : arbre de travail modifié (résultat non reproductible).")
    if FROZEN_MARK not in protocol_text:
        raise Refus("ouverture refusée : protocole non marqué « gelé ».")


def check_seal(out: Path, head: str, digest: Dict[str, str], reprise: bool) -> Optional[dict]:
    """Deuxième ouverture refusée ; reprise seulement au même SHA et à la même configuration."""
    seal = out / SEAL_NAME
    if not seal.exists():
        if reprise:
            raise Refus("reprise refusée : aucune ouverture antérieure.")
        return None
    s = json.loads(seal.read_text(encoding="utf-8"))
    if not reprise:
        raise Refus(f"ouverture refusée : graines finales déjà ouvertes le {s.get('ouvert_le')} (aucun rejeu).")
    if s.get("sha") != head:
        raise Refus("reprise refusée : SHA différent de celui de l'ouverture (résultat « non concluant »).")
    if s.get("configuration", {}).get("_ensemble") != digest["_ensemble"]:
        raise Refus("reprise refusée : configuration modifiée depuis l'ouverture.")
    return s


def check_seeds(seeds, mode: str) -> None:
    allowed = FINAL_SEEDS if mode == "ouverture" else (TRIAL_SEED,)
    bad = [s for s in seeds if s not in allowed]
    if bad or not seeds:
        raise Refus(f"graines refusées pour « {mode} » : {bad or 'aucune'} ; seules {allowed[0]}"
                    f"{'-' + str(allowed[-1]) if len(allowed) > 1 else ''} sont admises.")


# --------------------------------------------------------------------------------------------- unités
def units(seeds) -> List[dict]:
    out = [{"population": "simplifie", "graine": s, "entreprise": c, "fichier": f"simplifie/{s}/{c}.json"}
           for s in seeds for c in COMPANIES]
    out += [{"population": "reel", "graine": s, "entreprise": REAL_COMPANY, "fichier": f"reel/{s}/T0_T1_T2.json"}
            for s in seeds]
    return out


def pending(out: Path, seeds) -> List[dict]:
    """Unités à exécuter : ni résultat écrit, ni incident journalisé (une unité en incident n'est jamais relancée)."""
    failed = {e["fichier"] for e in read_journal(out) if e.get("evenement") == "incident"}
    return [u for u in units(seeds) if not (out / u["fichier"]).exists() and u["fichier"] not in failed]


def child(population: str, seed: int, company: str, days: Optional[int], path: Path) -> int:
    for p in (ROOT, PERF, ROOT / "tests" / "e2e"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if path.exists():
        raise Refus(f"{path.name} existe déjà : aucun recalcul.")
    if population == "simplifie":
        import experiment_m05_l08b as XB
        XB.unit(seed, company, list(SIMPLE_CONFIGS), days, path)
    else:
        import transfer_m05_l09 as L9
        L9.unit(seed, list(REAL_CONFIGS), None, days or L9.DAYS, path)
    return 0


def run_units(out: Path, seeds, days: Optional[int], ram: Callable[[], Optional[float]] = free_gib,
              spawn: Optional[Callable[[dict, Path], int]] = None) -> int:
    incidents = 0
    for u in pending(out, seeds):
        g = ram()
        if g is not None and g < MIN_FREE_GIB:
            journal(out, evenement="arret_ressources", fichier=u["fichier"], ram_libre_gio=round(g, 2))
            print(f"arrêt : RAM libre {g:.2f} Gio < {MIN_FREE_GIB} Gio ; reprise possible plus tard.", flush=True)
            return 2
        path = out / u["fichier"]
        t0 = time.time()
        if spawn is not None:
            code = spawn(u, path)
            err = ""
        else:
            cmd = [sys.executable, "-X", "utf8", str(ROOT / RUNNER), "unite", "--population", u["population"],
                   "--seed", str(u["graine"]), "--company", u["entreprise"], "--path", str(path)]
            cmd += ["--days", str(days)] if days else []
            try:
                r = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                   encoding="utf-8", errors="backslashreplace", timeout=UNIT_TIMEOUT_S)
                code, err = r.returncode, r.stderr[-1500:]
            except subprocess.TimeoutExpired:
                code, err = -1, f"délai dépassé ({UNIT_TIMEOUT_S} s)"
        ok = code == 0 and path.exists()
        incidents += int(not ok)
        journal(out, evenement="unite" if ok else "incident", fichier=u["fichier"], code=code,
                duree_s=round(time.time() - t0, 1), erreur=None if ok else err)
        print(f"{u['fichier']} : {'ok' if ok else 'INCIDENT'} ({time.time() - t0:.0f} s)", flush=True)
    return 1 if incidents else 0


# ----------------------------------------------------------------------------------------- règles (pures)
def _val(v):
    return v.get("valeur") if isinstance(v, dict) else v


def sat(b) -> Optional[float]:
    return _val(b["metriques"].get("taux_satisfaction_quantites"))


def metric(b, k) -> Optional[float]:
    return _val(b["metriques"].get(k))


def a_positive(b) -> int:
    return int(((b.get("comptes") or {}).get("commandes_executees") or {}).get("horizon_A", 0))


def _stats(xs) -> dict:
    v = [x for x in xs if x is not None]
    if not v:
        return {"n": 0, "moyenne": None, "mediane": None}
    a = np.asarray(v, float)
    return {"n": len(v), "moyenne": float(a.mean()), "mediane": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max())}


def verdict_simplifie(company: str, by_seed: Dict[int, Optional[dict]], n_expected: int = len(FINAL_SEEDS)) -> dict:
    """Ordre des règles (PROTOCOLE_L11.md §4.2) ; s'arrête à la première règle non satisfaite.

    `by_seed[s]` = résultat de l'unité (dict « configurations ») ou None si l'unité est absente (incident)."""
    thr = COMPANIES[company]
    notes: List[str] = []
    rv = company in HUMAN_REVIEW

    def done(v, motif, **kw):
        return {"entreprise": company, "verdict": v, "motif": motif, "revue_humaine_obligatoire": rv,
                "notes": notes, **kw}
    # R0 complétude : une unité absente ne vaut jamais un succès
    missing = [s for s, u in by_seed.items() if u is None]
    if len(by_seed) < n_expected or missing:
        return done("non_concluant", f"résultat absent pour {len(missing) + n_expected - len(by_seed)} graine(s)",
                    graines_absentes=missing)
    ref = {s: u["configurations"][REFERENCE] for s, u in by_seed.items()}
    fb = {s: u["configurations"][FALLBACK_ONLY] for s, u in by_seed.items()}
    # R1 intégrité et admissibilité (référence ET comparateur) : une seule violation suffit
    bad = sorted(s for s in by_seed if not (ref[s]["admissibilite"]["admissible"]
                                            and fb[s]["admissibilite"]["admissible"]))
    if bad:
        return done("aucune_politique_recommandable", "violation d'admissibilité ou d'intégrité", graines=bad)
    # R2 activité : au moins une commande A positive exécutée sur CHAQUE graine
    no_a = sorted(s for s in by_seed if a_positive(ref[s]) == 0)
    if no_a:
        return done("aucune_politique_recommandable", "aucune commande A positive exécutée", graines=no_a)
    # R3 seuil absolu de service : satisfaction non mesurable = jamais conforme ; < 9 mesurables = insuffisant
    s_vals = {s: sat(ref[s]) for s in by_seed}
    st = _stats(s_vals.values())
    stable = sum(v is not None and v >= thr - STABILITY_MARGIN for v in s_vals.values())
    service = {**st, "seuil": thr, "graines_au_dessus_seuil_moins_1pt": stable}
    if st["n"] < MIN_SEEDS:
        return done("donnees_insuffisantes", f"satisfaction mesurable sur {st['n']} graine(s) < {MIN_SEEDS}",
                    service=service)
    if not (st["moyenne"] >= thr and st["mediane"] >= thr and stable >= MIN_SEEDS):
        return done("aucune_politique_recommandable", "seuil absolu de service non atteint", service=service)
    # R4 cycles : ≥ 9 graines évaluables (≥ 20 cycles complets) ; puis moyenne ET médiane ≥ 0,85
    ev = {s: ref[s].get("cycles") or {} for s in by_seed}
    ev = {s: c for s, c in ev.items() if (c.get("complets") or 0) >= MIN_CYCLES}
    cst = _stats([c.get("part_sans_rupture") for c in ev.values()])
    cycles = {**cst, "graines_evaluables": len(ev)}
    if len(ev) < MIN_SEEDS:
        return done("donnees_insuffisantes", f"{len(ev)} graine(s) évaluable(s) pour les cycles < {MIN_SEEDS}",
                    service=service, cycles=cycles)
    if not (cst["moyenne"] >= CYCLE_MIN_SHARE and cst["mediane"] >= CYCLE_MIN_SHARE):
        return done("aucune_politique_recommandable", "part de cycles sans rupture < 0,85", service=service,
                    cycles=cycles)
    # R5 valeur ajoutée face au secours seul (apparié par graine)
    d = _stats([(sat(ref[s]) - sat(fb[s])) if sat(ref[s]) is not None and sat(fb[s]) is not None else None
                for s in by_seed])
    if d["mediane"] is None or d["mediane"] < VS_FALLBACK:
        return done("simulation_conditionnelle_seulement", "médiane Δsatisfaction face au secours seul < −1 point"
                    if d["mediane"] is not None else "comparaison au secours non mesurable", service=service,
                    cycles=cycles, face_au_secours=d)
    if rv:
        notes.append("revue humaine obligatoire (pièces intermittentes) : aucune A automatique")
    return done("reference_confirmee", "toutes les règles satisfaites", service=service, cycles=cycles,
                face_au_secours=d)


def transfer_rules(c: dict) -> dict:
    """Règles 1-6 de L09-A §5 sur UNE graine (T0, T1, T2)."""
    t0, t1, t2 = c.get("T0"), c.get("T1"), c.get("T2")
    if not (t0 and t1 and t2) or "refus" in t2:
        return {"executee": False, "refus": (t2 or {}).get("refus") if t2 else "T2 absent"}
    adm = all(x["admissibilite"]["admissible"] for x in (t0, t1, t2))
    s1, s2 = sat(t1), sat(t2)
    if s1 is None or s2 is None:
        return {"executee": True, "1_admissibilite": adm, "2_seuil": False, "3_veto": False,
                "4_non_regression": False, "5_activite": a_positive(t2) > 0, "6_cycles": "non_mesurable",
                "satisfaction_non_mesurable": True}
    ds = s2 - s1
    df = metric(t2, "frequence_rupture") - metric(t1, "frequence_rupture")
    dd = (metric(t2, "duree_moyenne_rupture") or 0.0) - (metric(t1, "duree_moyenne_rupture") or 0.0)
    cyc = t2.get("cycles") or {}
    return {"executee": True, "1_admissibilite": adm, "2_seuil": s2 >= T_SAT_MIN, "3_veto": ds >= T_VETO,
            "4_non_regression": ds >= T_D_SAT and df <= T_D_FREQ and dd <= T_D_DUR,
            "5_activite": a_positive(t2) > 0,
            "6_cycles": ("donnees_insuffisantes" if (cyc.get("complets") or 0) < MIN_CYCLES
                         else bool(cyc.get("part_sans_rupture") is not None
                                   and cyc["part_sans_rupture"] >= CYCLE_MIN_SHARE)),
            "d_sat_T2_T1": ds, "d_freq_T2_T1": df, "d_duree_T2_T1": dd}


def verdict_transfert(by_seed: Dict[int, Optional[dict]], n_expected: int = len(FINAL_SEEDS)) -> dict:
    """Règles 1-6 sur CHACUNE des graines. Rejet : 1, 2 ou 3 (ou T2 refusé par la chaîne) sur une graine.
    Confirmé : 1-5 sur toutes. Sinon non démontré. Unité absente : non concluant (jamais un succès)."""
    missing = [s for s, u in by_seed.items() if u is None]
    if len(by_seed) < n_expected or missing:
        return {"verdict": "non_concluant", "motif": "résultat absent", "graines_absentes": missing}
    per = {s: transfer_rules(u["configurations"]) for s, u in by_seed.items()}
    rej = sorted(s for s, r in per.items() if not r["executee"]
                 or not (r["1_admissibilite"] and r["2_seuil"] and r["3_veto"]))
    if rej:
        return {"verdict": "transfert_rejete", "motif": "règle 1, 2 ou 3 (ou T2 refusé)", "graines": rej,
                "par_graine": per}
    weak = sorted(s for s, r in per.items() if not (r["4_non_regression"] and r["5_activite"]))
    if weak:
        return {"verdict": "transfert_non_demontre", "motif": "règle 4 ou 5 non satisfaite", "graines": weak,
                "par_graine": per}
    return {"verdict": "transfert_confirme", "motif": "règles 1-5 sur toutes les graines (6 notée)",
            "par_graine": per}


def recommandation_globale(verdicts: Dict[str, dict]) -> dict:
    """Aucune recommandation globale si une entreprise n'est pas confirmée ; un NO GO n'invalide pas les autres."""
    ok = sorted(c for c, v in verdicts.items() if v["verdict"] == "reference_confirmee")
    ko = sorted(c for c in verdicts if c not in ok)
    return {"globale": "aucune recommandation globale" if ko or set(verdicts) != set(COMPANIES)
            else "référence H_F0 confirmée pour les six entreprises (qualification expérimentale, synthétique)",
            "qualification_limitee": ok, "no_go": ko}


# ------------------------------------------------------------------------------------------------- analyse
def load_population(out: Path, seeds, population: str, company: str) -> Dict[int, Optional[dict]]:
    res = {}
    for s in seeds:
        f = out / (f"simplifie/{s}/{company}.json" if population == "simplifie" else f"reel/{s}/T0_T1_T2.json")
        res[s] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return res


def analyse(out: Path, seeds, n_expected: int) -> dict:
    simp = {c: verdict_simplifie(c, load_population(out, seeds, "simplifie", c), n_expected) for c in COMPANIES}
    real = verdict_transfert(load_population(out, seeds, "reel", REAL_COMPANY), n_expected)
    inc = [e for e in read_journal(out) if e.get("evenement") == "incident"]
    return {"protocole": PROTOCOL, "graines": list(seeds), "moteur_simplifie": simp,
            "recommandation": recommandation_globale(simp), "chaine_reelle_supermarche": real,
            "incidents": inc, "portee": "données synthétiques ; ni validation réelle ni recommandation commerciale"}


# ------------------------------------------------------------------------------------------------ commandes
def cmd_essai(out: Path, days: int) -> int:
    out = out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise Refus("essai : sortie obligatoirement HORS dépôt (dossier QA possédé).")
    check_seeds([TRIAL_SEED], "essai")
    if not (out / ".horizon-owner.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / ".horizon-owner.json").write_text(
            '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    journal(out, evenement="debut_essai", graine=TRIAL_SEED, jours=days, sha=_git("rev-parse", "HEAD"),
            configuration=config_digest()["_ensemble"])
    code = run_units(out, [TRIAL_SEED], days)
    rep = analyse(out, [TRIAL_SEED], 1)
    rep["libelle"] = "ESSAI TECHNIQUE (graine 50586, 30 jours) : aucune conclusion, jamais comparé"
    p = out / "analyse.json"
    p.unlink(missing_ok=True)                   # l'analyse d'essai est recalculable (pas les unités)
    save_once(p, rep)
    journal(out, evenement="fin_essai", code=code)
    return code


def cmd_ouverture(a) -> int:
    out = Path(a.out).resolve()
    head = _git("rev-parse", "HEAD")
    digest = config_digest()
    check_seeds(list(FINAL_SEEDS), "ouverture")
    check_tree(head, a.sha_gel, _git("status", "--porcelain", "--untracked-files=no"),
               (ROOT / PROTOCOL).read_text(encoding="utf-8"))
    day = check_authorization(a.autorisation, head)
    ci = check_ci(a.ci_evidence, head, gh_verify)
    seal = check_seal(out, head, digest, a.reprise)
    g = free_gib()
    if g is not None and g < MIN_FREE_GIB:
        raise Refus(f"ouverture refusée : RAM libre {g:.2f} Gio < {MIN_FREE_GIB} Gio.")
    if seal is None:                            # sceau écrit AVANT la première unité
        save_once(out / SEAL_NAME, {"ouvert_le": datetime.datetime.now().isoformat(timespec="seconds"),
                                    "autorisation": a.autorisation, "date_autorisation": day, "sha": head,
                                    "ci": ci, "configuration": digest, "python": sys.version.split()[0],
                                    "politique": "ouverture unique ; aucun rejeu ; résultat publié tel quel"})
    journal(out, evenement="reprise" if seal else "ouverture", sha=head)
    code = run_units(out, FINAL_SEEDS, None)
    journal(out, evenement="fin_execution", code=code)
    return code


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("essai")
    e.add_argument("--out", required=True)
    e.add_argument("--days", type=int, default=TRIAL_DAYS)
    o = sub.add_parser("ouverture")
    o.add_argument("--autorisation")
    o.add_argument("--sha-gel")
    o.add_argument("--ci-evidence")
    o.add_argument("--reprise", action="store_true")
    o.add_argument("--out", default=str(OUT))
    u = sub.add_parser("unite")
    u.add_argument("--population", choices=("simplifie", "reel"), required=True)
    u.add_argument("--seed", type=int, required=True)
    u.add_argument("--company", required=True)
    u.add_argument("--days", type=int)
    u.add_argument("--path", required=True)
    n = sub.add_parser("analyse")
    n.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.cmd == "essai":
        return cmd_essai(Path(a.out), a.days)
    if a.cmd == "ouverture":
        return cmd_ouverture(a)
    if a.cmd == "unite":
        if a.company not in COMPANIES:
            raise Refus("entreprise hors protocole.")
        if a.seed not in FINAL_SEEDS + (TRIAL_SEED,):
            raise Refus(f"graine {a.seed} refusée.")
        return child(a.population, a.seed, a.company, a.days, Path(a.path))
    out = Path(a.out)
    seal = out / SEAL_NAME
    seeds = list(FINAL_SEEDS) if seal.exists() else [TRIAL_SEED]
    rep = analyse(out, seeds, len(seeds))
    p = out / "analyse.json"
    save_once(p, rep)
    print(json.dumps({c: v["verdict"] for c, v in rep["moteur_simplifie"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
