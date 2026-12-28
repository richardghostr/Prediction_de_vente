"""Audit de clôture M05 (lecture seule) : relit les résultats BRUTS publiés de L08-B, L09-A, L11, L11-BIS et
L11-TRANSFERT, sans aucune simulation, et publie `docs/module_05/benchmark/audit_cloture_m05.json`.

    python -X utf8 tests/validation/audit_cloture_m05.py [--check]

`--check` : recalcule et compare au fichier publié (aucune écriture). Aucune graine n'est générée ni rejouée."""
from __future__ import annotations

import hashlib
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BM = ROOT / "docs" / "module_05" / "benchmark"
OUT = BM / "audit_cloture_m05.json"
CONFIGS = ("T0", "T1", "T2")


def _v(x):
    return x.get("valeur") if isinstance(x, dict) else x


def _frac(x):
    return (x.get("numerateur"), x.get("denominateur")) if isinstance(x, dict) else (None, None)


def _agg(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "moyenne": round(st.mean(xs), 6), "mediane": round(st.median(xs), 6),
            "min": round(min(xs), 6), "max": round(max(xs), 6)}


def block(b: dict) -> dict:
    """Mesures d'une configuration, lues telles quelles (aucun recalcul de simulation)."""
    m, c = b["metriques"], b["comptes"]
    days, episodes = _frac(m["duree_moyenne_rupture"])
    ue = c.get("unites_executees") or {}
    ch = c.get("chaine") or {}
    cy = b.get("cycles") or {}
    tot = sum(ue.values()) or None
    return {"satisfaction": _v(m["taux_satisfaction_quantites"]), "frequence_rupture": _v(m["frequence_rupture"]),
            "jours_de_rupture": days, "episodes_de_rupture": episodes,
            "duree_moyenne_rupture": _v(m["duree_moyenne_rupture"]), "ventes_perdues": _v(m["ventes_perdues"]),
            "cycles_complets": cy.get("complets"), "cycles_sans_rupture": cy.get("sans_rupture"),
            "part_cycles_sans_rupture": cy.get("part_sans_rupture"), "cycles_evaluables": cy.get("evaluable"),
            "stock_moyen": _v(m["stock_moyen"]), "stock_max": _v(m["stock_max"]),
            "cout_comparable": _v(b["couts"]["total_comparable"]),
            "commandes_horizon_A": (c.get("commandes_executees") or {}).get("horizon_A", 0),
            "commandes_secours": (c.get("commandes_executees") or {}).get("repli", 0),
            "unites_horizon_A": ue.get("horizon_A", 0.0), "unites_secours": ue.get("repli", 0.0),
            "part_unites_horizon_A": (ue.get("horizon_A", 0.0) / tot) if tot else None,
            "niveaux": {k: ch.get(k) for k in ("A_commande_positive", "A_sans_commande", "B", "C")} if ch else None,
            "admissible": b["admissibilite"]["admissible"]}


def transfert_campaign(d: Path, seeds, sub: str = "reel") -> dict:
    per, chain = {}, {}
    for s in seeds:
        cf = json.loads((d / sub / str(s) / "T0_T1_T2.json").read_text(encoding="utf-8"))["configurations"]
        per[s] = {c: block(cf[c]) for c in CONFIGS}
        r = cf["T2"]["chaine_reelle"]
        chain[s] = {"modele_actif_du_run": r["modele_actif_du_run"], "modeles_par_emission": r["modeles_par_emission"],
                    "selections": r["selections"], "horizons_mesures": r["horizons_mesures"],
                    "methodes_par_serie_et_emission": r["methodes_par_serie_et_emission"],
                    "version_rattachee": r["version_rattachee"], "z1": r["z1"]}
    keys = [k for k, v in per[seeds[0]]["T1"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    agg = {c: {k: _agg([per[s][c][k] for s in seeds]) for k in keys} for c in CONFIGS}
    for c in CONFIGS:
        for lvl in ("A_commande_positive", "A_sans_commande", "B", "C"):
            vals = [(per[s][c]["niveaux"] or {}).get(lvl) for s in seeds]
            if any(v is not None for v in vals):
                agg[c]["niveau_" + lvl] = _agg(vals)
    deltas = {}
    for a, b in (("T2", "T0"), ("T2", "T1"), ("T1", "T0")):
        deltas[f"{a}-{b}"] = {k: _agg([per[s][a][k] - per[s][b][k] for s in seeds
                                       if per[s][a][k] is not None and per[s][b][k] is not None])
                              for k in ("satisfaction", "frequence_rupture", "stock_moyen", "cout_comparable",
                                        "commandes_horizon_A", "commandes_secours")}
    em = {}
    for s in seeds:
        for k, n in chain[s]["modeles_par_emission"].items():
            em[k] = em.get(k, 0) + n
    return {"par_graine": per, "chaine_par_graine": chain, "agregats": agg, "ecarts_apparies": deltas,
            "modeles_par_emission_total": em,
            "modele_actif_du_run": sorted({chain[s]["modele_actif_du_run"] for s in seeds})}


def tree_digest(d: Path) -> dict:
    files = sorted(p for p in d.rglob("*") if p.is_file())
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(d).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return {"fichiers": len(files), "octets": sum(p.stat().st_size for p in files), "sha256_ensemble": h.hexdigest()}


def git_clean(rel: str) -> bool:
    r = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip()


def build() -> dict:
    out = {"objet": "audit de clôture M05 — relecture des résultats bruts publiés, aucune simulation",
           "campagnes": {}}
    for name, rel in (("L08-B selection", "l08b/selection"), ("L09-A transfert", "l09/transfert"), ("L11", "l11"),
                      ("L11-BIS", "l11_bis"), ("L11-TRANSFERT", "l11_transfert")):
        d = BM / rel
        out["campagnes"][name] = {"emplacement": f"docs/module_05/benchmark/{rel}", **tree_digest(d),
                                  "conforme_au_commit": git_clean(f"docs/module_05/benchmark/{rel}")}
    for name in ("l11", "l11_bis", "l11_transfert"):
        a = BM / name / ("analyse.json" if (BM / name / "analyse.json").exists() else "analyse_provisoire.json")
        out["campagnes"][{"l11": "L11", "l11_bis": "L11-BIS", "l11_transfert": "L11-TRANSFERT"}[name]]["etat"] = \
            json.loads(a.read_text(encoding="utf-8"))["campagne"]["etat"]
    emp = json.loads((BM / "l11_bis_empreintes.json").read_text(encoding="utf-8"))
    ok = 0
    for e in emp:
        p = BM / "l11_bis" / e["fichier"]
        ok += int(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == e["sha256"])
    out["l11_bis_empreintes"] = {"publiees": len(emp), "conformes": ok}
    for p in (ROOT / "tests" / "validation", ROOT / "tests" / "performance"):
        sys.path.insert(0, str(p))
    import runner_m05_l11_transfert as RT
    import transfer_m05_l09 as L9
    out["l11_transfert"] = transfert_campaign(BM / "l11_transfert", list(RT.FINAL_SEEDS))
    out["l09a_transfert_developpement"] = transfert_campaign(BM / "l09", list(L9.MEASURE_SEEDS), "transfert")
    return out


def main(argv) -> int:
    rep = build()
    text = json.dumps(rep, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    if "--check" in argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == json.loads(text)
        print("conforme" if same else "DIFFÉRENT")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(OUT.relative_to(ROOT).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
