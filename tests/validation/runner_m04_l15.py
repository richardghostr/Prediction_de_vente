"""Runner de la NOUVELLE validation finale du module 04 (L15). Préparé en consolidation, **non exécuté**.

Protocole : `docs/module_04/PROTOCOLE_L15.md`. Critères et seuils : ceux de L11, gelés (`PLAN_VALIDATION.md` §4,
arbitrages a-i de `PROTOCOLE_L11.md` §4), appliqués par les mêmes fonctions (`runner_m04_l11`), jamais recopiés.

Trois moteurs sur les mêmes fichiers, un sous-processus à la fois :
- **M04 consolidé** (code courant, arbre propre exigé) : graines d'apprentissage 42 et 7 → les 9 critères gelés ;
- **L00** (`3b1f1b7`, extrait par `git archive`) : la référence des critères, comme en L11 ;
- **M04 L11** (`e898445`, extrait par `git archive`) : graine 42, **indicateurs complémentaires** seulement
  (définis avant mesure, sans verdict).

Verrous propres à L15 (indépendants de ceux de L11) :
1. autorisation écrite (`--autorisation`) ET `HORIZON_M04_L15_AUTORISE=1`, sinon refus avant toute génération ;
2. sceau `benchmark/l15_ouverture.json` écrit AVANT toute génération ; s'il existe : refus (aucun rejeu) ;
3. **graines tirées à l'ouverture** (`secrets`), hors de toute graine connue du dépôt, et écrites dans le sceau :
   aucune graine finale n'existe avant l'autorisation, personne ne peut régler le moteur dessus ;
4. générateur inchangé : empreinte de `m04_synth.py` (fins de ligne normalisées) égale à celle gelée dans le
   protocole, sinon refus (le générateur ne peut pas être rendu plus facile) ;
5. arbre de travail propre (`src`, `configs`, `tests/validation`, générateur), sinon refus.

Essai technique autorisé avant L15 : `--jeu dev` (graines de développement de L10), sans conclusion.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner_m04_l11 as rn  # noqa: E402

ROOT = rn.ROOT
SEAL = ROOT / "docs" / "module_04" / "benchmark" / "l15_ouverture.json"
AUTH_ENV = "HORIZON_M04_L15_AUTORISE"
L11_COMMIT = "e898445"
N_SEEDS = 5
SEED_RANGE = (100_000, 1_000_000)
# Empreinte gelée du générateur (contenu de m04_synth.py, fins de ligne LF) au moment de la préparation de L15.
GENERATOR = ROOT / "tests" / "performance" / "m04_synth.py"
GENERATOR_SHA256 = "56f33724238e6c4c004523abfd92633cb6c8f7d1ee6949bc1c81dccbff9b3d5d"
# Graines déjà utilisées par le dépôt (développement, bancs L11-BIS / L12, premier jeu final consommé) : exclues.
KNOWN_SEEDS = frozenset({20261224, 20261225, 30101, 30102, 30103, 30201, 30202, 30203,
                         *range(30301, 30309), 91001, 91002, 91003, 91004, 91005})


class SealedError(RuntimeError):
    """Jeu final L15 demandé sans autorisation, déjà ouvert, ou conditions de reproductibilité absentes."""


def generator_sha256(path: Path = GENERATOR) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def draw_seeds(n: int = N_SEEDS, known: Sequence[int] = tuple(KNOWN_SEEDS), rng=None) -> List[int]:
    """Graines nouvelles, distinctes, hors des graines connues ; tirage cryptographique (jamais une suite fixe)."""
    rng = rng or secrets.SystemRandom()
    out: List[int] = []
    known = set(known)
    while len(out) < n:
        s = rng.randrange(*SEED_RANGE)
        if s not in known and s not in out:
            out.append(s)
    return out


def check_opening(authorization: Optional[str], dirty: bool) -> None:
    """Toutes les conditions d'ouverture, vérifiées AVANT toute écriture et toute génération."""
    if not authorization or os.environ.get(AUTH_ENV) != "1":
        raise SealedError(f"jeu final L15 refusé : autorisation absente (--autorisation et {AUTH_ENV}=1)")
    if SEAL.exists():
        raise SealedError(f"jeu final L15 déjà ouvert ({SEAL.name}) : aucun rejeu, le résultat publié reste celui-là")
    if dirty:
        raise SealedError("jeu final L15 refusé : arbre de travail modifié — SHA non reproductible")
    got = generator_sha256()
    if got != GENERATOR_SHA256:
        raise SealedError(f"jeu final L15 refusé : générateur modifié (empreinte {got[:12]}…, gelée "
                          f"{GENERATOR_SHA256[:12]}…)")


def write_seal(authorization: str, sha: str, seeds: List[int], argv: List[str]) -> None:
    doc = {"opened_at": datetime.datetime.now().isoformat(timespec="seconds"), "authorization": authorization,
           "git_sha": sha, "generator_sha256": generator_sha256(), "seeds": seeds, "command": argv,
           "policy": "ouverture unique ; graines tirées à l'ouverture ; échec publié tel quel ; aucun seuil "
                     "modifié ; jamais rejoué (PROTOCOLE_L15.md)"}
    tmp = SEAL.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if SEAL.exists():
        tmp.unlink()
        raise SealedError("sceau L15 déjà présent")
    os.replace(tmp, SEAL)


def seeds_for(jeu: str, authorization: Optional[str], dirty: bool, sha: str, argv: List[str]) -> Dict[str, List[int]]:
    if jeu == "dev":
        return rn.seeds_for("dev")
    if jeu != "final":
        raise ValueError(f"jeu inconnu : {jeu}")
    check_opening(authorization, dirty)
    seeds = draw_seeds()
    write_seal(authorization, sha, seeds, argv)                 # AVANT toute génération
    return {c: list(seeds) for c in rn.COMPANIES}


def extract(commit: str, work: Path, name: str) -> Path:
    """Code exact d'un commit (`git archive <commit> src configs`), empreinte publiée ; réutilisé seulement si
    l'empreinte concorde."""
    import io
    import subprocess
    import tarfile
    dest = work / name
    stamp = dest / "source.json"
    blob = subprocess.run(["git", "archive", "--format=tar", commit, "src", "configs"], cwd=ROOT,
                          capture_output=True, check=True).stdout
    digest = hashlib.sha256(blob).hexdigest()
    full = subprocess.run(["git", "rev-parse", commit], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    if stamp.exists():
        s = json.loads(stamp.read_text(encoding="utf-8"))
        if s.get("commit") == full and s.get("archive_sha256") == digest:
            return dest
        raise RuntimeError(f"extraction de {dest} étrangère à {commit} : dossier de travail à renouveler")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob)) as t:
        t.extractall(dest, filter="data")
    stamp.write_text(json.dumps({"commit": full, "archive_sha256": digest}), encoding="utf-8")
    return dest


# --------------------------------------------------------------------------- indicateurs complémentaires
COMPLEMENTARY = (
    "weekly_WAPE, WAPE et biais de M04 consolidé, M04 L11 et L00 sur la population commune aux TROIS moteurs",
    "ratio par profil (M04 consolidé / meilleure baseline et M04 L11 / meilleure baseline)",
    "part de prévisions positives sur les séries toujours nulles (effet de Z1)",
    "abstentions et couverture de chaque moteur",
    "couverture 50 / 80 / 95 % centrale et effectifs par niveau, M04 consolidé et M04 L11",
    "dispersion entre graines de la weekly_WAPE (min, max)",
)


def complementary(seed_result: Dict[str, Any], ref: Dict[str, Any], d: Dict[str, Any]) -> Dict[str, Any]:
    """Indicateurs complémentaires (définis avant mesure, sans verdict) : consolidé vs `e898445` vs L00."""
    import numpy as np
    import pandas as pd
    from src.models import uncertainty
    from src.models.registry import load_json
    if seed_result.get("status") != "mesuré" or ref.get("status") != "ok":
        return {"status": "non mesuré", "motif": "un moteur n'a pas été mesuré"}
    cons = d["m04"][42]
    frames = {}
    for name, r in (("m04_consolide", cons), ("m04_l11", ref)):
        p = pd.read_csv(Path(r["report_dir"]) / "test_predictions.csv")
        sel = load_json(Path(r["run_dir"]) / "run.json")["selected"]
        frames[name] = p[p["model"] == sel].assign(origin=lambda x: x["origin"].astype(str))
        if name == "m04_consolide":
            for b in rn.BASELINES:
                if b in set(p["model"]):
                    frames[b] = p[p["model"] == b].assign(origin=lambda x: x["origin"].astype(str))
    frames["l00"] = pd.read_csv(Path(d["l00_dir"]) / "l00_test.csv").assign(origin=lambda x: x["origin"].astype(str))
    keys = rn.common_rows(frames)
    out: Dict[str, Any] = {"status": "mesuré", "common_rows": len(keys),
                           "engines": {k: rn.unit_metrics(rn.restrict(v, keys)) for k, v in frames.items()},
                           "abstentions": {k: int((v[v["h"] <= 7]["y_true"].notna() & v[v["h"] <= 7]["y_pred"].isna()
                                                   ).sum()) for k, v in frames.items()},
                           "profiles": {}, "intervals": {}}
    prof = d["profiles"]
    for pr in sorted(set(prof.values())):
        ks = {k for k in keys if prof.get(k[0]) == pr}
        m = {e: rn.unit_metrics(rn.restrict(frames[e], ks))["weekly_WAPE"] for e in frames}
        base = [m[b] for b in rn.BASELINES if m.get(b) is not None]
        best = min(base) if base else None
        out["profiles"][pr] = {"weekly_WAPE": m,
                               "ratio_m04_consolide": (m["m04_consolide"] / best) if best and m["m04_consolide"]
                               is not None else None,
                               "ratio_m04_l11": (m["m04_l11"] / best) if best and m["m04_l11"] is not None else None}
        if pr == "toujours_nul":
            for e in ("m04_consolide", "m04_l11", "l00"):
                mm = rn.restrict(frames[e], ks)
                out["profiles"][pr][f"share_positive_{e}"] = rn._f((mm["y_pred"] > 0).mean()) if len(mm) else None
    for name, r in (("m04_consolide", cons), ("m04_l11", ref)):
        day = (load_json(Path(r["run_dir"]) / "quantiles.json") or {}).get("day")
        mm = rn.restrict(frames[name], keys)
        q = uncertainty.quantiles(day, mm["y_pred"].to_numpy(float)) if day else {}
        y = mm["y_true"].to_numpy(float)
        iv = {}
        for lv, (lo, hi) in {"50": (0.25, 0.75), "80": (0.1, 0.9), "95": (0.025, 0.975)}.items():
            if lo in q and hi in q and np.isfinite(q[lo]).all() and np.isfinite(q[hi]).all():
                iv[lv] = {"coverage": float(((y >= q[lo]) & (y <= q[hi])).mean()), "rows": int(len(y))}
            else:
                iv[lv] = {"coverage": None, "rows": int(len(y)), "motif": "niveau non étalonné (abstention)"}
        out["intervals"][name] = iv
    return out


# --------------------------------------------------------------------------- rapport automatique
ENGINES = ("m04_consolide", "m04_l11", "l00")


def _num(x, pct: bool = False) -> str:
    if x is None:
        return "—"
    return f"{100 * x:.1f} %".replace(".", ",") if pct else f"{x:.4f}".replace(".", ",")


def render_report(doc: Dict[str, Any]) -> str:
    """Rapport Markdown produit depuis le JSON de résultat, sans aucun calcul de critère (ceux du runner L11).

    Verdict mécanique : « aucune conclusion » sur le développement ; sinon GO technique seulement si les 9
    critères sont « satisfait », NO GO dans tous les autres cas (un critère non vérifiable n'est pas satisfait).
    La décision reste au propriétaire. Les indicateurs complémentaires n'ont pas de verdict.
    """
    crit = doc.get("criteria") or {}
    n_ok = sum(1 for v in crit.values() if (v or {}).get("status") == "satisfait")
    if doc.get("jeu") != "final":
        verdict = "aucune conclusion (essai technique sur les données de développement)"
    elif len(crit) == 9 and n_ok == 9:
        verdict = "GO technique : 9 critères gelés sur 9 satisfaits (décision du propriétaire)"
    else:
        verdict = f"NO GO : {n_ok} critère(s) gelé(s) sur {len(crit) or 9} satisfait(s)"
    g = doc.get("git") or {}
    L = [f"# {doc.get('label') or 'Validation M04-L15'}", "",
         "Rapport produit automatiquement par `tests/validation/runner_m04_l15.py` depuis le JSON de résultat. "
         "Ne pas le modifier à la main : toute lecture complémentaire va dans `RAPPORT_L15.md`.", "",
         f"- SHA mesuré : `{g.get('sha')}` (arbre {'modifié' if g.get('dirty') else 'propre'})",
         f"- Références : L00 `{(doc.get('l00_source') or {}).get('commit')}`, M04 L11 "
         f"`{(doc.get('m04_l11_source') or {}).get('commit')}`",
         f"- Durée : {doc.get('elapsed_s') if doc.get('elapsed_s') is not None else '—'} s ; Python "
         f"{doc.get('python') or '—'}",
         f"- **Verdict mécanique : {verdict}**", "",
         "## Critères gelés (fonctions du runner L11, seuils inchangés)", "", "| Critère | Statut | Motif |",
         "|---|---|---|"]
    for k, v in crit.items():
        v = v or {}
        L.append(f"| {k} | {v.get('status')} | {v.get('motif') or ''} |")
    L += ["", "## Indicateurs complémentaires (définis avant mesure, sans verdict)", ""]
    L += [f"- {x}" for x in doc.get("complementary_indicators") or COMPLEMENTARY]
    for company, rows in (doc.get("complementary") or {}).items():
        L += ["", f"### Entreprise « {company} »", "",
              "| Graine | Lignes communes | weekly_WAPE consolidé | weekly_WAPE L11 | weekly_WAPE L00 | "
              "Abstentions (cons. / L11 / L00) | Couverture 80 % (cons. / L11) |", "|---|---|---|---|---|---|---|"]
        disp: Dict[str, List[float]] = {e: [] for e in ENGINES}
        for r in rows:
            if r.get("status") != "mesuré":
                L.append(f"| {r.get('seed_label')} | non mesuré : {r.get('motif')} | | | | | |")
                continue
            eng, ab, iv = r.get("engines") or {}, r.get("abstentions") or {}, r.get("intervals") or {}
            wk = {e: (eng.get(e) or {}).get("weekly_WAPE") for e in ENGINES}
            for e, x in wk.items():
                if x is not None:
                    disp[e].append(x)
            c80 = [((iv.get(e) or {}).get("80") or {}).get("coverage") for e in ("m04_consolide", "m04_l11")]
            L.append(f"| {r.get('seed_label')} | {r.get('common_rows')} | {_num(wk['m04_consolide'])} | "
                     f"{_num(wk['m04_l11'])} | {_num(wk['l00'])} | "
                     f"{' / '.join(str(ab.get(e, '—')) for e in ENGINES)} | "
                     f"{' / '.join(_num(x, pct=True) for x in c80)} |")
        L.append("")
        L.append("Dispersion entre graines (weekly_WAPE min – max) : " + " ; ".join(
            f"{e} {_num(min(v))} – {_num(max(v))}" if v else f"{e} —" for e, v in disp.items()))
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- orchestration
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jeu", choices=("dev", "final"), required=True)
    ap.add_argument("--autorisation")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--companies", default="long,court")
    ap.add_argument("--ci-evidence")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt (dossier QA temporaire)")
    state = rn.git_state()
    # refus éventuel AVANT toute création de dossier ou de donnée
    seeds = seeds_for(a.jeu, a.autorisation, state["dirty"], state["sha"], sys.argv)
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(
        '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    l00 = rn.extract_l00(work)
    l00_src = json.loads((l00 / "l00_source.json").read_text(encoding="utf-8"))
    if not rn.verify_l00_source(l00_src):
        raise RuntimeError(f"référence L00 étrangère à {rn.L00_COMMIT}")
    ref_code = extract(L11_COMMIT, work, "m04_l11_src")
    out = Path(a.out)
    header = {"runner": "tests/validation/runner_m04_l15.py", "jeu": a.jeu, "git": state, "l00_source": l00_src,
              "m04_l11_source": json.loads((ref_code / "source.json").read_text(encoding="utf-8")),
              "complementary_indicators": list(COMPLEMENTARY)}
    started = time.perf_counter()
    per: Dict[str, List[Dict[str, Any]]] = {}
    comp: Dict[str, List[Dict[str, Any]]] = {}
    for c in [x for x in a.companies.split(",") if x]:
        per[c], comp[c] = [], []
        for i, s in enumerate(seeds[c], 1):
            base = work / f"{c}_{s if a.jeu == 'dev' else 'g' + str(i)}"
            info = rn.prepare_data(c, s, base / "data")
            d: Dict[str, Any] = {"m04": {}, "profiles": info["profiles"]}
            for ts in rn.TRAINING_SEEDS:
                rd = base / f"m04_seed{ts}"
                rn.write_config(ROOT / "configs" / "pipeline.yaml", base / "data", rd, ts, info["overrides"])
                d["m04"][ts] = rn.run_child("m04", rd, work, ROOT)
            rd = base / "l00"
            rn.write_config(l00 / "configs" / "pipeline.yaml", base / "data", rd, 42, info["overrides"])
            d["l00"] = rn.run_child("l00", rd, work, l00)
            d["l00_dir"] = str(rd)
            rd = base / "m04_l11"
            rn.write_config(ref_code / "configs" / "pipeline.yaml", base / "data", rd, 42, info["overrides"])
            ref = rn.run_child("m04", rd, work, ref_code)
            print(f"{c} graine {i} : M04 {[d['m04'][t].get('status') for t in rn.TRAINING_SEEDS]} "
                  f"L00 {d['l00'].get('status')} M04-L11 {ref.get('status')}", flush=True)
            try:
                r = rn.analyse_seed(c, s, d)
            except Exception as exc:                      # publié tel quel, jamais exclu
                r = {"status": "non mesuré", "motif": f"analyse impossible : {type(exc).__name__}: {exc}"[:400]}
            try:
                cp = complementary(r, ref, d)
            except Exception as exc:
                cp = {"status": "non mesuré", "motif": f"{type(exc).__name__}: {exc}"[:400]}
            label = s if a.jeu == "dev" else f"graine finale {i}"
            r["data"] = {k: v for k, v in info.items() if k != "profiles"}
            r["seed_label"] = label
            per[c].append(r)
            comp[c].append({"seed_label": label, **cp,
                            "resources_m04_l11": {k: ref.get(k) for k in ("train_s", "test_s", "peak_rss_tree_mib")}})
            rn.checkpoint(work, out, {**header, "complementary": comp}, per, f"{c} graine {i}/{len(seeds[c])}")
    crit = rn.criteria(per, a.ci_evidence, state["sha"])
    rn.strip_rows(per)
    doc = {**header,
           "label": ("ESSAI TECHNIQUE sur les données de DÉVELOPPEMENT : aucune conclusion"
                     if a.jeu == "dev" else "VALIDATION FINALE L15 — résultat publié tel quel"),
           "python": sys.version.split()[0], "elapsed_s": round(time.perf_counter() - started, 1),
           "criteria": crit, "per_company_seed": per, "complementary": comp}
    rn.write_json_atomic(out, doc)
    out.with_name(out.stem + ".partiel.json").unlink(missing_ok=True)
    md = out.with_suffix(".md")                       # rapport automatique, à côté du JSON
    tmp = md.with_name(md.name + ".tmp")
    tmp.write_text(render_report(doc), encoding="utf-8")
    os.replace(tmp, md)
    print(json.dumps({k: v.get("status") for k, v in crit.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
