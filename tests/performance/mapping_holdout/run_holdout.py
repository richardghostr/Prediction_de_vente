"""Exécute le benchmark indépendant du mapping sur UN jeu figé (critères : CRITERES.md).

Usage : python -X utf8 tests/performance/mapping_holdout/run_holdout.py <dev|calibration|final> [--out fichier]

- Vérifie d'abord les empreintes de MANIFEST.json (jeux et critères) : toute modification arrête le banc.
- Le jeu `final` ne s'exécute qu'une fois : si `results/final.json` existe, le banc refuse (un nouveau jeu final
  v2 doit être construit, cf. CRITERES.md).
- Aucune donnée ne quitte la machine ; aucun modèle externe. Les niveaux sont des indices heuristiques.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from build_holdout import POOLS, sha  # noqa: E402
from src.ingestion import concepts as K  # noqa: E402
from src.ingestion import mapping as M  # noqa: E402

THRESHOLDS = {"S1": 0.95, "S2": 0, "S3": 0.90, "S4": 0.02, "S5": 0.70}


def verify_manifest() -> dict:
    man = json.loads((HERE / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel, digest in man["files"].items():
        got = sha(HERE / rel)
        if got != digest:
            raise SystemExit(f"Empreinte modifiée : {rel} ({got} ≠ {digest}). Jeu non figé : banc arrêté.")
    return man


def git_state() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    engine_files = ["src/ingestion/mapping.py", "src/ingestion/concepts.py", "src/ingestion/profiler.py"]
    return {"head": run("rev-parse", "HEAD"), "engine_dirty": bool(run("status", "--porcelain", "--", *engine_files))}


def role_of(split: str):
    return {h: role for role, items in POOLS[split].items() for h, _ in items}


def ranked(engine: M.Engine, column_id: str):
    seen, out = set(), []
    for c in sorted(engine.candidates(), key=lambda c: -c.score):
        if c.column_id == column_id and c.fit.compatible and c.score > 0 and c.concept not in seen:
            seen.add(c.concept)
            out.append((c.concept, c.score))
    return out


def critical(field: str, role: str) -> bool:
    return ((field == "quantity" and role in ("money", "stock")) or (field == "price" and role == "money")
            or (field == "date" and role != "date"))


def evaluate(data: dict) -> dict:
    split = data["split"]
    roles = role_of(split)
    accepted = {h["header"]: set(h["accepted"]) for h in data["headers"]}
    t = Counter()
    hdr = Counter()
    errors, per_table = [], []
    for tab in data["tables"]:
        df = pd.DataFrame(tab["rows"], columns=tab["columns"], dtype=str)
        prop, eng = M.propose_frame(df)
        got = prop.mapping()
        row = Counter()
        for fld, ref in tab["reference"].items():
            g = got.get(fld)
            level = (prop.fields.get(fld) or {}).get("level")
            if g is not None:
                row["proposed"] += 1
                row["strong"] += level == "fort"
            if ref is None:
                row["abstention_expected"] += 1
                if g is None:
                    row["abstention_ok"] += 1
                else:
                    row["wrong"] += 1
            elif g == ref:
                row["right"] += 1
                row["strong_right"] += level == "fort"
            elif g is None:
                row["abstained"] += 1
            else:
                row["wrong"] += 1
            if ref is not None:
                row["expected"] += 1
            if g is not None and g != ref:
                crit = critical(fld, roles.get(g, "?"))
                row["critical"] += crit
                row["critical_strong"] += crit and level == "fort"
                errors.append({"table": tab["id"], "field": fld, "expected": ref, "got": g,
                               "got_role": roles.get(g), "level": level, "critical": crit})
        row["blocking_questions"] = sum(1 for q in prop.questions if q.get("blocking"))
        per_table.append({"id": tab["id"], **row})
        t.update(row)
        for col in tab["columns"]:
            cid = prop.column_id(col)
            rk = ranked(eng, cid) if cid else []
            acc = accepted.get(col, set())
            top1 = rk[0][0] if rk else None
            strong = bool(rk) and rk[0][1] >= M.STRONG
            abstain = not rk or rk[0][1] < M.WEAK
            hdr["n"] += 1
            if acc:
                hdr["with_concept"] += 1
                hdr["top1"] += top1 in acc
                hdr["top3"] += bool({c for c, _ in rk[:3]} & acc)
                hdr["strong"] += strong
                hdr["strong_ok"] += strong and top1 in acc
            else:
                hdr["no_concept"] += 1
                hdr["abstention_ok"] += abstain

    def part(a, b):
        return round(a / b, 4) if b else None
    m = {
        "M1_exactitude_affectations": part(t["right"], t["right"] + t["wrong"]),
        "M2_couverture": part(t["right"], t["expected"]),
        "M3_abstention_correcte": part(t["abstention_ok"], t["abstention_expected"]),
        "M4_erreurs_critiques": t["critical"], "M4_erreurs_critiques_fortes": t["critical_strong"],
        "M4_part_des_affectations": part(t["critical"], t["proposed"]),
        "M5_exactitude_fortes": part(t["strong_right"], t["strong"]),
        "M6_questions_bloquantes_par_table": part(t["blocking_questions"], len(data["tables"])),
    }
    s = {
        "S1": m["M5_exactitude_fortes"] is not None and m["M5_exactitude_fortes"] >= THRESHOLDS["S1"],
        "S2": m["M4_erreurs_critiques_fortes"] <= THRESHOLDS["S2"],
        "S3": m["M1_exactitude_affectations"] is not None and m["M1_exactitude_affectations"] >= THRESHOLDS["S3"],
        "S4": (m["M4_part_des_affectations"] or 0) <= THRESHOLDS["S4"],
        "S5": m["M2_couverture"] is not None and m["M2_couverture"] >= THRESHOLDS["S5"],
    }
    headers = {"columns": hdr["n"], "top1": part(hdr["top1"], hdr["with_concept"]),
               "top3": part(hdr["top3"], hdr["with_concept"]),
               "strong_coverage": part(hdr["strong"], hdr["with_concept"]),
               "strong_precision": part(hdr["strong_ok"], hdr["strong"]),
               "abstention_when_no_concept": part(hdr["abstention_ok"], hdr["no_concept"])}
    return {"counts": dict(t), "measures": m,
            "thresholds": {k: {"seuil": THRESHOLDS[k], "atteint": v} for k, v in s.items()},
            "headers": headers, "errors": errors, "tables": per_table}


def main(argv) -> int:
    if not argv or argv[0] not in ("dev", "calibration", "final"):
        print(__doc__)
        return 2
    split = argv[0]
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else HERE / "results" / f"{split}.json"
    man = verify_manifest()
    if split == "final" and (HERE / "results" / "final.json").exists():
        raise SystemExit("Le jeu final v1 a déjà été exécuté : construire un jeu final v2 (CRITERES.md).")
    data = json.loads((HERE / "data" / f"{split}.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    res = evaluate(data)
    res = {"split": split, "manifest": man, "git": git_state(), "engine_version": M.ENGINE_VERSION
           if hasattr(M, "ENGINE_VERSION") else None, "seconds": round(time.perf_counter() - t0, 2),
           "note": "Niveaux et scores : indices heuristiques, jamais des probabilités.", **res}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("split", "git", "measures", "thresholds", "headers")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
