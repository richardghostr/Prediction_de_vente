"""Benchmark du mapping L03 : qualité (jeu d'évaluation séparé) et performance par nombre de colonnes.

Usage : python -X utf8 tests/performance/benchmark_mapping.py [--out rapport.json] [paliers de colonnes…]
        (défaut : 5 20 50 100 200)

Qualité, mesurée sur `tests/module03/m03_mapping_cases` :
- en-têtes seuls (`EVAL_HEADERS`, et `TUNING` à part pour comparaison) : exactitude top-1 et top-3,
  précision et couverture des suggestions fortes, abstention, par langue et par concept ;
- confusions quantité/montant, stock/ventes, entre dates ;
- entreprises K à X : champs justes, faux, abstentions, questions bloquantes (effort de confirmation) ;
- mémoire : réutilisation après publication, invalidation quand le contenu change.
Les scores sont des indices heuristiques, jamais des probabilités.

Performance : temps de suggestion (profil + moteur), de validation, de lecture de la mémoire (5 000 entrées),
mémoire du processus (K32GetProcessMemoryInfo) et pic d'allocation Python (tracemalloc). Données synthétiques,
base de mémoire dans un dossier temporaire supprimé à la fin. Un palier n'est lancé que si la mémoire physique
libre dépasse 0,75 Gio.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import tracemalloc
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tests" / "module03"))

from benchmark_contract import free_bytes  # noqa: E402
from benchmark_reader import process_memory  # noqa: E402
import m03_mapping_cases as C  # noqa: E402

from src.ingestion import concepts as K  # noqa: E402
from src.ingestion import mapping as M  # noqa: E402

warnings.filterwarnings("ignore")
MIN_FREE = int(0.75 * 1024 ** 3)
SAMPLE_ROWS = 2000


def _ranked(engine: M.Engine, column_id: str):
    """Concepts d'une colonne, du plus sûr au moins sûr (candidats compatibles, concept unique)."""
    seen, out = set(), []
    for c in sorted(engine.candidates(), key=lambda c: -c.score):
        if c.column_id == column_id and c.fit.compatible and c.score > 0 and c.concept not in seen:
            seen.add(c.concept)
            out.append((c.concept, c.score))
    return out


def _family(concept):
    return K.CONCEPTS[concept].family if concept in K.CONCEPTS else None


def header_quality(rows):
    per_lang, per_concept = defaultdict(Counter), defaultdict(Counter)
    total = Counter()
    confusions = Counter()
    for i, (header, lang, kind, accepted) in enumerate(rows):
        df = pd.DataFrame({header: C.content(kind, seed=i)})
        _p, eng = M.propose_frame(df)
        ranked = _ranked(eng, "c0")
        top1 = ranked[0][0] if ranked else None
        top3 = [c for c, _ in ranked[:3]]
        strong = bool(ranked) and ranked[0][1] >= M.STRONG
        abstain = not ranked or ranked[0][1] < M.WEAK
        ok1, ok3 = top1 in accepted, bool(set(top3) & set(accepted))
        for bucket in (total, per_lang[lang], per_concept[accepted[0]]):
            bucket["n"] += 1
            bucket["top1"] += ok1
            bucket["top3"] += ok3
            bucket["strong"] += strong
            bucket["strong_ok"] += strong and ok1
            bucket["abstain"] += abstain
        exp, got = _family(accepted[0]), _family(top1)
        if top1 and not ok1:
            if {exp, got} == {K.QTY, K.MONEY}:
                confusions["quantité ↔ montant"] += 1
            elif {exp, got} == {K.QTY, K.STOCK_F}:
                confusions["ventes ↔ stock"] += 1
            elif exp == got == K.DATE_F:
                confusions["date ↔ autre date"] += 1
            else:
                confusions[f"{accepted[0]} → {top1}"] += 1

    def rates(c):
        n = c["n"] or 1
        return {"n": c["n"], "top1": round(c["top1"] / n, 3), "top3": round(c["top3"] / n, 3),
                "strong_coverage": round(c["strong"] / n, 3),
                "strong_precision": round(c["strong_ok"] / c["strong"], 3) if c["strong"] else None,
                "abstention": round(c["abstain"] / n, 3)}
    return {"overall": rates(total), "by_language": {k: rates(v) for k, v in sorted(per_lang.items())},
            "by_concept": {k: rates(v) for k, v in sorted(per_concept.items())}, "confusions": dict(confusions)}


def case_quality():
    out, totals = {}, Counter()
    for key, make in sorted(C.SINGLE_CASES.items()):
        case = make()
        p, eng = M.propose_frame(case.frame)
        got = p.mapping()
        r = Counter()
        for fld, ref in case.reference.items():
            g = got.get(fld)
            if ref is None:
                r["abstention_ok" if g is None else "wrong"] += 1
            elif g == ref:
                r["right"] += 1
            elif g is None:
                r["abstained"] += 1
            else:
                r["wrong"] += 1
        r["blocking_questions"] = sum(1 for q in p.questions if q.get("blocking"))
        before = M.validate(eng, case.final, {})
        r["confirmations_to_publish"] = len(before.pending)
        after = M.validate(eng, case.final, case.answers)
        r["publishable_after_answers"] = int(after.ok)
        out[key] = dict(r)
        totals.update(r)
    return {"cases": out, "totals": dict(totals)}


def memory_quality():
    from src.ingestion import memory as mem
    v1, v2 = C.case_t()
    p0, eng = M.propose_frame(v1.frame)
    val = M.validate(eng, v1.final, {})
    spec = M.build_spec(eng, p0, v1.final, val, numbers={}, orders={}, source={"file": "t"}, audit={"user": "b"})
    mem.remember("bench-org", "bench-ws", M.learnable(spec, eng), spec.fingerprint)
    hints = mem.hints("bench-org", "bench-ws")
    p1, _ = M.propose_frame(v1.frame, hints)
    p2, _ = M.propose_frame(v2.frame, hints)
    other, _ = M.propose_frame(v1.frame, mem.hints("autre-org", "bench-ws"))
    return {"learned_entries": len(hints),
            "reused_on_same_file": sum(1 for s in p1.fields.values() if s.get("origin") == "memory"),
            "quantity_from_memory": p1.fields.get("quantity", {}).get("origin") == "memory",
            "invalidated_on_changed_content": [x["column"] for x in p2.memory.get("ignored", [])],
            "leak_to_other_organisation": sum(1 for s in other.fields.values() if s.get("origin") == "memory")}


def wide_frame(n_cols: int) -> pd.DataFrame:
    cols = {}
    pool = C.EVAL_HEADERS
    for i in range(n_cols):
        header, _lang, kind, _acc = pool[i % len(pool)]
        name = header if i < len(pool) else f"{header} {i // len(pool) + 1}"
        cols[name] = C.content(kind, n=SAMPLE_ROWS, seed=i)
    return pd.DataFrame(cols)


def performance(tiers):
    from src.ingestion import memory as mem
    from src.ingestion import profiler
    items = [(f"entete{i}", "quantity", {"kind": "number", "currency": False, "percent": False, "decimals": False,
                                         "convention": None}, f"Entête {i}") for i in range(5000)]
    mem.remember("perf-org", "perf-ws", items, "bench")
    out = []
    for n in tiers:
        free = free_bytes()
        if free < MIN_FREE:
            out.append({"columns": n, "skipped": f"mémoire libre insuffisante ({free / 1024 ** 3:.2f} Gio)"})
            continue
        df = wide_frame(n)
        tracemalloc.start()
        t0 = time.perf_counter()
        prof = profiler.profile_frame(df)
        t1 = time.perf_counter()
        eng = M.Engine(prof["columns"], df.head(200), [])
        proposal = eng.propose()
        t2 = time.perf_counter()
        mapping = {k: v for k, v in proposal.mapping().items() if v and k in M.IMPORT_FIELDS.values()}
        imp = {v: k for k, v in M.IMPORT_FIELDS.items()}
        M.validate(eng, {imp[k]: v for k, v in mapping.items()}, {})
        t3 = time.perf_counter()
        hints = mem.hints("perf-org", "perf-ws")
        t4 = time.perf_counter()
        _cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out.append({"columns": n, "rows": len(df), "profile_s": round(t1 - t0, 3), "suggest_s": round(t2 - t1, 3),
                    "validate_s": round(t3 - t2, 3), "memory_read_s": round(t4 - t3, 4),
                    "memory_entries": len(hints), "tracemalloc_peak_mib": round(peak / 1024 ** 2, 1),
                    "process": process_memory(), "free_gib_before": round(free / 1024 ** 3, 2)})
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    return out


def main(argv):
    out_path = None
    if "--out" in argv:
        i = argv.index("--out")
        out_path = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    tiers = [int(x) for x in argv] or [5, 20, 50, 100, 200]
    with tempfile.TemporaryDirectory(prefix="horizon-bench-mapping-") as tmp:
        os.environ["HORIZON_MAPPING_MEMORY_DB"] = str(Path(tmp) / "memory.sqlite")
        report = {"engine": M.ENGINE_VERSION, "thresholds": {"strong": M.STRONG, "medium": M.MEDIUM,
                                                             "weak": M.WEAK, "margin": M.MARGIN},
                  "evaluation_headers": header_quality(C.EVAL_HEADERS),
                  "tuning_headers": header_quality(C.TUNING)["overall"],
                  "companies_k_to_x": case_quality(), "memory": memory_quality(),
                  "performance": performance(tiers)}
        os.environ.pop("HORIZON_MAPPING_MEMORY_DB", None)
    text = json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False)
    if out_path:
        out_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
