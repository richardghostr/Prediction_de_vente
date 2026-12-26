"""K5 (protocole de la consolidation complémentaire §6.3) : la partie finale scellée des jeux publics n'est
jamais lue par un script de développement.

- Seul `realdata_m04_k5.py` construit un chemin vers `sealed/`, et uniquement pour l'ÉCRIRE (`_write_csv`).
- Aucun autre script des bancs ni du runner ne construit ce chemin.
- Les bancs K5 ne lisent que `dev/`.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "tests" / "performance" / "realdata_m04_k5.py"
BENCH = ROOT / "tests" / "performance" / "experiment_m04_k5_reel.py"
# chemin vers le dossier scellé : « / "sealed" » (pathlib) ou une chaîne contenant « sealed/ » ou « sealed\ »
SEALED_PATH = re.compile(r"""/\s*["']sealed["']|["'][^"'\n]*sealed[/\\][^"'\n]*["']""")


def _scripts():
    for d in ("performance", "validation"):
        yield from sorted((ROOT / "tests" / d).glob("*.py"))


def test_only_the_preparation_script_builds_a_sealed_path():
    offenders = [p.name for p in _scripts() if p != PREP and SEALED_PATH.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_preparation_script_only_writes_the_sealed_part():
    lines = [ln for ln in PREP.read_text(encoding="utf-8").splitlines() if SEALED_PATH.search(ln)]
    assert lines, "la préparation doit écrire la partie scellée"
    for ln in lines:
        # écriture atomique (`_write_csv`) ou nom publié dans le manifeste ("file": ...) ; jamais une lecture
        assert "_write_csv(" in ln or '"file":' in ln, ln
    assert not re.search(r"read_\w+\([^)]*sealed", PREP.read_text(encoding="utf-8"))


def test_k5_bench_reads_development_history_only():
    src = BENCH.read_text(encoding="utf-8")
    assert '"dev" / "canonical.csv"' in src
    assert not SEALED_PATH.search(src)
    assert "HORIZON_M04_REEL_FINAL_AUTORISE" not in src


def test_pattern_detects_sealed_paths():
    assert SEALED_PATH.search('root / "sealed" / "x.csv"')
    assert SEALED_PATH.search("open('data/sealed/x.csv')")
    assert not SEALED_PATH.search('doc["sealed"] = 1')
