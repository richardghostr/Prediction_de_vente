"""La matrice de traçabilité, le registre des défauts et les tests restent cohérents."""
from __future__ import annotations

import re
from pathlib import Path

from m03_defects import KNOWN_DEFECTS

HERE = Path(__file__).parent
MATRIX = HERE.parents[1] / "docs" / "module_03" / "MATRICE_TRACABILITE.md"
SHORT = {"probes", "parsing", "files", "business", "integrity", "companies"}


def _sources():
    return {p.stem.removeprefix("test_m03_"): p.read_text(encoding="utf-8") for p in HERE.glob("test_m03_*.py")}


def test_every_registered_defect_is_in_the_matrix_and_used_by_a_test():
    text = MATRIX.read_text(encoding="utf-8")
    code = "\n".join(_sources().values())
    for ident, d in KNOWN_DEFECTS.items():
        assert f"| {ident} |" in text, f"{ident} absent de la matrice"
        assert f'known_defect("{ident}"' in code, f"{ident} enregistré mais jamais testé"
        assert d.cause and d.removal and re.fullmatch(r"L\d\d", d.lot) and d.severity in {"P0", "P1", "P2", "P3"}


def test_every_test_cited_in_the_matrix_exists():
    text = MATRIX.read_text(encoding="utf-8")
    sources = _sources()
    cited = re.findall(r"`(\w+)::(test_\w+?)(\*)?`", text)
    assert cited
    for short, name, star in cited:
        assert short in SHORT, short
        if star:
            assert re.search(rf"def {name}\w*\(", sources[short]), f"{short}::{name}*"
        else:
            assert f"def {name}(" in sources[short], f"{short}::{name} introuvable"


def test_every_used_defect_id_is_registered():
    used = set(re.findall(r'known_defect\("(ING-\d+)"', "\n".join(_sources().values())))
    assert used <= set(KNOWN_DEFECTS)
