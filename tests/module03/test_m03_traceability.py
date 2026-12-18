"""La matrice de traçabilité, le registre des défauts et les tests restent cohérents."""
from __future__ import annotations

import re
from pathlib import Path

from m03_defects import KNOWN_DEFECTS, RESOLVED_DEFECTS

HERE = Path(__file__).parent
MATRIX = HERE.parents[1] / "docs" / "module_03" / "MATRICE_TRACABILITE.md"
SHORT = {"probes", "parsing", "files", "business", "integrity", "companies", "reader", "mapping", "mapping_companies",
         "assembly_companies", "assembly_properties", "assembly_api", "l06_versioning", "l06_api", "l07_audit",
         "l07_incremental", "l07_api",
         "l07_companies", "l08_invalid_chars", "l08_exact", "l08_resources", "l08_reimport", "l08_queue",
         "l08_api", "l08_streaming", "l08_delta", "l09_service", "l09_api", "l09_limits", "l10_consent", "l10_routes",
         "l10_queue"}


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


def test_resolved_defects_are_marked_in_the_matrix_and_no_longer_expected_to_fail():
    """Un défaut corrigé (lot L02 et suivants) quitte le registre actif : la matrice le dit « RÉSOLU » et
    plus aucun test ne l'attend en échec."""
    text = MATRIX.read_text(encoding="utf-8")
    code = "\n".join(_sources().values())
    assert not set(RESOLVED_DEFECTS) & set(KNOWN_DEFECTS)
    for ident in RESOLVED_DEFECTS:
        row = next((line for line in text.splitlines() if line.startswith(f"| {ident} |")), "")
        assert "RÉSOLU" in row, f"{ident} : ligne de matrice sans « RÉSOLU »"
        assert f'known_defect("{ident}"' not in code, f"{ident} corrigé mais encore marqué xfail"


def test_every_used_defect_id_is_registered():
    used = set(re.findall(r'known_defect\("(ING-\d+)"', "\n".join(_sources().values())))
    assert used <= set(KNOWN_DEFECTS)


def test_no_generic_xfail_or_skip_in_module03():
    """Aucun xfail/skip direct : un défaut connu passe obligatoirement par `known_defect` (xfail strict,
    ciblé sur AssertionError, identifiant du registre)."""
    import ast
    offenders = []
    for path in HERE.glob("test_m03_*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in {"xfail", "skip", "skipif"}:
                offenders.append(f"{path.name}:{node.lineno}:{node.attr}")
    assert offenders == []


def test_known_defect_marker_is_strict_and_targeted(monkeypatch):
    # M03-L07 : le registre actif est vide ; le mécanisme est vérifié sur un défaut temporaire.
    from m03_defects import KnownDefect, known_defect
    ident = "ING-" + "98"
    monkeypatch.setitem(KNOWN_DEFECTS, ident, KnownDefect(ident, "P2", "contrôle", "cause", "retrait", "L07"))
    mark = known_defect(ident, "contrôle").mark
    assert mark.name == "xfail" and mark.kwargs["strict"] is True and mark.kwargs["raises"] is AssertionError
    assert mark.kwargs["reason"].startswith(ident + " ")
    import pytest
    with pytest.raises(KeyError):
        known_defect("ING-" + "99", "inconnu")


def test_module03_has_no_conftest():
    """Un conftest.py ici masquerait tests/conftest.py (`from conftest import …`).

    Régression du lot L00 découverte pendant L01 (RAPPORT_L00 §7).
    """
    assert not (HERE / "conftest.py").exists()
