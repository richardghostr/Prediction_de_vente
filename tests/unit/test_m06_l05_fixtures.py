"""M06-L05 : les fixtures d'affichage de la recette suivent le catalogue réel des motifs (aucun texte inventé)."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "e2e"


def test_fixtures_follow_catalog():
    spec = importlib.util.spec_from_file_location("mk", HERE / "make_m06_l05_fixtures.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    saved = json.loads((HERE / "fixtures" / "m06_l05_motifs.json").read_text(encoding="utf-8"))
    assert saved == mk.build(), "fixtures M06-L05 obsolètes : relancer tests/e2e/make_m06_l05_fixtures.py"
    for code, m in saved["motifs"].items():
        assert m["level"] in ("B", "C") and m["text"] and m["code"] == code
