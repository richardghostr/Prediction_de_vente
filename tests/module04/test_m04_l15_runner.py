"""Préparation de L15 : verrous du runner de la nouvelle validation finale (jamais exécutée ici).

Aucun test ne génère de donnée finale : chaque refus est vérifié AVANT toute génération, et le chemin autorisé est
interrompu dès la première étape après l'écriture du sceau (dans un dossier temporaire).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
import runner_m04_l15 as r15  # noqa: E402


class Stop(Exception):
    pass


@pytest.fixture
def sealed_tmp(tmp_path, monkeypatch):
    seal = tmp_path / "l15_ouverture.json"
    monkeypatch.setattr(r15, "SEAL", seal)
    monkeypatch.setattr(r15.rn, "git_state", lambda: {"sha": "f" * 40, "l00_commit": "3b1f1b7", "dirty": False})
    return seal


def _main(tmp_path, *extra):
    return r15.main(["--jeu", "final", "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out.json"), *extra])


def test_refused_without_environment_authorization(tmp_path, sealed_tmp, monkeypatch):
    monkeypatch.delenv(r15.AUTH_ENV, raising=False)
    with pytest.raises(r15.SealedError, match="autorisation absente"):
        _main(tmp_path, "--autorisation", "message du propriétaire")
    assert not sealed_tmp.exists() and not (tmp_path / "work").exists()


def test_refused_without_written_authorization(tmp_path, sealed_tmp, monkeypatch):
    monkeypatch.setenv(r15.AUTH_ENV, "1")
    with pytest.raises(r15.SealedError, match="autorisation absente"):
        _main(tmp_path)
    assert not sealed_tmp.exists() and not (tmp_path / "work").exists()


def test_never_replayed_once_opened(tmp_path, sealed_tmp, monkeypatch):
    monkeypatch.setenv(r15.AUTH_ENV, "1")
    sealed_tmp.write_text("{}", encoding="utf-8")
    with pytest.raises(r15.SealedError, match="déjà ouvert"):
        _main(tmp_path, "--autorisation", "x")
    assert sealed_tmp.read_text(encoding="utf-8") == "{}" and not (tmp_path / "work").exists()


def test_refused_on_a_modified_tree(sealed_tmp, monkeypatch):
    monkeypatch.setenv(r15.AUTH_ENV, "1")
    with pytest.raises(r15.SealedError, match="arbre de travail modifié"):
        r15.check_opening("x", dirty=True)


def test_refused_if_the_generator_changed(sealed_tmp, monkeypatch):
    monkeypatch.setenv(r15.AUTH_ENV, "1")
    monkeypatch.setattr(r15, "GENERATOR_SHA256", "0" * 64)
    with pytest.raises(r15.SealedError, match="générateur modifié"):
        r15.check_opening("x", dirty=False)


def test_generator_fingerprint_is_frozen():
    """Toute modification du générateur fait échouer ce test : elle doit être visible et datée (PROTOCOLE_L15)."""
    assert r15.generator_sha256() == r15.GENERATOR_SHA256


def test_seeds_are_drawn_at_opening_outside_known_seeds():
    class Fake:
        def __init__(self, seq):
            self.seq = list(seq)

        def randrange(self, a, b):
            return self.seq.pop(0)
    known = sorted(r15.KNOWN_SEEDS)
    seeds = r15.draw_seeds(5, rng=Fake([known[0], 123456, 123456, known[-1], 234567, 345678, 456789, 567890]))
    assert seeds == [123456, 234567, 345678, 456789, 567890]
    real = r15.draw_seeds()
    assert len(set(real)) == 5 and not set(real) & r15.KNOWN_SEEDS
    assert all(r15.SEED_RANGE[0] <= s < r15.SEED_RANGE[1] for s in real)


def test_seal_with_seeds_is_written_before_any_generation(tmp_path, sealed_tmp, monkeypatch):
    import json
    monkeypatch.setenv(r15.AUTH_ENV, "1")
    seen = {}

    def first_step(work):
        seen["seal"] = json.loads(sealed_tmp.read_text(encoding="utf-8"))
        raise Stop()
    monkeypatch.setattr(r15.rn, "extract_l00", first_step)
    monkeypatch.setattr(r15.rn, "prepare_data", lambda *a, **k: pytest.fail("donnée générée"))
    with pytest.raises(Stop):
        _main(tmp_path, "--autorisation", "message daté du propriétaire")
    s = seen["seal"]
    assert len(s["seeds"]) == r15.N_SEEDS and not set(s["seeds"]) & r15.KNOWN_SEEDS
    assert s["generator_sha256"] == r15.GENERATOR_SHA256 and s["git_sha"] == "f" * 40
    assert s["authorization"] == "message daté du propriétaire"


def test_runner_holds_no_future_final_seed_and_reuses_frozen_criteria():
    src = Path(r15.__file__).read_text(encoding="utf-8")
    assert "FINAL_SEEDS" not in src and "sealed_seeds" not in src
    # seuils et critères : ceux du runner L11 (une seule définition)
    assert r15.rn.PROFILE_TOLERANCE == 1.05 and r15.rn.COVERAGE_80 == (0.75, 0.85)
    assert r15.rn.COVERAGE_95_MIN == 0.90 and r15.rn.STABILITY_MAX == 0.05 and r15.rn.RSS_MAX_MIB == 1024.0
    assert r15.SEAL.name == "l15_ouverture.json" and r15.SEAL != r15.rn.SEAL and r15.AUTH_ENV != r15.rn.AUTH_ENV


# --------------------------------------------------------------------------- rapport automatique
def _doc(jeu, statuses):
    crit = {f"{i + 1}_c": {"status": s, "motif": None if s == "satisfait" else "motif"} for i, s in enumerate(statuses)}
    comp = {"long": [{"status": "mesuré", "seed_label": "graine finale 1", "common_rows": 120,
                      "engines": {"m04_consolide": {"weekly_WAPE": 0.1}, "m04_l11": {"weekly_WAPE": 0.11},
                                  "l00": {"weekly_WAPE": None}},
                      "abstentions": {"m04_consolide": 0, "m04_l11": 0, "l00": 3},
                      "intervals": {"m04_consolide": {"80": {"coverage": 0.8, "rows": 120}},
                                    "m04_l11": {"80": {"coverage": None, "rows": 120, "motif": "abstention"}}}},
                     {"status": "non mesuré", "seed_label": "graine finale 2", "motif": "un moteur n'a pas été mesuré"}]}
    return {"jeu": jeu, "label": "x", "git": {"sha": "a" * 40, "dirty": False}, "criteria": crit, "complementary": comp,
            "l00_source": {"commit": "3b1f1b7"}, "m04_l11_source": {"commit": "e898445"}}


def test_report_dev_never_concludes():
    md = r15.render_report(_doc("dev", ["satisfait"] * 9))
    assert "aucune conclusion" in md and "GO technique" not in md


def test_report_final_go_only_when_all_nine_satisfied():
    assert "GO technique : 9 critères gelés sur 9" in r15.render_report(_doc("final", ["satisfait"] * 9))
    seven = r15.render_report(_doc("final", ["satisfait"] * 7 + ["non satisfait"] * 2))
    assert "NO GO : 7 critère(s) gelé(s) sur 9" in seven
    unverifiable = r15.render_report(_doc("final", ["satisfait"] * 8 + ["non vérifiable"]))
    assert "NO GO : 8" in unverifiable                        # non vérifiable ≠ satisfait


def test_report_publishes_unmeasured_and_undefined_values_without_nan():
    md = r15.render_report(_doc("final", ["satisfait"] * 9))
    assert "non mesuré : un moteur n'a pas été mesuré" in md
    assert "NaN" not in md and "None" not in md
    assert "0,1000 | 0,1100 | — |" in md and "0 / 0 / 3" in md and "80,0 % / —" in md
