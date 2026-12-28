"""M05-L08-B : règles pré-enregistrées du runner (`experiment_m05_l08b.py`, `PROTOCOLE_L08_B.md` §3, §5, §8) sur des
résultats fabriqués à la main (aucune simulation)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "performance"))
import experiment_m05_l08b as R  # noqa: E402


def _blk(sat, *, cov=0.9, freq=0.01, dur=1.0, stock=10.0, cost=100.0, perimes=0.0, cycles=(30, 28), pos_a=5,
         admissible=True):
    v = lambda x: {"valeur": x}  # noqa: E731
    c, ok = cycles
    return {"admissibilite": {"admissible": admissible},
            "metriques": {"taux_satisfaction_quantites": v(sat), "frequence_rupture": v(freq),
                          "duree_moyenne_rupture": v(dur), "stock_moyen": v(stock), "commandes": v(20.0),
                          "perimes": v(perimes)},
            "besoins": {"couverture_besoins": v(cov)},
            "couts": {"statut": "connu", "total_comparable": v(cost)},
            "comptes": {"chaine": {"A_commande_executable": pos_a}},
            "cycles": {"complets": c, "sans_rupture": ok, "part_sans_rupture": ok / c if c else None,
                       "evaluable": c >= R.MIN_CYCLES}}


def test_graines_hors_plages_refusees(tmp_path):
    for bad in ([33], [52021], [50600], [50593, 52001]):
        with pytest.raises(SystemExit):
            R.guard(bad, tmp_path)
    with pytest.raises(SystemExit):                    # développement sans --out distinct
        R.guard([50593], R.OUT)
    R.guard([50593], tmp_path)                          # développement accepté hors du dossier de sélection


def test_graines_de_selection_exigent_un_protocole_gele(monkeypatch):
    monkeypatch.setattr(R, "_git", lambda *a: "")       # protocole non commité
    with pytest.raises(SystemExit):
        R.guard([52001], R.OUT)
    with pytest.raises(SystemExit):                     # dossier autre que le dossier versionné
        R.guard([52001], Path("ailleurs"))


def _res(pairs):
    return {52000 + i: {"configurations": {R.REFERENCE: r, R.CANDIDATE: c}} for i, (c, r) in enumerate(pairs, 1)}


def test_arret_anticipe_veto_et_non_conformites():
    ok = [(_blk(0.96), _blk(0.96))] * 3
    assert R.early_stop(_res(ok)) is None
    veto = ok + [(_blk(0.93), _blk(0.955))]
    assert R.early_stop(_res(veto))["motif"] == "veto_individuel"
    bad = [(_blk(0.95, freq=0.03), _blk(0.95))] * 3          # non conforme (fréquence + 2 pts) sans veto
    assert R.early_stop(_res(bad))["motif"] == "plus_de_2_graines_non_conformes"
    adm = [(_blk(0.96, admissible=False), _blk(0.96))]
    assert R.early_stop(_res(adm))["motif"] == "admissibilite"


def test_seuil_absolu_moyenne_mediane_et_stabilite():
    assert R.service_ok([_blk(0.96)] * 20, 0.95)["conforme"]
    two_low = [_blk(0.96)] * 17 + [_blk(0.93)] * 3            # 3 graines sous seuil − 1 pt : instable
    assert not R.service_ok(two_low, 0.95)["conforme"]
    assert not R.service_ok([_blk(0.949)] * 20, 0.95)["conforme"]


def test_cycles_insuffisants_jamais_reussis():
    few = [_blk(0.96, cycles=(10, 10))] * 20
    r = R.cycles_ok(few)
    assert r["statut"] == "donnees_insuffisantes" and not r["conforme"]
    assert not R.cycles_ok([_blk(0.96, cycles=(30, 24))] * 20)["conforme"]      # 0,80 < 0,85
    assert R.cycles_ok([_blk(0.96, cycles=(30, 27))] * 20)["conforme"]
    assert not R.cycles_ok([_blk(0.96, pos_a=0)] * 20)["conforme"]              # aucune A positive


def test_economie_equivalence_par_test_des_signes():
    ref = [_blk(0.96, cost=100.0)] * 20
    low = [_blk(0.96, cost=95.0)] * 20
    assert R.economy(low, ref, "supermarche")["cout_comparable"]["statut"] == "inferieur"
    mixed = [_blk(0.96, cost=95.0)] * 14 + [_blk(0.96, cost=105.0)] * 6
    assert R.economy(mixed, ref, "supermarche")["cout_comparable"]["statut"] == "equivalent"
    tiny = [_blk(0.96, cost=99.5)] * 20                                          # < 2 %
    assert R.economy(tiny, ref, "supermarche")["cout_comparable"]["statut"] == "equivalent"
    unknown = [dict(_blk(0.96), couts={"statut": "inconnu"})] * 20
    assert R.economy(unknown, ref, "supermarche")["cout_comparable"]["statut"] == "inconnu"
    waste = R.economy([_blk(0.96, perimes=5.0)] * 20, [_blk(0.96, perimes=1.0)] * 20, "perissables")
    assert waste["gaspillage"]["hausse"]


def test_verdict_jamais_positif_sur_campagne_incomplete():
    rep = {R.REFERENCE: {}, R.CANDIDATE: {}}
    assert R.verdict_company(rep, "supermarche", 12, [])["verdict"] == "donnees_insuffisantes"


def test_sans_A_positive_aucune_politique_recommandable():
    ref = {"admissible": True, "service": {"conforme": True},
           "cycles": {"conforme": False, "statut": "donnees_insuffisantes", "A_positives_executees": 0}}
    cand = {"admissible": True, "service": {"conforme": True}, "cycles": dict(ref["cycles"])}
    rep = {R.REFERENCE: ref, R.CANDIDATE: cand, "arret_anticipe_R15": None,
           "R15_contre_reference": {"veto": False, "graines_conformes": 20,
                                    "d_sat": {"moyenne": 0.0, "mediane": 0.0}},
           "reference_contre_repli_seul": {"d_sat": {"mediane": 0.0}}}
    assert R.verdict_company(rep, "reseau", 20, [])["verdict"] == "aucune_politique_recommandable"
    ref["cycles"]["A_positives_executees"] = 3
    assert R.verdict_company(rep, "reseau", 20, [])["verdict"] == "donnees_insuffisantes"
