"""M05-L07 — adaptateurs de décision : exécution A seulement, abstention ≠ zéro, repli crédité au repli, scénarios B
publiés à part, chaîne réelle sur petits environnements (ventes seules, contraintes incompatibles, Z1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.inventory import protection as PR
from src.inventory import sim_deciders as D
from src.inventory import simulate as S
from src.inventory.policies import rules as RU

START = pd.Timestamp("2027-01-04")          # lundi


def _env(n_days=9, *, hist=None, stock=10, stock_known=True, constraints=None, declared=None, keys=("S|A",),
         planned_lead=2, history_leads=True, mode=S.LOST):
    rng = np.random.default_rng(5)
    specs = []
    for k in keys:
        hy = np.asarray(hist if hist is not None else rng.poisson(5, 400), float)
        hs = np.where(hy > 0, "observed", "explicit_zero").astype(object)
        specs.append(S.SeriesSpec(key=k, store_id="S", product_id=k.split("|")[1], supplier_id="F",
                                  demand=rng.poisson(5, n_days), store_open=np.ones(n_days, bool),
                                  delivery_open=np.ones(n_days, bool), lead=np.full(n_days, 2),
                                  initial_stock=stock, history_y=hy, history_status=hs,
                                  history_leads=[2] * 26 if history_leads else None))
    rows = [(kind, "S", ("F" if kind == "livraison" else None), d, "ouvert", -1)
            for kind in ("ouverture", "livraison") for d in range(n_days + 60)]
    return S.Environment("org-t", START, n_days, specs, mode=mode, planned_lead=planned_lead, stock_known=stock_known,
                         calendar_rows=rows, constraints=constraints or {}, declared=declared or {},
                         capacity_declared=10_000)


# ------------------------------------------------------------------------------------------- règle de continuité
def test_repli_calcule_a_la_main():
    # 28 derniers jours : 2 ventes/jour ; cible = 2 × (7 + 2 + 7) = 32 ; position = 10 → 22 ; multiple 6, minimum 6 → 24
    e = _env(hist=[2.0] * 400, stock=10)
    view = S.InfoView(S._Run(e), 0)
    assert D.Fallback().quantity(0, view, "S|A") == 22
    e = _env(hist=[2.0] * 400, stock=10, constraints={"order_multiple": 6, "min_order_quantity": 6})
    assert D.Fallback().quantity(0, S.InfoView(S._Run(e), 0), "S|A") == 24
    # stock inconnu : « vendu-remplacé » = ventes observées des 7 derniers jours = 14
    e = _env(hist=[2.0] * 400, stock_known=False)
    assert D.Fallback().quantity(0, S.InfoView(S._Run(e), 0), "S|A") == 14


def test_repli_seulement_le_jour_de_commande():
    e = _env(n_days=3)
    r = S.run(e, D.Fallback())
    assert set(r.decisions["day"]) == {0} and set(r.decisions["source"]) == {S.FALLBACK}


# ------------------------------------------------------------------------------------------- routage
class _Stub(D.HorizonDecider):
    def __init__(self, chain, **kw):
        super().__init__(RU.MIN_MAX, {"service_level": 0.9, "unit": "u"}, review=PR.CONTINUOUS, **kw)
        self._stub = chain

    def _calibrate(self, t, view, durations):
        self._ctx = {"classes": {}, "groups": {}}

    def _chain(self, t, view):
        return self._stub


CHAIN = {"S|A": {"executable": True, "quantity": 5, "level": "A", "scenario_quantity": None, "detail": {}},
         "S|B": {"executable": False, "quantity": 0, "level": "B", "scenario_quantity": 3, "detail": {}},
         "S|C": {"executable": False, "quantity": 0, "level": "C", "scenario_quantity": None, "detail": {}}}


def test_routage_A_execute_B_et_C_au_repli():
    e = _env(n_days=2, keys=("S|A", "S|B", "S|C"))
    out = _Stub(CHAIN).decide(0, S.InfoView(S._Run(e), 0))                 # lundi : jour de repli
    assert out["S|A"].source == S.HORIZON_A and out["S|A"].quantity == 5
    assert out["S|B"].source == S.FALLBACK and out["S|C"].source == S.FALLBACK
    b = _Stub(CHAIN, strategy=D.HORIZON_PLUS_B).decide(0, S.InfoView(S._Run(e), 0))
    assert b["S|B"].source == S.SCENARIO_B and b["S|B"].quantity == 3 and b["S|C"].source == S.FALLBACK
    # mardi : ni A exécutable ni jour de repli → aucune décision (une abstention n'est pas « commander zéro »)
    tue = _Stub(CHAIN).decide(1, S.InfoView(S._Run(e), 1))
    assert set(tue) == {"S|A"}


def test_journal_de_chaine_complet_meme_sans_action():
    """Le journal publie chaque qualification de la chaîne, y compris celles qui ne donnent lieu à aucune action."""
    e = _env(n_days=2, keys=("S|A", "S|B", "S|C"))
    dec = _Stub(CHAIN)
    out = dec.decide(1, S.InfoView(S._Run(e), 1))                         # mardi : seule A agit
    assert set(out) == {"S|A"}
    assert [(r["day"], r["key"], r["executable"]) for r in dec.log] == [
        (1, "S|A", True), (1, "S|B", False), (1, "S|C", False)]


# ------------------------------------------------------------------------------------------- chaîne réelle
def _horizon(strategy=D.HORIZON_PLUS_FALLBACK):
    return D.HorizonDecider(RU.PERIODIC, {"service_level": 0.9, "review_days": 7,
                                          "review_anchor": str(START.date())},
                            review=PR.PERIODIC, strategy=strategy)


def test_ventes_seules_jamais_A_et_trajectoire_identique_au_repli():
    e1, e2 = _env(stock_known=False, planned_lead=None, history_leads=False), \
        _env(stock_known=False, planned_lead=None, history_leads=False)
    h = S.run(e1, _horizon())
    f = S.run(e2, D.Fallback())
    assert h.conservation == [] and (h.decisions["source"] != S.HORIZON_A).all()
    assert (h.decisions["d_chain_level"] == "C").all()
    # aucune décision exécutée par Horizon → trajectoire identique au repli seul (aucun gain attribuable)
    pd.testing.assert_frame_equal(h.days, f.days)


def test_contraintes_incompatibles_jamais_executees():
    e = _env(constraints={"min_order_quantity": 50, "max_order_quantity": 10})
    r = S.run(e, _horizon())
    d = r.decisions
    assert (d["source"] != S.HORIZON_A).all() and (d["d_chain_level"] == "C").all()


def test_z1_jamais_A_et_scenario_minimum_declare_publie_a_part():
    hist = np.r_[np.full(300, 3.0), np.zeros(100)]                       # 100 jours observés sans vente
    e = _env(hist=hist, stock=0, declared={"S|A": {"minimum_stock": 2.0}})
    r = S.run(e, _horizon(D.HORIZON_PLUS_B))
    d = r.decisions
    # jour 0 : signal Z1 ; au jour 7 la série vend de nouveau après deux jours censurés (la règle « reprise » exige 56
    # jours observés nuls juste avant : elle ne se déclenche pas, constat mesuré en campagne) ; jamais A ici
    assert (d["d_chain_level"] != "A").all() and bool(d["d_z1"].iloc[0])
    first = d.iloc[0]
    assert first["source"] == S.SCENARIO_B and first["quantity"] == 2       # max(0, 2 − position 0)
    plain = S.run(_env(hist=hist, stock=0, declared={"S|A": {"minimum_stock": 2.0}}), _horizon())
    assert (plain.decisions["source"] != S.SCENARIO_B).all()                # jamais dans la stratégie Horizon + repli
