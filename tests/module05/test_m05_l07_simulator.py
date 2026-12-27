"""M05-L07 — tests de référence du simulateur chronologique (valeurs calculées à la main dans les commentaires,
indépendamment du code de simulation) et tests de propriétés sur scénarios aléatoires.

Ordre d'un jour (protocole L07 §3) : décision → réceptions → péremption → demande → service → démarque →
observation. Délai nul : arrivée le jour même avant les ventes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inventory import simulate as S

START = "2027-01-04"


def spec(demand, *, stock=10, lead=2, key="S|P", open_=None, deliv=None, **kw):
    n = len(demand)
    return S.SeriesSpec(key=key, store_id=key.split("|")[0], product_id=key.split("|")[1], supplier_id="F",
                        demand=np.asarray(demand, dtype=np.int64),
                        store_open=np.ones(n, bool) if open_ is None else np.asarray(open_, bool),
                        delivery_open=np.ones(n, bool) if deliv is None else np.asarray(deliv, bool),
                        lead=(np.full(n, lead, dtype=np.int64) if np.isscalar(lead) else np.asarray(lead)),
                        initial_stock=stock, **kw)


def env(*specs, mode=S.LOST, org="org-a", planned_lead=2, **kw):
    return S.Environment(org, START, len(specs[0].demand), list(specs), mode=mode, planned_lead=planned_lead, **kw)


def col(res, name, key="S|P"):
    return res.days[res.days["key"] == key].sort_values("day")[name].tolist()


def ok(res):
    assert res.conservation == [], res.conservation
    return res


# ------------------------------------------------------------------------------------------- scénarios manuels
def test_stock_suffisant():
    r = ok(S.run(env(spec([3, 3, 3], stock=10)), S.Scripted({})))
    assert col(r, "served_new") == [3, 3, 3]
    assert col(r, "physical_end") == [7, 4, 1]
    assert col(r, "lost") == [0, 0, 0] and col(r, "stockout") == [None, None, None]


def test_rupture_complete():
    r = ok(S.run(env(spec([4, 0, 2], stock=0)), S.Scripted({})))
    assert col(r, "served_new") == [0, 0, 0]
    assert col(r, "lost") == [4, 0, 2]
    assert col(r, "stockout") == ["totale", None, "totale"]


def test_rupture_partielle():
    # jour 0 : 5 − 3 = 2 ; jour 1 : demande 4, servi 2, perdu 2 (partielle)
    r = ok(S.run(env(spec([3, 4], stock=5)), S.Scripted({})))
    assert col(r, "served_new") == [3, 2] and col(r, "lost") == [0, 2]
    assert col(r, "stockout") == [None, "partielle"]


def test_reception_avant_et_apres_consommation():
    # commande de 6 au jour 0, délai 1 : arrive au jour 1 avant les ventes → 5 servis, 1 reste
    r = ok(S.run(env(spec([0, 5], stock=0, lead=1)), S.Scripted({0: {"S|P": 6}})))
    assert col(r, "receipts") == [0, 6] and col(r, "served_new") == [0, 5] and col(r, "physical_end") == [0, 1]
    # délai 2 : la demande du jour 1 (5) est perdue, la réception du jour 2 sert 1 et laisse 5
    r = ok(S.run(env(spec([0, 5, 1], stock=0, lead=2)), S.Scripted({0: {"S|P": 6}})))
    assert col(r, "lost") == [0, 5, 0] and col(r, "receipts") == [0, 0, 6] and col(r, "physical_end") == [0, 0, 5]


def test_commande_partiellement_recue():
    # 10 commandés au jour 0, délai 1 : 40 % (4) au jour 1, le reste (6) 2 jours plus tard (jour 3)
    n = 5
    s = spec([0] * n, stock=0, lead=1, partial_share=np.full(n, 0.4), remainder_delay=np.full(n, 2))
    seen = {}

    class Spy:
        name = "spy"

        def decide(self, t, view):
            seen[t] = view.lines("S|P")
            return {"S|P": S.Decision(10, S.SCRIPT)} if t == 0 else {}

    r = ok(S.run(env(s), Spy()))
    assert col(r, "receipts") == [0, 4, 0, 6, 0] and col(r, "physical_end") == [0, 4, 4, 10, 10]
    ln = seen[2][0]
    assert (ln["received"], ln["remaining"], ln["status"]) == (4, 6, "partiellement_recue")
    ln = seen[4][0]
    assert (ln["received"], ln["remaining"], ln["status"]) == (10, 0, "recue")


def test_delai_nul_convention_explicite():
    # délai 0 : arrivée le jour même, AVANT les ventes (convention ZERO_LEAD) : 5 reçus, 3 servis, 2 restent
    r = ok(S.run(env(spec([3], stock=0, lead=0)), S.Scripted({0: {"S|P": 5}})))
    assert col(r, "receipts") == [5] and col(r, "served_new") == [3] and col(r, "physical_end") == [2]
    assert r.meta["zero_lead"] == S.ZERO_LEAD


def test_commande_annulee():
    # 10 commandés au jour 0, délai 1, part livrée 0, reste annulé : annulation connue au jour 1 (lue à t = 2)
    n = 3
    s = spec([0] * n, stock=0, lead=1, partial_share=np.zeros(n), cancel_remainder=np.ones(n, bool))
    seen = {}

    class Spy:
        name = "spy"

        def decide(self, t, view):
            seen[t] = view.lines("S|P")
            return {"S|P": S.Decision(10, S.SCRIPT)} if t == 0 else {}

    r = ok(S.run(env(s), Spy()))
    assert col(r, "receipts") == [0, 0, 0]
    assert seen[1][0]["remaining"] == 10 and seen[1][0]["cancelled"] == 0      # pas encore connue
    assert (seen[2][0]["cancelled"], seen[2][0]["remaining"], seen[2][0]["status"]) == (10, 0, "annulee")
    ln = r.lines.iloc[0]
    assert (ln["received"], ln["cancelled"], ln["open_remaining"]) == (0, 10, 0)


def test_fermeture_et_reouverture():
    # fermé aux jours 1 et 2 : aucune demande (rien de perdu), réouverture : demande 3, disponible 2 → 1 perdu
    r = ok(S.run(env(spec([2, 9, 9, 3], stock=4, open_=[1, 0, 0, 1])), S.Scripted({})))
    assert col(r, "demand") == [2, 0, 0, 3] and col(r, "demand_closed_ignored") == [0, 9, 9, 0]
    assert col(r, "lost") == [0, 0, 0, 1] and col(r, "physical_end") == [2, 2, 2, 0]


def test_reception_interdite_reportee():
    # arrivée due au jour 2, jour de livraison fermé : reçue au jour 3 (report compté au jour 2)
    r = ok(S.run(env(spec([0, 0, 0, 4], stock=0, lead=2, deliv=[1, 1, 0, 1])), S.Scripted({0: {"S|P": 5}})))
    assert col(r, "receipts") == [0, 0, 0, 5] and col(r, "postponed") == [0, 0, 5, 0]
    assert col(r, "served_new") == [0, 0, 0, 4] and col(r, "physical_end") == [0, 0, 0, 1]
    assert r.lines.iloc[0]["postponed_days"] == 1


def test_commandes_en_attente_jamais_doublees():
    # stock 2, demande 5 : 2 servis, 3 en attente ; jour 2 : 10 reçus, attente (3) servie d'abord puis demande (3)
    r = ok(S.run(env(spec([5, 0, 3, 0], stock=2, lead=2), mode=S.BACKORDER), S.Scripted({0: {"S|P": 10}})))
    assert col(r, "served_new") == [2, 0, 3, 0] and col(r, "served_backlog") == [0, 0, 3, 0]
    assert col(r, "backlog_new") == [3, 0, 0, 0] and col(r, "backlog_end") == [3, 3, 0, 0]
    assert col(r, "lost") == [0, 0, 0, 0] and col(r, "physical_end") == [0, 0, 4, 4]
    # demande totale 8 = servie le jour même (5) + mise en attente (3) ; l'unité en attente n'est pas redemandée
    assert sum(col(r, "demand")) == 8


def test_reservation_deduite_une_seule_fois():
    # physique 12, réservé 5 → disponible 7 : 7 servis, 3 perdus ; fin : physique 5, disponible 0 (jamais −5)
    seen = {}

    class Spy:
        name = "spy"

        def decide(self, t, view):
            seen[t] = view.snapshot("S|P")
            return {}

    r = ok(S.run(env(spec([10, 3], stock=12, reserved=5)), Spy()))
    assert col(r, "served_new") == [7, 0] and col(r, "lost") == [3, 3]
    assert col(r, "physical_end") == [5, 5] and col(r, "available_end") == [0, 0]
    assert seen[1] == {"day": 0, "physical": 5, "available": 0, "reserved": 5}


def test_capacite_depassee_comptee():
    # capacité physique 8 : 5 + 6 reçus (délai nul) = 11 → dépassement 3, jamais refusé en silence
    r = ok(S.run(env(spec([0], stock=5, lead=0, capacity=8)), S.Scripted({0: {"S|P": 6}})))
    assert col(r, "physical_end") == [11] and col(r, "capacity_excess") == [3]


def test_peremption_et_demarque():
    # durée de vie 2 : le stock initial (5) périme au jour 2 ; démarque de 1 au jour 1
    r = ok(S.run(env(spec([1, 1, 1], stock=5, shelf_life=2, shrink=np.array([0, 1, 0]))), S.Scripted({})))
    assert col(r, "served_new") == [1, 1, 0] and col(r, "shrink") == [0, 1, 0]
    assert col(r, "expired") == [0, 0, 2] and col(r, "lost") == [0, 0, 1] and col(r, "physical_end") == [4, 2, 0]


def test_observation_censuree_par_la_rupture():
    # ventes perdues : le décideur voit les ventes (servies), et une fin de journée à zéro censure le jour
    seen = {}

    class Spy:
        name = "spy"

        def decide(self, t, view):
            seen[t] = view.history("S|P")
            return {}

    S.run(env(spec([2, 5, 0, 0], stock=4, history_y=np.array([1.0]), history_status=np.array(["observed"]))), Spy())
    _, y, st = seen[3]
    assert list(y) == [1.0, 2.0, 2.0, 0.0] and list(st) == ["observed", "observed", "stockout", "stockout"]


def test_quantite_non_entiere_refusee():
    with pytest.raises(S.SimulationError):
        S.run(env(spec([0])), S.Scripted({0: {"S|P": 1.5}}))


# ------------------------------------------------------------------------------------------- équité, isolement
def _random_env(seed, mode=S.LOST, org="org-r", n=60, k=3):
    rng = np.random.default_rng(seed)
    specs = []
    for i in range(k):
        specs.append(spec(rng.poisson(3, n), stock=int(rng.integers(0, 20)), key=f"S|P{i}",
                          lead=rng.integers(0, 6, n), open_=rng.random(n) > 0.1, deliv=rng.random(n) > 0.2,
                          partial_share=np.where(rng.random(n) < 0.3, rng.random(n), 1.0),
                          remainder_delay=rng.integers(1, 5, n), cancel_remainder=rng.random(n) < 0.3,
                          shrink=(rng.random(n) < 0.05).astype(int), reserved=int(rng.integers(0, 3)),
                          shelf_life=(int(rng.integers(3, 15)) if rng.random() < 0.5 else None)))
    return env(*specs, mode=mode, org=org)


class Reactive:
    """Décideur de test qui lit l'information : commande la somme des ventes observées des 3 derniers jours."""
    name = "reactif"

    def __init__(self, mult=1):
        self.mult = mult

    def decide(self, t, view):
        out = {}
        for k in view.keys:
            _, y, st = view.history(k)
            out[k] = S.Decision(int(self.mult * np.nansum(y[-3:])), S.SCRIPT)
        return out


@pytest.mark.parametrize("mode", [S.LOST, S.BACKORDER])
def test_meme_graine_meme_resultat(mode):
    a = S.run(_random_env(7, mode), Reactive())
    b = S.run(_random_env(7, mode), Reactive())
    pd.testing.assert_frame_equal(a.days, b.days)
    pd.testing.assert_frame_equal(a.lines, b.lines)


def test_isolement_des_organisations():
    ea, eb = _random_env(1, org="org-a"), _random_env(2, org="org-b")
    dec = Reactive()
    alone = S.run(_random_env(1, org="org-a"), dec)
    S.run(eb, dec)
    again = S.run(ea, dec)
    pd.testing.assert_frame_equal(alone.days, again.days)
    with pytest.raises(S.SimulationError):
        S.run(_random_env(1, org="org-a"), S.Scripted({0: {"S|AUTRE": 1}}))


def test_aucune_fuite_temporelle():
    k = 30
    e1, e2 = _random_env(3), _random_env(3)
    for s in e2.series:
        s.demand[k + 1:] = s.demand[k + 1:] * 5 + 7              # futur différent après le jour k
    r1 = S.Recorder(Reactive(), [s.key for s in e1.series])
    r2 = S.Recorder(Reactive(), [s.key for s in e2.series])
    a, b = S.run(e1, r1), S.run(e2, r2)
    for (t1, v1), (t2, v2) in zip(r1.seen[:k + 2], r2.seen[:k + 2]):
        for key in v1:
            np.testing.assert_array_equal(v1[key][0], v2[key][0])
            assert v1[key][1] == v2[key][1]
    da, db = a.decisions, b.decisions
    pd.testing.assert_frame_equal(da[da["day"] <= k + 1].reset_index(drop=True),
                                  db[db["day"] <= k + 1].reset_index(drop=True))
    assert not da[da["day"] > k + 1].equals(db[db["day"] > k + 1])


@pytest.mark.parametrize("mode", [S.LOST, S.BACKORDER])
def test_evenements_exogenes_invariants_entre_politiques(mode):
    a = S.run(_random_env(11, mode), Reactive(1))
    b = S.run(_random_env(11, mode), Reactive(4))
    c = S.run(_random_env(11, mode), S.Scripted({}))
    e = _random_env(11, mode)
    for r in (a, b, c):
        for s in e.series:
            g = r.days[r.days["key"] == s.key].sort_values("day")
            np.testing.assert_array_equal(g["demand"].to_numpy() + g["demand_closed_ignored"].to_numpy(), s.demand)
            np.testing.assert_array_equal(g["open"].to_numpy(), s.store_open)
    # même jour de passation → même délai réalisé et même sort (réception partielle, annulation), quelle que soit la
    # politique : livraison complète = premier jour de livraison ouvert ≥ passation + délai tiré pour ce jour
    la, lb = a.lines.set_index(["key", "placed"]), b.lines.set_index(["key", "placed"])
    common = la.index.intersection(lb.index)
    assert len(common) > 10
    sp = {s.key: s for s in e.series}
    checked = 0
    for idx in common:
        x, y = la.loc[idx], lb.loc[idx]
        s, d = sp[idx[0]], idx[1]
        assert (x["cancelled"] > 0) == (y["cancelled"] > 0)
        if s.partial_share[d] >= 1.0:
            due = d + int(s.lead[d])
            first = next((j for j in range(due, len(s.demand)) if s.delivery_open[j]), None)
            for z in (x, y):
                assert (None if pd.isna(z["first_receipt"]) else int(z["first_receipt"])) == first
            checked += 1
    assert checked > 5


@pytest.mark.parametrize("seed", range(40))
def test_conservation_exacte_scenarios_aleatoires(seed):
    for mode in (S.LOST, S.BACKORDER):
        e = _random_env(1000 + seed, mode)
        r = S.run(e, Reactive(1 + seed % 3))
        assert r.conservation == [], r.conservation[:3]
        d = r.days
        # aucun double compte : réceptions = reçu des lignes ; ventes observées = servies (perdues) ; demande
        assert int(d["receipts"].sum()) == int(r.lines["received"].sum())
        assert ((r.lines["received"] + r.lines["cancelled"] + r.lines["open_remaining"]) == r.lines["quantity"]).all()
        assert (d["available_service"] >= 0).all() and (d["physical_end"] >= 0).all()
        if mode == S.LOST:
            assert (d["backlog_end"] == 0).all()
        else:
            assert (d["lost"] == 0).all()
            assert int(d["served_backlog"].sum()) <= int(d["backlog_new"].sum())
        for s in e.series:
            g = d[d["key"] == s.key]
            t = r.terminal[s.key]
            assert t["physical"] == int(g["physical_end"].iloc[-1])
            got = int(g["receipts"].sum())
            # bilan global : initial + reçu − périmé − servi − démarque = final
            assert s.initial_stock + got - int(g["expired"].sum()) - int(g["served_new"].sum()) \
                - int(g["served_backlog"].sum()) - int(g["shrink"].sum()) == t["physical"]
