"""M05-L07 — évaluateur indépendant : métriques calculées à la main, dénominateurs explicites, coûts déclarés."""
from __future__ import annotations

import numpy as np
import pytest

from src.inventory import sim_metrics as M
from src.inventory import simulate as S


def _run(demand, stock, plan, lead=1, mode=S.LOST):
    n = len(demand)
    s = S.SeriesSpec(key="S|P", store_id="S", product_id="P", supplier_id="F", demand=np.asarray(demand),
                     store_open=np.ones(n, bool), delivery_open=np.ones(n, bool), lead=np.full(n, lead),
                     initial_stock=stock)
    e = S.Environment("org", "2027-01-04", n, [s], mode=mode, planned_lead=lead)
    r = S.run(e, S.Scripted(plan))
    assert r.conservation == []
    return r


def test_stock_rotation_surstock_a_la_main():
    # stock 5, demande 2/jour, commande de 4 au jour 1 (arrivée jour 2) : fins 3, 1, 3, 1
    r = _run([2, 2, 2, 2], 5, {1: {"S|P": 4}})
    m = M.series_metrics(r.days, r.lines, coverage_days=1, n_days=4)
    assert m["taux_satisfaction_quantites"]["valeur"] == 1.0
    assert m["taux_satisfaction_quantites"]["denominateur"] == 8.0
    assert m["stock_moyen"]["valeur"] == 2.0 and m["stock_max"]["valeur"] == 3.0
    assert m["rotation"]["valeur"] == 4.0                               # 8 servis / stock moyen 2
    # surstock (N = 1) : jours 0, 1, 2 mesurables ; excès 1, 0, 1
    assert m["surstock_unites_moyennes"]["valeur"] == pytest.approx(2 / 3)
    assert m["surstock_part_des_jours"]["valeur"] == pytest.approx(2 / 3)
    assert m["service_par_cycle"]["valeur"] is None and m["service_par_cycle"]["motif"] == "aucun_cycle_complet"
    assert m["jours_de_couverture"]["valeur"] == 1.0                    # stock moyen 2 / demande 2 par jour


def test_ruptures_totales_partielles_et_durees():
    # stock 1, demande 2, 2, 0, 2 : partielle (1 perdu), totale (2), rien, totale (2)
    r = _run([2, 2, 0, 2], 1, {})
    m = M.series_metrics(r.days, r.lines, coverage_days=1, n_days=4)
    assert (m["frequence_rupture"]["numerateur"], m["frequence_rupture"]["denominateur"]) == (3.0, 4.0)
    assert m["ruptures_totales"]["numerateur"] == 2.0 and m["ruptures_partielles"]["numerateur"] == 1.0
    assert m["duree_moyenne_rupture"]["valeur"] == 1.5                 # séries de 2 puis 1 jour
    assert m["ventes_perdues"]["valeur"] == 5.0
    assert m["taux_satisfaction_quantites"]["valeur"] == pytest.approx(1 / 6)


def test_service_par_cycle():
    # réceptions aux jours 0, 2, 4 (délai nul) : cycle [0, 2) avec rupture au jour 1, cycle [2, 4) sans rupture
    r = _run([2, 2, 2, 0, 1, 0], 0, {0: {"S|P": 3}, 2: {"S|P": 3}, 4: {"S|P": 3}}, lead=0)
    m = M.series_metrics(r.days, r.lines, coverage_days=1, n_days=6)
    assert (m["service_par_cycle"]["numerateur"], m["service_par_cycle"]["denominateur"]) == (1.0, 2.0)


def test_couts_declares_seulement_et_postes_absents():
    r = _run([2, 2, 2, 2], 5, {1: {"S|P": 4}})
    c = M.costs(r.days, r.lines, {"currency": "EUR", "order_fixed": 10.0, "holding_per_unit_day": 0.5,
                                  "stockout_per_unit": None, "expiry_per_unit": None})
    assert c["commande"]["valeur"] == 10.0 and c["possession"]["valeur"] == 4.0      # 8 unités-jours × 0,5
    assert c["rupture"]["valeur"] is None and c["total_comparable"]["valeur"] == 14.0
    assert c["total_comparable"]["postes_absents"] == ["rupture", "peremption"]
    assert M.costs(r.days, r.lines, None)["total_comparable"]["valeur"] is None
    assert M.costs(r.days, r.lines, {"order_fixed": 1.0})["statut"] == "devise_absente"


def test_attente_mesuree_sans_double_compte():
    r = _run([5, 0, 3, 0], 2, {0: {"S|P": 10}}, lead=2, mode=S.BACKORDER)
    m = M.series_metrics(r.days, r.lines, coverage_days=1, n_days=4)
    assert m["unites_mises_en_attente"]["valeur"] == 3.0 and m["ventes_perdues"]["valeur"] == 0.0
    assert m["taux_satisfaction_quantites"]["valeur"] == pytest.approx(5 / 8)


def test_denominateur_nul_publie_comme_indisponible():
    r = _run([0, 0], 0, {})
    m = M.series_metrics(r.days, r.lines, coverage_days=1, n_days=2)
    v = m["taux_satisfaction_quantites"]
    assert v["valeur"] is None and v["motif"] == "denominateur_nul" and v["denominateur"] == 0.0
