"""M05-L08-A-BIS (STK-19) : prévisions historiques hors échantillon glissantes (`src.forecasting.backcast`).

Panel synthétique de `tests/conftest.py` (2023, séries quotidiennes). Procédure courte pour la vitesse : les garanties
testées (aucune fuite, sélection sans futur, cache, invalidation, provenance) ne dépendent pas de l'horizon."""
import pandas as pd
import pytest

from src.forecasting import backcast as BC

PROC = BC.Procedure(horizon=14, min_selection_origins=4, selection_days=91)
O1 = pd.Timestamp("2023-06-04")
O2 = pd.Timestamp("2023-08-27")


def _rows(df):
    return df.sort_values(["series_key", "origin", "h"]).reset_index(drop=True)


def test_prevision_a_l_origine_n_utilise_jamais_le_futur(cfg, panel):
    """Fuite : modifier toutes les ventes postérieures à O1 ne change ni les prévisions ni la sélection ≤ O1."""
    a, _, _ = BC.build(cfg, panel, through=O1, proc=PROC)
    p2 = panel.copy()
    after = p2["date"] > O1
    p2.loc[after, "quantity"] = p2.loc[after, "quantity"] * 10 + 3
    b, _, _ = BC.build(cfg, p2, through=O1, proc=PROC)
    pd.testing.assert_frame_equal(_rows(a), _rows(b))
    assert (a["provenance"] == BC.SIMULATED).all() and (a["origin"] <= O1).all()


def test_selection_glissante_et_defaut_marque(cfg, panel):
    out, _, info = BC.build(cfg, panel, through=O2, proc=PROC)
    first = out[out["origin"] == out["origin"].min()]
    assert (first["selection"] == "selection_par_defaut").all() and (first["model"] == PROC.candidates[0]).all()
    assert "selection_glissante" in info["selection"]
    # une seule prévision par série, origine et h (le candidat retenu)
    assert not out.duplicated(["series_key", "origin", "h"]).any()


def test_cache_incremental_identique_au_calcul_complet(cfg, panel):
    full, _, _ = BC.build(cfg, panel, through=O2, proc=PROC)
    _, c1, _ = BC.build(cfg, panel, through=O1, proc=PROC)
    inc, _, info = BC.build(cfg, panel, through=O2, proc=PROC, cache=c1)
    assert info["cache"] == "reutilise" and 0 < info["origines_calculees"] < len(BC.origins(panel, _spec(cfg), PROC,
                                                                                            O2))
    pd.testing.assert_frame_equal(_rows(full), _rows(inc))


def _spec(cfg):
    from src.features.build import FeatureSpec
    return FeatureSpec.from_config(cfg)


def test_cache_invalide_si_donnees_anterieures_ou_procedure_modifiees(cfg, panel):
    _, c1, _ = BC.build(cfg, panel, through=O1, proc=PROC)
    p2 = panel.copy()
    p2.loc[p2["date"] == pd.Timestamp("2023-03-01"), "quantity"] += 1          # correction d'une donnée passée
    _, _, info = BC.build(cfg, p2, through=O2, proc=PROC, cache=c1)
    assert info["cache"] == "invalide" and info["invalidation"] == "donnees_anterieures_modifiees"
    _, _, info = BC.build(cfg, panel, through=O2, proc=BC.Procedure(horizon=14, min_selection_origins=5),
                          cache=c1)
    assert info["invalidation"] == "procedure_modifiee"


def test_modele_avec_etat_refuse(cfg, panel):
    with pytest.raises(BC.ModeleAvecEtat):
        BC.build(cfg, panel, through=O1, proc=BC.Procedure(candidates=("lightgbm",), horizon=14))


def test_prevision_emise_meme_procedure_provenance_distincte(cfg, panel):
    out, cache, _ = BC.build(cfg, panel, through=O2, proc=PROC)
    em, info = BC.emit(cfg, panel, O2, proc=PROC, cache=cache)
    assert (em["provenance"] == BC.EMITTED).all() and sorted(em["h"].unique()) == list(range(1, 15))
    assert (em["date"] > O2).all()
    same = out[out["origin"] == O2]
    m = em.merge(same, on=["series_key", "origin", "h"], suffixes=("", "_bc"))
    assert len(m) == len(em) and (m["y_pred"] == m["y_pred_bc"]).all() and (m["model"] == m["model_bc"]).all()


def test_verite_jamais_en_cache(cfg, panel):
    _, cache, _ = BC.build(cfg, panel, through=O1, proc=PROC)
    assert "y_true" not in cache.candidates.columns


def test_periode_connue_sans_ligne_finale(cfg, panel):
    """Recette §9 : la veille de la décision n'a aucune ligne (dimanche fermé). Sans `known_through`, refus ; avec,
    jours finals à cible INCONNUE (jamais 0) : prévisions identiques à un panel portant ces jours en NaN explicites."""
    cut = O2 - pd.Timedelta(days=2)
    short = panel[panel["date"] <= cut]
    with pytest.raises(ValueError):
        BC.build(cfg, short, through=O2, proc=PROC)
    a, ca, _ = BC.build(cfg, short, through=O2, proc=PROC, known_through=O2)
    explicit = panel[panel["date"] <= O2].copy()
    gone = [c for c in explicit.columns if c not in ("date", "store_id", "product_id")]
    explicit.loc[explicit["date"] > cut, gone] = float("nan")       # jour sans ligne : rien n'est connu
    b, cb, _ = BC.build(cfg, explicit, through=O2, proc=PROC)
    pd.testing.assert_frame_equal(_rows(a), _rows(b))
    ea, _ = BC.emit(cfg, short, O2, proc=PROC, cache=ca, known_through=O2)
    eb, _ = BC.emit(cfg, explicit, O2, proc=PROC, cache=cb)
    pd.testing.assert_frame_equal(_rows(ea), _rows(eb))
    with pytest.raises(ValueError):
        BC.emit(cfg, short, O2, proc=PROC, cache=ca)


def test_selection_avec_un_jour_inconnu_par_semaine(cfg, panel):
    """Reproduction (mise au point 50588) : commerce fermé le dimanche, jour sans vérité. La v1 exigeait 7 jours
    connus par semaine : aucune semaine, sélection toujours « par défaut ». v2 = weekly_WAPE de M04 (jours inconnus
    absents des sommes, même population pour tous les candidats)."""
    p = panel.copy()
    p.loc[p["date"].dt.dayofweek == 6, "quantity"] = float("nan")
    out, _, _ = BC.build(cfg, p, through=O2, proc=PROC)
    assert (out[out["origin"] == O2]["selection"] == "selection_glissante").all()
    rows = pd.DataFrame({"series_key": "a", "origin": O1, "h": range(1, 8), "y_true": [1, 2, None, 4, 5, 6, 7],
                         "y_pred": [2.0] * 7})
    assert BC._weekly_wape(rows) == pytest.approx(abs(25 - 12) / 25)
    assert BC._weekly_wape(rows[rows["h"] <= 6]) is None          # semaine non couverte jusqu'à h = 7
    assert BC.Procedure().version == 2
