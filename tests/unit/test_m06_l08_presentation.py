"""M06-L08 (L08-A) : présentation des horizons et des motifs (D-M06-80). Aucun moteur modifié : les motifs
enregistrés dans le run sont relus tels quels, seule leur présentation change."""
from src.serve.forecast_view import agree, horizon_states


def test_agree_accorde_selon_le_nombre():
    assert agree("J1-7 : 84 ligne(s) prévue(s) admissible(s) (minimum 200)") == \
        "J1-7 : 84 lignes prévues admissibles (minimum 200)"
    assert agree("1 origine(s) de validation") == "1 origine de validation"
    assert agree("0 origine(s)") == "0 origine"
    assert agree(None) is None and agree("") == ""


def _run(H, horizons):
    return {"spec": {"horizon": H}, "horizons": horizons}


def test_horizon_evalue_entrainement_et_mesure_insuffisante_ne_se_contredisent_plus():
    """Capture 15 (L07) : J+7 « non évalué » faute d'effectif, mais 56 j citait « horizon évalué (7 jours) »."""
    run = _run(7, {
        "7": {"horizon": 7, "status": "non évalué", "motif": "J1-7 : 84 ligne(s) prévue(s) admissible(s) (minimum 200)"},
        "90": {"horizon": 90, "status": "non évalué", "motif": "0 origine(s) de validation dont la fenêtre de 90 jours est complète (minimum 3)"},
    })
    st = {s["days"]: s for s in horizon_states(run)}
    assert st[7]["kind"] == "mesure_insuffisante" and st[7]["status"] == "non évalué"
    assert "84 prévisions comparables" in st[7]["plain"] and "(s)" not in st[7]["motif"]
    for d in (14, 28, 56):
        assert st[d]["kind"] == "au_dela"
        assert "horizon évalué" not in (st[d]["motif"] or "")
        assert "entraîn" in st[d]["plain"]
    assert st[56]["motif"].startswith("au-delà de l'horizon d'entraînement (7 jours)")
    assert st[90]["kind"] == "non_servi" and st[90]["served"] is False
    assert all(s["training_horizon"] == 7 for s in st.values())


def test_horizon_evalue_reste_evalue():
    run = _run(28, {"7": {"horizon": 7, "status": "évalué"}, "28": {"horizon": 28, "status": "évalué"}})
    st = {s["days"]: s for s in horizon_states(run)}
    assert st[7]["kind"] == st[28]["kind"] == "evalue" and st[14]["kind"] == "evalue"
    assert st[56]["kind"] == "au_dela" and st[56]["status"] == "non évalué"
