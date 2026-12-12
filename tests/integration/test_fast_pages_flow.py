"""Accélérations de l'application : elles ne doivent rien changer aux chiffres.

  - prévision à 7 ou 14 jours découpée dans la prévision à 28 jours : identique à un calcul direct
    (valeurs, ordre, avertissements) ;
  - pages mises en cache : même réponse tant que rien ne change, recalcul quand le plan change.
"""
import pandas.testing as pt


def _direct(service, ctx, horizon):
    """Prévision calculée sans aucun cache (ni découpage)."""
    service.invalidate()
    return service.base_forecast(ctx, horizon)


def test_short_horizon_is_prefix(trained_run):
    from src.serve import service
    ctx = service.get_ctx("demo")
    direct = {h: _direct(service, ctx, h) for h in (7, 14)}
    service.invalidate()
    service.base_forecast(ctx, service.LONGEST)               # la prévision longue est en cache…
    for h, (per, info, warns) in direct.items():
        cut, cinfo, cwarns = service.base_forecast(ctx, h)     # … et les horizons courts en sont découpés
        pt.assert_frame_equal(cut, per, check_exact=True)
        assert cinfo == info
        assert cwarns == warns
    assert not any("Horizon" in w for w in direct[7][2])       # 7 j = horizon évalué : pas d'avertissement
    assert any("Horizon 14 > 7" in w for w in direct[14][2])


def test_pages_are_cached_until_something_changes(trained_run):
    from src.serve import service
    service.invalidate()
    ctx = service.get_ctx("demo")
    a = service.dashboard(ctx, 7)
    assert service.dashboard(service.get_ctx("demo"), 7) is a          # rien n'a changé : réponse gardée
    assert service.forecast_table(ctx, 7) is service.forecast_table(ctx, 7)
    service.invalidate("demo")
    b = service.dashboard(ctx, 7)
    assert b is not a and b["kpi"] == a["kpi"]                          # recalculée, mêmes chiffres
