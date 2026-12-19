"""Plan futur : lecture des fichiers, rattachement aux séries, jours, prix, superposition des dépôts."""
import numpy as np
import pandas as pd
import pytest

from src.workspace import plan as pl

END = "2023-12-31"
BOTH = ["price", "on_promo"]


def _hist(promo_max=1.0):
    rows = []
    for st in ("S1", "S2"):
        for pr, price in (("P1", 10.0), ("Lait demi-écrémé (P2)", 2.0)):
            for d in pd.date_range("2023-12-01", END):
                rows.append({"date": d, "store_id": st, "product_id": pr, "quantity": 5.0, "price": price,
                             "on_promo": promo_max if d.day == 10 else 0.0})
    return pd.DataFrame(rows)


def _plan(csv: str, hist=None, plannable=BOTH, name="plan.csv"):
    rows, files, notes = pl.read([(name, csv.encode("utf-8"))], data_end=END)
    return pl.resolve(rows, _hist() if hist is None else hist, END, plannable)


def _days(plan, product, store=None, col="on_promo"):
    m = plan["product_id"] == product
    if store:
        m &= plan["store_id"] == store
    sub = plan[m & plan[col].notna() & ((plan[col] > 0) if col == "on_promo" else True)]
    return sorted({str(d.date()) for d in sub["date"]})


def test_period_all_stores_and_code_or_name():
    plan, f, st = _plan("produit;magasin;debut;fin;promotion\n"
                        "P1;;03/01/2024;05/01/2024;oui\n"
                        "P2;S2;10/01/2024;10/01/2024;oui\n")        # code entre parenthèses dans les ventes
    assert _days(plan, "P1", "S1") == _days(plan, "P1", "S2") == ["2024-01-03", "2024-01-04", "2024-01-05"]
    assert _days(plan, "Lait demi-écrémé (P2)", "S2") == ["2024-01-10"]
    assert _days(plan, "Lait demi-écrémé (P2)", "S1") == []
    assert st["promo_days"] == 7 and st["promo_products"] == 2
    assert f[0]["level"] == "good" and "03/01/2024 au 10/01/2024" in f[0]["text"]


def test_unknown_products_stores_past_and_far_rows_are_reported():
    plan, f, _ = _plan("date;article;magasin;promo\n"
                       "02/01/2024;P1;;1\n"
                       "02/01/2024;ZZ9;;1\n"                    # produit inconnu
                       "02/01/2024;P1;S9;1\n"                   # magasin inconnu
                       "20/12/2023;P1;;1\n"                     # déjà passé
                       "15/06/2024;P1;;1\n")                    # au-delà de 90 jours
    text = " ".join(x["text"] for x in f)
    assert "ZZ9" in text and "S9" in text and "déjà passés" in text and "au-delà" in text
    assert _days(plan, "P1") == ["2024-01-02"]


def test_name_without_code_and_case_and_spaces():
    plan, _, _ = _plan("produit;debut;fin\n  lait DEMI-écrémé ;04/01/2024;04/01/2024\n", name="promos.csv")
    assert _days(plan, "Lait demi-écrémé (P2)") == ["2024-01-04"]      # sans colonne promotion : en promo


def test_prices_point_until_next_and_period_reverts():
    plan, f, st = _plan("date;produit;prix\n05/01/2024;P1;11,00\n20/01/2024;P1;12,00\n", name="prix.csv")
    p1 = plan[(plan["product_id"] == "P1") & (plan["store_id"] == "S1")].set_index("date")["price"]
    assert np.isnan(p1.get(pd.Timestamp("2024-01-04"), np.nan))       # avant : dernier prix connu (rien de planifié)
    assert p1[pd.Timestamp("2024-01-05")] == 11 and p1[pd.Timestamp("2024-01-19")] == 11
    assert p1[pd.Timestamp("2024-01-20")] == 12 and p1.index.max() == pd.Timestamp("2024-03-30")
    plan, _, _ = _plan("produit;debut;fin;prix\nP1;05/01/2024;07/01/2024;8,5\n", name="prix promo.csv")
    p1 = plan[(plan["product_id"] == "P1") & (plan["store_id"] == "S1")].set_index("date")["price"]
    assert list(p1.index.strftime("%d")) == ["05", "06", "07"] and set(p1) == {8.5}


def test_price_checks_and_ignored_variables():
    _, f, _ = _plan("date;produit;prix\n05/01/2024;P1;1000\n06/01/2024;P1;-2\n", name="prix.csv")
    text = " ".join(x["text"] for x in f)
    assert "très éloigné" in text and "négatif" in text
    # prix lus dans les tickets (non planifiables) : ignorés, la promotion reste
    plan, f, st = _plan("produit;debut;fin;promotion;prix\nP1;2024-01-03;2024-01-03;oui;9\n", plannable=["on_promo"])
    assert st["price_days"] == 0 and st["promo_days"] == 2
    assert any("Prix ignorés" in x["text"] for x in f)


def test_ambiguous_plan_dates_are_read_only_when_the_calendar_decides():
    """L04-A (D32) : le plan ne pose pas de question. « 03/01 → 05/01 » : en mois/jour, le 1er mai dépasse les
    90 jours, seule la lecture jour/mois tient. « 03/01 » seul : 3 janvier ou 1er mars, tous deux à venir :
    refusé, aucune lecture choisie d'office. « 31/01 » dans le fichier : preuve par les valeurs."""
    plan, _, _ = _plan("produit;debut;fin\nP1;03/01/2024;05/01/2024\n", name="promos.csv")
    assert _days(plan, "P1", "S1") == ["2024-01-03", "2024-01-04", "2024-01-05"]
    with pytest.raises(ValueError, match="jour/mois ou mois/jour.*AAAA-MM-JJ"):
        _plan("produit;debut;fin\nP1;03/01/2024;03/01/2024\n", name="promos.csv")
    plan, _, _ = _plan("produit;debut;fin\nP1;03/01/2024;03/01/2024\nP2;31/01/2024;31/01/2024\n", name="promos.csv")
    assert _days(plan, "P1", "S1") == ["2024-01-03"]
    rows, _, _ = pl.read([("promos.csv", b"produit;debut;fin\nP1;03/01/2024;03/01/2024\n")])   # sans fin des ventes
    assert rows["start"].isna().all()                              # inconnue, jamais lue d'office


def test_unusable_plans_are_refused_with_a_reason():
    with pytest.raises(pl.PlanError, match="aucune variable"):
        _plan("produit;debut;fin\nP1;03/01/2024;05/01/2024\n", plannable=[])
    with pytest.raises(pl.PlanError, match="Aucun jour à venir"):
        _plan("produit;debut;fin\nP1;03/12/2023;05/12/2023\n", name="promos.csv")
    with pytest.raises(pl.PlanError, match="ressemble à des ventes|Aucun fichier"):
        _plan("date;produit;quantite\n03/01/2024;P1;4\n")


def test_promo_level_follows_history_when_not_binary():
    plan, _, _ = _plan("produit;debut;fin\nP1;2024-01-03;2024-01-03\n", hist=_hist(promo_max=6.0), name="promos.csv")
    assert set(plan.loc[plan["on_promo"] > 0, "on_promo"]) == {6.0}


def test_promo_counts_given_in_the_plan_are_kept():
    """Favorita : « onpromotion » = nombre d'articles en promotion. Le plan le donne : on le garde."""
    plan, _, st = _plan("date;magasin;famille;onpromotion\n2024-01-03;S1;P1;40\n2024-01-03;S2;P1;1\n"
                        "2024-01-03;S1;P2;0\n", hist=_hist(promo_max=6.0))
    v = plan.set_index(["store_id", "product_id"])["on_promo"]
    assert v[("S1", "P1")] == 40 and v[("S2", "P1")] == 1 and st["promo_days"] == 2


def test_sources_overlay_and_removal(tmp_path):
    h = _hist()
    a, fa, sa = _plan("produit;debut;fin;promotion\nP1;03/01/2024;06/01/2024;oui\n", hist=h)
    b, fb, sb = _plan("produit;debut;fin;promotion\nP1;05/01/2024;05/01/2024;non\n", hist=h)
    orig = tmp_path / "mon plan.csv"
    orig.write_text("x", encoding="utf-8")
    s1 = pl.add_source(tmp_path, a, fa, sa, "a", [orig])
    s2 = pl.add_source(tmp_path, b, fb, sb, "b")
    eff = pl.effective(tmp_path)
    assert _days(eff, "P1", "S1") == ["2024-01-03", "2024-01-04", "2024-01-06"]   # le plus récent l'emporte
    assert (tmp_path / "plan" / "originaux" / s1["id"] / "mon plan.csv").exists()
    st0 = pl.stamp(tmp_path)
    assert pl.remove_source(tmp_path, s2["id"]) == 1
    assert _days(pl.effective(tmp_path), "P1", "S1") == ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"]
    assert pl.stamp(tmp_path) != st0
    pl.remove_source(tmp_path)
    assert pl.effective(tmp_path) is None
    assert (tmp_path / "plan" / "originaux" / s1["id"] / "mon plan.csv").exists()   # originaux conservés


def test_template_is_readable_as_a_plan():
    h = _hist()
    tpl = pl.template(h, END, BOTH)
    plan, f, st = pl.resolve(*pl.read([("modele.csv", tpl.encode("utf-8"))], data_end=END)[:1], h, END, BOTH)
    assert st["promo_products"] == 2 and st["price_products"] == 2
    assert not [x for x in f if x["level"] == "warning"]
