"""M06-L09-BIS : référentiel produits (`src/catalog`) et classifications dans les analyses.

Données synthétiques uniquement (aucune graine réservée). Cas calculés à la main, puis propriétés génératives
(graine fixe 20270101) : partition des totaux par classification, réconciliation, parité sans référentiel.
"""
import datetime as dt
import json
import types
import uuid

import numpy as np
import pandas as pd
import pytest

from src.analytics import sales as A
from src.catalog import contract as C
from src.catalog import query as Q
from src.catalog import store as S

D0 = dt.date(2025, 1, 1)
SEED = 20270101


# ------------------------------------------------------------------------------------------------ aides
def _rows(store, product, start, days, qty, price=None):
    out = []
    for i in range(days):
        d = start + dt.timedelta(days=i)
        q = qty(i) if callable(qty) else qty
        out.append({"date": pd.Timestamp(d), "store_id": store, "product_id": product, "quantity": float(q),
                    "price": np.nan if price is None else float(price),
                    "price_source": "observed" if price is not None else "unknown", "on_promo": 0.0,
                    "day_status": "observed"})
    return out


def _data(rows, series, labels=None):
    df = pd.DataFrame(rows).sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    units = [{"store_id": s, "product_id": p, "unit": "piece", "currency": "EUR"} for s, p in series]
    lab = {"products": labels or {}, "stores": {}, "units": {"series": units}}
    return A._prepare(("k", "dsv-test", "m"), "dsv-test", df, lab, {"stats": {"target": "quantity_sold"}})


@pytest.fixture
def ws(tmp_path, monkeypatch):
    w = types.SimpleNamespace(path=tmp_path / "espace", slug="espace")
    w.path.mkdir()
    A.invalidate()
    Q.invalidate()
    yield w
    A.invalidate()
    Q.invalidate()


@pytest.fixture
def sales(monkeypatch):
    def _use(D):
        A.invalidate()
        Q.invalidate()
        monkeypatch.setattr(A, "load", lambda ws: D)
        return D
    return _use


def _deposit(ws, text, name="referentiel.csv", org="org-1"):
    uid = uuid.uuid4().hex
    d = S.pending_dir(ws.path) / uid
    d.mkdir(parents=True)
    (d / name).write_text(text, encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({"name": name, "sha256": "x", "organization_id": org}), encoding="utf-8")
    return uid


MAP = {"product_id": "Code", "label": "Libellé", "aisle": "Rayon", "family": "Famille", "brand": "Marque"}


def _publish(ws, text, intent="update", mapping=None, **kw):
    uid = _deposit(ws, text)
    pv = S.build_preview(ws, uid, mapping or MAP, intent, "org-1")
    return pv, S.publish(ws, uid, mapping or MAP, intent, pv["token"], organization_id="org-1", actor="u1", **kw)


V1 = ("Code;Libellé;Rayon;Famille;Marque\n"
      "00123;Yaourt nature;Crèmerie;A;Val\n"
      "123;Yaourt autre;Crèmerie;A;Val\n"
      "café-É;Café moulu;Épicerie;Cafés;Kora\n")


# ------------------------------------------------------------------------------------------------ contrat
def test_codes_are_kept_exactly_and_bad_codes_rejected_never_cleaned():
    raw = pd.DataFrame({"Code": ["00123", "123", "Abc", "abc", "a b", " x", "", "__z", "ÉTÉ-1"],
                        "Nom": ["a", "b", "c", "d", "e", "f", "g", "h", "i"]})
    df, issues, stats = C.normalize(raw, {"product_id": "Code", "label": "Nom"})
    assert df["product_id"].tolist() == sorted(["00123", "123", "Abc", "abc", "a b", "ÉTÉ-1"])
    codes = {i["code"] for i in issues}
    assert {"code_vide", "espace_de_bord", "prefixe_reserve"} <= codes
    assert stats["rows_rejected"] == 3


def test_identical_duplicates_merge_and_contradictory_duplicates_block():
    raw = pd.DataFrame({"Code": ["A", "A", "B", "B"], "Famille": ["F", "F", "F", "G"]})
    df, issues, _ = C.normalize(raw, {"product_id": "Code", "family": "Famille"})
    assert df["product_id"].tolist() == ["A", "B"]
    blocking = {i["code"] for i in C.blocking(issues)}
    assert "doublon_contradictoire" in blocking
    assert any(i["code"] == "doublon_identique" and i["count"] == 1 for i in issues)


def test_long_label_blocks_and_is_never_truncated():
    raw = pd.DataFrame({"Code": ["A"], "Libellé": ["x" * (C.MAX_LABEL + 1)]})
    _, issues, _ = C.normalize(raw, {"product_id": "Code", "label": "Libellé"})
    assert any(i["level"] == C.BLOCKING for i in issues)


def test_every_issue_describes_problem_consequence_fix_and_next_check():
    raw = pd.DataFrame({"Code": ["A", "A", "", "B"], "Famille": ["F", "G", "H", None]})
    _, issues, _ = C.normalize(raw, {"product_id": "Code", "family": "Famille"})
    assert issues
    for i in issues:
        assert i["problem"] and i["consequence"] and i["fix"] and i["next_check"] and i["level"]
    assert "score" not in json.dumps(issues)


def test_column_proposals_french_english_and_one_column_per_field():
    p = {x["column"]: x["field"] for x in C.propose(["Code article", "Libellé produit", "Rayon", "Sous-famille",
                                                     "Famille", "Catégorie produit", "Brand"])}
    assert p == {"Code article": "product_id", "Libellé produit": "label", "Rayon": "aisle",
                 "Sous-famille": "subfamily", "Famille": "family", "Catégorie produit": "category",
                 "Brand": "brand"}
    with pytest.raises(C.CatalogError) as e:
        C.validate_mapping({"product_id": "Code", "family": "X", "aisle": "X"}, ["Code", "X"])
    assert e.value.code == "colonne_en_double"
    with pytest.raises(C.CatalogError) as e:
        C.validate_mapping({"label": "Nom"}, ["Nom"])
    assert e.value.code == "code_non_associe"


def test_code_and_label_only_is_a_valid_referential(ws):
    _, out = _publish(ws, "Code;Libellé\nA;Produit A\n", mapping={"product_id": "Code", "label": "Libellé"})
    assert out["status"] == "publie"
    info, maps, dims = Q.group_map(ws)
    assert dims == [] and maps == {} and info["labels"] == {"A": "Produit A"}


# ------------------------------------------------------------------------------------------------ publication
def test_publish_is_versioned_immutable_and_idempotent(ws):
    pv, out = _publish(ws, V1)
    assert pv["summary"]["added"] == 3 and out["status"] == "publie"
    v1 = out["version"]
    text1 = (ws.path / "catalog" / "versions" / v1["file"]).read_text(encoding="utf-8")
    assert S.fingerprint(text1) == v1["fingerprint"]
    assert v1["previous"] is None and v1["author_id"] == "u1" and v1["source"]["name"] == "referentiel.csv"
    _, again = _publish(ws, V1)
    assert again["status"] == "inchange" and len(S.manifest(ws.path)["versions"]) == 1
    assert isinstance(again["version"], dict) and again["version"]["id"] == S.manifest(ws.path)["current"]
    # version 2 : un changement ; la version 1 reste lisible à l'identique
    _, out2 = _publish(ws, V1.replace("Café moulu", "Café moulu 250 g"))
    assert out2["version"]["previous"] == v1["id"] and out2["version"]["stats"]["changed"] == 1
    assert (ws.path / "catalog" / "versions" / v1["file"]).read_text(encoding="utf-8") == text1
    assert S.read_version(ws.path, v1["id"])["label"].tolist().count("Café moulu") == 1


def test_update_keeps_values_for_empty_cells_and_absent_codes(ws):
    _publish(ws, V1)
    pv, out = _publish(ws, "Code;Libellé;Rayon;Famille;Marque\n00123;;Crèmerie;B;\n")
    assert pv["summary"]["kept_absent_from_file"] == 2 and pv["summary"]["removed"] == 0
    df = S.read_version(ws.path, out["version"]["id"]).set_index("product_id")
    assert df.loc["00123", "family"] == "B" and df.loc["00123", "brand"] == "Val"
    assert df.loc["00123", "label"] == "Yaourt nature" and "123" in df.index


def test_replace_requires_explicit_confirmation_and_never_deletes_implicitly(ws):
    _publish(ws, V1)
    uid = _deposit(ws, "Code;Libellé;Rayon;Famille;Marque\n00123;Y;Crèmerie;A;Val\n")
    pv = S.build_preview(ws, uid, MAP, "replace", "org-1")
    assert pv["needs_confirm_replace"] and pv["summary"]["removed"] == 2
    with pytest.raises(C.CatalogError) as e:
        S.publish(ws, uid, MAP, "replace", pv["token"], organization_id="org-1", actor="u1")
    assert e.value.code == "confirmation_remplacement" and len(S.manifest(ws.path)["versions"]) == 1
    out = S.publish(ws, uid, MAP, "replace", pv["token"], organization_id="org-1", actor="u1", confirm_replace=True)
    assert out["version"]["stats"]["removed"] == 2


def test_stale_preview_is_refused_after_a_concurrent_publication(ws):
    _publish(ws, V1)
    u1 = _deposit(ws, "Code;Libellé;Rayon;Famille;Marque\n00123;Y1;Crèmerie;A;Val\n")
    u2 = _deposit(ws, "Code;Libellé;Rayon;Famille;Marque\n00123;Y2;Crèmerie;A;Val\n")
    p1 = S.build_preview(ws, u1, MAP, "update", "org-1")
    p2 = S.build_preview(ws, u2, MAP, "update", "org-1")
    S.publish(ws, u1, MAP, "update", p1["token"], organization_id="org-1", actor="u1")
    with pytest.raises(C.CatalogError) as e:
        S.publish(ws, u2, MAP, "update", p2["token"], organization_id="org-1", actor="u2")
    assert e.value.code == "apercu_perime" and e.value.status == 409
    assert len(S.manifest(ws.path)["versions"]) == 2


def test_blocking_issue_refuses_publication_with_details(ws):
    uid = _deposit(ws, "Code;Libellé;Rayon;Famille;Marque\nA;x;R;F;M\nA;x;R;G;M\n")
    pv = S.build_preview(ws, uid, MAP, "update", "org-1")
    with pytest.raises(C.CatalogError) as e:
        S.publish(ws, uid, MAP, "update", pv["token"], organization_id="org-1", actor="u1")
    assert e.value.code == "publication_bloquee" and e.value.status == 422
    assert not (ws.path / "catalog" / "manifest.json").exists()


def test_massive_change_requires_confirmation(ws):
    rows = "".join(f"P{i:02d};L;R;F;M\n" for i in range(20))
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\n" + rows)
    moved = "".join(f"P{i:02d};L;R;{'G' if i < 6 else 'F'};M\n" for i in range(20))
    uid = _deposit(ws, "Code;Libellé;Rayon;Famille;Marque\n" + moved)
    pv = S.build_preview(ws, uid, MAP, "update", "org-1")
    assert pv["massive"] and pv["summary"]["reclassified"] == 6
    with pytest.raises(C.CatalogError) as e:
        S.publish(ws, uid, MAP, "update", pv["token"], organization_id="org-1", actor="u1")
    assert e.value.code == "confirmation_changement_massif"
    assert S.publish(ws, uid, MAP, "update", pv["token"], organization_id="org-1", actor="u1",
                     confirm_massive=True)["status"] == "publie"


def test_audit_failure_publishes_nothing(ws):
    uid = _deposit(ws, V1)
    pv = S.build_preview(ws, uid, MAP, "update", "org-1")

    def broken(_e):
        raise C.CatalogError("audit_indisponible", "indisponible", 503)
    with pytest.raises(C.CatalogError) as e:
        S.publish(ws, uid, MAP, "update", pv["token"], organization_id="org-1", actor="u1", audit=broken)
    assert e.value.status == 503
    assert not (ws.path / "catalog" / "manifest.json").exists()
    assert not list((ws.path / "catalog").glob("versions/*.csv"))


def test_deposit_of_another_organization_is_invisible(ws):
    uid = _deposit(ws, V1, org="org-1")
    with pytest.raises(C.CatalogError) as e:
        S.build_preview(ws, uid, MAP, "update", "org-2")
    assert e.value.status == 404


def test_reactivation_creates_a_new_version_with_old_content(ws):
    _, a = _publish(ws, V1)
    _, b = _publish(ws, V1.replace(";A;", ";B;"))
    with pytest.raises(C.CatalogError) as e:
        S.reactivate(ws, a["version"]["id"], expected_current=a["version"]["id"], actor="u1")
    assert e.value.code == "apercu_perime"
    out = S.reactivate(ws, a["version"]["id"], expected_current=b["version"]["id"], actor="u1")
    e3 = out["version"]
    assert e3["reactivated_from"] == a["version"]["id"] and e3["fingerprint"] == a["version"]["fingerprint"]
    h = S.history(ws.path)
    assert [v["id"] for v in h["versions"]] == [e3["id"], b["version"]["id"], a["version"]["id"]]
    with pytest.raises(C.CatalogError) as e:
        S.reactivate(ws, a["version"]["id"], expected_current=e3["id"], actor="u1")
    assert e.value.code == "deja_active"


def test_corrupted_version_file_is_refused_never_read(ws):
    _, a = _publish(ws, V1)
    p = ws.path / "catalog" / "versions" / a["version"]["file"]
    p.write_text(p.read_text(encoding="utf-8").replace("Kora", "Korb"), encoding="utf-8")
    S.invalidate()
    with pytest.raises(C.CatalogError) as e:
        S.read_version(ws.path, a["version"]["id"])
    assert e.value.status == 409


# ------------------------------------------------------------------------------------------------ lectures
def test_listing_is_union_of_catalog_and_sold_codes_with_unclassified(ws, sales):
    sales(_data(_rows("M1", "00123", D0, 7, 1) + _rows("M1", "999", D0, 7, 2) + _rows("M2", "00123", D0, 7, 1),
                [("M1", "00123"), ("M1", "999"), ("M2", "00123")]))
    _publish(ws, V1)
    r = Q.listing(ws)
    assert r["counts"] == {"references": 3, "sold": 2, "sold_unclassified": 1, "not_sold": 2}
    un = Q.listing(ws, status="unclassified")
    assert [x["product_id"] for x in un["rows"]] == ["999"]
    f = Q.listing(ws, filters={"family": ["A"]})
    assert sorted(x["product_id"] for x in f["rows"]) == ["00123", "123"]
    nc = Q.listing(ws, filters={"family": [C.UNCLASSIFIED]})
    assert [x["product_id"] for x in nc["rows"]] == ["999"]
    s = Q.listing(ws, q="YAOURT")
    assert s["total"] == 2
    p = Q.product(ws, "00123")
    assert p["reference"]["stores"] == 2 and [s["id"] for s in p["stores"]] == ["M1", "M2"]
    assert p["sales"]["by_unit"][0]["quantity"]["value"] == 14
    assert p["provenance"]["version"] == r["version"]["id"]
    with pytest.raises(C.CatalogError):
        Q.product(ws, "0123")                                  # jamais rapproché de « 00123 »


def test_export_protects_formulas_and_keeps_codes(ws):
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\n007;=HYPERLINK(\"x\");R;F;+M\n",)
    text, name = Q.export_csv(ws)
    assert "\n007;\"'=HYPERLINK" in text and ";'+M\n" in text and name.startswith("referentiel_produits_cv-")


def test_compare_versions_lists_changes(ws):
    _, a = _publish(ws, V1)
    _, b = _publish(ws, V1.replace("café-É;Café moulu;Épicerie;Cafés", "café-É;Café moulu;Épicerie;Torréfiés"))
    c = Q.compare(ws.path, a["version"]["id"], b["version"]["id"])
    assert c["stats"]["changed"] == 1 and c["total"] == 1 and c["rows"][0]["product_id"] == "café-É"


# ------------------------------------------------------------------------------------------------ analyses
def _cat(ws, version=None):
    return A.classification(ws, version)


def test_hand_example_1000_eur_moved_from_a_to_b_is_not_a_variation(ws, sales):
    # P : 100 €/j sur 10 jours dans chaque période (1 000 € avant, 1 000 € après). Version 1 : P dans A ;
    # version 2 : P dans B. La MÊME version s'applique aux deux périodes : A et B ne varient pas.
    rows = _rows("M1", "P", D0, 20, 10, price=10) + _rows("M1", "Q", D0, 20, lambda i: 1 if i < 10 else 2, price=10)
    sales(_data(rows, [("M1", "P"), ("M1", "Q")]))
    _, a = _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nP;p;R;A;M\nQ;q;R;A;M\n")
    _, b = _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nP;p;R;B;M\nQ;q;R;A;M\n")
    kw = dict(period="custom", start="2025-01-11", end="2025-01-20", compare="previous", measure="revenue",
              dimension="family", sort="code")
    r2 = A.analyze(ws, **kw)
    rows2 = {x["key"]: x for x in r2["table"]["rows"]}
    assert r2["data"]["classification"]["id"] == b["version"]["id"]
    assert rows2["B"]["current"] == 1000 and rows2["B"]["reference"] == 1000 and rows2["B"]["variation"]["abs"] == 0
    assert rows2["A"]["current"] == 200 and rows2["A"]["reference"] == 100 and rows2["A"]["variation"]["abs"] == 100
    r1 = A.analyze(ws, catalog_version=a["version"]["id"], **kw)
    rows1 = {x["key"]: x for x in r1["table"]["rows"]}
    assert set(rows1) == {"A"} and rows1["A"]["current"] == 1200 and rows1["A"]["reference"] == 1100
    assert r1["data"]["classification"]["id"] == a["version"]["id"]
    # total identique quelle que soit la version : la classification ne change que le regroupement
    t1 = next(k for k in r1["kpis"] if k["id"] == "revenue")["current"]["value"]
    t2 = next(k for k in r2["kpis"] if k["id"] == "revenue")["current"]["value"]
    assert t1 == t2 == 1200


def test_unclassified_group_and_filters(ws, sales):
    rows = _rows("M1", "P", D0, 14, 3) + _rows("M1", "X", D0, 14, 4)
    sales(_data(rows, [("M1", "P"), ("M1", "X")]))
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nP;p;R;F;M\n")
    r = A.analyze(ws, period="last7", dimension="family", sort="code")
    keys = {x["key"]: x for x in r["table"]["rows"]}
    assert keys["F"]["current"] == 21 and keys[C.UNCLASSIFIED]["current"] == 28
    assert keys[C.UNCLASSIFIED]["label"] == "Non classé"
    f = A.analyze(ws, period="last7", dimension="product", cat_filters={"family": [C.UNCLASSIFIED]})
    assert [x["key"] for x in f["table"]["rows"]] == ["X"]
    with pytest.raises(A.AnalyticsError) as e:
        A.analyze(ws, period="last7", dimension="category")
    assert e.value.code == "classification_indisponible"


def test_product_labels_come_from_the_referential_numbers_unchanged(ws, sales):
    rows = _rows("M1", "P", D0, 14, lambda i: i % 3)
    sales(_data(rows, [("M1", "P")], labels={"P": "ancien"}))
    before = A.analyze(ws, period="last7")
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nP;Nouveau libellé;R;F;M\n")
    after = A.analyze(ws, period="last7")
    assert after["table"]["rows"][0]["label"] == "Nouveau libellé"
    def strip(r):
        def no_label(o):
            if isinstance(o, dict):
                return {k: no_label(v) for k, v in o.items() if k != "label"}
            if isinstance(o, list):
                return [no_label(v) for v in o]
            return o
        return json.dumps(no_label({k: r[k] for k in ("kpis", "perimeter", "contributions", "timeseries",
                                                       "table")}), sort_keys=True)
    assert strip(before) == strip(after)


def test_property_classification_partitions_totals_and_reconciles(ws, sales):
    rng = np.random.default_rng(SEED)
    series, rows = [], []
    for s in ("M1", "M2", "M3"):
        for p in range(25):
            code = f"{p:04d}"
            if rng.random() < 0.15:
                continue
            series.append((s, code))
            start = D0 + dt.timedelta(days=int(rng.integers(0, 20)))
            days = int(rng.integers(5, 56 - (start - D0).days))
            rows += _rows(s, code, start, days, lambda i, r=rng: int(r.integers(0, 9)), price=float(rng.integers(1, 9)))
    sales(_data(rows, series))
    fams = ["Frais", "Sec", "Boissons"]
    lines = "".join(f"{p:04d};L{p};R{p % 2};{fams[p % 3]};M{p % 4}\n" for p in range(25) if rng.random() < 0.8)
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\n" + lines)
    for measure in ("quantity", "revenue"):
        base = A.analyze(ws, period="last28", compare="previous", measure=measure, dimension="product", size=200)
        total = next(k for k in base["kpis"] if k["id"] == measure)["current"]["value"]
        for dim in ("family", "aisle", "brand"):
            r = A.analyze(ws, period="last28", compare="previous", measure=measure, dimension=dim, size=200)
            s = sum(x["current"] or 0 for x in r["table"]["rows"])
            assert s == pytest.approx(total)
            assert r["contributions"]["reconciled"]
            assert r["contributions"]["total_delta"] == pytest.approx(base["contributions"]["total_delta"])
            # partition par filtres : la somme des totaux filtrés valeur par valeur = total
            acc = 0.0
            for x in r["table"]["rows"]:
                f = A.analyze(ws, period="last28", compare="previous", measure=measure, dimension="product",
                              cat_filters={dim: [x["key"]]})
                acc += next(k for k in f["kpis"] if k["id"] == measure)["current"]["value"] or 0
            assert acc == pytest.approx(total)


def test_export_names_the_classification_version(ws, sales):
    sales(_data(_rows("M1", "P", D0, 14, 2), [("M1", "P")]))
    _, a = _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nP;p;R;F;M\n")
    text, _ = A.export_csv(ws, period="last7", dimension="family", cat_filters={"family": ["F"]})
    assert a["version"]["id"] in text and "Filtres : family = F" in text


def test_facet_of_a_dimension_ignores_its_own_filter(ws, sales):
    # défaut trouvé par la mesure navigateur : une famille choisie ne doit pas empêcher d'en choisir une autre
    sales(_data(_rows("M1", "00123", D0, 7, 1), [("M1", "00123")]))
    _publish(ws, V1)
    r = Q.listing(ws, filters={"family": ["A"]})
    fam = {v["value"]: v["count"] for v in r["facets"]["family"]["values"]}
    assert fam == {"A": 2, "Cafés": 1} and r["total"] == 2
    aisle = {v["value"]: v["count"] for v in r["facets"]["aisle"]["values"]}
    assert aisle == {"Crèmerie": 2}                           # les autres facettes suivent le filtre


def test_estimated_revenue_stays_declared_per_classification_group(ws, sales):
    """CA observé et CA estimé restent distincts par groupe : les jours valorisés à un prix reporté (estimé) sont
    comptés à part dans le groupe qui les porte, jamais fondus ; la somme des groupes égale le total déclaré."""
    rows = _rows("M1", "P", D0, 14, 2, price=5)
    est = _rows("M1", "Q", D0, 14, 3, price=4)
    for r in est[7:]:
        r["price_source"] = "carried_forward"          # prix reporté = estimé
    sales(_data(rows + est, [("M1", "P"), ("M1", "Q")]))
    _publish(ws, "Code;Libellé;Rayon;Famille;Marque\nP;p;R;Obs;M\nQ;q;R;Est;M\n")
    r = A.analyze(ws, period="last7", measure="revenue", dimension="family", sort="code")
    g = {x["key"]: x for x in r["table"]["rows"]}
    assert g["Obs"]["current"] == 70 and g["Obs"]["estimated_days"] == 0
    assert g["Est"]["current"] == 84 and g["Est"]["estimated_days"] == 7
    k = next(x for x in r["kpis"] if x["id"] == "revenue")["current"]
    assert k["value"] == 154 and k["estimated_days"] == 7


def test_same_preview_published_twice_creates_one_version(ws):
    """M06-L10-H (anti-double soumission) : deux envois du même aperçu (double clic, requête rejouée) ne créent
    qu'une version ; le second est refusé (aperçu périmé) ou sans effet (« inchange »), jamais une seconde version."""
    _publish(ws, V1)
    uid = _deposit(ws, V1.replace("Café moulu", "Café moulu 250 g"))
    pv = S.build_preview(ws, uid, MAP, "update", "org-1")
    first = S.publish(ws, uid, MAP, "update", pv["token"], organization_id="org-1", actor="u1")
    assert first["status"] == "publie"
    try:
        again = S.publish(ws, uid, MAP, "update", pv["token"], organization_id="org-1", actor="u1")
    except C.CatalogError as e:
        assert e.code in {"apercu_perime", "depot_inconnu"}
    else:
        assert again["status"] == "inchange"
    assert len(S.manifest(ws.path)["versions"]) == 2
