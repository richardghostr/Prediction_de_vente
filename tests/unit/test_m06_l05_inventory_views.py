"""M06-L05 : extensions de PRÉSENTATION de l'inventaire (non scientifiques) — état du suivi, consultation, fraîcheur
du relevé, jours d'ouverture déclarés, décomptes par fournisseur. Aucune règle de décision, aucun seuil, aucune
écriture : seulement lire le journal M05 et l'index existant, filtrer et paginer."""
import pandas as pd
import pytest

from tests.module05.test_m05_l09_api import computed, env, stocked  # noqa: F401  (fixtures partagées)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _items(c, sid, **q):
    r = c.get(f"/api/spaces/{sid}/inventory/items", params={"size": 200, **q})
    assert r.status_code == 200, r.text
    return r.json()


def test_rows_carry_follow_state_seen_and_freshness_without_touching_the_index(computed):  # noqa: F811
    from src.inventory import views as V
    from src.workspace.store import get_workspace
    c, sid = computed["client"], computed["sid"]
    d = _items(c, sid)
    assert d["total"] == d["population"] > 0
    assert d["set_id"] == computed["set"]["set_id"]
    assert set(d["states"]) == {"a_traiter", "declaree", "sans_decision"}
    for r in d["rows"]:
        assert r["follow"] in ("sans_reponse", "suivie", "modifiee", "refusee", "reportee", "commande_externe")
        assert isinstance(r["seen"], bool)
        assert r["stock_freshness"] in ("inconnu", "ancien", "utilisable")
        assert (r["stock_freshness"] == "inconnu") == (r["available"] is None)
    # l'index en cache (partagé entre utilisateurs) ne reçoit jamais l'état d'un utilisateur
    ws = get_workspace(sid)
    ix = V._index(ws, computed["org"])
    assert all("follow" not in r and "seen" not in r for r in ix["rows"])


def test_freshness_partitions_the_population(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    tot = _items(c, sid)["total"]
    parts = [_items(c, sid, fresh=f)["total"] for f in ("inconnu", "ancien", "utilisable")]
    assert sum(parts) == tot


def test_consultation_is_not_treatment_and_feedback_moves_to_declared(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    rows = _items(c, sid, state="a_traiter")["rows"]
    assert rows, "au moins une référence à traiter après le calcul"
    ref = rows[0]
    before_seen = _items(c, sid, seen="oui")["total"]
    r = c.get(f"/api/spaces/{sid}/inventory/items/{ref['store_id']}/{ref['product_id']}")
    assert r.status_code == 200
    seen = _items(c, sid, seen="oui")
    assert seen["total"] == before_seen + 1
    assert any(x["store_id"] == ref["store_id"] and x["product_id"] == ref["product_id"] for x in seen["rows"])
    # consulter ne vaut pas traiter : la référence reste « à traiter »
    still = _items(c, sid, state="a_traiter")["rows"]
    assert any(x["store_id"] == ref["store_id"] and x["product_id"] == ref["product_id"] for x in still)
    j = c.get(f"/api/spaces/{sid}/inventory/journal/items/{ref['store_id']}/{ref['product_id']}").json()
    dec = next(x for x in j["decisions"] if x["series_key"] == ref["series_key"])
    fb = c.post(f"/api/spaces/{sid}/inventory/journal/feedback", json={"decision_id": dec["decision_id"], "status": "reportee"})
    assert fb.status_code == 201, fb.text
    declared = _items(c, sid, state="declaree")["rows"]
    hit = [x for x in declared if x["store_id"] == ref["store_id"] and x["product_id"] == ref["product_id"]]
    assert hit and hit[0]["follow"] == "reportee"
    assert not any(x["store_id"] == ref["store_id"] and x["product_id"] == ref["product_id"]
                   for x in _items(c, sid, state="a_traiter")["rows"])


def test_unknown_filters_are_refused(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    for q in ({"state": "tout"}, {"fresh": "vieux"}, {"seen": "peut-etre"}):
        assert c.get(f"/api/spaces/{sid}/inventory/items", params=q).status_code == 422, q


def test_item_exposes_declared_opening_and_stock_mode_of_the_set(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    ref = _items(c, sid)["rows"][0]
    d = c.get(f"/api/spaces/{sid}/inventory/items/{ref['store_id']}/{ref['product_id']}").json()
    assert d["stock_mode"] == "ventes_perdues"                        # réglage déclaré (SETTINGS des fixtures M05)
    assert isinstance(d["opening"], dict)
    days = {x["date"] for x in (d["recommendation"] or {}).get("projection_days") or []}
    assert set(d["opening"]) <= days and set(d["opening"].values()) <= {"ouvert", "ferme"}


def test_supplier_counts_come_from_the_index(computed):  # noqa: F811
    c, sid = computed["client"], computed["sid"]
    s = c.get(f"/api/spaces/{sid}/inventory/suppliers").json()
    rows = _items(c, sid)["rows"]
    assert sum(x["references"] for x in s["suppliers"]) + s["unassigned_references"] == len(rows)
    for x in s["suppliers"]:
        assert x["references"] == sum(r.get("supplier_id") == x["supplier_id"] for r in rows)
        assert 0 <= x["references_missing_info"] <= x["references"]
        assert x["constraints_declared"] >= 0
        assert "note" not in x and "score" not in x                  # aucune note de fournisseur



def _direct_sales(ws, t):
    """Lecture d'origine de la fiche (avant le cache L05) : tranche des ventes de `load_sales`, 56 jours avant t."""
    import pandas as pd
    from src.data.load import load_sales
    from src.inventory.views import _num
    cfg = ws.config()
    df = load_sales(cfg).df
    d, y = cfg.data.date_col, cfg.data.target

    def one(s, p):
        g = df[(df["store_id"].astype(str) == s) & (df["product_id"].astype(str) == p)]
        if t is not None:
            g = g[(g[d] < t) & (g[d] >= t - pd.Timedelta(days=56))]
        return [{"date": str(x.date()), "quantity": _num(v)} for x, v in zip(g[d], g[y])]
    return one


def test_item_recent_sales_cache_is_identical_reused_and_keyed_on_data_and_config(computed, monkeypatch):  # noqa: F811
    """§14 : la fiche ne relit plus toutes les ventes à chaque ouverture ; mêmes valeurs, clé = version des données,
    configuration et date d'observation."""
    import pandas as pd
    import src.data.load as L
    from src.inventory import views as V
    from src.workspace.store import get_workspace
    ws = get_workspace(computed["sid"])
    org = computed["org"]
    V.invalidate(ws.slug)
    ix = V._index(ws, org)
    t = pd.Timestamp(ix["reference_date"]) if ix["reference_date"] else None
    one = _direct_sales(ws, t)
    calls = []
    real = L.load_sales
    monkeypatch.setattr(L, "load_sales", lambda *a, **k: calls.append(1) or real(*a, **k))
    for r in ix["rows"]:
        got = V.item(ws, org, r["store_id"], r["product_id"])["sales_recent"]
        assert got == one(r["store_id"], r["product_id"])
    assert len(calls) == 1                                   # une lecture pour toutes les fiches
    monkeypatch.setattr(V, "_config_digest", lambda ws: "configuration modifiée")
    V.item(ws, org, ix["rows"][0]["store_id"], ix["rows"][0]["product_id"])
    assert len(calls) == 2                                   # configuration changée : relue
    V.invalidate(ws.slug)
    assert not [k for k in V._sales_cache if k[0] == ws.slug]


def test_list_prefetches_recent_sales_in_background_only_when_enabled(computed, monkeypatch):  # noqa: F811
    import threading
    from src.inventory import views as V
    from src.workspace.store import get_workspace
    ws = get_workspace(computed["sid"])
    V.invalidate(ws.slug)
    V.items(ws, computed["org"])                             # désactivé pendant les tests (conftest)
    assert not [k for k in V._sales_cache if k[0] == ws.slug]
    monkeypatch.setenv("HORIZON_INVENTORY_PREFETCH", "1")
    V.items(ws, computed["org"])
    for th in [x for x in threading.enumerate() if x.name == "horizon-inv-sales"]:
        th.join(60)
    assert [k for k in V._sales_cache if k[0] == ws.slug]


def test_simulation_names_its_reference_and_a_null_scenario_equals_it(computed):  # noqa: F811
    """M06-L06-A (C) : la base comparée est nommée (« sans nouvelle commande ») ; un scénario sans commande ni stock
    déclaré reproduit exactement cette base (la référence n'est ni la proposition ni une autre politique)."""
    c, sid = computed["client"], computed["sid"]
    done = 0
    for r in _items(c, sid)["rows"]:
        body = {"store": r["store_id"], "product": r["product_id"]}
        a = c.post(f"/api/spaces/{sid}/inventory/simulate", json={**body, "quantity": 0})
        if a.status_code != 200:
            continue
        d = a.json()
        assert d["reference"]["kind"] == "sans_nouvelle_commande"
        assert d["reference"]["label"] == "Sans nouvelle commande"
        assert "sans la commande simulée ni la proposition" in d["reference"]["text"]
        assert d["scenario"] == d["base"]
        assert not any("commande hypothétique" in h for h in d["hypotheses"])
        assert all(x["scenario"] == x["base"] for x in d["days"])
        b = c.post(f"/api/spaces/{sid}/inventory/simulate", json={**body, "quantity": 50, "lead_days": 1}).json()
        assert b["base"] == d["base"]                       # même référence, quelle que soit l'hypothèse
        done += 1
    assert done > 0, "au moins une référence simulable"


def test_inventory_tables_cache_is_exact_isolated_and_follows_each_publication(computed):  # noqa: F811
    """M06-L06-A (UX-52) : tables lues une fois par état du manifeste ; résultat identique à une lecture directe ;
    copies rendues (le cache ne peut pas être altéré) ; toute publication change la clé. Dernier test du module :
    il publie un lot (délai) dans l'espace partagé par les tests précédents."""
    from src.inventory import contract as C
    from src.inventory import store as ST
    from src.inventory import views as V
    from src.workspace.store import get_workspace
    from tests.module05.test_m05_l09_api import _import
    c, sid = computed["client"], computed["sid"]
    ws = get_workspace(sid)
    V._frames_cache.clear()
    a = V._frames(ws)
    assert len(V._frames_cache) == 1
    for k in C.TABLES:
        direct = ST.read(ws.path, k)
        if direct is None or direct.empty:
            assert a[k] is None
        else:
            pd.testing.assert_frame_equal(a[k], direct)
    # un appelant qui modifie sa copie n'altère ni le cache ni l'appel suivant
    k0 = next(k for k, f in a.items() if f is not None)
    n0 = len(a[k0])
    a[k0].drop(a[k0].index, inplace=True)
    a[k0]["intrus"] = 1
    b = V._frames(ws)
    assert len(b[k0]) == n0 and "intrus" not in b[k0].columns
    # publication d'un lot : nouvelle clé, la nouvelle ligne est vue immédiatement
    before = len(b["lead_time"])
    k_before = next(iter(V._frames_cache))
    r = _import(c, sid, "lead_time", [{"effective_date": "2024-02-01", "supplier_id": "F1", "product_id": "007",
                                       "nominal_days": "4"}], known_at="2024-07-14T22:00:00")
    assert r.status_code == 200, r.text
    after = V._frames(ws)
    assert len(after["lead_time"]) == before + 1
    assert list(V._frames_cache) != [k_before] and k_before[1] != V._manifest_digest(ws)
    # invalidation explicite : le cache est vidé
    V.invalidate(ws.slug if hasattr(ws, "slug") else sid)
    assert len(V._frames_cache) == 0


def test_item_order_shows_known_receipts_ordered_received_and_remaining(computed):  # noqa: F811
    """M06-L06 (S-04 réel) : une commande de 24, une réception connue de 10 et aucune annulation donnent, sur la fiche,
    commandé 24, REÇU 10 (somme des réceptions connues, auparavant jamais exposée) et reste 14."""
    from tests.module05.test_m05_l09_api import _import
    c, sid = computed["client"], computed["sid"]
    items = _items(c, sid)
    od = pd.Timestamp(items["reference_date"])
    prev = (od - pd.Timedelta(days=1)).date().isoformat()
    row = items["rows"][0]
    known = f"{prev}T06:00:00"
    r = _import(c, sid, "purchase_order_line", [{
        "effective_date": prev, "order_id": "T-S04", "line_id": "1", "supplier_id": "F1", "store_id": row["store_id"],
        "product_id": row["product_id"], "ordered_quantity": "24", "cancelled_quantity": "0", "unit": row["unit"],
        "order_date": prev, "expected_receipt_date": od.date().isoformat(), "status": "partiellement_recue"}],
        known_at=known)
    assert r.status_code == 200, r.text
    r = _import(c, sid, "receipt", [{"effective_date": prev, "receipt_id": "R-T-S04", "order_id": "T-S04", "line_id": "1",
                                     "store_id": row["store_id"], "product_id": row["product_id"],
                                     "received_quantity": "10", "unit": row["unit"]}], known_at=known)
    assert r.status_code == 200, r.text
    d = c.get(f"/api/spaces/{sid}/inventory/items/{row['store_id']}/{row['product_id']}")
    assert d.status_code == 200, d.text
    o = next(x for x in d.json()["orders"] if x["order_id"] == "T-S04")
    assert (o["ordered_quantity"], o["received"], o["remaining"]) == (24.0, 10.0, 14.0)
