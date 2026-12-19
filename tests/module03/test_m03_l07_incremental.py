"""M03-L07 — imports incrémentaux : delta explicable, modes ajout / correction / remplacement, idempotence,
lignée, plan d'import lié à l'état vu, concurrence et pannes.

Les résultats attendus sont établis indépendamment du moteur testé : quantités calculées ici à partir des
tableaux synthétiques (fonction `qty`), sommes pandas sur les lignes brutes, empreintes comparées entre
versions publiées. Données exclusivement synthétiques ; une racine d'espaces par test (fixture `ws_root`).
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import threading

import pandas as pd
import pytest
import yaml
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)

from src.config import ROOT
from src.ingestion import delta as dmod
from src.workspace import config_migrations, dataset_ops, versions
from src.workspace import ingest as ingest_module
from src.workspace.ingest import ImportDecisionRequired, ingest, set_exclusions, upgrade_config
from src.workspace.store import get_workspace

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}
SKIP = {"runs", "reports", "jobs"}


# --------------------------------------------------------------------------- référence indépendante
def qty(day: pd.Timestamp, store: str, product: str, bump: int = 0) -> int:
    """Quantité de référence : déterministe, dépend du jour, du magasin et du produit."""
    return (day.dayofyear * 7 + sum(map(ord, store)) * 3 + sum(map(ord, product))) % 9 + 1 + bump


def sales(start, end, stores=("M1", "M2"), products=("A1", "A2"), bump=0, bump_stores=None) -> pd.DataFrame:
    rows = []
    for d in pd.date_range(start, end):
        for s in stores:
            for p in products:
                b = bump if bump_stores is None or s in bump_stores else 0
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Qte": str(qty(d, s, p, b))})
    return pd.DataFrame(rows)


def expected_total(*frames: pd.DataFrame) -> int:
    """Somme des quantités de jeux de ventes DISJOINTS (vérifié ici)."""
    keys = pd.concat([f[["Date", "Magasin", "Article"]] for f in frames])
    assert not keys.duplicated().any()
    return int(sum(f["Qte"].astype(int).sum() for f in frames))


def do_import(ws, df, name="ventes.csv", **kw):
    kw.setdefault("missing_days", "zero")
    kw.setdefault("holidays", "none")
    return ingest(ws, df, MAPPING, upload_name=name, upload_bytes=df.to_csv(index=False).encode("utf-8"), **kw)


def published(ws) -> pd.DataFrame:
    return pd.concat([pd.read_csv(ws.path / "data" / "original" / f"{s}.csv", dtype={"store_id": str,
                                                                                     "product_id": str})
                      for s in ("train", "validation", "test")], ignore_index=True)


def pointer(ws) -> str:
    return versions.read_current(ws.path)["dataset_version_id"]


def fingerprints(ws, vid) -> dict:
    return json.loads(versions.read_version_file(ws.path, vid, "metadata/series_month_fingerprints.json.gz"))


def import_manifest(ws, import_id) -> dict:
    return json.loads((ws.path / "imports" / import_id / "manifest.json").read_text(encoding="utf-8"))


def snapshot(ws) -> dict:
    return {p.relative_to(ws.path).as_posix(): p.read_bytes() for p in sorted(ws.path.rglob("*"))
            if p.is_file() and p.relative_to(ws.path).parts[0] not in SKIP}


def normalized(df: pd.DataFrame) -> pd.DataFrame:
    return ingest_module.normalize(df, MAPPING, "zero")[0]


# =========================================================================== L07-B : delta
def test_delta_classifies_months_series_and_quantities():
    parent = normalized(sales("2024-01-01", "2024-06-30"))
    new = pd.concat([sales("2024-05-01", "2024-05-31"),                               # identique
                     sales("2024-06-01", "2024-06-30", bump=2, bump_stores={"M2"}),   # M2 corrigé
                     sales("2024-07-01", "2024-07-31", stores=("M1", "M2", "M3"))], ignore_index=True)
    dl = dmod.compare(parent, normalized(new))
    doc = dmod.summary(dl)
    status = {m["month"]: m["status"] for m in doc["months"]}
    assert status == {"2024-05": "identical", "2024-06": "corrected", "2024-07": "new"}
    june = next(m for m in doc["months"] if m["month"] == "2024-06")
    m2 = sales("2024-06-01", "2024-06-30", stores=("M2",))
    assert june["changed"] == len(m2) and june["quantity_after"] - june["quantity_before"] == 2 * len(m2)
    assert doc["counts"]["parent_only"] == len(sales("2024-01-01", "2024-04-30"))
    assert doc["references"]["new_stores"] == ["M3"] and doc["series"]["new"] == 2
    assert {x["store_id"] for x in doc["changes_by_store_month"]} == {"M2"}
    assert doc["attributes_changed"] == {"quantity": len(m2)} and dl.proposal == "decision"
    json.dumps(doc, allow_nan=False)                                                 # strictement JSON


def test_series_month_fingerprints_ignore_order_but_see_every_value():
    df = normalized(sales("2024-01-01", "2024-03-31"))
    shuffled = df.sample(frac=1, random_state=3)[list(reversed(df.columns))]
    assert dmod.series_month_fingerprints(df) == dmod.series_month_fingerprints(shuffled)
    changed = df.copy()
    changed.loc[changed.index[5], "quantity"] += 1
    a, b = dmod.series_month_fingerprints(df), dmod.series_month_fingerprints(changed)
    diff = [(s, m) for s in a for m in a[s] if a[s][m] != b[s][m]]
    assert len(diff) == 1                                                            # une seule série × mois


def test_delta_keeps_zero_unknown_and_identifier_text_distinct():
    a = pd.DataFrame({"store_id": ["001", "1"], "product_id": ["Épi", "Epi"], "date": ["2024-01-01"] * 2,
                      "quantity": [0.0, float("nan")], "day_status": ["explicit_zero", "unknown"]})
    b = a.copy()
    b["quantity"] = [float("nan"), 0.0]
    b["day_status"] = ["unknown", "explicit_zero"]
    dl = dmod.compare(a, b)
    assert dl.counts["changed"] == 2 and dl.counts["identical"] == 0                 # 0 ≠ inconnu ; 001 ≠ 1


# =========================================================================== L07-D : idempotence
def test_same_file_twice_renamed_or_reordered_creates_no_version(new_ws):
    ws = new_ws("Idempotence")
    df = sales("2024-01-01", "2024-06-30")
    v1 = do_import(ws, df)["dataset_version_id"]
    set_exclusions(ws, ["M1 / A2"])
    cfg = ws.config_path.read_bytes()
    variants = {"même fichier": (df, "ventes.csv"), "renommé": (df, "copie.csv"),
                "réordonné": (df.sample(frac=1, random_state=1)[["Qte", "Article", "Date", "Magasin"]], "x.csv")}
    for label, (frame, name) in variants.items():
        r = do_import(ws, frame, name=name)
        assert r["outcome"] == "unchanged" and r["dataset_version_id"] == v1, label
    assert versions.version_ids(ws.path) == [v1] and ws.config_path.read_bytes() == cfg
    events = [e["type"] for e in versions.audit_events(ws.path) if e.get("type", "").startswith("reimport_")]
    assert events == ["reimport_unchanged"] * 3                                      # audit borné, explicite


def test_identical_legitimate_transactions_keep_their_multiplicity(new_ws):
    ws = new_ws("Multiplicité")
    df = sales("2024-01-01", "2024-06-30", stores=("M1",), products=("A1",))
    twice = pd.concat([df, df.iloc[:10]], ignore_index=True)             # 10 tickets identiques en double
    do_import(ws, twice)
    expected = int(df["Qte"].astype(int).sum() + df.iloc[:10]["Qte"].astype(int).sum())
    assert published(ws)["quantity"].sum() == expected
    assert do_import(ws, twice.sample(frac=1, random_state=2))["outcome"] == "unchanged"
    assert published(ws)["quantity"].sum() == expected                  # réimport : aucun doublement


def test_same_source_with_another_mapping_or_policy_is_re_evaluated(new_ws):
    ws = new_ws("Réévaluation")
    df = sales("2024-01-01", "2024-06-30")
    df["Qte2"] = (df["Qte"].astype(int) + 1).astype(str)
    do_import(ws, df)
    with pytest.raises(ImportDecisionRequired) as err:                  # autre colonne de quantité
        ingest(ws, df, {**MAPPING, "quantity": "Qte2"}, upload_name="ventes.csv", missing_days="zero",
               holidays="none")
    assert err.value.code == "import_mode_required"
    with pytest.raises(ImportDecisionRequired) as err:                  # autre politique des jours absents
        do_import(ws, df, missing_days="unknown")
    assert err.value.code == "policy_changed" and err.value.payload["allowed_modes"] == ["replace"]
    assert len(versions.version_ids(ws.path)) == 1


def test_xlsx_and_csv_with_the_same_facts_are_one_version(new_ws, tmp_path):
    ws = new_ws("CSV puis XLSX")
    df = sales("2024-01-01", "2024-06-30")
    v1 = do_import(ws, df)["dataset_version_id"]
    path = tmp_path / "ventes.xlsx"
    df.to_excel(path, index=False)
    raw = pd.read_excel(path, dtype=str)
    r = ingest(ws, raw, MAPPING, upload_name="ventes.xlsx", upload_path=path, missing_days="zero",
               holidays="none")
    assert r["outcome"] == "unchanged" and r["dataset_version_id"] == v1


# =========================================================================== L07-C : modes
def test_append_keeps_history_settings_and_links_to_its_parent(new_ws):
    ws = new_ws("Ajout")
    h1, h2 = sales("2024-01-01", "2024-06-30"), sales("2024-07-01", "2024-12-31")
    v1 = do_import(ws, h1)["dataset_version_id"]
    set_exclusions(ws, ["M2 / A1"])
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["selection"]["relative_tolerance"] = 0.07
    ws.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    r = do_import(ws, h2)
    assert r["outcome"] == "published" and r["mode"] == "append" and r["base_version"] == v1
    assert published(ws)["quantity"].sum() == expected_total(h1, h2)
    cfg = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert [(e["store_id"], e["product_id"]) for e in cfg["data"]["excluded_series"]] == [("M2", "A1")]
    assert cfg["selection"]["relative_tolerance"] == 0.07
    man = import_manifest(ws, r["import_id"])
    assert man["base_version"] == v1 and man["mode"] == "append" and man["outcome"] == "published"
    before, after = fingerprints(ws, v1), fingerprints(ws, r["dataset_version_id"])
    assert all(after[s][m] == before[s][m] for s in before for m in before[s])     # passé inchangé
    assert v1 in versions.version_ids(ws.path)                                       # restaurable


def test_correction_of_one_store_changes_nothing_else(new_ws):
    ws = new_ws("Correction magasin")
    full = sales("2024-01-01", "2024-12-31")
    v1 = do_import(ws, full)["dataset_version_id"]
    fix = sales("2024-10-01", "2024-12-31", stores=("M2",), bump=5)
    with pytest.raises(ImportDecisionRequired) as err:
        do_import(ws, fix)
    assert err.value.code == "import_mode_required"
    scope = err.value.payload["proposed_scope"]
    assert scope == {"start": "2024-10-01", "end": "2024-12-31", "stores": ["M2"], "series_scope": "series"}
    with pytest.raises(ImportDecisionRequired) as err:                 # sans confirmation : rien
        do_import(ws, fix, mode="correction", correction=scope)
    assert err.value.code == "import_confirmation_required" and pointer(ws) == v1
    r = do_import(ws, fix, mode="correction", correction=scope, confirm=True)
    assert r["mode"] == "correction" and r["applied"]["replaced"] == len(fix) and r["applied"]["removed"] == 0
    pub = published(ws)
    m1 = pub[pub["store_id"] == "M1"]
    assert m1["quantity"].sum() == full[full["Magasin"] == "M1"]["Qte"].astype(int).sum()   # M1 intact
    assert pub["quantity"].sum() == full["Qte"].astype(int).sum() + 5 * len(fix)
    a, b = fingerprints(ws, v1), fingerprints(ws, r["dataset_version_id"])
    changed = sorted((s.split("\x1f")[0], m) for s in a for m in a[s] if a[s][m] != b[s][m])
    assert changed == sorted((s, m) for s in ["M2"] * 2 for m in ("2024-10", "2024-11", "2024-12"))


def test_correction_with_store_scope_removes_only_absent_products_of_that_store(new_ws):
    ws = new_ws("Correction portée magasin")
    full = sales("2024-01-01", "2024-08-31")
    do_import(ws, full)
    fix = sales("2024-07-01", "2024-08-31", stores=("M2",), products=("A1",))
    scope = {"start": "2024-07-01", "end": "2024-08-31", "stores": ["M2"], "series_scope": "stores"}
    r = do_import(ws, fix, mode="correction", correction=scope, confirm=True)
    removed = sales("2024-07-01", "2024-08-31", stores=("M2",), products=("A2",))
    assert r["applied"]["removed"] == len(removed)
    pub = published(ws)
    assert pub["quantity"].sum() == full["Qte"].astype(int).sum() - removed["Qte"].astype(int).sum()
    assert len(pub[pub["store_id"] == "M1"]) == len(full[full["Magasin"] == "M1"])


def test_correction_deposit_outside_its_scope_is_refused(new_ws):
    ws = new_ws("Hors portée")
    do_import(ws, sales("2024-01-01", "2024-08-31"))
    before = snapshot(ws)
    fix = sales("2024-06-01", "2024-08-31", bump=1)
    with pytest.raises(ImportDecisionRequired) as err:
        do_import(ws, fix, mode="correction", confirm=True,
                  correction={"start": "2024-07-01", "end": "2024-08-31", "stores": ["M1", "M2"]})
    assert err.value.code == "deposit_outside_scope"
    after = snapshot(ws)
    assert {k: v for k, v in after.items() if not k.startswith("upload/")} == \
        {k: v for k, v in before.items() if not k.startswith("upload/")}


def test_explicit_replace_keeps_the_old_version_restorable(new_ws):
    ws = new_ws("Remplacement")
    old = sales("2024-01-01", "2024-08-31")
    v1 = do_import(ws, old)["dataset_version_id"]
    new = sales("2024-03-01", "2024-09-30", stores=("M9",))
    with pytest.raises(ImportDecisionRequired) as err:                  # aucune série commune
        do_import(ws, new)
    assert err.value.code == "series_unrelated"
    r = do_import(ws, new, mode="replace", confirm=True)
    assert published(ws)["quantity"].sum() == new["Qte"].astype(int).sum()
    dataset_ops.activate(ws, v1, actor="test", expected_current=r["dataset_version_id"])
    assert published(ws)["quantity"].sum() == old["Qte"].astype(int).sum()


def test_append_conflict_is_never_applied(new_ws):
    ws = new_ws("Conflit")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    with pytest.raises(ImportDecisionRequired) as err:
        do_import(ws, sales("2024-06-01", "2024-07-31", bump=1), mode="append")
    assert err.value.code == "append_conflict"


def test_absent_series_in_an_append_is_unknown_never_zero_and_can_reappear(new_ws):
    ws = new_ws("Série réapparue")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    july = sales("2024-07-01", "2024-07-31")
    july = july[~((july["Magasin"] == "M1") & (july["Article"] == "A2"))]        # M1/A2 absent en juillet
    do_import(ws, july)
    do_import(ws, sales("2024-08-01", "2024-08-31"))                              # réapparaît en août
    pub = published(ws)
    gap = pub[(pub["store_id"] == "M1") & (pub["product_id"] == "A2") & pub["date"].str.startswith("2024-07")]
    assert len(gap) == 31 and gap["quantity"].isna().all() and set(gap["day_status"]) == {"unknown"}
    aug = pub[(pub["store_id"] == "M1") & (pub["product_id"] == "A2") & pub["date"].str.startswith("2024-08")]
    assert aug["quantity"].notna().all() and len(aug) == 31


def test_unicode_identifiers_and_leading_zeros_stay_distinct_across_appends(new_ws):
    ws = new_ws("Unicode")
    stores, products = ("Épicerie-Nord", "店舗1"), ("00123", "123")
    do_import(ws, sales("2024-01-01", "2024-06-30", stores=stores, products=products))
    r = do_import(ws, sales("2024-07-01", "2024-07-31", stores=stores, products=products))
    assert r["mode"] == "append"
    pub = published(ws)
    assert set(pub["product_id"]) == set(products) and set(pub["store_id"]) == set(stores)
    assert len(pub) == 4 * len(pd.date_range("2024-01-01", "2024-07-31"))


# =========================================================================== L07-G : scénario H et lignée
def test_company_h_scenario_three_versions_and_correction_survives_old_reimport(new_ws):
    ws = new_ws("H incrémental")
    h1, h2 = sales("2024-01-01", "2024-06-30"), sales("2024-07-01", "2024-12-31")
    fix = sales("2024-10-01", "2024-12-31", bump=3)
    v1 = do_import(ws, h1, name="janvier-juin.csv")["dataset_version_id"]
    v2 = do_import(ws, h2, name="juillet-decembre.csv")["dataset_version_id"]
    scope = {"start": "2024-10-01", "end": "2024-12-31", "stores": ["M1", "M2"]}
    v3 = do_import(ws, fix, name="correction.csv", mode="correction", correction=scope,
                   confirm=True)["dataset_version_id"]
    old = h2.sample(frac=1, random_state=9)[["Magasin", "Date", "Qte", "Article"]]
    again = do_import(ws, old, name="ancien juillet-decembre (copie).csv")
    assert again["outcome"] == "already_imported" and pointer(ws) == v3
    assert sorted(versions.version_ids(ws.path)) == sorted({v1, v2, v3}) and len({v1, v2, v3}) == 3
    total = expected_total(h1, h2) + 3 * len(fix)
    assert published(ws)["quantity"].sum() == total                    # correction conservée, aucun doublon
    f2, f3 = fingerprints(ws, v2), fingerprints(ws, v3)
    for s in f2:
        for m in f2[s]:
            assert (f2[s][m] == f3[s][m]) == (m < "2024-10"), (s, m)   # seuls oct.–déc. ont changé
    # lignée : v1 → v2 → v3, sans cycle ; manifestes immuables
    manifests = [import_manifest(ws, p.name) for p in sorted((ws.path / "imports").iterdir())]
    parents = {m["dataset_version_id"]: m["base_version"] for m in manifests}
    assert parents == {v1: None, v2: v1, v3: v2}
    seen, v = set(), v3
    while v:
        assert v not in seen
        seen.add(v)
        v = parents[v]
    m2 = (ws.path / "datasets" / v2 / "manifest.json").read_bytes()
    dataset_ops.activate(ws, v2, actor="test", expected_current=v3)                # retour arrière
    assert published(ws)["quantity"].sum() == expected_total(h1, h2)
    dataset_ops.activate(ws, v3, actor="test", expected_current=v2)
    assert published(ws)["quantity"].sum() == total
    assert (ws.path / "datasets" / v2 / "manifest.json").read_bytes() == m2


def test_monthly_imports_over_two_years_build_a_linear_lineage(new_ws):
    ws = new_ws("Mensuel")
    first = sales("2023-01-01", "2023-06-30", stores=("M1",), products=("A1",))
    frames = [first]
    vids = [do_import(ws, first)["dataset_version_id"]]
    for start in pd.date_range("2023-07-01", "2024-12-01", freq="MS"):
        month = sales(start, start + pd.offsets.MonthEnd(0), stores=("M1",), products=("A1",))
        frames.append(month)
        r = do_import(ws, month)
        assert r["mode"] == "append" and r["base_version"] == vids[-1]
        vids.append(r["dataset_version_id"])
    assert len(set(vids)) == 19 and published(ws)["quantity"].sum() == expected_total(*frames)


# =========================================================================== L07-F : plan, concurrence, pannes
def test_plan_is_bound_to_what_the_user_saw(new_ws):
    ws = new_ws("Plan")
    do_import(ws, sales("2024-01-01", "2024-06-30"), audit={"organization_id": "org-a"})
    fix = sales("2024-05-01", "2024-06-30", bump=1)
    with pytest.raises(ImportDecisionRequired) as err:
        do_import(ws, fix, audit={"organization_id": "org-a"})
    plan = err.value.payload["plan"]
    kw = {"mode": "replace", "confirm": True}
    for forged in ("0" * 40, plan[:-1] + ("0" if plan[-1] != "0" else "1")):
        with pytest.raises(versions.VersionError) as e:
            do_import(ws, fix, plan=forged, audit={"organization_id": "org-a"}, **kw)
        assert e.value.code == "plan_stale"
    with pytest.raises(versions.VersionError) as e:                     # plan d'une autre organisation
        do_import(ws, fix, plan=plan, audit={"organization_id": "org-b"}, **kw)
    assert e.value.code == "plan_stale"
    set_exclusions(ws, ["M1 / A1"])                                     # réglages modifiés depuis l'aperçu
    with pytest.raises(versions.VersionError) as e:
        do_import(ws, fix, plan=plan, audit={"organization_id": "org-a"}, **kw)
    assert e.value.code == "plan_stale"
    with pytest.raises(ImportDecisionRequired) as err:
        do_import(ws, fix, audit={"organization_id": "org-a"})
    r = do_import(ws, fix, plan=err.value.payload["plan"], audit={"organization_id": "org-a"},
                  mode="correction", confirm=True)
    assert r["mode"] == "correction"


def test_two_appends_on_one_space_are_serialized_without_duplicates(new_ws):
    ws = new_ws("Concurrence")
    h1 = sales("2024-01-01", "2024-06-30")
    do_import(ws, h1)
    h2 = sales("2024-07-01", "2024-07-31")
    out, errors = [], []

    def run():
        try:
            out.append(do_import(get_workspace(ws.slug), h2))
        except Exception as exc:   # noqa: BLE001 — toute erreur est un échec, rapporté
            errors.append(exc)
    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    # publications sérialisées par le verrou de l'espace : la seconde voit l'ajout de la première
    # (« unchanged ») ou, préparée avant cette publication, est refusée comme périmée (`plan_stale`)
    assert [r["outcome"] for r in out].count("published") == 1
    assert all(r["outcome"] == "unchanged" for r in out if r["outcome"] != "published")
    assert all(isinstance(e, versions.VersionError) and e.code == "plan_stale" for e in errors), errors
    assert len(out) + len(errors) == 2
    assert len(versions.version_ids(ws.path)) == 2
    assert published(ws)["quantity"].sum() == expected_total(h1, h2)


def test_appends_on_two_spaces_run_independently(new_ws):
    a, b = new_ws("Espace A"), new_ws("Espace B")
    base = sales("2024-01-01", "2024-06-30")
    do_import(a, base)
    do_import(b, base)
    nxt = sales("2024-07-01", "2024-07-31")
    res = {}

    def run(ws):
        res[ws.slug] = do_import(get_workspace(ws.slug), nxt)["mode"]
    threads = [threading.Thread(target=run, args=(w,)) for w in (a, b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert res == {a.slug: "append", b.slug: "append"}


_CRASH_APPEND = r"""
import os, sys
from pathlib import Path
import pandas as pd
slug, path, csv_path, n = sys.argv[1:5]
from src.workspace import publish
from src.workspace.ingest import ingest
from src.workspace.store import Workspace
calls = []
real = publish._replace
def crash(a, b):
    calls.append(1)
    if len(calls) == int(n):
        os._exit(3)
    return real(a, b)
publish._replace = crash
ingest(Workspace(slug, Path(path)), pd.read_csv(csv_path, dtype=str),
       {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
        "price": None, "on_promo": None, "stock": None},
       upload_name="juillet.csv", upload_path=Path(csv_path), missing_days="zero", holidays="none")
"""


@pytest.mark.parametrize("crash_at", [1, 4, 9])
def test_interrupted_append_then_reimport_has_no_duplicates(new_ws, tmp_path, crash_at):
    ws = new_ws(f"Ajout interrompu {crash_at}")
    h1, h2 = sales("2024-01-01", "2024-06-30"), sales("2024-07-01", "2024-07-31")
    v1 = do_import(ws, h1)["dataset_version_id"]
    path = tmp_path / "juillet.csv"
    path.write_bytes(h2.to_csv(index=False).encode("utf-8"))
    code = subprocess.run([sys.executable, "-X", "utf8", "-c", _CRASH_APPEND, ws.slug, str(ws.path), str(path),
                           str(crash_at)], cwd=str(ROOT), capture_output=True, timeout=180).returncode
    ws = get_workspace(ws.slug)                                         # récupération au redémarrage
    assert code in (0, 3)
    total = published(ws)["quantity"].sum()
    assert total in (expected_total(h1), expected_total(h1, h2))       # jamais d'état mélangé
    if code == 3 and total == expected_total(h1):
        assert pointer(ws) == v1
    r = do_import(ws, h2)                                               # reprise : aucun doublon
    assert r["outcome"] in ("published", "unchanged")
    assert published(ws)["quantity"].sum() == expected_total(h1, h2)


def test_quota_or_full_disk_during_an_append_publish_nothing(new_ws):
    ws = new_ws("Quota ajout")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    before = {k: v for k, v in snapshot(ws).items() if not k.startswith("upload/")}
    nxt = sales("2024-07-01", "2024-07-31")

    class Quota(RuntimeError):
        pass

    def refuse(needed):
        raise Quota("quota")
    with pytest.raises(Quota):
        do_import(ws, nxt, storage_check=refuse)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(versions.shutil, "disk_usage", lambda p: type("U", (), {"free": 1024})())
        with pytest.raises(versions.VersionError) as err:
            do_import(ws, nxt)
    assert err.value.code == "storage_full"
    assert {k: v for k, v in snapshot(ws).items() if not k.startswith("upload/")} == before


# =========================================================================== L07-E : configuration
def test_corrupted_or_unknown_config_blocks_instead_of_defaults(new_ws):
    ws = new_ws("Config corrompue")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    good = ws.config_path.read_bytes()
    for bad, code in ((b"selection: [\n", "config_unreadable"), (b"- a\n- b\n", "config_invalid")):
        ws.config_path.write_bytes(bad)
        with pytest.raises(config_migrations.ConfigUnreadable) as err:
            upgrade_config(ws)
        assert err.value.code == code and ws.config_path.read_bytes() == bad          # jamais remplacée
    raw = yaml.safe_load(good)
    raw["config_revision"] = 99
    ws.config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(config_migrations.ConfigUnreadable) as err:
        upgrade_config(ws)
    assert err.value.code == "config_unknown"


def test_upgrade_config_is_minimal_and_idempotent_on_an_old_revision(new_ws):
    ws = new_ws("Migration")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw.pop("config_revision", None)                                    # espace d'avant L07
    raw["selection"]["reference_margin"] = 0.33
    ws.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert upgrade_config(ws) is True
    after = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert after["selection"]["reference_margin"] == 0.33
    assert after["config_revision"] == config_migrations.CONFIG_REVISION
    assert after["data"] == raw["data"]                                 # rien d'autre touché
    snap = ws.config_path.read_bytes()
    assert upgrade_config(ws) is False and ws.config_path.read_bytes() == snap


def test_compressed_fingerprints_are_written_with_the_version(new_ws):
    ws = new_ws("Empreintes")
    vid = do_import(ws, sales("2024-01-01", "2024-06-30"))["dataset_version_id"]
    raw = (ws.path / "datasets" / vid / "metadata" / "series_month_fingerprints.json.gz").read_bytes()
    doc = json.loads(gzip.decompress(raw))
    assert set(doc) == {f"{s}\x1f{p}" for s in ("M1", "M2") for p in ("A1", "A2")}
    assert all(set(v) == {f"2024-0{i}" for i in range(1, 7)} for v in doc.values())
    assert not versions.verify_version(ws.path, vid, deep=True)


# =========================================================================== validation ML (sans refonte : M04)
def test_training_after_import_append_keeps_old_model_and_new_training_uses_new_data(new_ws):
    from src.config import load_config
    from src.pipeline import run_pipeline
    ws = new_ws("ML incrémental")
    h1 = sales("2023-01-01", "2023-12-31", stores=("M1",))
    v1 = do_import(ws, h1)["dataset_version_id"]
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["selection"]["complexity_order"] = ["naive", "seasonal_naive"]  # choix utilisateur : entraînement court
    raw["selection"]["relative_tolerance"] = 0.08                       # réglage personnalisé
    ws.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    run1 = run_pipeline(load_config(ws.config_path), _managed=True)
    doc1 = (ws.path / "runs" / run1 / "run.json").read_bytes()
    assert json.loads(doc1)["dataset_version_id"] == v1
    v2 = do_import(ws, sales("2024-01-01", "2024-03-31", stores=("M1",)))["dataset_version_id"]
    assert (ws.path / "runs" / run1 / "run.json").read_bytes() == doc1  # ancien modèle intact, lié à v1
    status = dataset_ops.model_status(ws.path)
    assert status["state"] == "different" and status["model_dataset_version_id"] == v1
    cfg = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert cfg["selection"]["relative_tolerance"] == 0.08
    assert cfg["selection"]["complexity_order"] == ["naive", "seasonal_naive"]
    run2 = run_pipeline(load_config(ws.config_path), _managed=True)
    doc2 = json.loads((ws.path / "runs" / run2 / "run.json").read_text(encoding="utf-8"))
    assert sorted(doc2["candidates"]) == ["naive", "seasonal_naive"]         # réglage appliqué
    assert doc2["dataset_version_id"] == v2 and dataset_ops.model_status(ws.path)["state"] == "aligned"
    dataset_ops.activate(ws, v1, actor="test", expected_current=v2)     # retour arrière : provenance respectée
    assert dataset_ops.model_status(ws.path)["model_dataset_version_id"] == v2
    assert dataset_ops.model_status(ws.path)["state"] == "different"


def test_old_model_without_version_is_never_given_one(new_ws):
    ws = new_ws("Modèle ancien")
    do_import(ws, sales("2024-01-01", "2024-06-30"))
    run = ws.path / "runs" / "20230101-000000"
    run.mkdir(parents=True)
    doc = json.dumps({"run_id": run.name, "stage": "production", "selected": "naive"}).encode("utf-8")
    (run / "run.json").write_bytes(doc)
    (run / "model_production.pkl").write_bytes(b"synthetic")
    do_import(ws, sales("2024-07-01", "2024-07-31"))
    assert (run / "run.json").read_bytes() == doc
    assert dataset_ops.model_status(ws.path)["state"] == "unknown"


def test_written_zeros_of_an_already_sold_series_stay_written_zeros_in_an_append(new_ws):
    """Constat du benchmark L07 : la règle « avant la première vente » s'appliquait au dépôt seul. Un ajout
    dont une série commence par des zéros écrits (ou n'a aucune vente du mois) les perdait : jours
    « imputés »/« inconnus », et le réimport de l'historique complet n'était plus reconnu identique."""
    ws = new_ws("Zéros écrits")
    h1 = sales("2024-01-01", "2024-06-30", stores=("M1",))
    h2 = sales("2024-07-01", "2024-07-31", stores=("M1",))
    h2.loc[h2["Date"].isin(["2024-07-01", "2024-07-02"]) & (h2["Article"] == "A1"), "Qte"] = "0"
    h2.loc[h2["Article"] == "A2", "Qte"] = "0"                          # aucun A2 vendu en juillet
    do_import(ws, h1, missing_days="unknown")
    assert do_import(ws, h2, missing_days="unknown")["mode"] == "append"
    pub = published(ws)
    july = pub[pub["date"].str.startswith("2024-07")]
    assert len(july) == 62 and set(july["day_status"]) <= {"observed", "explicit_zero"}
    assert (july[july["product_id"] == "A2"]["day_status"] == "explicit_zero").all()
    again = do_import(ws, pd.concat([h1, h2]).sample(frac=1, random_state=5), missing_days="unknown")
    assert again["outcome"] == "unchanged"
