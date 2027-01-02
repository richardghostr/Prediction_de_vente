// M06-L09-BIS : module pur du référentiel produits et navigation par classification des analyses.
import test from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const CL = await load("catalog_logic.js");
const SA = await load("sales_analysis.js");

test("référentiel : état ↔ URL, valeurs hors domaine écartées, fiche jamais recopiée", () => {
  const st = CL.listState({ st: "unclassified", sort: "family", page: "3", f_family: "Yaourts", f_x: "y", code: "00123", q: "lait" });
  assert.deepEqual(st, { tab: "liste", q: "lait", status: "unclassified", sort: "family", page: 3, filters: { family: "Yaourts" } });
  assert.deepEqual(CL.listParams(st), { q: "lait", st: "unclassified", sort: "family", f_family: "Yaourts", page: "3" });
  const bad = CL.listState({ st: "tout", sort: "prix", page: "-2", tab: "x" });
  assert.deepEqual([bad.status, bad.sort, bad.page, bad.tab], ["all", "code", 1, "liste"]);
  assert.deepEqual(CL.listQuery(st, 50), [["page", "3"], ["size", "50"], ["status", "unclassified"], ["sort", "family"], ["q", "lait"], ["f_family", "Yaourts"]]);
  assert.equal(CL.hasFilters(CL.listState({})), false);
});

test("référentiel : textes d'état, changements et historique", () => {
  assert.deepEqual(CL.stateBadges({ in_catalog: false, sold: true }), [["warning", "non classé"]]);
  assert.deepEqual(CL.stateBadges({ in_catalog: true, sold: false }), [["", "sans vente"]]);
  assert.equal(CL.valueText("__non_classe__"), "Non classé");
  assert.equal(CL.statsText({ added: 3, changed: 1, removed: 0, reclassified: 2 }), "3 nouvelles, 1 modifiée, 0 retirée, 2 changements de classification");
  assert.equal(CL.changeDetail({ change: "modification", before: { family: "A", label: "x" }, after: { family: "B", label: "x" } }), "famille : A → B");
  assert.equal(CL.changeDetail({ change: "ajout", after: { label: "Yaourt", brand: null } }), "libellé : Yaourt");
  assert.equal(CL.historyText({ label: "Y", aisle: null }, { label: "Libellé" }), "Libellé : Y");
  assert.deepEqual(CL.issueGroups([{ level: "information" }, { level: "bloquant" }]).map(([l, , x]) => [l, x.length]),
    [["bloquant", 1], ["avertissement", 0], ["information", 1]]);
});

test("analyses : navigation agrégé → détail, filtres de classification dans l'URL, la requête et les vues", () => {
  const avail = ["aisle", "family", "brand"];
  assert.equal(SA.firstLevel(avail), "aisle");
  assert.equal(SA.firstLevel(["brand"]), "brand");
  assert.equal(SA.firstLevel([]), null);
  assert.equal(SA.nextLevel("aisle", avail), "family");
  assert.equal(SA.nextLevel("family", avail), "product");
  assert.equal(SA.nextLevel("brand", avail), "product");
  const st = SA.analysisState({ tab: "classif", dim: "family", c_aisle: "Crèmerie", cv: "cv-1", c_x: "z" });
  assert.equal(st.dimension, "family");
  assert.deepEqual(st.cats, { aisle: "Crèmerie" });
  assert.deepEqual(SA.stateParams(st), { tab: "classif", dim: "family", c_aisle: "Crèmerie", cv: "cv-1" });
  const q = SA.apiQuery(st);
  assert.ok(q.some(([k, v]) => k === "cat_aisle" && v === "Crèmerie"));
  assert.ok(q.some(([k, v]) => k === "catalog_version" && v === "cv-1"));
  const vp = SA.viewParams(st);
  assert.deepEqual([vp.cat_aisle, vp.catalog_version, vp.dimension], [["Crèmerie"], "cv-1", "family"]);
  assert.deepEqual(SA.paramsOfView(vp), { tab: "classif", dim: "family", c_aisle: "Crèmerie", cv: "cv-1" });
  const f = SA.activeFilters(st).find((x) => x.key === "c_aisle");
  assert.equal(f.text, "Crèmerie");
  assert.deepEqual(SA.without(st, "c_aisle").cats, {});
  assert.equal(SA.analysisState({ cv: "a b" }).cv, "");
});

test("vue enregistrée : la version du référentiel appliquée est figée dès qu'une classification est utilisée", () => {
  const info = { id: "cv-20270101T000000Z-abc123", published_at: "2027-01-01T00:00:00Z" };
  const base = SA.analysisState({});
  assert.equal(SA.pinClassification(base, info), base);                               // aucune classification
  assert.equal(SA.pinClassification({ ...base, tab: "classif" }, info).cv, info.id);
  assert.equal(SA.pinClassification({ ...base, cats: { family: "Laits" } }, info).cv, info.id);
  assert.equal(SA.pinClassification({ ...base, tab: "classif", cv: "cv-old" }, info).cv, "cv-old");   // déjà figée
  assert.equal(SA.pinClassification({ ...base, tab: "classif" }, null).cv || "", "");          // aucun référentiel
  assert.equal(SA.pinClassification({ ...base, tab: "classif" }, { id: "../x" }).cv || "", "");
  assert.equal(SA.viewParams(SA.pinClassification({ ...base, tab: "classif" }, info)).catalog_version, info.id);
});

// M06-L11 §2.2 : identification commerciale — libellé du référentiel, puis du fichier de ventes, sinon le code seul
test("identité d'une référence : libellé prioritaire, code exact conservé, magasin homonyme avec son code", () => {
  const id = CL.identity({ code: "007", store: "LIL", catalog: { label: "Café moulu pur arabica 250 g" },
    labels: { product_label: "CAFE 250", store_label: "Lille Centre", store_label_unique: true } });
  assert.deepEqual(id, { title: "Café moulu pur arabica 250 g", code: "007", codeShown: true, store: "Lille Centre", titleSource: "référentiel" });
  const f = CL.identity({ code: "007", store: "LIL", catalog: null, labels: { product_label: "CAFE 250", store_label: "Centre", store_label_unique: false } });
  assert.equal(f.title, "CAFE 250"); assert.equal(f.titleSource, "fichier de ventes");
  assert.equal(f.store, "Centre (LIL)");                              // homonyme : le code lève l'ambiguïté
  const none = CL.identity({ code: "007", store: "__single__", catalog: null, labels: null });
  assert.deepEqual(none, { title: "007", code: "007", codeShown: false, store: "Votre magasin", titleSource: "code" });
  assert.equal(CL.identity({ code: "X", store: "S", catalog: { label: "  " }, labels: null }).title, "X");   // vide = absent
});
