// M06-L10-F : filtre descriptif par classification (URL ↔ filtres, « Non classé » explicite, valeur absente dite).
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const F = await load("class_filter.js");
const Q = await load("stock_queue.js");
const fmt = { esc: (x) => String(x), num: (n) => String(n), plural: (n, a, b) => `${n} ${n > 1 ? b : a}` };

const facets = { catalog_version: { id: "v2" }, dimensions: {
  family: { label: "Famille", values: [{ value: "Cafés", count: 2 }, { value: "__non_classe__", count: 1 }] } } };

test("seules les dimensions de classification sont lues dans l'URL", () => {
  assert.deepEqual(F.readCls({ family: "Cafés", store: "M1", label: "x", brand: "" }), { family: "Cafés" });
});

test("« Non classé » est une valeur proposée, avec le nombre de produits", () => {
  const h = F.barHtml(facets, {}, null, { fmt });
  assert.match(h, /Non classé \(1 produit\)/);
  assert.match(h, /Cafés \(2 produits\)/);
  assert.match(h, /Aucun filtre de classification/);
  assert.doesNotMatch(h, /onsubmit|onclick/);                    // CSP : aucun gestionnaire en ligne
});

test("une valeur de l'URL absente de la version active reste affichée et dite absente", () => {
  const h = F.barHtml(facets, { family: "Thés" }, { kept: 0, population: 12, filters: [{ label: "Famille", value_text: "Thés" }] }, { fmt });
  assert.match(h, /Thés \(absent de la version active\)/);
  assert.match(h, /0 série sur 12 · Famille : Thés/);
  assert.match(h, /Retirer les filtres/);
});

test("sans aucun niveau disponible, la barre explique au lieu de disparaître", () => {
  assert.match(F.barHtml({ catalog_version: null, dimensions: {} }, {}, null, { fmt }), /Aucun référentiel produits publié/);
  assert.match(F.barHtml({ catalog_version: { id: "v1" }, dimensions: {} }, {}, null, { fmt }), /ne renseigne ni rayon/);
  assert.doesNotMatch(F.barHtml({ catalog_version: null, dimensions: {} }, {}, null, { fmt }), /<select/);
});

test("sans référentiel publié, la barre le dit", () => {
  assert.match(F.barHtml({ catalog_version: null, dimensions: {} }, { family: "__non_classe__" }, null, { fmt }), /Aucun référentiel publié/);
});

test("file des stocks : la classification voyage dans l'URL et se retire comme un autre filtre", () => {
  const st = Q.queueState({ family: "Cafés", aisle: "__non_classe__", page: "3" });
  assert.deepEqual(Q.queueParams(st), { aisle: "__non_classe__", family: "Cafés", page: "3" });
  assert.deepEqual(Q.queueParams(Q.without(st, "family")), { aisle: "__non_classe__" });
  const chips = Q.activeFilters(st, { family: F.valueText, aisle: F.valueText });
  assert.deepEqual(chips.map((a) => `${a.name} : ${a.text}`), ["Rayon : Non classé", "Famille : Cafés"]);
});
