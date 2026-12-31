// M06-L08 (L08-G) : libellés métier de l'inventaire ; les codes envoyés au serveur ne changent pas.
import { test } from "node:test";
import assert from "node:assert/strict";
import { CHOICES, FIELDS, choiceLabel, fieldLabel, groupFields } from "../../src/web/assets/js/inv_fields.js";

test("aucun nom technique affiché pour les champs du contrat", () => {
  for (const n of ["store_id", "product_id", "supplier_id", "effective_date", "known_at", "measure", "cancelled_quantity", "value_status"]) {
    assert.ok(FIELDS[n], n); assert.doesNotMatch(fieldLabel(n), /_/, n);
  }
  assert.equal(fieldLabel("store_id"), "Magasin"); assert.equal(fieldLabel("product_id"), "Produit"); assert.equal(fieldLabel("supplier_id"), "Fournisseur");
});
test("natures de stock toutes distinctes et codes conservés", () => {
  const m = CHOICES.measure;
  assert.equal(new Set(Object.values(m)).size, Object.keys(m).length);
  for (const k of ["physique", "disponible", "reserve", "initial", "final", "en_transit"]) assert.ok(m[k], k);
  assert.equal(choiceLabel("measure", "code_inconnu"), "code_inconnu");   // jamais masqué
  assert.equal(fieldLabel("champ_inconnu"), "champ_inconnu");
});
test("absence jamais présentée comme zéro, unité jamais convertie", () => {
  assert.match(FIELDS.quantity.help, /inconnue \(jamais 0\)/);
  assert.match(FIELDS.cancelled_quantity.help, /inconnue/);
  assert.match(FIELDS.unit.help, /jamais convertie/);
  assert.match(FIELDS.currency.help, /jamais supposée/);
});
test("regroupement : ordre du contrat conservé, champ inconnu en complément", () => {
  const g = groupFields([{ name: "product_id" }, { name: "quantity" }, { name: "store_id" }, { name: "unit" }, { name: "zz" }, { name: "effective_date" }]);
  assert.deepEqual(g.map((x) => x.id), ["identification", "dates", "mesure", "unite", "complement"]);
  assert.deepEqual(g[0].fields.map((f) => f.name), ["product_id", "store_id"]);
  assert.deepEqual(g[4].fields.map((f) => f.name), ["zz"]);
});
