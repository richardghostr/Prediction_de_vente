// UX-03 : formateur partagé des quantités, unités et devises (M06-L01).
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const F = await load("format.js");
const NB = "\u00a0";                                  // D-M06-40 : espace insécable entre nombre et unité
const sp = (s) => s.replace(/[\u202f\u00a0]/g, " ");   // séparateurs français normalisés pour les comparaisons

test("pièces : singulier, pluriel, zéro", () => {
  assert.equal(F.formatQty(1, "piece"), `1${NB}pièce`);
  assert.equal(sp(F.formatQty(12, "pieces")), "12 pièces");
  assert.equal(sp(F.formatQty(0, "piece")), "0 pièce");
  assert.equal(sp(F.formatQty(1.5, "pièce")), "1,5 pièce");
});

test("masse et volume : aucune conversion, symboles normalisés", () => {
  assert.equal(sp(F.formatQty(2.5, "kg")), "2,5 kg");
  assert.equal(sp(F.formatQty(1, "l")), "1 L");
  assert.equal(sp(F.formatQty(1500, "g")), "1 500 g");        // jamais « 1,5 kg »
  assert.equal(sp(F.formatQty(250, "ml")), "250 mL");
});

test("unités personnalisées et Unicode affichées telles qu'écrites", () => {
  assert.equal(sp(F.formatQty(3, "barquette")), "3 barquette");
  assert.equal(sp(F.formatQty(2, "箱")), "2 箱");
  assert.equal(sp(F.formatQty(4, "m²")), "4 m²");
});

test("unité inconnue : jamais devinée", () => {
  for (const u of [null, undefined, "", "inconnue", "unknown", "None", "nan"]) {
    assert.equal(F.unitKey(u), null, String(u));
    assert.equal(F.formatQty(7, u), "7");
    assert.equal(F.formatQty(7, u, { explicit: true }), "7 (unité non précisée)");
  }
});

test("absence ≠ zéro", () => {
  for (const v of [null, undefined, NaN, Infinity, "12"]) assert.equal(F.formatQty(v, "kg"), "—");
  assert.equal(F.formatNumber(null), "—");
  assert.equal(F.formatNumber(0), "0");
  assert.equal(F.formatMoney(null, "EUR"), "—");
});

test("négatifs (variations autorisées) : signe moins typographique, jamais « −0 »", () => {
  assert.equal(sp(F.formatQty(-3, "kg")), "\u22123 kg");
  assert.equal(F.formatNumber(-0.001), "0");
  assert.equal(F.formatNumber(-0), "0");
});

test("grandes valeurs et décimales", () => {
  assert.equal(sp(F.formatNumber(1234567.891)), "1 234 567,89");
  assert.equal(sp(F.formatNumber(0.125, { max: 3 })), "0,125");
});

test("quantité commandable : aucun arrondi d'affichage qui change le sens", () => {
  assert.equal(sp(F.formatOrderQty(2.5, "kg")), "2,5 kg");
  assert.equal(sp(F.formatOrderQty(0.333333, "kg")), "0,333333 kg");
  assert.equal(sp(F.formatOrderQty(0.4, "piece")), "0,4 pièce");     // jamais « 0 pièce »
  assert.equal(F.formatOrderQty(5, null), "5 (unité non précisée)");
});

test("devise : ISO 4217 seulement, jamais inventée", () => {
  assert.match(sp(F.formatMoney(1234.5, "EUR")), /^1 234,50 €$/);
  assert.match(sp(F.formatMoney(10, "usd")), /\$/);
  assert.equal(F.formatMoney(10, null), "10 (devise non précisée)");
  assert.equal(F.formatMoney(10, "euros"), "10 (devise non précisée)");
  assert.equal(F.formatMoney(10, ""), "10 (devise non précisée)");
  assert.equal(sp(F.formatMoney(-5, "EUR")), "\u22125,00 €");
});

test("totaux par unité : jamais additionnés entre unités, absences comptées à part", () => {
  const { totals, missing } = F.totalsByUnit([
    { value: 2, unit: "kg" }, { value: 3, unit: "piece" }, { value: 1.5, unit: "kg" }, { value: null, unit: "kg" },
    { value: 4, unit: null },
  ]);
  assert.deepEqual(Object.fromEntries(totals), { kg: 3.5, piece: 3, "": 4 });
  assert.equal(missing, 1);
});

test("tri : l'unité d'abord, jamais un classement global entre unités", () => {
  const rows = [{ v: 100, unit: "piece" }, { v: 5, unit: "kg" }, { v: 50, unit: "piece" }, { v: 9, unit: "kg" }];
  rows.sort(F.byUnitThen((a, b) => b.v - a.v));
  assert.deepEqual(rows.map((r) => `${r.unit}:${r.v}`), ["kg:9", "kg:5", "piece:100", "piece:50"]);
});

// M06-L10-BIS (UX-109) : une même prévision agrégée a la même présentation dans la Synthèse et dans Prévisions
test("formatForecastQty : entier à partir de 100, une décimale en dessous ; valeur non modifiée", () => {
  const { formatForecastQty, formatOrderQty } = F;
  assert.equal(formatForecastQty(79.75, "kg"), "79,8\u00a0kg");
  assert.equal(formatForecastQty(460.5, "pièce"), "461\u00a0pièces");
  assert.equal(formatForecastQty(0.04, "kg"), "0\u00a0kg");
  assert.equal(formatForecastQty(null, "kg"), "—");
  assert.equal(formatForecastQty(12.5, null, { explicit: true }), "12,5 (unité non précisée)");
  assert.equal(formatOrderQty(460.5, "pièce"), "460,5\u00a0pièces");   // une quantité commandable n'est jamais arrondie
});

// M06-L10-BIS (lot F) : séparateur de milliers lisible (espace insécable normale, jamais l'espace fine)
test("milliers : espace insécable normale dans les nombres, quantités et montants", () => {
  assert.equal(F.formatNumber(1842), "1\u00a0842");
  assert.equal(F.formatQty(12345.5, "kg"), "12\u00a0345,5\u00a0kg");
  assert.ok(!/\u202f/.test(F.formatMoney(1234567.5, "EUR")));
  assert.equal(F.formatNumber(-1842), "\u22121\u00a0842");
});

// M06-L10-BIS (UX-114) : dates ISO d'un texte serveur présentées en français, valeur d'origine conservée
test("isoDatesFr : date française, valeur technique en attribut, non-dates intactes", () => {
  const out = F.isoDatesFr("reprise de la mémoire de correspondance dans cet espace le 2027-01-01");
  assert.match(out, /<time datetime="2027-01-01" title="2027-01-01">1 janv\. 2027<\/time>/);
  assert.equal(F.isoDatesFr("code 2027-13-45 inchangé"), "code 2027-13-45 inchangé");
  assert.equal(F.isoDatesFr("aucune date"), "aucune date");
});
