// M06-L06 : module pur de la rubrique « Analyses des ventes » (état ↔ URL, requête, synthèse déterministe).
import test from "node:test";
import assert from "node:assert/strict";
import { activeFilters, analysisState, analysisSummary, apiQuery, paramsOfView, stateParams, variationText,
  viewParams, without } from "../../src/web/assets/js/sales_analysis.js";

test("état : défauts, valeurs hors domaine écartées, personnalisée incomplète refusée", () => {
  const st = analysisState({});
  assert.equal(st.period, "last28"); assert.equal(st.compare, "previous"); assert.equal(st.dimension, "product");
  const bad = analysisState({ period: "demain", compare: "x", grain: "heure", measure: "marge", sort: "profit", page: "-3" });
  assert.deepEqual([bad.period, bad.compare, bad.grain, bad.measure, bad.sort, bad.page], ["last28", "previous", "day", "quantity", "contribution", 1]);
  assert.equal(analysisState({ period: "custom", start: "2025-01-01" }).period, "last28");
  assert.equal(analysisState({ period: "custom", start: "2025-01-01", end: "2025-13-01" }).period, "last28");
  assert.equal(analysisState({ tab: "store" }).dimension, "store");
});

test("aller-retour URL : défauts omis, magasin unique = périmètre partagé, plusieurs = liste", () => {
  const p = { tab: "product", period: "custom", start: "2025-03-01", end: "2025-03-31", compare: "yoy", stores: "M1,M2",
    products: "007,A2", q: "lait", unit: "kg", page: "2" };
  const st = analysisState(p);
  assert.deepEqual(analysisState(stateParams(st)), st);
  assert.deepEqual(stateParams(analysisState({ store: "M1" })), { store: "M1" });
  assert.deepEqual(stateParams(analysisState({})), {});
  assert.equal(analysisState({ products: "007" }).products[0], "007");                   // zéro initial conservé
});

test("requête serveur : listes répétées, dates seulement en personnalisé", () => {
  const q = apiQuery(analysisState({ stores: "M1,M2", period: "last7" }));
  assert.deepEqual(q.filter(([k]) => k === "store").map(([, v]) => v), ["M1", "M2"]);
  assert.ok(!q.some(([k]) => k === "start"));
  const c = apiQuery(analysisState({ compare: "custom", cstart: "2024-01-01", cend: "2024-01-31" }));
  assert.deepEqual(c.filter(([k]) => k.startsWith("c")).map(([k, v]) => `${k}=${v}`), ["compare=custom", "cstart=2024-01-01", "cend=2024-01-31"]);
});

test("vues enregistrées : période relative gardée relative, aller-retour fidèle", () => {
  const st = analysisState({ tab: "store", period: "mtd", stores: "M1", q: "lait" });
  const v = viewParams(st);
  assert.equal(v.period, "mtd"); assert.ok(!("start" in v)); assert.deepEqual(v.stores, ["M1"]);
  assert.deepEqual(analysisState(paramsOfView(v)), st);
});

test("filtres actifs et retrait", () => {
  const st = analysisState({ stores: "M1,M2", q: "lait" });
  assert.deepEqual(activeFilters(st).map((f) => f.key), ["stores", "q"]);
  assert.deepEqual(without(st, "stores").stores, []);
});

test("variations : règles du contrat (aucun epsilon)", () => {
  const f = (v) => String(v);
  assert.equal(variationText({ abs: 20, pct: 20 }, f), "+20 (+20,0\u00a0%)");
  assert.equal(variationText({ abs: 50, pct: null, pct_reason: "reference_nulle" }, f), "+50 (en % : indisponible, référence nulle)");
  assert.equal(variationText({ abs: null, pct: null, pct_reason: "prix_inconnu" }, f), "non calculable (prix inconnu)");   // M06-L11 UX-133
  assert.equal(variationText({ abs: 0, pct: null, pct_reason: "reference_nulle" }, f), "0 (en % : indisponible, référence nulle)");
  assert.equal(variationText({ abs: null, pct: null }, f), "non calculable");
  assert.equal(variationText({ abs: null, pct: null, pct_reason: "non_comparable" }, f), "non comparable");
  assert.equal(variationText({ abs: -5, pct: -10 }, f), "\u22125 (\u221210,0\u00a0%)");
});

test("synthèse déterministe : chiffres du serveur, partiel signalé, aucune cause", () => {
  const a = { measure: "quantity", period: { start: "2025-04-03", end: "2025-04-30" }, reference: { start: "2025-03-06", end: "2025-04-02" },
    kpis: [{ id: "quantity", available: true, current: { value: 120, status: "partiel" }, reference: { value: 100, status: "complet" },
      variation: { abs: 20, pct: 20 } }],
    contributions: { positive: [{ key: "007", delta: 30 }], negative: [{ key: "A2", delta: -10 }] },
    perimeter: { comparable: 4, nouvelle: 1, absente: 0 } };
  const s = analysisSummary(a, { q: String, d: (x) => x });
  assert.equal(s.length, 3);
  assert.match(s[0], /^Ventes : 120, \+20 \(\+20,0/);
  assert.match(s[0], /total partiel/);
  for (const x of s) assert.equal(x.split(/[.!?](?:\s+(?=[A-ZÀ-Ý])|\s*$)/).filter((y) => y.trim()).length, 1, x);   // une phrase par élément
  assert.equal(s[1], "Plus forte hausse 007 (+30), plus forte baisse A2 (\u221210), à périmètre comparable, sans cause établie.");
  assert.equal(s[2], "Hors comparaison : 1 nouvellement observée.");
  for (const x of s) assert.ok(x.length <= 110, x);                                         // synthèse courte
  assert.deepEqual(analysisSummary(a, { q: String, d: (x) => x }), s);                     // reproductible
  const unk = analysisSummary({ ...a, kpis: [{ ...a.kpis[0], current: { value: null, status: "inconnu" }, variation: { abs: null } }] }, { q: String, d: (x) => x });
  assert.match(unk[0], /inconnues/); assert.equal(unk.length, 2);
  for (const t of s) assert.doesNotMatch(t, /parce que|grâce à|à cause|en raison/);
});

test("M06-L07 : 42 → inconnu n'est jamais « la plus forte baisse » ; non comparables nommées", () => {
  // réponse serveur (contrat 1.1) : FIN-01 hors classement, effet porté par « non_comparable »
  const a = { measure: "quantity", period: { start: "2025-01-08", end: "2025-01-14" }, reference: { start: "2025-01-01", end: "2025-01-07" },
    kpis: [{ id: "quantity", available: true, current: { value: 84, status: "partiel" }, reference: { value: 112, status: "complet" },
      variation: { abs: -28, pct: -25 } }],
    contributions: { positive: [{ key: "A", delta: 14 }], negative: [], by_class: { comparable: 14, nouvelle: 0, absente: 0, non_comparable: -42 } },
    perimeter: { comparable: 1, nouvelle: 0, absente: 0, actuelle_inconnue: 1, reference_inconnue: 0 } };
  const s = analysisSummary(a, { q: String, d: (x) => x });
  assert.ok(!s.some((x) => /baisse/.test(x)), s.join(" | "));
  assert.equal(s[1], "Plus forte hausse A (+14), à périmètre comparable, sans cause établie.");
  assert.equal(s[2], "Hors comparaison : 1 non comparable (jours sans observation).");
});
