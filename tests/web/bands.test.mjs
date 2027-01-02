// UX-01 : ce que l'interface affirme d'une fourchette (M06-L01). Côté serveur : tests/unit/test_m06_bands.py.
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const B = await load("bands.js");
const days = (n, band) => Array.from({ length: n }, (_, i) => ({ date: `2025-08-${String(i + 1).padStart(2, "0")}`, y: 5,
  ...(band(i) ? { lo: 3, hi: 7 } : { lo: null, hi: null }) }));

test("absence complète : aucune légende ni promesse, motif métier", () => {
  const i = B.bandInfo({ forecast: days(7, () => false) });
  assert.equal(i.status, "indisponible");
  const t = B.bandTexts(i);
  assert.equal(t.legend, null);
  assert.doesNotMatch(t.sub, /80|8 fois|fourchette/i);
  assert.match(t.note, /non disponible/);
});

test("bande sur certains horizons seulement : partielle", () => {
  const i = B.bandInfo({ forecast: days(14, (k) => k < 7) });
  assert.equal(i.status, "partielle");
  assert.equal(i.days_with_band, 7);
  assert.match(B.bandTexts(i).note, /partie des jours/);
});

test("le serveur décrit l'état, mais les bornes reçues priment", () => {
  const server = { status: "disponible", nominal_level: 0.8, motif: null, observed: null, calibration: { status: "étalonné", horizon: 7 } };
  assert.equal(B.bandInfo({ forecast: days(7, () => false), band: server }).status, "indisponible");
  assert.equal(B.bandInfo({ forecast: days(7, (k) => k < 3), band: server }).status, "partielle");
});

test("niveau nominal ≠ couverture observée ; effectif et horizon affichés", () => {
  const band = { status: "disponible", nominal_level: 0.8, observed: { coverage: 0.74, n: 1820 },
    calibration: { status: "étalonné", n: 640, horizon: 14 } };
  const t = B.bandTexts(B.bandInfo({ forecast: days(7, () => true), band }), { expert: true });
  assert.match(t.sub, /niveau nominal 80 %/);
  assert.match(t.sub, /jusqu'à 14 jours/);
  assert.match(t.sub, /pas une garantie/);
  assert.match(t.note, /74 %/);
  assert.match(t.note.replace(/\s/g, " "), /1 820/);
  assert.doesNotMatch(t.sub + t.note, /8 fois sur 10|8 jours sur 10/);
});

test("couverture non mesurée : dit comme tel, jamais supposée", () => {
  const t = B.bandTexts(B.bandInfo({ forecast: days(7, () => true) }));
  assert.match(t.note, /non vérifiée/);
});

test("bornes égales à zéro (jours fermés) : ce sont des bornes, pas une absence", () => {
  const f = days(7, () => true).map((r, k) => (k === 6 ? { ...r, y: 0, lo: 0, hi: 0 } : r));
  assert.equal(B.bandInfo({ forecast: f }).status, "disponible");
});

test("données manquantes ou série vide", () => {
  assert.equal(B.bandInfo({}).status, "indisponible");
  assert.equal(B.bandInfo(null).status, "indisponible");
  assert.equal(B.bandInfo({ forecast: [] }).status, "indisponible");
});

test("total du tableau de bord : motif serveur, partiel, disponible", () => {
  assert.equal(B.totalBandInfo({ forecast: [["d", 1, null, null]], band_motif: "non étalonnée" }).status, "indisponible");
  assert.equal(B.totalBandInfo({ forecast: [["d", 1, null, null]] }).status, "indisponible");
  const p = B.totalBandInfo({ forecast: [["a", 1, 0, 2], ["b", 1, null, null]] });
  assert.equal(p.status, "partielle");
  assert.match(p.motif, /1 jour sur 2/);
  assert.equal(B.totalBandInfo({ forecast: [["a", 1, 0, 2]] }).status, "disponible");
});
