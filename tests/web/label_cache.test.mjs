// UX-118 : le cache des descriptions du référentiel retire ses entrées expirées et reste borné.
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const L = await load("label_cache.js");

test("entrée fraîche pendant 60 s, puis expirée", () => {
  const c = L.makeLabelCache();
  c.set("esp|A", { label: "Lait" }, 0);
  assert.equal(c.fresh("esp|A", 60_000), true);
  assert.equal(c.fresh("esp|A", 60_001), false);
  assert.deepEqual(c.item("esp|A"), { label: "Lait" });
});

test("les entrées expirées sont retirées (espace quitté : plus aucune chaîne retenue)", () => {
  const c = L.makeLabelCache();
  for (const code of ["A", "B", "C"]) c.set(`ancien|${code}`, { label: code }, 0);
  c.set("nouveau|X", { label: "X" }, 61_000);
  c.prune(61_000);
  assert.equal(c.size, 1);
  assert.equal(c.item("ancien|A"), null);
  assert.deepEqual(c.item("nouveau|X"), { label: "X" });
});

test("taille bornée : les plus anciennes partent d'abord, une réécriture rajeunit l'entrée", () => {
  const c = L.makeLabelCache({ max: 3 });
  for (const k of ["a", "b", "c"]) c.set(k, k, 0);
  c.set("a", "a2", 1);                     // « a » devient la plus récente
  c.set("d", "d", 2);
  c.prune(2);
  assert.equal(c.size, 3);
  assert.equal(c.item("b"), null);
  assert.equal(c.item("a"), "a2");
  assert.equal(c.item("d"), "d");
});

test("absence déclarée (aucun référentiel) gardée comme null, jamais inventée", () => {
  const c = L.makeLabelCache();
  c.set("esp|Z", null, 0);
  assert.equal(c.fresh("esp|Z", 10), true);
  assert.equal(c.item("esp|Z"), null);
});
