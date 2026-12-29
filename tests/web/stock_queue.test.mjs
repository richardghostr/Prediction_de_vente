// M06-L05 (L05-D/G) : état de la file (URL ↔ filtres), voisins, séquenceur et validation des hypothèses.
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const Q = await load("stock_queue.js");

test("aller-retour URL : une même file a une seule adresse (défauts omis)", () => {
  const st = Q.queueState({ flag: "rupture", q: "lait", page: "2" });
  assert.deepEqual(Q.queueParams(st), { q: "lait", flag: "rupture", page: "2" });
  assert.deepEqual(Q.queueParams(Q.queueState({})), {});
  assert.deepEqual(Q.queueParams(Q.queueState({ sort: "attention", page: "1" })), {});
  assert.equal(Q.queueState({ page: "-3" }).page, 1);
  assert.equal(Q.queueState({ page: "x" }).page, 1);
});

test("requête serveur : tri et page toujours explicites, taille bornée par l'appelant", () => {
  const q = Q.queueQuery(Q.queueState({ store: "M1" }), 50);
  assert.deepEqual(q, { store: "M1", sort: "attention", page: 1, size: 50 });
});

test("filtres actifs : libellés lisibles, valeur brute si inconnue ; retirer un filtre revient à la page 1", () => {
  const st = Q.queueState({ flag: "retard", seen: "non", fresh: "zzz", page: "3" });
  const a = Q.activeFilters(st, { flag: { retard: "Réception en retard" }, seen: { non: "Jamais consultées" } });
  assert.deepEqual(a.map((x) => [x.key, x.text]), [["flag", "Réception en retard"], ["fresh", "zzz"], ["seen", "Jamais consultées"]]);
  const w = Q.without(st, "flag");
  assert.equal(w.flag, "");
  assert.equal(w.page, 1);
  assert.equal(w.seen, "non");
});

test("référence : séparateur unique, codes avec espaces ou accents conservés, entrée invalide refusée", () => {
  assert.deepEqual(Q.parseRef("M 1|Crème fraîche"), { store: "M 1", product: "Crème fraîche" });
  assert.deepEqual(Q.parseRef(Q.refKey("A", "B|C")), { store: "A", product: "B|C" });
  assert.equal(Q.parseRef("|x"), null);
  assert.equal(Q.parseRef("x|"), null);
  assert.equal(Q.parseRef(""), null);
});

test("voisins : bords de page signalés (la page voisine est chargée, jamais un saut silencieux)", () => {
  const rows = ["a", "b", "c"].map((p) => ({ store_id: "S", product_id: p }));
  assert.deepEqual(Q.neighbors(rows, "S|b"), { index: 1, prev: "S|a", next: "S|c", atStart: false, atEnd: false });
  assert.equal(Q.neighbors(rows, "S|a").atStart, true);
  assert.equal(Q.neighbors(rows, "S|c").atEnd, true);
  assert.equal(Q.neighbors(rows, "S|z").index, -1);
  assert.equal(Q.rank(Q.queueState({ page: "2" }), 4, 50), 55);
});

test("séquenceur : une réponse ancienne ne remplace jamais une plus récente", () => {
  const s = Q.latest();
  const t1 = s.next(), t2 = s.next();
  assert.equal(s.is(t1), false);
  assert.equal(s.is(t2), true);
  s.cancel();
  assert.equal(s.is(t2), false);
});

test("hypothèses du simulateur : mêmes bornes que le serveur, champ vide = valeur du calcul", () => {
  assert.deepEqual(Q.validateScenario({ quantity: "", lead_days: "" }), { errs: {}, body: {} });
  const ok = Q.validateScenario({ quantity: "12,5", receipt_delay_days: "2", stock: "-3", pack_size: "6" });
  assert.deepEqual(ok, { errs: {}, body: { quantity: 12.5, receipt_delay_days: 2, stock: -3, pack_size: 6 } });
  const bad = Q.validateScenario({ quantity: "-1", lead_days: "1.5", receipt_delay_days: "400", pack_size: "0", minimum_stock: "abc" });
  assert.deepEqual(Object.keys(bad.errs).sort(), ["lead_days", "minimum_stock", "pack_size", "quantity", "receipt_delay_days"]);
  assert.deepEqual(bad.body, {});
  // seuls les paramètres réels du moteur sont proposés
  assert.deepEqual(Q.SCENARIO_FIELDS.map((f) => f[0]), ["quantity", "lead_days", "receipt_delay_days", "stock", "pack_size", "minimum_stock"]);
});
