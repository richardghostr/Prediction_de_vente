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

// M06-L06-A
const day = (date, o = {}) => ({ date, obs: null, proj: null, scen: null, short: null, rc: 0, rp: 0, open: null, inProj: false, ...o });

test("forme de projection : nulle, constante, sinon courbe (réception, négatif, inconnu, variation)", () => {
  const z = [day("2025-08-22", { obs: 0 }), day("2025-08-23", { inProj: true, proj: 0, short: 4 }), day("2025-08-24", { inProj: true, proj: 0, short: 5 })];
  const s = Q.projectionShape(z);
  assert.equal(s.kind, "nulle"); assert.equal(s.short, 9); assert.equal(s.shortDays, 2);
  assert.equal(s.from, "2025-08-23"); assert.equal(s.to, "2025-08-24");
  const c = [day("a", { inProj: true, proj: 7, short: 0 }), day("b", { inProj: true, proj: 7, short: 0 })];
  assert.equal(Q.projectionShape(c).kind, "constante");
  assert.equal(Q.projectionShape([...z, day("2025-08-25", { inProj: true, proj: 0, short: 5, rp: 10 })]).kind, "courbe");
  assert.equal(Q.projectionShape([day("x", { obs: -3 }), ...z.slice(1)]).kind, "courbe");
  assert.equal(Q.projectionShape([...z, day("2025-08-25", { inProj: true, proj: null })]).kind, "courbe");
  assert.equal(Q.projectionShape([day("a", { inProj: true, proj: 3 }), day("b", { inProj: true, proj: 2 })]).kind, "courbe");
  assert.equal(Q.projectionShape([]).kind, "courbe");
});

test("synthèse de simulation : écarts tirés des indicateurs serveur, résolution partielle dite", () => {
  const q = (v) => `${v} pièces`, d = (x) => x;
  const base = { shortfall: 430, stockout_days: 41, first_stockout: "2025-08-24", end_stock: 0, unknown_days: 0 };
  const scen = { shortfall: 370, stockout_days: 36, first_stockout: "2025-08-24", end_stock: 0, unknown_days: 0 };
  assert.deepEqual(Q.simulationSummary(base, scen, { q, d }), [
    "Le scénario réduit le manque projeté de 60 pièces et réduit la durée de rupture de 5 jours.",
    "La première rupture reste prévue le 2025-08-24.",
    "Un manque de 370 pièces reste projeté : la situation n'est pas entièrement résolue."]);
  const fixed = Q.simulationSummary(base, { shortfall: 0, stockout_days: 0, first_stockout: null, end_stock: 12, unknown_days: 2 }, { q, d });
  assert.equal(fixed[0], "Le scénario supprime le manque projeté (430 pièces sans nouvelle commande) et réduit la durée de rupture de 41 jours.");
  assert.ok(fixed.includes("Plus aucune rupture projetée sur la période (elle l'était le 2025-08-24)."));
  assert.ok(fixed.includes("Stock en fin de période : 12 pièces (0 pièces sans nouvelle commande)."));
  assert.ok(fixed.includes("2 jours sans prévision : le manque n'y est pas évalué."));
  const none = { shortfall: 0, stockout_days: 0, first_stockout: null, end_stock: 5, unknown_days: 0 };
  assert.deepEqual(Q.simulationSummary(none, none, { q, d }), ["Aucun manque n'est projeté, avec ou sans cette hypothèse."]);
  const worse = Q.simulationSummary(base, { ...base, shortfall: 450, stockout_days: 43, first_stockout: "2025-08-23" }, { q, d });
  assert.equal(worse[0], "Le scénario augmente le manque projeté de 20 pièces et allonge la durée de rupture de 2 jours.");
  assert.equal(worse[1], "La première rupture est avancée du 2025-08-24 au 2025-08-23.");
  assert.deepEqual(Q.simulationSummary(null, scen), []);
  assert.deepEqual(Q.simulationSummary({ shortfall: null }, { shortfall: null }), []);
});

// M06-L11 (§2.1) : une proposition d'un jeu périmé ou historique n'est jamais lue comme actuelle dans la file
test("proposition de la file : jeu actuel, périmé, historique, inconnu", () => {
  const rowA = { level: "A", proposal: 138 };
  const cur = Q.proposalState(rowA, { status: "actuelle", actionable: true });
  assert.equal(cur.usable, true);
  assert.equal(cur.human, "À vérifier");
  for (const status of ["perimee", "historique"]) {
    const s = Q.proposalState(rowA, { status, actionable: false });
    assert.equal(s.usable, false, status);
    assert.equal(s.value, 138, "valeur historique conservée");
    assert.match(s.note, status === "perimee" ? /périmé/ : /historique/);
    assert.doesNotMatch(s.human, /À vérifier/);
  }
  // fraîcheur absente (réponse ancienne) : jamais présentée comme actuelle
  assert.equal(Q.proposalState(rowA, null).usable, false);
  // sans quantité : rien à barrer, décision humaine
  const c = Q.proposalState({ level: "C", proposal: null }, { status: "perimee", actionable: false });
  assert.equal(c.value, null);
  assert.equal(Q.proposalState({ level: null, proposal: null }, null).value, null);
});
