// M06-L02 : architecture de navigation (nav.js, module pur). Univers, noms stables, anciennes ancres,
// validation des paramètres d'URL, périmètre magasin borné (UX-08, 09, 19, 20).
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const N = await load("nav.js");

test("quatre univers métier, dans l'ordre du plan", () => {
  assert.deepEqual(N.UNIVERSES.map((u) => u.label), ["Piloter", "Prévoir", "Approvisionner", "Données et modèles"]);
});

test("chaque destination a un identifiant et un nom uniques (UX-08)", () => {
  const ids = N.ITEMS.map((it) => it.id), labels = N.ITEMS.map((it) => it.label);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(labels).size, labels.length);
  assert.ok(labels.includes("Fiabilité des modèles"));
  assert.ok(!labels.includes("Modèles"));
});

test("chaque vue existante reste atteignable depuis le menu", () => {
  for (const v of N.VIEW_KEYS) assert.ok(N.ALL_ITEMS.some((it) => it.view === v), v);
  for (const it of N.ALL_ITEMS) assert.ok(N.VIEW_KEYS.includes(it.view), it.id);
});

test("tous les onglets de Stocks ont une entrée (directe, ou rattachée à « Importer des données »)", () => {
  const direct = N.ITEMS.filter((it) => it.view === "stocks").map((it) => it.params?.tab);
  const also = N.ITEMS.flatMap((it) => (it.also || []).filter((a) => a.view === "stocks").map((a) => a.tab));
  assert.deepEqual([...direct, ...also].sort(), ["apercu", "fournisseurs", "imports", "preparation", "produits", "suivi"]);
  // M06-L08 : les anciennes ancres des rubriques de stock restent valides et désignent « Importer des données »
  assert.equal(N.activeItem("stocks", { tab: "imports" }).id, "importer");
  assert.equal(N.activeItem("stocks", { tab: "preparation" }).id, "importer");
  assert.equal(N.activeItem("stocks", { tab: "produits" }).id, "produits");
});

test("M06-L08 : centre de données en cinq accès ; ancienne ancre `data` = vue d'ensemble", () => {
  assert.deepEqual(N.UNIVERSES[3].items.map((it) => it.label),
    ["Vue d'ensemble des données", "Importer des données", "Référentiel produits", "Qualité des données", "Historique et versions", "Compléter un fichier"]);
  assert.equal(N.activeItem("data", {}).id, "donnees-apercu");
  assert.deepEqual(N.legacyRedirect("data", { import: "1", store: "M1" }), { view: "data", params: { store: "M1", tab: "importer", kind: "ventes" } });
  assert.equal(N.activeItem("data", { tab: "qualite" }).id, "qualite");
  assert.ok(!N.UNIVERSES[3].items.some((it) => it.view === "models"));   // l'entraînement reste dans Prévoir
});

test("univers Prévoir : quatre destinations, dans l'ordre du plan M06-L07", () => {
  assert.deepEqual(N.UNIVERSES[1].items.map((it) => it.label),
    ["Prévisions", "Événements à venir", "Fiabilité des modèles", "Préparer les prévisions"]);
});

test("raccourcis générés depuis les univers (UX-19)", () => {
  assert.deepEqual(N.SHORTCUTS.map((s) => s.key), ["1", "2", "3", "4"]);
  N.SHORTCUTS.forEach((s, i) => assert.equal(s.item, N.UNIVERSES[i].items[0].id));
});

test("rubrique active : onglet par défaut et onglet explicite", () => {
  assert.equal(N.activeItem("stocks", {}).id, "stocks");
  assert.equal(N.activeItem("stocks", { tab: "suivi" }).id, "suivi");
  assert.equal(N.activeItem("stocks", { tab: "inconnu" }).id, "stocks");
  assert.equal(N.activeItem("models").id, "fiabilite");
  // M06-L07 : l'onglet exact l'emporte sur la destination sans onglet ; onglet inconnu → destination sans onglet
  assert.equal(N.activeItem("models", { tab: "preparer" }).id, "preparer");
  assert.equal(N.activeItem("models", { tab: "suivi" }).id, "fiabilite");
  assert.equal(N.universeOf(N.activeItem("models", { tab: "preparer" })).id, "prevoir");
  assert.equal(N.activeItem("nulle-part"), null);
  assert.equal(N.universeOf(N.activeItem("events")).id, "prevoir");
  assert.equal(N.universeOf(N.activeItem("fill")).id, "donnees");
});

test("anciennes ancres redirigées (UX-09), paramètres conservés", () => {
  assert.deepEqual(N.legacyRedirect("forecasts", { fill: "1", store: "S1" }), { view: "fill", params: { store: "S1" } });
  assert.deepEqual(N.legacyRedirect("data", { plan: "1" }), { view: "events", params: {} });
  assert.equal(N.legacyRedirect("forecasts", { store: "S1" }), null);
  assert.equal(N.legacyRedirect("dashboard", {}), null);
});

test("paramètres d'URL : clés et valeurs invalides écartées sans être recopiées", () => {
  const { params, dropped } = N.sanitizeParams({
    store: "S1", "Bad-Key": "x", q: "a".repeat(201), page: "2", ctl: "a\u0000b", vide: "",
  });
  assert.deepEqual(params, { store: "S1", page: "2" });
  assert.deepEqual(dropped.sort(), ["?", "ctl", "q"]);
  for (const d of dropped) assert.ok(!d.includes("a".repeat(20)));
});

test("magasin inconnu de l'espace retiré (V-ISO-02 : pas de magasin d'un autre espace)", () => {
  const r = N.sanitizeParams({ store: "AUTRE" }, { stores: ["S1", "S2"] });
  assert.deepEqual(r.params, {});
  assert.deepEqual(r.dropped, ["store"]);
  assert.deepEqual(N.sanitizeParams({ store: "S2" }, { stores: ["S1", "S2"] }).params, { store: "S2" });
  // Liste pas encore chargée : le contrôle est refait après le chargement du résumé.
  assert.deepEqual(N.sanitizeParams({ store: "S9" }).params, { store: "S9" });
});

test("destination : onglet propre + seul le contexte partagé est transporté", () => {
  const it = N.ITEMS.find((x) => x.id === "produits");
  assert.deepEqual(N.destinationParams(it, { store: "S1", page: "3", q: "lait", tab: "suivi" }), { tab: "produits", store: "S1" });
  assert.deepEqual(N.destinationParams(N.ITEMS[0], {}), {});
  assert.deepEqual(N.SHARED, ["store"]);
});

test("récents : sans doublon, bornés", () => {
  let r = [];
  for (const c of ["A", "B", "A", "C", "D", "E", "F"]) r = N.pushRecent(r, c);
  assert.deepEqual(r, ["F", "E", "D", "C", "A"]);
});

test("périmètre : jamais de liste illimitée, recherche et récents", () => {
  const stores = Array.from({ length: 40 }, (_, i) => `M${String(i).padStart(2, "0")}`);
  const a = N.storeChoices(stores, { recent: ["M30", "ABSENT"] });
  assert.equal(a.shown.length, 8);
  assert.equal(a.shown[0], "M30");
  assert.equal(a.recent, 1);
  assert.equal(a.more, 32);
  const b = N.storeChoices(stores, { query: "m1" });
  assert.equal(b.searched, true);
  assert.equal(b.shown.length, 8);
  assert.equal(b.more, 2);
  assert.deepEqual(N.storeChoices(stores, { query: "zz" }).shown, []);
});

test("M06-L09 : compte et administration hors des univers, identifiants et noms uniques, onglets par défaut", () => {
  const ids = N.ALL_ITEMS.map((it) => it.id), labels = N.ALL_ITEMS.map((it) => it.label);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(labels).size, labels.length);
  assert.equal(N.UNIVERSES.length, 4);                       // aucun univers ajouté (raccourcis 1-4 inchangés)
  assert.equal(N.SHORTCUTS.length, 4);
  assert.equal(N.activeItem("account", {}).id, "profil");
  assert.equal(N.activeItem("admin", {}).id, "organisation");
  assert.equal(N.activeItem("admin", { tab: "membres" }).id, "membres");
  assert.equal(N.universeOf(N.activeItem("admin", { tab: "activite" })).label, "Administration");
  assert.equal(N.universeOf(N.activeItem("account", { tab: "securite" })).label, "Mon compte");
});
