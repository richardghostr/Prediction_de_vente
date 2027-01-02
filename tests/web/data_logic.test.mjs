// M06-L08 : centre de données, logique pure (états lus, jamais supposés ; aucune progression chiffrée).
import { test } from "node:test";
import assert from "node:assert/strict";
import { ageText, domainState, firstUseSteps, qualityGroups } from "../../src/web/assets/js/data_logic.js";

const states = (steps) => Object.fromEntries(steps.map((s) => [s.id, s.state]));

test("espace vide : seule la première étape est à faire, les suivantes attendent", () => {
  const s = states(firstUseSteps({ sales: { status: "absent" }, domains: [] }, null));
  assert.deepEqual(s, { importer: "a_faire", verifier: "bloque", qualite: "bloque", publier: "bloque", preparer: "bloque", stock: "facultatif" });
});

test("reprise : l'état de la session serveur fixe l'étape en cours", () => {
  const ov = { sales: { status: "absent" }, domains: [] };
  assert.equal(states(firstUseSteps(ov, { state: "mapping_pending" })).verifier, "en_cours");
  const q = states(firstUseSteps(ov, { state: "decisions_pending" }));
  assert.equal(q.verifier, "fait"); assert.equal(q.qualite, "en_cours"); assert.equal(q.publier, "bloque");
  assert.equal(states(firstUseSteps(ov, { state: "ready" })).publier, "en_cours");
});

test("après publication : préparer reste à faire tant que le modèle n'est pas aligné ; aucune autorisation implicite", () => {
  const base = { sales: { status: "present" }, domains: [], consent: { granted: false }, version: { model: { state: "no_model" } } };
  const st = firstUseSteps(base);
  assert.equal(states(st).publier, "fait"); assert.equal(states(st).preparer, "a_faire");
  assert.match(st.find((x) => x.id === "preparer").detail, /autorisation explicite/);
  assert.equal(states(firstUseSteps({ ...base, version: { model: { state: "aligned" } } })).preparer, "fait");
  assert.equal(states(firstUseSteps({ ...base, version: { model: { state: "different" } } })).preparer, "a_faire");
});

test("stock facultatif : jamais présenté comme obligatoire ni comme garantie d'une recommandation", () => {
  const st = firstUseSteps({ sales: { status: "present" }, domains: [{ id: "stock_snapshot", status: "present" }] });
  const k = st.find((x) => x.id === "stock");
  assert.equal(k.state, "fait"); assert.equal(k.optional, true); assert.match(k.detail, /sans garantir/);
  assert.equal(domainState({ status: "absent", optional: true }).label, "Non fourni (facultatif)");
  assert.equal(domainState({ status: "absent", optional: false }).label, "À fournir");
  for (const s of st) assert.doesNotMatch(`${s.label} ${s.detail}`, /%/);
});

test("qualité : groupes par gravité, éléments traités séparés, aucun score", () => {
  const g = qualityGroups([{ severity: "WARNING", state: "open" }, { severity: "BLOCKER", state: "open" },
    { severity: "WARNING", state: "applied" }, { severity: "ZZZ", state: "open" }]);
  assert.deepEqual(g.map((x) => x.id), ["BLOCKER", "WARNING", "INFO"]);
  assert.equal(g[1].open.length, 1); assert.equal(g[1].treated.length, 1);
  assert.ok(g.every((x) => !("score" in x)));
});

test("ancienneté en mots", () => {
  assert.equal(ageText(null), "ancienneté inconnue");
  assert.equal(ageText(1), "dernière vente connue hier");
  assert.equal(ageText(12), "dernière vente connue il y a 12 jours");
  assert.match(ageText(400), /environ 13 mois/);
});
