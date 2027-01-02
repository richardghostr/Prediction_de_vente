// M06-L05 (L05-A) : traductions centralisées des motifs — jamais plus que le motif serveur, texte exact en expert.
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const M = await load("motifs.js");

test("fourchette en abstention : phrase simple, texte serveur conservé pour l'expert", () => {
  const raw = "fourchette du total non étalonnée (étalonnage du total en abstention)";
  const m = M.bandMotif(raw);
  assert.equal(m.expert, raw);
  assert.doesNotMatch(m.simple, /abstention|étalonn/i);
  assert.match(m.simple, /historique insuffisant/);
});

test("modèle ancien : la phrase dit ce qui manque, sans promesse de résultat", () => {
  const m = M.bandMotif("fourchette du total non étalonnée pour ce modèle (entraîné avant M04-L09)");
  assert.doesNotMatch(m.simple, /M04|L09/);
  assert.match(m.simple, /ne fournit pas/);
});

test("motif inconnu : repris tel quel, jamais masqué ; motif vide : formulation neutre", () => {
  assert.deepEqual(M.bandMotif("raison inédite"), { simple: "raison inédite", expert: null });
  assert.equal(M.bandMotif("").simple, "fourchette non disponible");
});

test("niveaux : aucune probabilité ni garantie, A = éligibilité technique", () => {
  for (const k of ["A", "B", "C"]) assert.doesNotMatch(M.LEVELS[k].text, /%|probab|garanti(e|t) (de|que)/i);
  assert.match(M.LEVELS.A.text, /éligibilité technique/);
  assert.match(M.LEVELS.A.text, /pas une garantie/);
  assert.match(M.LEVELS.C.text, /une personne décide/);
});

test("situations : un libellé pour chaque situation publiée par le serveur ; code inconnu lisible", () => {
  for (const f of ["rupture", "rupture_avant_livraison", "surstock", "retard", "donnees_manquantes", "peremption", "a_examiner", "proposition"]) {
    assert.ok(M.FLAGS[f], f);
    assert.ok(M.FLAG_ORDER.includes(f), f);
  }
  assert.equal(M.flagLabel("code_neuf"), "code neuf");
  assert.equal(M.flagTone("rupture"), "critical");
});

test("suivi : déclaré n'est jamais présenté comme commandé ni reçu", () => {
  for (const [k, v] of Object.entries(M.FOLLOW)) {
    if (["suivie", "modifiee", "refusee", "reportee", "commande_externe"].includes(k)) assert.match(v, /^Déclarée/, k);
    assert.doesNotMatch(v, /reçue|livrée/i, k);
  }
});

test("statuts de commande et mesures de stock en mots ; code inconnu sans tiret bas", () => {
  assert.equal(M.orderStatus("partiellement_recue"), "partiellement reçue");
  assert.equal(M.measureLabel("final"), "stock de fin de journée");
  assert.equal(M.orderStatus("statut_nouveau"), "statut nouveau");
  for (const s of ["ouverte", "partiellement_recue", "recue", "annulee"]) assert.doesNotMatch(M.orderStatus(s), /_/);
  for (const m of ["physique", "disponible", "reserve", "initial", "final", "en_transit", "attente_clients"]) assert.doesNotMatch(M.measureLabel(m), /_/);
});

// M06-L10-BIS (lot B) : libellé court des tableaux denses, jamais un autre sens que le libellé complet
test("flagShort : libellé court cohérent avec le libellé complet", () => {
  const { flagShort, flagLabel, FLAG_ORDER } = M;
  assert.equal(flagShort("rupture_avant_livraison"), "Rupture projetée");
  assert.ok(flagLabel("rupture_avant_livraison").startsWith(flagShort("rupture_avant_livraison")));
  for (const f of FLAG_ORDER.filter((x) => x !== "rupture_avant_livraison")) assert.equal(flagShort(f), flagLabel(f));
  assert.equal(flagShort("code_inconnu"), flagLabel("code_inconnu"));
});
