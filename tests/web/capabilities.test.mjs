// UX-02 : capacités d'interface par rôle (M06-L01). La parité avec le serveur est vérifiée en Python
// (tests/unit/test_m06_web_modules.py) ; ici, le comportement de la table côté client.
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const C = await load("capabilities.js");

test("lecteur : lecture seule", () => {
  const c = C.capabilities("viewer");
  assert.equal(c.read, true);
  for (const a of ["write", "simulate", "export", "train", "delete"]) assert.equal(c[a], false, a);
  assert.equal(c.roleLabel, "lecteur");
});

test("analyste : export, simulation, préparation ; pas de suppression", () => {
  const c = C.capabilities("analyst");
  for (const a of ["read", "write", "simulate", "export", "train"]) assert.equal(c[a], true, a);
  assert.equal(c.delete, false);
});

test("administrateur : tout", () => {
  const c = C.capabilities("org_admin");
  for (const a of Object.keys(C.ACTION_ROLES)) assert.equal(c[a], true, a);
});

test("rôle inconnu ou absent : rien n'est proposé (prudence)", () => {
  for (const r of [undefined, null, "", "owner", "platform_admin", "__proto__", "toString"]) {
    const c = C.capabilities(r);
    for (const a of Object.keys(C.ACTION_ROLES)) assert.equal(c[a], false, `${r}:${a}`);
    assert.equal(c.role, null);
  }
});

test("espace de démonstration : lecture seulement, quel que soit le rôle", () => {
  const c = C.capabilities("org_admin", { demo: true });
  assert.equal(c.read, true);
  for (const a of ["write", "simulate", "export", "train", "delete"]) assert.equal(c[a], false, a);
});

test("changement de rôle : un nouvel appel reflète le nouveau rôle (aucun état retenu)", () => {
  assert.equal(C.capabilities("analyst").export, true);
  assert.equal(C.capabilities("viewer").export, false);
  assert.equal(C.capabilities("analyst").export, true);
});

test("motif d'indisponibilité : rôles requis et rôle actuel, accord correct", () => {
  assert.equal(C.unavailableText("export", C.capabilities("viewer")),
    "L'export est réservé aux rôles analyste ou administrateur (votre rôle : lecteur).");
  assert.equal(C.unavailableText("delete", C.capabilities("analyst")),
    "La suppression est réservée aux rôles administrateur (votre rôle : analyste).");
  assert.match(C.unavailableText("export", C.capabilities(null)), /réservé aux rôles analyste ou administrateur\.$/);
});
