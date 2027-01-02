// UX-07 : présentation centralisée des erreurs (M06-L01).
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const E = await load("errors.js");
const err = (status, message, code) => Object.assign(new Error(message), { status, code });
const FIELDS = ["title", "explain", "consequence", "action", "retry"];

const CASES = [
  ["autorisation révoquée", { status: -1, message: "TrainingAuthorizationRevoked: consent withdrawn" }, "authorization_revoked", false],
  ["session expirée", err(401, "Authentication required"), "session_expired", false],
  ["accès interdit", err(403, "Forbidden"), "forbidden", false],
  ["espace non trouvé", err(404, "Espace introuvable"), "not_found", false],
  ["données incompatibles", err(422, "La colonne quantité contient du texte."), "invalid", false],
  ["traitement en attente / verrou", err(409, "Un import est déjà en cours."), "conflict", true],
  ["délai dépassé", err(504, "Gateway Timeout"), "timeout", true],
  ["erreur réseau (statut 0)", err(0, ""), "network", true],
  ["erreur réseau (fetch rejeté)", new TypeError("Failed to fetch"), "network", true],
  ["serveur saturé", err(503, "busy"), "busy", true],
  ["erreur serveur inattendue", err(500, "Internal Server Error"), "server", true],
  ["erreur inconnue", new Error("quelque chose"), "unknown", true],
];

for (const [name, e, kind, retry] of CASES) {
  test(`${name} → ${kind}`, () => {
    const d = E.describeError(e);
    assert.equal(d.kind, kind);
    for (const f of FIELDS) assert.ok(f in d, f);
    assert.ok(d.title && d.explain && d.action, "titre, explication, action");
    assert.equal(d.retry, retry);
    assert.equal(d.expert, null, "aucun détail technique en mode simple");
  });
}

test("aucune trace Python, aucun chemin, aucun jeton dans le détail expert", () => {
  const msg = 'Erreur de lecture\nTraceback (most recent call last):\n  File "C:\\Users\\x\\src\\serve\\web.py", line 3\nKeyError';
  const d = E.describeError(err(500, msg), { expert: true });
  assert.doesNotMatch(d.expert, /Traceback|web\.py|C:\\/);
  const p = E.sanitize("lecture de /home/app/workspaces/acme/data.csv refusée ; C:\\Users\\r\\AppData\\x.db");
  assert.doesNotMatch(p, /home\/app|AppData/);
  assert.match(p, /\[chemin masqué\]/);
  const t = E.sanitize("jeton 6f1c0a9e4b2d4c8e9a7b3f5d1e2c4a6b8d0f2e4a6c8b0d2f");
  assert.match(t, /\[masqué\]/);
  assert.ok(E.sanitize("x".repeat(1000)).length <= 300);
});

test("422 : le message serveur (en français) est repris, nettoyé", () => {
  const d = E.describeError(err(422, "Date illisible dans C:\\data\\ventes.csv"), { what: "importer" });
  assert.match(d.explain, /Date illisible/);
  assert.doesNotMatch(d.explain, /C:\\/);
  assert.match(d.title, /impossible de importer|impossible d'importer|importer/);
});

test("aucun diagnostic inventé pour une erreur inconnue", () => {
  const d = E.describeError(new Error("x"));
  assert.match(d.title, /non identifiée/);
});

test("tâches : échec, interruption, autorisation retirée", () => {
  assert.equal(E.describeJobError({ state: "failed", error: "ValueError: boom" }).kind, "job_failed");
  assert.equal(E.describeJobError({ state: "interrupted", error: "" }).kind, "job_interrupted");
  assert.equal(E.describeJobError({ state: "stale" }).kind, "job_interrupted");
  const r = E.describeJobError({ state: "failed", error: "TrainingAuthorizationRevoked: x" });
  assert.equal(r.kind, "authorization_revoked");
  assert.equal(r.expert, null);
  const x = E.describeJobError({ state: "failed", error: 'Traceback (most recent call last):\n File "/srv/a.py"' }, { expert: true });
  assert.doesNotMatch(x.expert, /Traceback|\/srv/);
});
