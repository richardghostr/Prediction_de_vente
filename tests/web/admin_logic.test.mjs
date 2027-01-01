// M06-L09 : logique pure de l'administration (récapitulatifs, filtres, statuts, matrice, calendrier).
import { test } from "node:test";
import assert from "node:assert/strict";
import { load } from "./load.mjs";

const A = await load("admin_logic.js");
const MATRIX = {
  roles: [{ id: "viewer" }, { id: "analyst" }, { id: "org_admin" }],
  functions: [
    { id: "read", group: "Ventes", label: "Consulter", kind: "role", roles: ["viewer", "analyst", "org_admin"] },
    { id: "export", group: "Ventes", label: "Exporter (CSV)", kind: "role", roles: ["analyst", "org_admin"] },
    { id: "delete", group: "Admin", label: "Supprimer un espace", kind: "role", roles: ["org_admin"] },
    { id: "act", group: "Prévisions", label: "Mise en service", kind: "none", roles: [] },
  ],
};
const M = [
  { id: "a", display_name: "Alice", email: "alice@example.invalid", role: "org_admin", status: "active" },
  { id: "m", display_name: "Marie", email: "marie@example.invalid", role: "analyst", status: "active" },
  { id: "z", display_name: "Zoé", email: "zoe@example.invalid", role: "viewer", status: "disabled" },
];

test("filtre des membres : recherche, rôle, statut, ordre par nom", () => {
  assert.deepEqual(A.filterMembers(M, { q: "MAR" }).map((m) => m.id), ["m"]);
  assert.deepEqual(A.filterMembers(M, { role: "viewer" }).map((m) => m.id), ["z"]);
  assert.deepEqual(A.filterMembers(M, { status: "active" }).map((m) => m.id), ["a", "m"]);
  assert.deepEqual(A.filterMembers(M, { q: "example zoé" }).map((m) => m.id), ["z"]);
  assert.deepEqual(A.filterMembers(M, {}).map((m) => m.id), ["a", "m", "z"]);
});

test("récapitulatif du changement de rôle : phrase exacte, fonctions perdues, sessions fermées", () => {
  const s = A.roleChangeSummary({ member: M[1], to: "viewer", organization: "X", members: M, matrix: MATRIX, selfId: "a" });
  assert.equal(s.lines[0], "Marie passera du rôle Analyste au rôle Lecteur dans l'organisation « X ».");
  assert.ok(s.consequences.some((c) => c === "Ne pourra plus : Exporter (CSV)."));
  assert.ok(s.consequences.some((c) => /sessions ouvertes seront fermées/.test(c)));
  assert.equal(s.blocked, null);
  assert.ok(!s.consequences.some((c) => /Mise en service/.test(c)));       // fonction sans commande : jamais listée
});

test("dernier administrateur : changement et retrait signalés comme refusés par le serveur", () => {
  const s = A.roleChangeSummary({ member: M[0], to: "analyst", organization: "X", members: M, matrix: MATRIX, selfId: "a" });
  assert.match(s.blocked, /dernier administrateur/);
  assert.equal(s.self, true);
  assert.ok(s.lines[0].startsWith("Vous passerez"));
  const r = A.removalSummary({ member: M[0], organization: "X", members: M, spaces: 2, selfId: "x" });
  assert.match(r.blocked, /dernier administrateur/);
  // un second administrateur actif lève le blocage (la règle reste appliquée par le serveur)
  const two = [...M, { id: "b", display_name: "Bob", role: "org_admin", status: "active" }];
  assert.equal(A.roleChangeSummary({ member: M[0], to: "analyst", organization: "X", members: two, matrix: MATRIX, selfId: "a" }).blocked, null);
  // un administrateur désactivé ne compte pas
  const off = [...M, { id: "b", display_name: "Bob", role: "org_admin", status: "disabled" }];
  assert.match(A.roleChangeSummary({ member: M[0], to: "viewer", organization: "X", members: off, matrix: MATRIX, selfId: "q" }).blocked, /dernier/);
});

test("même rôle : rien à envoyer", () => {
  assert.match(A.roleChangeSummary({ member: M[1], to: "analyst", organization: "X", members: M, matrix: MATRIX }).blocked, /déjà/);
});

test("retrait : compte conservé, sessions fermées, nombre d'espaces", () => {
  const r = A.removalSummary({ member: M[1], organization: "Nandú 東京", members: M, spaces: 3, selfId: "a" });
  assert.equal(r.lines[0], "Marie perdra l'accès à l'organisation « Nandú 東京 » et à ses 3 espaces.");
  assert.ok(r.consequences.some((c) => /n'est pas supprimé/.test(c)));
  assert.equal(r.blocked, null);
});

test("statuts d'invitation : seulement ceux que le serveur connaît", () => {
  assert.equal(A.invitationStatus("pending").label, "En attente");
  assert.equal(A.invitationStatus("expired").label, "Expirée");
  assert.equal(A.invitationStatus("revoked").label, "Révoquée");                 // état réel du serveur (SEC-C)
  const fmt = (x) => x;
  assert.equal(A.invitationDeadline({ status: "revoked", revoked_at: "R", revoked_by: "Ana" }, fmt), "révoquée le R par Ana");
  assert.equal(A.invitationDeadline({ status: "accepted", accepted_at: "A", membership_active: false }, fmt), "acceptée le A ; accès retiré depuis");
  assert.equal(A.invitationDeadline({ status: "accepted", accepted_at: "A", membership_active: true }, fmt), "acceptée le A ; accès actif");
  assert.equal(A.invitationDeadline({ status: "pending", expires_at: "E" }, fmt), "expire le E");
  const rs = A.revocationSummary({ invitation: { email: "x@example.invalid", role: "viewer", status: "pending" }, organization: "Org" });
  assert.ok(rs.lines.some((l) => l.includes("x@example.invalid")) && rs.lines.some((l) => l.includes("« Org »")));
  assert.ok(rs.consequences.some((c) => /Aucun compte ni aucun accès existant/.test(c)) && rs.blocked === null);
  assert.match(A.revocationSummary({ invitation: { email: "x", role: "viewer", status: "accepted" }, organization: "O" }).blocked, /en attente/);
  assert.match(A.adminError({ status: 409, code: "invitation_not_pending", message: "Cette invitation est déjà révoquée." }), /déjà révoquée/);
  assert.equal(A.invitationStatus("sent").label, "statut inconnu");
});

test("erreurs M02 traduites sans détail interne", () => {
  assert.match(A.adminError({ status: 409, message: "An organization must retain at least one active administrator" }), /au moins un administrateur/);
  assert.match(A.adminError({ status: 409, message: "User is already a member of this organization" }), /déjà à un membre/);
  assert.match(A.adminError({ status: 400, message: "Current password is incorrect" }), /actuel est incorrect/);
  assert.match(A.adminError({ status: 400, code: "current_password_incorrect", message: "Le mot de passe actuel est incorrect." }), /actuel est incorrect/);
  assert.equal(A.adminError({ status: 429, code: "password_change_rate_limited", message: "Trop d'essais du mot de passe actuel. Réessayez dans 3 minutes ; votre session reste ouverte." }),
    "Trop d'essais du mot de passe actuel. Réessayez dans 3 minutes ; votre session reste ouverte.");
  assert.doesNotMatch(A.adminError({ status: 500, message: "Traceback /srv/app.py" }), /Traceback|srv/);
});

test("mot de passe : contrôle local (le serveur revalide)", () => {
  assert.match(A.passwordProblem("court", "court"), /12 caractères/);
  assert.match(A.passwordProblem("x".repeat(129), "x".repeat(129)), /128/);
  // valeurs construites (pas de littéral ressemblant à un mot de passe : faux positif GitGuardian 46091224)
  const v13 = "m".repeat(13), w13 = "m".repeat(12) + "n";
  assert.match(A.passwordProblem(v13, w13), /différentes/);
  assert.match(A.passwordProblem(v13, v13, v13), /différent de l'actuel/);
  assert.equal(A.passwordProblem("une phrase assez longue", "une phrase assez longue", "ancienne"), null);
});

test("matrice regroupée et fonctions permises", () => {
  const g = A.groupMatrix(MATRIX);
  assert.deepEqual(g.map((x) => x.group), ["Ventes", "Admin", "Prévisions"]);
  assert.deepEqual(g[0].rows[1].cells, { viewer: false, analyst: true, org_admin: true });
  assert.deepEqual(A.allowedFor(MATRIX, "viewer"), ["Consulter"]);
  assert.deepEqual(A.roleDelta(MATRIX, "viewer", "org_admin").gained, ["Exporter (CSV)", "Supprimer un espace"]);
});

test("calendrier : déclaration manuelle validée avant envoi (le serveur revalide)", () => {
  const today = "2027-01-01";
  assert.match(A.calendarEntryFromForm({ kind: "weekly_closed", weekdays: [], known_since: today, today }).error, /au moins un jour/);
  assert.match(A.calendarEntryFromForm({ kind: "closed", start: "2027-02-10", end: "2027-02-01", known_since: today, today }).error, /précède/);
  assert.match(A.calendarEntryFromForm({ kind: "closed", start: "2027-02-01", end: "2027-02-02", known_since: "2027-03-01", today }).error, /futur/);
  assert.match(A.calendarEntryFromForm({ kind: "closed", start: "2027-02-01", end: "2027-02-02", known_since: "" , today }).error, /connue/);
  const ok = A.calendarEntryFromForm({ kind: "weekly_closed", weekdays: ["6", 6, "0"], store: "007", known_since: today, today });
  assert.deepEqual(ok.entry, { kind: "weekly_closed", weekdays: [0, 6], store_id: "007", known_since: today, source: "déclaré par l'utilisateur" });
  const op = A.calendarEntryFromForm({ kind: "open", start: "2027-05-01", end: "2027-05-01", known_since: today, today, storeKey: "magasin", store: "Café" });
  assert.equal(op.entry.magasin, "Café");
  assert.match(A.calendarEntryFromForm({ kind: "hidden", known_since: today, today }).error, /inconnu/);
});

test("UX-85 : segments d'adresse aux points naturels, adresse reconstituée à l'identique", async () => {
  const { mailSegments } = await import("../../src/web/assets/js/admin_logic.js");
  const cases = ["a@b.c", "jean-françois.dupont+achats@sous-domaine.example.invalid",
    "très.long.prénom_composé-de-plusieurs-mots-sans-espace@exemple-d-entreprise-régionale.example.invalid",
    "名前@例え.example.invalid", "", "sans-arobase"];
  for (const e of cases) assert.equal(mailSegments(e).join(""), e);
  assert.deepEqual(mailSegments("ab.cd@ef.gh"), ["ab", ".cd@", "ef", ".gh"]);
  assert.deepEqual(mailSegments(null), []);
});
