// M06-L09 : logique pure de l'administration et du compte (aucun DOM, aucun import ; testée par node:test).
// Rien ici n'autorise quoi que ce soit : le serveur vérifie chaque lecture et chaque écriture (403 / 404 / 409).
// Ces fonctions servent à expliquer une action AVANT qu'elle soit envoyée, avec les règles réelles de M02.

export const ROLE_NAME = { viewer: "Lecteur", analyst: "Analyste", org_admin: "Administrateur" };
export const ROLE_ORDER = ["org_admin", "analyst", "viewer"];
export const roleName = (r) => ROLE_NAME[r] || "rôle inconnu";

/** Membres filtrés (recherche sur nom et adresse, rôle, statut de compte) ; ordre stable par nom. */
export function filterMembers(members, { q = "", role = "", status = "" } = {}) {
  const words = String(q).trim().toLowerCase().split(/\s+/).filter(Boolean);
  return (members || [])
    .filter((m) => !role || m.role === role)
    .filter((m) => !status || m.status === status)
    .filter((m) => words.every((w) => `${m.display_name || ""} ${m.email || ""}`.toLowerCase().includes(w)))
    .sort((a, b) => String(a.display_name || a.email).localeCompare(String(b.display_name || b.email), "fr", { sensitivity: "base" }));
}

export const activeAdmins = (members) => (members || []).filter((m) => m.role === "org_admin" && m.status === "active").length;

/** Fonctions gagnées et perdues entre deux rôles, lues dans la matrice publiée par le serveur (`droits/1`). */
export function roleDelta(matrix, from, to) {
  const fns = (matrix?.functions || []).filter((f) => f.kind === "role");
  const has = (f, r) => (f.roles || []).includes(r);
  return {
    gained: fns.filter((f) => has(f, to) && !has(f, from)).map((f) => f.label),
    lost: fns.filter((f) => has(f, from) && !has(f, to)).map((f) => f.label),
  };
}

/**
 * Récapitulatif d'un changement de rôle, AVANT envoi. `blocked` : le serveur refusera (dernier administrateur) ;
 * le bouton reste une commodité, la règle est appliquée par le serveur (409).
 */
export function roleChangeSummary({ member, to, organization, members, matrix, selfId }) {
  const from = member.role;
  const self = member.id === selfId;
  const who = self ? "Vous" : member.display_name || member.email;
  const verb = self ? "passerez" : "passera";
  const lines = [`${who} ${verb} du rôle ${roleName(from)} au rôle ${roleName(to)} dans l'organisation « ${organization} ».`];
  const consequences = [];
  let blocked = null;
  if (from === to) blocked = "Le rôle choisi est déjà celui de ce membre.";
  else if (from === "org_admin" && member.status === "active" && activeAdmins(members) <= 1) {
    blocked = "C'est le dernier administrateur actif : une organisation garde toujours au moins un administrateur. Nommez d'abord un autre administrateur.";
  }
  const d = roleDelta(matrix, from, to);
  if (d.gained.length) consequences.push(`Pourra désormais : ${d.gained.join(" ; ")}.`);
  if (d.lost.length) consequences.push(`Ne pourra plus : ${d.lost.join(" ; ")}.`);
  if (from === "org_admin" && to !== "org_admin") consequences.push("Perd l'administration de l'organisation (membres, invitations, espaces, activité).");
  if (to === "org_admin" && from !== "org_admin") consequences.push("Pourra administrer l'organisation : membres, invitations, création et suppression d'espaces.");
  consequences.push(self ? "Toutes vos sessions seront fermées : vous devrez vous reconnecter."
    : "Toutes ses sessions ouvertes seront fermées : il ou elle devra se reconnecter.");
  consequences.push("Le rôle s'applique à tous les espaces de l'organisation.");
  return { lines, consequences, blocked, self };
}

/** Récapitulatif d'un retrait d'accès (appartenance), AVANT envoi. Le compte lui-même n'est pas supprimé. */
export function removalSummary({ member, organization, members, spaces, selfId }) {
  const self = member.id === selfId;
  const who = self ? "Vous" : member.display_name || member.email;
  let blocked = null;
  if (member.role === "org_admin" && member.status === "active" && activeAdmins(members) <= 1) {
    blocked = "C'est le dernier administrateur actif : le serveur refusera ce retrait. Nommez d'abord un autre administrateur.";
  }
  return {
    lines: [`${who} ${self ? "perdrez" : "perdra"} l'accès à l'organisation « ${organization} »${spaces != null ? ` et à ses ${spaces} espace${spaces > 1 ? "s" : ""}` : ""}.`],
    consequences: [
      self ? "Toutes vos sessions seront fermées." : "Toutes ses sessions ouvertes seront fermées immédiatement.",
      "Son compte Horizon n'est pas supprimé : il reste utilisable dans ses autres organisations.",
      "Ses vues d'analyse personnelles ne sont plus accessibles ; elles ne sont transmises à personne.",
      "Pour lui redonner accès, créez une nouvelle invitation.",
    ],
    blocked, self,
  };
}

export const INVITATION_STATUS = {
  pending: { label: "En attente", tone: "warning" },
  accepted: { label: "Acceptée", tone: "good" },
  expired: { label: "Expirée", tone: "neutral" },
  revoked: { label: "Révoquée", tone: "neutral" },
};
/** Statut connu du serveur seulement (révocation réelle depuis M06-L09-SEC) ; jamais « envoyée » (aucun service d'envoi). */
export const invitationStatus = (s) => INVITATION_STATUS[s] || { label: "statut inconnu", tone: "neutral" };

export const SPACE_STATE = {
  empty: "Espace vide : aucune vente importée",
  data: "Données importées, aucun modèle en service",
  forecasts: "Prévisions disponibles",
  model_behind: "Modèle entraîné sur une version précédente des données",
  processing: "Entraînement en cours",
  missing: "Espace introuvable sur le serveur",
};
export const spaceState = (s) => SPACE_STATE[s] || "état illisible";

/** Messages M02 (anglais, volontairement génériques) traduits en français courant, sans détail interne. */
export function adminError(e) {
  const st = e?.status, msg = String(e?.message || "");
  if (st === 409 && /administrator/i.test(msg)) return "Une organisation garde toujours au moins un administrateur actif : le serveur a refusé. Nommez d'abord un autre administrateur.";
  if (st === 409 && /already a member/i.test(msg)) return "Cette adresse appartient déjà à un membre de l'organisation.";
  if (st === 404) return "Ce membre ou cette organisation n'est plus accessible : la liste a été relue.";
  if (st === 403) return "Votre rôle ne permet plus cette action : les droits ont été relus.";
  if (st === 401) return "Votre session est terminée : reconnectez-vous.";
  if (st === 400 && (e?.code === "current_password_incorrect" || /password/i.test(msg))) return "Le mot de passe actuel est incorrect.";
  if (st === 429 && e?.code === "password_change_rate_limited") return msg;
  if (st === 409 && e?.code === "invitation_not_pending") return msg;
  if (st === 503 && /aucune modification/i.test(msg)) return msg;
  if (st === 422) return "La valeur saisie n'est pas acceptée (adresse, rôle ou longueur).";
  if (st === 429) return "Trop de tentatives : réessayez dans quelques minutes.";
  return "L'opération n'a pas abouti. Réessayez ; si le problème continue, contactez l'administrateur de la plateforme.";
}

/** Récapitulatif avant révocation d'une invitation (SEC-C) : organisation, destinataire, conséquences exactes. */
export function revocationSummary({ invitation, organization }) {
  return {
    lines: [`Destinataire : ${invitation.email}`, `Organisation : « ${organization} »`, `Rôle prévu : ${roleName(invitation.role)}`],
    consequences: [
      "Le lien d'invitation ne fonctionnera plus, même s'il a déjà été transmis.",
      "Aucun compte ni aucun accès existant n'est modifié : pour retirer l'accès d'un membre, utilisez « Retirer l'accès ».",
      "L'invitation reste visible dans l'historique, avec la date et l'auteur de la révocation.",
      "Pour inviter à nouveau cette personne, créez une nouvelle invitation.",
    ],
    blocked: invitation.status !== "pending" ? "Seule une invitation en attente peut être révoquée." : null,
  };
}

/** Texte d'échéance d'une invitation selon son statut (jamais « envoyée »). */
export function invitationDeadline(i, fmt) {
  if (i.status === "accepted") return `acceptée le ${fmt(i.accepted_at)}${i.membership_active === false ? " ; accès retiré depuis" : i.membership_active ? " ; accès actif" : ""}`;
  if (i.status === "revoked") return `révoquée le ${fmt(i.revoked_at)}${i.revoked_by ? ` par ${i.revoked_by}` : ""}`;
  return `${i.status === "expired" ? "expirée le" : "expire le"} ${fmt(i.expires_at)}`;
}

/** Contrôle local du nouveau mot de passe (le serveur revalide : 12 à 128 caractères). Jamais conservé. */
export function passwordProblem(next, confirm, current) {
  if (!next || next.length < 12) return "Le nouveau mot de passe doit compter au moins 12 caractères.";
  if (next.length > 128) return "Le nouveau mot de passe doit compter au plus 128 caractères.";
  if (next !== confirm) return "Les deux saisies du nouveau mot de passe sont différentes.";
  if (current && next === current) return "Le nouveau mot de passe doit être différent de l'actuel.";
  return null;
}

/** Matrice regroupée pour l'affichage : [{ group, rows:[{label, cells:{role:bool}, note, kind}] }]. */
export function groupMatrix(matrix) {
  const out = [];
  for (const f of matrix?.functions || []) {
    let g = out.find((x) => x.group === f.group);
    if (!g) out.push(g = { group: f.group, rows: [] });
    const cells = Object.fromEntries((matrix.roles || []).map((r) => [r.id, (f.roles || []).includes(r.id)]));
    g.rows.push({ id: f.id, label: f.label, cells, note: f.note || null, kind: f.kind });
  }
  return out;
}

/** Fonctions permises à un rôle (pour « Mes droits »). */
export const allowedFor = (matrix, role) => (matrix?.functions || []).filter((f) => (f.roles || []).includes(role)).map((f) => f.label);

/** Description d'une préférence et de l'endroit où elle est gardée (UX-26 : ne jamais confondre les niveaux). */
export const PREF_SCOPE = {
  browser: "Enregistrée dans ce navigateur, pour toute personne qui l'utilise.",
  system: "Réglée par votre système ou votre navigateur ; Horizon la suit.",
  space: "Paramètre de l'espace : s'applique à tous ses membres.",
  organization: "Paramètre de l'organisation : s'applique à tous ses espaces.",
};

/** Conséquences d'un changement du calendrier d'ouverture (règles M04, D-M04-98/99). */
export const CALENDAR_EFFECTS = [
  "Les jours fermés que vous déclarez sont prévus à zéro dans les prochaines prévisions.",
  "Les prévisions déjà émises et l'historique des ventes ne sont pas modifiés.",
  "Une fermeture ne change jamais une journée inconnue en vente nulle : elle ne vaut qu'à partir de sa date de connaissance.",
  "Aucun recalcul n'est lancé : les vérifications en tiennent compte à la prochaine préparation des prévisions, les recommandations de stock à leur prochain calcul.",
];

/** Entrée de calendrier saisie à la main (contrat M04 : weekly_closed, closed, open). `null` + motif si invalide. */
export function calendarEntryFromForm({ kind, weekdays = [], start = "", end = "", store = "", storeKey = "store_id", known_since = "", today }) {
  const iso = /^\d{4}-\d{2}-\d{2}$/;
  if (!iso.test(known_since || "")) return { error: "Indiquez depuis quand cette information est connue." };
  if (today && known_since > today) return { error: "La date de connaissance ne peut pas être dans le futur." };
  const scope = store ? { [storeKey]: store } : {};
  if (kind === "weekly_closed") {
    const days = [...new Set(weekdays.map(Number))].filter((d) => d >= 0 && d <= 6).sort();
    if (!days.length) return { error: "Choisissez au moins un jour de la semaine." };
    return { entry: { kind, weekdays: days, ...scope, known_since, source: "déclaré par l'utilisateur" } };
  }
  if (kind === "closed" || kind === "open") {
    if (!iso.test(start) || !iso.test(end)) return { error: "Indiquez la première et la dernière date." };
    if (end < start) return { error: "La dernière date précède la première." };
    return { entry: { kind, start, end, ...scope, known_since, source: "déclaré par l'utilisateur" } };
  }
  return { error: "Type de déclaration inconnu." };
}

/** UX-85 : segments d'une adresse électronique aux points de coupure naturels (après « @ », avant « . », « + »,
 *  « - », « _ »). La concaténation des segments redonne exactement l'adresse : rien n'est tronqué ni modifié ;
 *  l'affichage insère une opportunité de coupure (`<wbr>`) entre segments, au lieu de couper n'importe où. */
export function mailSegments(email) {
  const s = String(email ?? "");
  return s ? s.split(/(?<=@)|(?=[.+\-_])/u).filter((p) => p !== "") : [];
}
