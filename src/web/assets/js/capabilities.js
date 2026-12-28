// Capacités de l'interface (M06-L01, UX-02). Module pur, testé par `tests/web/capabilities.test.mjs`.
// MIROIR de `src/security/auth.py` (ACTION_ROLES) : un test Python vérifie que les deux tables sont identiques.
// Masquer une action n'est JAMAIS une protection : le serveur reste la seule autorité (403). Cette table
// sert seulement à ne pas proposer une action que le serveur refusera.

export const ACTION_ROLES = {
  read: ["viewer", "analyst", "org_admin"],
  write: ["analyst", "org_admin"],
  simulate: ["analyst", "org_admin"],
  export: ["analyst", "org_admin"],
  train: ["analyst", "org_admin"],
  delete: ["org_admin"],
};

export const ROLE_LABEL = { viewer: "lecteur", analyst: "analyste", org_admin: "administrateur" };

/** Capacités pour un rôle d'espace. Rôle inconnu ou absent : lecture seule de prudence (aucune action
 *  proposée), jamais l'inverse. `demo` : espace de démonstration, toujours en lecture seule. */
export function capabilities(role, { demo = false } = {}) {
  const known = Object.prototype.hasOwnProperty.call(ROLE_LABEL, role) ? role : null;
  const can = {};
  for (const [action, roles] of Object.entries(ACTION_ROLES)) {
    can[action] = !!known && roles.includes(known) && (action === "read" || !demo);
  }
  return { ...can, role: known, roleLabel: known ? ROLE_LABEL[known] : "rôle inconnu" };
}

/** Phrase affichée à la place d'une action que le rôle ne permet pas. */
export function unavailableText(action, cap) {
  const [who, g] = { export: ["L'export", ""], write: ["La modification", "e"], simulate: ["La simulation", "e"],
    train: ["La préparation des prévisions", "e"], delete: ["La suppression", "e"] }[action] || ["Cette action", "e"];
  const roles = (ACTION_ROLES[action] || []).map((r) => ROLE_LABEL[r]).join(" ou ");
  return `${who} est réservé${g} aux rôles ${roles}${cap?.role ? ` (votre rôle : ${cap.roleLabel})` : ""}.`;
}
