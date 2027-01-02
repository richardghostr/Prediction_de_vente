// M06-L03 (UX-32) : fin de session et changement de personne connus du navigateur.
//
// Le serveur reste la seule autorité : une révocation (rôle modifié, accès retiré, expiration) n'est connue du
// navigateur qu'à la requête suivante. Ce module rend cette « requête suivante » systématique là où des données
// pouvaient s'afficher sans elle, sans interrogation périodique :
// - avant d'afficher une lecture tirée du cache de l'interface (une vérification par rendu, regroupée sur 300 ms) ;
// - au retour sur l'onglet et à la restauration depuis le cache du navigateur (bfcache) ;
// - entre onglets d'un même navigateur : déconnexion et connexion d'une autre personne diffusées immédiatement.
// Dès que la session est perdue : lectures annulées, réponses tardives ignorées, page vidée puis rechargée sur
// l'écran de connexion avec un motif en français (boot.js).

const ME = "/api/auth/me";
const RECENT_MS = 300;                 // regroupe les lectures en cache d'un même rendu
let confirmedAt = 0;
let pending = null;
let lost = false;
const listeners = new Set();
const channel = typeof BroadcastChannel === "function" ? new BroadcastChannel("horizon-session") : null;

const currentUser = () => window.horizonSession?.id ?? null;

/** Une réponse authentifiée vient d'arriver : la session est confirmée à cet instant. */
export function confirmed() { confirmedAt = Date.now(); }
export const isLost = () => lost;
/** Abonnement à la perte de session (annulation des lectures, purge des caches). */
export function onLost(fn) { listeners.add(fn); return () => listeners.delete(fn); }

/** Session perdue : `expired` (401), `logout-elsewhere`, `changed` (autre personne connectée). */
export function sessionLost(reason = "expired") {
  if (lost) return;
  lost = true;
  for (const fn of listeners) { try { fn(reason); } catch { /* purge au mieux, la page est rechargée */ } }
  window.dispatchEvent(new CustomEvent("horizon-auth-expired", { detail: { reason } }));
}

/** Vérification légère (`GET /api/auth/me`, réponse sans cache). Résultat : true si la même personne est connectée. */
export function confirmSession({ force = false } = {}) {
  if (lost) return Promise.resolve(false);
  if (!force && Date.now() - confirmedAt < RECENT_MS) return Promise.resolve(true);
  if (pending) return pending;
  pending = (async () => {
    try {
      const r = await fetch(ME, { credentials: "same-origin", cache: "no-store" });
      if (r.status === 401) { sessionLost("expired"); return false; }
      if (!r.ok) return true;                       // panne passagère : pas une preuve de fin de session
      const me = (await r.json().catch(() => ({})))?.user;
      if (me?.id && currentUser() && me.id !== currentUser()) { sessionLost("changed"); return false; }
      confirmed();
      return true;
    } catch {
      return true;                                  // serveur injoignable : les lectures échoueront d'elles-mêmes
    } finally {
      pending = null;
    }
  })();
  return pending;
}

/** Annonce aux autres onglets (aucune donnée transmise, seulement l'identifiant interne de la personne). */
export function announce(type) {
  try { channel?.postMessage({ type, user: currentUser() }); } catch { /* canal indisponible */ }
}

channel?.addEventListener("message", (e) => {
  const m = e.data || {};
  if (!currentUser()) return;
  if (m.type === "logout") sessionLost("logout-elsewhere");
  else if (m.type === "login" && m.user && m.user !== currentUser()) sessionLost("changed");
  else if (m.type === "login") confirmSession({ force: true });
});
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && currentUser()) confirmSession({ force: true });
});
window.addEventListener("pageshow", (e) => {
  if (e.persisted && currentUser()) confirmSession({ force: true });
});
