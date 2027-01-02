// Présentation centralisée des erreurs (M06-L01, UX-07). Module pur, testé par `tests/web/errors.test.mjs`.
// Chaque erreur devient : titre, explication, conséquence, action suivante, possibilité de réessayer, et un
// détail expert NETTOYÉ (aucune trace Python, aucun chemin interne, aucun jeton). Une erreur inconnue reste
// présentée comme inconnue : aucun diagnostic n'est inventé.

const MAX_DETAIL = 300;

/** Retire d'un texte serveur ce qui ne doit jamais apparaître dans l'interface. */
export function sanitize(text) {
  if (text == null) return "";
  let s = typeof text === "string" ? text : (() => { try { return JSON.stringify(text); } catch { return String(text); } })();
  const tb = s.search(/Traceback \(most recent call last\)|\n\s+File "/);
  if (tb >= 0) s = s.slice(0, tb);
  s = s
    .replace(/[A-Za-z]:\\[^\s"'<>|]+/g, "[chemin masqué]")                       // C:\…
    .replace(/(^|[\s"'(=])\/(?:[\w.-]+\/)+[\w.-]*/g, "$1[chemin masqué]")       // /home/…/fichier
    .replace(/\b[A-Za-z0-9+/_-]{32,}={0,2}/g, "[masqué]")                       // jetons, empreintes, secrets
    .replace(/\s+/g, " ").trim();
  return s.length > MAX_DETAIL ? s.slice(0, MAX_DETAIL - 1) + "…" : s;
}

// Exceptions connues renvoyées par le serveur ou la file (nom de classe en tête du message).
const KNOWN = [
  { re: /^TrainingAuthorizationRevoked\b/, kind: "authorization_revoked" },
  { re: /^(PermissionError|Forbidden|AuthorizationError)\b/, kind: "forbidden" },
  { re: /^(TimeoutError|JobTimeout)\b/, kind: "timeout" },
  { re: /^(MemoryError)\b/, kind: "server" },
];

const MESSAGES = {
  network: { title: "Le serveur ne répond pas", explain: "La connexion a été coupée avant la réponse.",
    consequence: "Rien n'a été enregistré pendant cette tentative.", action: "Vérifiez que l'application est lancée et votre connexion active, puis réessayez.", retry: true },
  session_expired: { title: "Votre session a expiré", explain: "Par sécurité, une session inactive est fermée.",
    consequence: "L'action n'a pas été faite.", action: "Reconnectez-vous, puis recommencez.", retry: false },
  forbidden: { title: "Action non autorisée", explain: "Votre rôle dans cet espace ne permet pas cette action, ou il a changé depuis l'ouverture de la page.",
    consequence: "Rien n'a été modifié.", action: "Demandez à un administrateur de l'organisation si vous avez besoin de ce droit.", retry: false },
  authorization_revoked: { title: "Autorisation de préparation retirée",
    explain: "La préparation des prévisions s'est arrêtée parce que l'autorisation donnée pour ces données n'est plus valable (retirée, expirée ou données modifiées depuis).",
    consequence: "Aucune nouvelle prévision n'a été produite ; les prévisions précédentes, s'il y en a, restent affichées.",
    action: "Relancez la préparation : l'autorisation vous sera redemandée.", retry: false },
  not_found: { title: "Élément introuvable", explain: "L'espace ou l'élément demandé n'existe pas, ou n'est plus accessible avec votre compte.",
    consequence: "Rien n'a été modifié.", action: "Revenez à la liste de vos espaces.", retry: false },
  conflict: { title: "La situation a changé", explain: "Les données ont été modifiées entre-temps, ou un traitement est déjà en cours.",
    consequence: "Votre action n'a pas été appliquée pour éviter d'écraser un changement.", action: "Rechargez la page pour voir l'état actuel, puis recommencez si nécessaire.", retry: true },
  too_large: { title: "Fichier trop volumineux", explain: "Le fichier dépasse la taille acceptée.",
    consequence: "Rien n'a été importé.", action: "Rassemblez vos fichiers dans une archive ZIP, ou déposez-les en plusieurs fois.", retry: false },
  invalid: { title: "Données incompatibles", explain: "",
    consequence: "Rien n'a été modifié.", action: "Corrigez le point indiqué, puis réessayez.", retry: false },
  busy: { title: "Traitement en attente", explain: "Un autre traitement est en cours ou trop de demandes ont été envoyées.",
    consequence: "Votre demande n'a pas été prise en compte.", action: "Patientez un instant, puis réessayez.", retry: true },
  timeout: { title: "Délai dépassé", explain: "Le traitement a pris plus de temps que prévu.",
    consequence: "Il n'a pas abouti.", action: "Réessayez ; si cela se répète, réduisez la période ou le nombre de produits.", retry: true },
  server: { title: "Erreur inattendue du serveur", explain: "Le serveur a rencontré un problème qu'il n'a pas pu qualifier.",
    consequence: "Vos données n'ont pas été modifiées par cette demande.", action: "Réessayez dans un instant ; si cela recommence, transmettez le détail technique (mode expert).", retry: true },
  unknown: { title: "Erreur non identifiée", explain: "Nous ne savons pas qualifier cette erreur.",
    consequence: "L'action n'a peut-être pas abouti.", action: "Réessayez ; si cela recommence, transmettez le détail technique (mode expert).", retry: true },
  job_failed: { title: "La préparation des prévisions a échoué", explain: "La tâche s'est arrêtée sur une erreur que nous ne savons pas qualifier.",
    consequence: "Aucune nouvelle prévision n'a été produite.", action: "Relancez la préparation ; si l'échec se répète, consultez le détail technique (mode expert).", retry: true },
  job_interrupted: { title: "Préparation interrompue", explain: "La tâche s'est arrêtée avant la fin (arrêt de l'application ou du traitement).",
    consequence: "Aucune nouvelle prévision n'a été produite.", action: "Relancez la préparation.", retry: true },
};

function kindOf(status, code, message) {
  for (const k of KNOWN) if (k.re.test(message)) return k.kind;
  if (status === 0) return "network";
  // fetch rejeté sans réponse (TypeError des navigateurs) : réseau, jamais une erreur serveur supposée
  if (status < 0 && /Failed to fetch|NetworkError|Load failed|network error/i.test(message)) return "network";
  if (status === 401) return "session_expired";
  if (status === 403) return "forbidden";
  if (status === 404) return "not_found";
  if (status === 408 || status === 504) return "timeout";
  if (status === 409 || status === 412 || status === 423) return "conflict";
  if (status === 413) return "too_large";
  if (status === 400 || status === 422) return "invalid";
  if (status === 429 || status === 503) return "busy";
  if (status >= 500) return "server";
  return "unknown";
}

/** Erreur d'API (ou d'exécution) → présentation. `e` : { status, code, message, path } (ApiError) ou Error. */
export function describeError(e, { what = "", expert = false } = {}) {
  const status = typeof e?.status === "number" ? e.status : -1;
  const message = String(e?.message ?? e ?? "");
  const kind = kindOf(status, e?.code, message);
  const m = { ...MESSAGES[kind] };
  // 400 / 422 : le serveur rédige un message en français destiné à l'utilisateur ; il est repris, nettoyé
  if (kind === "invalid") m.explain = sanitize(message) || "Une valeur envoyée n'est pas acceptée.";
  if (what && (kind === "invalid" || kind === "unknown" || kind === "server")) m.title = `${m.title} : impossible ${/^[aeiouyàâéèêëîïôöûùh]/i.test(what) ? "d’" : "de "}${what}`;
  const tech = [status >= 0 ? (status === 0 ? "pas de réponse" : `HTTP ${status}`) : (e?.name || "Error"),
    e?.code ? `code « ${sanitize(e.code)} »` : "", sanitize(message)].filter(Boolean).join(" · ");
  return { kind, ...m, expert: expert ? tech : null, detail: tech };
}

/** Échec d'une tâche de la file (état et message enregistrés) → présentation, sans exception brute. */
export function describeJobError(job, { expert = false } = {}) {
  const message = String(job?.error ?? "");
  let kind = "job_failed";
  if (/^TrainingAuthorizationRevoked\b/.test(message)) kind = "authorization_revoked";
  else if (job?.state === "interrupted" || job?.state === "stale") kind = "job_interrupted";
  const m = { ...MESSAGES[kind] };
  const tech = [job?.state ? `état « ${sanitize(job.state)} »` : "", sanitize(message)].filter(Boolean).join(" · ");
  return { kind, ...m, expert: expert && tech ? tech : null, detail: tech };
}
