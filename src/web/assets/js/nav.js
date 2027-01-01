// M06-L02 : architecture de navigation (module pur, sans DOM, testé par node:test).
// Quatre univers métier + administration selon les droits. Chaque destination a UN nom, identique en mode
// simple et expert (UX-08, UX-25). Les vues restent celles de M01-M05 : aucune route serveur ne change, les
// anciennes ancres restent valides (redirigées quand la destination a déménagé).

/** Vues de l'interface (clé d'ancre `#/<espace>/<vue>`). `scoped` : la vue applique le magasin du périmètre. */
export const VIEW_KEYS = ["dashboard", "sales", "forecasts", "events", "models", "stocks", "data", "fill", "catalog", "account", "admin"];

/** Arborescence : univers → destinations. `params` distingue les rubriques d'une même vue (onglets Stocks). */
export const UNIVERSES = [
  { id: "piloter", label: "Piloter", items: [
    { id: "synthese", label: "Synthèse", view: "dashboard", icon: "dashboard" },
    { id: "analyses", label: "Analyses des ventes", view: "sales", icon: "chart", scoped: true },
  ] },
  { id: "prevoir", label: "Prévoir", items: [
    { id: "previsions", label: "Prévisions", view: "forecasts", icon: "forecast", scoped: true },
    { id: "evenements", label: "Événements à venir", view: "events", icon: "calendar" },
    { id: "fiabilite", label: "Fiabilité des modèles", view: "models", icon: "models" },
    // M06-L07 : préparation et entraînement en un seul parcours (même vue, onglet dédié ; ancienne ancre conservée)
    { id: "preparer", label: "Préparer les prévisions", view: "models", params: { tab: "preparer" }, icon: "play" },
  ] },
  { id: "approvisionner", label: "Approvisionner", items: [
    { id: "stocks", label: "Situation des stocks", view: "stocks", params: { tab: "apercu" }, icon: "box" },
    { id: "produits", label: "Produits à suivre", view: "stocks", params: { tab: "produits" }, icon: "table", scoped: true },
    { id: "suivi", label: "Suivi des décisions", view: "stocks", params: { tab: "suivi" }, icon: "clock" },
    { id: "fournisseurs", label: "Fournisseurs", view: "stocks", params: { tab: "fournisseurs" }, icon: "store" },
  ] },
  // M06-L08 : centre de données en cinq accès. L'entraînement reste dans Prévoir. Les rubriques de stock
  // (préparation, imports et saisie) restent des onglets de la vue Stocks, ouverts depuis « Importer des données » :
  // leurs anciennes ancres restent valides et mettent en évidence cette destination (`also`).
  { id: "donnees", label: "Données et modèles", short: "Données", items: [
    { id: "donnees-apercu", label: "Vue d'ensemble des données", view: "data", params: { tab: "apercu" }, icon: "data" },
    { id: "importer", label: "Importer des données", view: "data", params: { tab: "importer" }, icon: "upload",
      also: [{ view: "stocks", tab: "imports" }, { view: "stocks", tab: "preparation" }] },
    // M06-L09-BIS : libellés, rayons, familles et marques (versions immuables, import en cinq étapes)
    { id: "referentiel", label: "Référentiel produits", view: "catalog", icon: "table" },
    { id: "qualite", label: "Qualité des données", view: "data", params: { tab: "qualite" }, icon: "check" },
    { id: "historique", label: "Historique et versions", view: "data", params: { tab: "historique" }, icon: "clock" },
    { id: "completer", label: "Compléter un fichier", view: "fill", icon: "table" },
  ] },
];

export const ITEMS = UNIVERSES.flatMap((u) => u.items.map((it) => ({ ...it, universe: u.id })));

// M06-L09 : le compte (tout utilisateur connecté) et l'administration (administrateurs d'organisation, droits
// vérifiés par le serveur à chaque lecture). Hors des quatre univers : pas de raccourci numérique, pas d'onglet
// dans la barre des univers. Les pages portent l'espace courant dans l'adresse (contexte conservé) mais ne lisent
// aucune donnée commerciale.
export const ACCOUNT = { id: "compte", label: "Mon compte", items: [
  { id: "profil", label: "Mon profil", view: "account", params: { tab: "profil" }, icon: "user" },
  { id: "preferences", label: "Préférences", view: "account", params: { tab: "preferences" }, icon: "layers" },
  { id: "securite", label: "Mot de passe et session", view: "account", params: { tab: "securite" }, icon: "shield" },
  { id: "droits", label: "Droits par rôle", view: "account", params: { tab: "droits" }, icon: "table" },
] };
export const ADMIN = { id: "admin", label: "Administration", items: [
  { id: "organisation", label: "Organisation", view: "admin", params: { tab: "organisation" }, icon: "store" },
  { id: "membres", label: "Membres et accès", view: "admin", params: { tab: "membres" }, icon: "user" },
  { id: "espaces", label: "Espaces de travail", view: "admin", params: { tab: "espaces" }, icon: "data" },
  { id: "parametres", label: "Calendriers et paramètres", view: "admin", params: { tab: "parametres" }, icon: "calendar" },
  { id: "activite", label: "Activité administrative", view: "admin", params: { tab: "activite" }, icon: "clock" },
] };
const tag = (g) => g.items.map((it) => ({ ...it, universe: g.id }));
export const ACCOUNT_ITEMS = tag(ACCOUNT);
export const ADMIN_ITEMS = tag(ADMIN);
/** Toutes les destinations (menu complet) ; `ITEMS` reste la liste des univers métier (raccourcis, palette). */
export const ALL_ITEMS = [...ITEMS, ...ACCOUNT_ITEMS, ...ADMIN_ITEMS];

/** Raccourcis clavier : générés depuis l'arborescence (UX-19), un par univers. */
export const SHORTCUTS = UNIVERSES.map((u, i) => ({ key: String(i + 1), item: u.items[0].id, label: u.label }));

/** Onglet par défaut d'une vue dont toutes les destinations portent un onglet. */
const DEFAULT_TAB = { stocks: "apercu", data: "apercu", account: "profil", admin: "organisation" };

/** Destination active pour une vue et ses paramètres : l'onglet exact d'abord (M06-L07 : une destination sans
 *  onglet ne l'emporte plus sur l'onglet demandé), sinon la destination sans onglet, sinon l'onglet par défaut. */
export function activeItem(view, params = {}) {
  const same = ALL_ITEMS.filter((it) => it.view === view);
  if (!same.length) return null;
  const tab = params.tab;
  // M06-L08 : une rubrique rattachée à une autre destination (`also`) la met en évidence
  const alias = tab && ITEMS.find((it) => (it.also || []).some((a) => a.view === view && a.tab === tab));
  return (tab && same.find((it) => it.params?.tab === tab)) || alias || same.find((it) => !it.params)
    || same.find((it) => it.params?.tab === DEFAULT_TAB[view]) || same[0];
}

export const universeOf = (item) => [...UNIVERSES, ACCOUNT, ADMIN].find((u) => u.id === item?.universe) || null;

/** Paramètres partagés entre destinations (le périmètre). Le reste appartient à la vue. */
export const SHARED = ["store"];

// ---------------------------------------------------------------- Validation des paramètres d'URL
// Un paramètre inconnu, trop long ou mal formé est retiré, sans jamais être réaffiché ni journalisé.
const KEY_RE = /^[a-z][a-z_]{0,23}$/;
const MAX_VALUE = 200;
// Caractères de contrôle exclus des valeurs (aucune valeur d'URL ne doit pouvoir injecter de mise en forme)
const CTRL_RE = /[\u0000-\u001f\u007f]/;

/**
 * Nettoie les paramètres d'une ancre. `stores` : codes de magasin connus de l'espace (null = inconnus, la
 * valeur est conservée et vérifiée par la vue). Retourne `{ params, dropped }` (noms retirés, jamais leur valeur).
 */
export function sanitizeParams(raw, { stores = null } = {}) {
  const params = {}, dropped = [];
  for (const [k, v] of Object.entries(raw || {})) {
    const s = String(v ?? "");
    if (!KEY_RE.test(k) || s.length > MAX_VALUE || CTRL_RE.test(s)) { dropped.push(KEY_RE.test(k) ? k : "?"); continue; }
    if (k === "store" && s && stores && !stores.includes(s)) { dropped.push(k); continue; }
    if (s !== "") params[k] = s;
  }
  return { params, dropped };
}

/**
 * Anciennes ancres : la destination a déménagé (L02) ; l'ancre reste valide et renvoie vers la nouvelle place.
 * Retourne `{ view, params }` à substituer, ou `null`.
 */
export function legacyRedirect(view, params = {}) {
  if (view === "forecasts" && params.fill) {
    const { fill: _f, ...rest } = params;
    return { view: "fill", params: rest };
  }
  // M06-L08 : l'ancien accès direct à l'assistant d'import des ventes ouvre la même étape, sous « Importer des données »
  if (view === "data" && params.import === "1") {
    const { import: _i, ...rest } = params;
    return { view: "data", params: { ...rest, tab: "importer", kind: "ventes" } };
  }
  if (view === "data" && params.plan) {
    const { plan: _p, ...rest } = params;
    return { view: "events", params: rest };
  }
  return null;
}

/** Paramètres à porter vers une destination : son onglet + le périmètre partagé encore valide. */
export function destinationParams(item, current = {}) {
  const out = { ...(item.params || {}) };
  for (const k of SHARED) if (current[k]) out[k] = current[k];
  return out;
}

/** Récents (magasins) : nouvel ordre, sans doublon, borné. */
export function pushRecent(list, code, max = 5) {
  return [code, ...(list || []).filter((x) => x !== code)].slice(0, max);
}

/**
 * Liste des magasins à montrer dans le menu de périmètre : jamais illimitée. Avec une recherche, les
 * correspondances (bornées) ; sans recherche, les récents puis les premiers codes, dans la limite `max`.
 */
export function storeChoices(stores, { recent = [], query = "", max = 8 } = {}) {
  const all = stores || [];
  const q = query.trim().toLowerCase();
  if (q) {
    const hits = all.filter((s) => s.toLowerCase().includes(q));
    return { shown: hits.slice(0, max), more: Math.max(0, hits.length - max), searched: true };
  }
  const rec = recent.filter((s) => all.includes(s));
  const rest = all.filter((s) => !rec.includes(s));
  const shown = [...rec, ...rest].slice(0, max);
  return { shown, recent: rec.length, more: Math.max(0, all.length - shown.length), searched: false };
}
