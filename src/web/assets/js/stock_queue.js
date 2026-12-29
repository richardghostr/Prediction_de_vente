// M06-L05 : état de la file de travail Approvisionner (module pur, sans DOM, testé par node:test).
// L'URL porte TOUT l'état utile (filtres, tri, page, référence ouverte) : le retour depuis une fiche, un lien partagé
// ou le bouton « précédent » du navigateur restaurent exactement la même file. Aucune règle de décision ici :
// filtres et ordre sont appliqués par le serveur (`/inventory/items`).

export const FILTER_KEYS = ["q", "store", "supplier", "level", "flag", "state", "fresh", "seen"];
export const DEFAULT_SORT = "attention";
export const PAGE_SIZE = 50;

/** Paramètres d'URL → état de la file (valeurs inconnues laissées au serveur, qui les refuse en 422). */
export function queueState(params = {}) {
  const st = { sort: params.sort || DEFAULT_SORT, page: Math.max(1, parseInt(params.page, 10) || 1) };
  for (const k of FILTER_KEYS) st[k] = params[k] ? String(params[k]) : "";
  return st;
}

/** État → paramètres d'URL (défauts omis : une même file a une seule adresse). */
export function queueParams(st, extra = {}) {
  const out = {};
  for (const k of FILTER_KEYS) if (st[k]) out[k] = st[k];
  if (st.sort && st.sort !== DEFAULT_SORT) out.sort = st.sort;
  if (st.page > 1) out.page = String(st.page);
  return { ...out, ...extra };
}

/** Requête serveur : filtres + tri + page + taille. */
export const queueQuery = (st, size = PAGE_SIZE) => ({ ...queueParams(st), sort: st.sort || DEFAULT_SORT, page: st.page || 1, size });

/**
 * Filtres actifs, dans l'ordre d'affichage, avec un libellé lisible. `labels` : { key: { value: "texte" } } ou
 * { key: (v) => "texte" }. Un filtre inconnu reste affiché avec sa valeur brute (jamais masqué).
 */
export function activeFilters(st, labels = {}) {
  const NAMES = { q: "Recherche", store: "Magasin", supplier: "Fournisseur", level: "Niveau", flag: "Situation",
    state: "Suivi", fresh: "Relevé", seen: "Consultation" };
  return FILTER_KEYS.filter((k) => st[k]).map((k) => {
    const l = labels[k];
    const text = typeof l === "function" ? l(st[k]) : (l && l[st[k]]) || st[k];
    return { key: k, name: NAMES[k], value: st[k], text };
  });
}

/** Retire un filtre (la page revient à 1 : la page courante n'a plus de sens). */
export function without(st, key) {
  return { ...st, [key]: "", page: 1 };
}

/** Clé d'une référence (magasin, produit) : séparateur absent des codes ordinaires, comparée telle quelle. */
export const refKey = (store, product) => `${store}|${product}`;
export function parseRef(p) {
  const s = String(p || "");
  const i = s.indexOf("|");
  return i > 0 && i < s.length - 1 ? { store: s.slice(0, i), product: s.slice(i + 1) } : null;
}

/**
 * Voisins d'une référence dans la page chargée. `atStart` / `atEnd` : la référence est en bord de page ; la vue
 * charge alors la page voisine (jamais un saut silencieux vers une autre file).
 */
export function neighbors(rows, key) {
  const keys = (rows || []).map((r) => refKey(r.store_id, r.product_id));
  const i = keys.indexOf(key);
  if (i < 0) return { index: -1, prev: null, next: null, atStart: false, atEnd: false };
  return { index: i, prev: i > 0 ? keys[i - 1] : null, next: i < keys.length - 1 ? keys[i + 1] : null,
    atStart: i === 0, atEnd: i === keys.length - 1 };
}

/** Position lisible : « 3 sur 128 » à partir de la page et de l'index dans la page. */
export const rank = (st, index, size = PAGE_SIZE) => (index < 0 ? null : (st.page - 1) * size + index + 1);

/**
 * Séquenceur : seule la DERNIÈRE demande s'applique (une réponse ancienne ne remplace jamais une plus récente).
 * `const s = latest(); const t = s.next(); … if (!s.is(t)) return;`
 */
export function latest() {
  let n = 0;
  return { next: () => ++n, is: (t) => t === n, cancel: () => { n += 1; } };
}

/** Clé de mémoire du défilement d'une file (même espace, mêmes filtres, même tri, même page). */
export const scrollKey = (space, st) => `stk-scroll:${space}:${JSON.stringify(queueParams(st))}`;

// M06-L05 (L05-G) : validation locale des hypothèses du simulateur ; le serveur reste l'autorité (422).
const fmt = (v) => String(v).replace(".", ",");
/** Paramètres RÉELS du simulateur serveur (`inventory_api.ScenarioBody`), mêmes bornes. */
export const SCENARIO_FIELDS = [
  ["quantity", "Quantité commandée", { min: 0, step: "any" }],
  ["lead_days", "Délai de livraison (jours)", { min: 0, max: 365, step: 1 }],
  ["receipt_delay_days", "Retard de réception (jours)", { min: 0, max: 365, step: 1 }],
  ["stock", "Stock de départ (hypothèse)", { min: -1e9, max: 1e9, step: "any" }],
  ["pack_size", "Conditionnement", { min: 0, step: "any", exclusiveMin: true }],
  ["minimum_stock", "Stock minimal (repère)", { min: 0, step: "any" }],
];

/** Validation locale (mêmes bornes que le serveur) ; le serveur reste l'autorité (422). */
export function validateScenario(values) {
  const errs = {};
  const body = {};
  for (const [k, label, o] of SCENARIO_FIELDS) {
    const raw = values[k];
    if (raw == null || raw === "") continue;
    const v = Number(String(raw).replace(",", "."));
    if (!Number.isFinite(v)) { errs[k] = `${label} : nombre attendu.`; continue; }
    if (o.step === 1 && !Number.isInteger(v)) { errs[k] = `${label} : nombre entier de jours.`; continue; }
    if (o.exclusiveMin ? v <= o.min : v < o.min) { errs[k] = `${label} : ${o.exclusiveMin ? "strictement positif" : `au moins ${fmt(o.min)}`}.`; continue; }
    if (o.max != null && v > o.max) { errs[k] = `${label} : au plus ${fmt(o.max)}.`; continue; }
    body[k] = v;
  }
  return { errs, body };
}

