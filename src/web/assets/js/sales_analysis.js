// M06-L06 : état, URL et textes de la rubrique « Analyses des ventes » (module PUR, sans DOM, testé par node:test).
// Les nombres viennent tous du serveur (`/analytics/sales`) ; ce module ne calcule aucune mesure, il met en forme et
// rédige une synthèse DÉTERMINISTE (aucun appel à un modèle de langage, aucune cause attribuée).

export const PERIODS = ["last7", "last28", "last30", "mtd", "prev_month", "qtd", "ytd", "custom"];
export const COMPARES = ["previous", "yoy", "shift364", "custom", "none"];
export const GRAINS = ["day", "week", "month"];
export const MEASURES = ["quantity", "revenue"];
// M06-L09-BIS (contrat 1.2) : classifications du référentiel produits (ordre de navigation de l'agrégé vers le détail)
export const CAT_DIMENSIONS = ["department", "aisle", "family", "subfamily", "category", "brand"];
export const HIERARCHY = ["department", "aisle", "family", "subfamily", "category"];
export const UNCLASSIFIED = "__non_classe__";
export const DIMENSIONS = ["store", "product", "series", ...CAT_DIMENSIONS];
export const SORTS = ["contribution", "ventes", "hausse", "baisse", "nouvelles", "ventes_nulles", "code"];
export const TABS = ["general", "store", "product", "classif", "views"];

export const PERIOD_LABEL = {
  last7: "7 derniers jours de données", last28: "28 derniers jours de données", last30: "30 derniers jours de données",
  mtd: "Mois en cours", prev_month: "Mois précédent", qtd: "Trimestre en cours", ytd: "Année en cours",
  custom: "Période personnalisée",
};
export const COMPARE_LABEL = {
  previous: "Période précédente de même durée", yoy: "Mêmes dates l'année précédente",
  shift364: "Même jour de semaine, 52 semaines avant (364 jours)", custom: "Période de référence personnalisée",
  none: "Aucune comparaison",
};
export const GRAIN_LABEL = { day: "Jour", week: "Semaine", month: "Mois" };
export const MEASURE_LABEL = { quantity: "Quantités vendues", revenue: "Chiffre d'affaires" };
export const DIM_LABEL = { store: "Magasin", product: "Produit", series: "Produit dans un magasin",
  department: "Département", aisle: "Rayon", family: "Famille", subfamily: "Sous-famille", category: "Catégorie",
  brand: "Marque" };
export const SORT_LABEL = {
  contribution: "Plus fortes contributions", ventes: "Plus fortes ventes", hausse: "Plus fortes hausses",
  baisse: "Plus fortes baisses", nouvelles: "Nouvelles références d'abord", ventes_nulles: "Ventes nulles observées d'abord",
  code: "Code",
};
export const NOTE_TEXT = {
  mois_incomplet: "mois en cours, incomplet",
  trimestre_en_cours: "trimestre en cours, incomplet",
  annee_en_cours: "année en cours, incomplète",
  decalage_364_jours: "décalage de 364 jours : mêmes jours de semaine, pas les mêmes dates",
  "29_fevrier_ramene_au_28": "le 29 février est rapproché du 28 février",
  durees_differentes: "les deux périodes n'ont pas la même durée : comparez plutôt les moyennes par jour",
  periodes_qui_se_chevauchent: "les deux périodes se chevauchent",
};
export const STATUS_TEXT = {
  complet: "complet", partiel: "partiel", inconnu: "inconnu", hors_historique: "hors de l'historique",
  non_calculable: "non calculable",
};
export const CLASS_TEXT = {
  comparable: "comparable", nouvelle: "nouvellement observée", absente: "aucune ligne sur la période", inconnue: "inconnue",
  sans_ligne: "aucune vente enregistrée", courante: "vendue sur la période",
  // M06-L07 (contrat 1.1) : une absence d'observation n'est jamais une baisse
  partiellement_comparable: "en partie comparable", actuelle_inconnue: "période sans observation",
  reference_inconnue: "référence sans observation",
};
/** Composantes nommées de la réconciliation des totaux connus (contrat 1.1). */
export const RECON_TEXT = {
  comparable: "Évolution à périmètre comparable", nouvelle: "Références nouvellement observées",
  absente: "Références sans ligne sur la période", non_comparable: "Données non comparables (jours sans observation)",
};

const DEFAULTS = { tab: "general", period: "last28", compare: "previous", grain: "day", measure: "quantity",
  sort: "contribution" };
const ISO_RE = /^\d{4}-\d{2}-\d{2}$/;
/** Date AAAA-MM-JJ réelle (le 30 février ou le mois 13 sont refusés). */
const ISO = { test: (s) => { if (!ISO_RE.test(s)) return false; const t = Date.parse(`${s}T00:00:00Z`); return Number.isFinite(t) && new Date(t).toISOString().slice(0, 10) === s; } };
const DIM_OF_TAB = { general: "product", store: "store", product: "product", classif: null, views: "product" };

const list = (v) => String(v || "").split(",").map((x) => x.trim()).filter(Boolean).slice(0, 200);

/** État normalisé depuis les paramètres d'URL ; une valeur hors domaine revient au défaut (jamais transmise). */
export function analysisState(p = {}) {
  const pick = (k, dom) => (dom.includes(p[k]) ? p[k] : DEFAULTS[k]);
  const st = {
    tab: pick("tab", TABS), period: pick("period", PERIODS), compare: pick("compare", COMPARES),
    grain: pick("grain", GRAINS), measure: pick("measure", MEASURES), sort: SORTS.includes(p.sort) ? p.sort : DEFAULTS.sort,
    start: ISO.test(p.start || "") ? p.start : "", end: ISO.test(p.end || "") ? p.end : "",
    cstart: ISO.test(p.cstart || "") ? p.cstart : "", cend: ISO.test(p.cend || "") ? p.cend : "",
    stores: p.stores ? list(p.stores) : (p.store ? [p.store] : []), products: list(p.products),
    q: String(p.q || "").slice(0, 120), tq: String(p.tq || "").slice(0, 120),
    unit: String(p.unit || "").slice(0, 120), currency: String(p.currency || "").slice(0, 120),
    page: Math.max(1, Math.min(100000, parseInt(p.page, 10) || 1)),
    dim: DIMENSIONS.includes(p.dim) ? p.dim : null,
    // filtres de classification : un chemin (une valeur par niveau), `c_<niveau>` dans l'URL ; `cv` = version figée
    cats: Object.fromEntries(CAT_DIMENSIONS.filter((d) => p["c_" + d]).map((d) => [d, String(p["c_" + d]).slice(0, 120)])),
    cv: /^[A-Za-z0-9_-]{1,80}$/.test(p.cv || "") ? p.cv : "",
  };
  if (st.period === "custom" && !(st.start && st.end)) st.period = DEFAULTS.period;
  if (st.compare === "custom" && !(st.cstart && st.cend)) st.compare = DEFAULTS.compare;
  st.dimension = st.dim || DIM_OF_TAB[st.tab];
  return st;
}

/** Paramètres d'URL (défauts omis) ; `store` (périmètre partagé) n'est écrit que pour un seul magasin. */
export function stateParams(st) {
  const out = {};
  for (const k of ["tab", "period", "compare", "grain", "measure", "sort"]) if (st[k] && st[k] !== DEFAULTS[k]) out[k] = st[k];
  if (st.period === "custom") { out.start = st.start; out.end = st.end; }
  if (st.compare === "custom") { out.cstart = st.cstart; out.cend = st.cend; }
  if (st.stores?.length === 1) out.store = st.stores[0];
  else if (st.stores?.length > 1) out.stores = st.stores.join(",");
  if (st.products?.length) out.products = st.products.join(",");
  for (const k of ["q", "tq", "unit", "currency"]) if (st[k]) out[k] = st[k];
  if (st.dim && st.dim !== DIM_OF_TAB[st.tab]) out.dim = st.dim;
  for (const [d, v] of Object.entries(st.cats || {})) if (v) out["c_" + d] = v;
  if (st.cv) out.cv = st.cv;
  if (st.page > 1) out.page = String(st.page);
  return out;
}

/** Niveau suivant de la navigation (agrégé → détail) : prochain niveau renseigné de la hiérarchie, sinon le produit. */
export function nextLevel(dim, available = []) {
  if (dim === "brand") return "product";
  const i = HIERARCHY.indexOf(dim);
  if (i < 0) return "product";
  return HIERARCHY.slice(i + 1).find((d) => available.includes(d)) || "product";
}

/** Niveau affiché par défaut dans « Par classification » : le plus haut niveau renseigné, sinon la marque. */
export function firstLevel(available = []) {
  return HIERARCHY.find((d) => available.includes(d)) || (available.includes("brand") ? "brand" : null);
}

/** Libellé d'une valeur de classification (« Non classé » pour les codes absents du référentiel). */
export const catValue = (v) => (v === UNCLASSIFIED ? "Non classé" : String(v ?? ""));

/** Requête serveur (magasins et produits répétés), sans valeur vide. */
export function apiQuery(st, { size = 50 } = {}) {
  const q = [];
  const add = (k, v) => { if (v != null && v !== "") q.push([k, String(v)]); };
  add("period", st.period); add("compare", st.compare); add("grain", st.grain); add("measure", st.measure);
  add("dimension", st.dimension); add("sort", st.sort); add("page", st.page); add("size", size);
  if (st.period === "custom") { add("start", st.start); add("end", st.end); }
  if (st.compare === "custom") { add("cstart", st.cstart); add("cend", st.cend); }
  for (const s of st.stores || []) add("store", s);
  for (const p of st.products || []) add("product", p);
  add("q", st.q); add("tq", st.tq); add("unit", st.unit); add("currency", st.currency);
  for (const [d, v] of Object.entries(st.cats || {})) add("cat_" + d, v);
  add("catalog_version", st.cv);
  return q;
}

/** Paramètres enregistrables d'une vue (période relative conservée relative). */
/** Vue enregistrée qui utilise une classification (onglet, niveau ou filtre) : la version du référentiel APPLIQUÉE est
 *  figée (`cv`), pour que la vue reste reproductible après une nouvelle publication. Sans classification : inchangé. */
export function pinClassification(st, info) {
  const uses = st.tab === "classif" || CAT_DIMENSIONS.includes(st.dimension) || Object.values(st.cats || {}).some(Boolean);
  return uses && !st.cv && info?.id && /^[A-Za-z0-9_-]{1,80}$/.test(info.id) ? { ...st, cv: info.id } : st;
}

export function viewParams(st) {
  const p = { view: st.tab === "views" ? "general" : st.tab, period: st.period, compare: st.compare, grain: st.grain,
    measure: st.measure, dimension: st.dimension, sort: st.sort };
  if (st.period === "custom") { p.start = st.start; p.end = st.end; }
  if (st.compare === "custom") { p.cstart = st.cstart; p.cend = st.cend; }
  if (st.stores?.length) p.stores = st.stores;
  if (st.products?.length) p.products = st.products;
  for (const k of ["q", "unit", "currency"]) if (st[k]) p[k] = st[k];
  for (const [d, v] of Object.entries(st.cats || {})) if (v) p["cat_" + d] = [v];
  if (st.cv) p.catalog_version = st.cv;
  return p;
}

/** Paramètres d'URL d'une vue enregistrée (inverse de `viewParams`). */
export function paramsOfView(p = {}) {
  const tab = TABS.includes(p.view) && p.view !== "views" ? p.view : "general";
  const cats = Object.fromEntries(CAT_DIMENSIONS.filter((d) => (p["cat_" + d] || []).length).map((d) => ["c_" + d, p["cat_" + d][0]]));
  return stateParams(analysisState({ ...p, ...cats, tab, stores: (p.stores || []).join(","), products: (p.products || []).join(","),
    dim: p.dimension, cv: p.catalog_version || "" }));
}

/** Filtres actifs (résumé lisible, chacun retirable). */
export function activeFilters(st, { storeName = (s) => s } = {}) {
  const out = [];
  if (st.stores?.length) out.push({ key: "stores", name: st.stores.length > 1 ? "Magasins" : "Magasin", text: st.stores.map(storeName).join(", ") });
  if (st.products?.length) out.push({ key: "products", name: st.products.length > 1 ? "Produits" : "Produit", text: st.products.join(", ") });
  if (st.q) out.push({ key: "q", name: "Recherche", text: `« ${st.q} »` });
  if (st.unit) out.push({ key: "unit", name: "Unité", text: st.unit });
  if (st.currency) out.push({ key: "currency", name: "Devise", text: st.currency });
  for (const [d, v] of Object.entries(st.cats || {})) out.push({ key: "c_" + d, name: DIM_LABEL[d], text: catValue(v) });
  return out;
}

export function without(st, key) {
  const n = { ...st, page: 1 };
  if (key === "stores" || key === "products") n[key] = [];
  else if (key.startsWith("c_")) { n.cats = { ...st.cats }; delete n.cats[key.slice(2)]; }
  else n[key] = "";
  return n;
}

const sign = (v) => (v > 0 ? "+" : v < 0 ? "\u2212" : "");

/** « +20 (+20 %) », « +50 (en % : indisponible, référence nulle) », « non calculable (valeur inconnue) ». */
export function variationText(v, fmt = String, pct = (x) => `${x.toFixed(1).replace(".", ",")}\u00a0%`) {
  if (!v) return "";
  // M06-L07 : un seul mot, sans répétition ; le motif est porté par la colonne « Statut »
  if (v.abs == null) return v.pct_reason === "non_comparable" ? "non comparable" : v.pct_reason === "prix_inconnu" ? "non calculable (prix inconnu)" : "non calculable";
  const a = `${sign(v.abs)}${fmt(Math.abs(v.abs))}`;
  if (v.pct != null) return `${a} (${sign(v.pct)}${pct(Math.abs(v.pct))})`;
  const why = v.pct_reason === "reference_nulle" ? "référence nulle" : v.pct_reason === "reference_negative" ? "référence négative" : "indisponible";
  return `${a} (en % : indisponible, ${why})`;
}

/**
 * Synthèse de trois phrases au plus, courtes, tirée des seuls champs publiés par le serveur. Aucune cause : les
 * hausses et baisses citées sont des écarts arithmétiques à périmètre COMPARABLE (contrat 1.1) ; une absence
 * d'observation n'est jamais présentée comme une baisse. `q(v)` : quantité ou montant mis en forme ; `d(iso)` : date.
 */
export function analysisSummary(a, { q = String, d = String, label = (x) => x.label || x.key } = {}) {
  if (!a?.kpis) return [];
  const out = [];
  const main = a.kpis.find((k) => k.id === a.measure) || a.kpis[0];
  const cur = main?.current, ref = main?.reference;
  const what = a.measure === "revenue" ? "Chiffre d'affaires" : "Ventes";
  if (!main?.available) out.push(`${what} indisponibles : ${main?.reason || "donnée absente"}.`);
  else if (cur?.value == null) out.push(`${what} ${cur?.status === "hors_historique" ? "hors de l'historique publié" : "inconnues sur la période (aucun jour observé)"}.`);
  else {
    let s = `${what} : ${q(cur.value)}`;
    if (a.reference && ref) {
      const v = main.variation;
      s += v?.abs == null ? ", comparaison non calculable" : `, ${variationText(v, q)} sur la référence`;
    }
    // une seule phrase par élément (contrat §13)
    if (cur.status === "partiel" || ref?.status === "partiel") s += " (total partiel)";
    out.push(`${s}.`);
  }
  const c = a.contributions;
  if (c && main?.available && cur?.value != null) {
    const up = c.positive?.[0], down = c.negative?.[0];
    const parts = [];
    if (up) parts.push(`hausse ${label(up)} (${sign(up.delta)}${q(Math.abs(up.delta))})`);
    if (down) parts.push(`baisse ${label(down)} (${sign(down.delta)}${q(Math.abs(down.delta))})`);
    if (parts.length) out.push(`Plus forte ${parts.join(", plus forte ")}, à périmètre comparable, sans cause établie.`);   // contrat §13 (UX-110) : absence de cause toujours dite
  }
  const p = a.perimeter;
  if (p && a.reference) {
    const bits = [];
    const n = (k) => p[k] || 0;
    if (n("nouvelle")) bits.push(`${n("nouvelle")} nouvellement observée${n("nouvelle") >= 2 ? "s" : ""}`);
    if (n("absente")) bits.push(`${n("absente")} sans ligne sur la période`);
    const nc = n("actuelle_inconnue") + n("reference_inconnue");
    if (nc) bits.push(`${nc} non comparable${nc >= 2 ? "s" : ""} (jours sans observation)`);
    if (bits.length) out.push(`Hors comparaison : ${bits.join(", ")}.`);
  }
  return out.slice(0, 3);
}
