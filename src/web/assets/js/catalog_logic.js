// M06-L09-BIS : état, URL et textes du référentiel produits (module PUR, sans DOM, testé par node:test).
// Aucun calcul de mesure : les effectifs viennent du serveur ; ce module met en forme.

export const DIMENSIONS = ["department", "aisle", "family", "subfamily", "category", "brand"];
export const STATUSES = ["all", "catalog", "unclassified", "incomplete", "not_sold"];
export const UNCLASSIFIED = "__non_classe__";
const SORTS = ["code", "label", ...DIMENSIONS];
const TABS = ["liste", "importer", "historique"];

export const STATUS_TEXT = { complet: "complet", partiel: "partiel", inconnu: "inconnu", hors_historique: "hors de l'historique" };
export const INTENT_TEXT = { update: "Mise à jour", replace: "Remplacement complet", reactivate: "Réactivation d'une version" };
export const CHANGE_TEXT = { ajout: "Nouvelle", modification: "Modifiée", retrait: "Retirée" };
const FIELD_TEXT = { label: "libellé", department: "département", aisle: "rayon", family: "famille", subfamily: "sous-famille",
  category: "catégorie", brand: "marque" };

/** État normalisé depuis l'URL ; une valeur hors domaine revient au défaut (jamais transmise au serveur). */
export function listState(p = {}) {
  const filters = {};
  for (const d of DIMENSIONS) if (p["f_" + d]) filters[d] = String(p["f_" + d]).slice(0, 120);
  return {
    tab: TABS.includes(p.tab) ? p.tab : "liste",
    q: String(p.q || "").slice(0, 120),
    status: STATUSES.includes(p.st) ? p.st : "all",
    sort: SORTS.includes(p.sort) ? p.sort : "code",
    page: Math.max(1, Math.min(100000, parseInt(p.page, 10) || 1)),
    filters,
  };
}

/** Paramètres d'URL (défauts omis ; la fiche ouverte `code` n'est jamais recopiée). */
export function listParams(st) {
  const out = {};
  if (st.tab && st.tab !== "liste") out.tab = st.tab;
  if (st.q) out.q = st.q;
  if (st.status && st.status !== "all") out.st = st.status;
  if (st.sort && st.sort !== "code") out.sort = st.sort;
  for (const [d, v] of Object.entries(st.filters || {})) if (v && DIMENSIONS.includes(d)) out["f_" + d] = v;
  if (st.page > 1) out.page = String(st.page);
  return out;
}

/** Requête serveur (liste de paires). */
export function listQuery(st, size = 50) {
  const q = [["page", String(st.page)], ["size", String(size)], ["status", st.status], ["sort", st.sort]];
  if (st.q) q.push(["q", st.q]);
  for (const [d, v] of Object.entries(st.filters || {})) if (v) q.push(["f_" + d, v]);
  return q;
}

export const hasFilters = (st) => !!(st.q || st.status !== "all" || Object.values(st.filters || {}).some(Boolean) || st.sort !== "code");

export const valueText = (v) => (v === UNCLASSIFIED ? "Non classé" : String(v ?? ""));

/** Badges d'état d'une référence : au référentiel ou non, vendue ou non. Texte toujours présent (jamais la couleur seule). */
export function stateBadges(r) {
  const out = [];
  if (!r.in_catalog && r.sold) out.push(["warning", "non classé"]);
  if (r.in_catalog && !r.sold) out.push(["", "sans vente"]);
  if (r.in_catalog && r.sold) out.push(["good", "classé et vendu"]);
  return out;
}

/** « 3 nouvelles, 1 modifiée, 0 retirée » (seulement les effectifs présents). */
export function statsText(s = {}) {
  const parts = [];
  const add = (n, one, many) => { if (n != null) parts.push(`${n} ${n >= 2 ? many : one}`); };
  add(s.added, "nouvelle", "nouvelles");
  add(s.changed, "modifiée", "modifiées");
  add(s.removed, "retirée", "retirées");
  if (s.reclassified) parts.push(`${s.reclassified} changement${s.reclassified >= 2 ? "s" : ""} de classification`);
  if (s.kept_absent_from_file) parts.push(`${s.kept_absent_from_file} conservée${s.kept_absent_from_file >= 2 ? "s" : ""} hors du fichier`);
  return parts.join(", ") || "aucun changement";
}

/** Détail lisible d'un changement `{change, before, after}` : champs modifiés, « avant → après ». */
export function changeDetail(x) {
  if (!x) return "";
  if (x.change === "ajout") return Object.entries(x.after || {}).filter(([, v]) => v).map(([k, v]) => `${FIELD_TEXT[k] || k} : ${v}`).join(" ; ");
  if (x.change === "retrait") return "retirée du référentiel";
  const b = x.before || {}, a = x.after || {};
  return Object.keys(FIELD_TEXT).filter((k) => (b[k] ?? null) !== (a[k] ?? null))
    .map((k) => `${FIELD_TEXT[k]} : ${b[k] ?? "vide"} → ${a[k] ?? "vide"}`).join(" ; ");
}

/** Valeurs d'une version de la référence (niveaux renseignés seulement). */
export function historyText(values, labels = {}) {
  const parts = Object.entries(values || {}).filter(([, v]) => v).map(([k, v]) => `${(labels[k] || FIELD_TEXT[k] || k)} : ${v}`);
  return parts.join(" ; ") || "code seul";
}

/** Problèmes groupés par niveau, bloquants d'abord. */
export function issueGroups(issues = []) {
  const by = (lvl) => issues.filter((i) => i.level === lvl);
  return [["bloquant", "À corriger avant de publier", by("bloquant")], ["avertissement", "À vérifier", by("avertissement")],
    ["information", "Pour information", by("information")]];
}

const txt = (v) => (typeof v === "string" && v.trim() ? v.trim() : null);

/** M06-L11 : identification d'une référence dans une fiche. Titre = libellé du référentiel produits, sinon le nom du
 *  produit du fichier de ventes, sinon le code ; le code exact reste affiché dès qu'un libellé le remplace. Magasin :
 *  nom du fichier de ventes s'il est propre à ce magasin, « Nom (CODE) » s'il est partagé, sinon le code. Rien n'est
 *  inventé ni rapproché. */
export function identity({ code, store, catalog, labels }) {
  const c = String(code ?? ""), s = String(store ?? "");
  const cat = txt(catalog?.label), file = txt(labels?.product_label), sl = txt(labels?.store_label);
  const title = cat || file || c;
  return {
    title, code: c, codeShown: title !== c,
    store: s === "__single__" ? "Votre magasin" : sl ? (labels.store_label_unique === false ? `${sl} (${s})` : sl) : s,
    titleSource: cat ? "référentiel" : file ? "fichier de ventes" : "code",
  };
}
