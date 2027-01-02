// M06-L09-BIS (F) : intégration DESCRIPTIVE du référentiel produits dans Prévoir et Approvisionner. Après le rendu d'un
// tableau, les codes produits visibles (≤ 500) sont décrits par leur libellé et leur classification (rayon, famille,
// marque) lus dans la version ACTIVE du référentiel. Rien d'autre ne change : ni prévision, ni intervalle, ni seuil,
// ni recommandation, ni ordre des lignes. Référentiel absent ou illisible : aucune mention (le code reste affiché).
import { api } from "./api.js";
import { esc } from "./ui.js";
import { makeLabelCache } from "./label_cache.js";

// `${espace}|${code}` → description ; 60 s, entrées expirées retirées, taille bornée (UX-118)
const cache = makeLabelCache();

const SHOWN = ["aisle", "family", "brand"];

/** Texte court « Libellé · Rayon › Famille · Marque » (niveaux renseignés seulement). */
export function describe(item) {
  if (!item) return "";
  const path = ["department", "aisle", "family", "subfamily", "category"].filter((d) => SHOWN.includes(d) && item[d]).map((d) => item[d]);
  return [item.label, path.join(" › "), item.brand].filter(Boolean).join(" · ");
}

/** Classification seule « Rayon › Famille · Marque » (sans le libellé). */
export function classPath(item) {
  if (!item) return "";
  const path = ["aisle", "family"].filter((d) => item[d]).map((d) => item[d]);
  return [path.join(" › "), item.brand].filter(Boolean).join(" · ");
}

/**
 * Décrit les lignes `rowSel` de `root` : `codeOf(tr)` donne le code produit ; `cellOf(tr)` la cellule où ajouter la
 * description. Idempotent (une ligne déjà décrite n'est pas retouchée).
 */
export async function decorate(root, space, { rowSel, codeOf, cellOf, render }) {
  if (!root || !space) return;
  const rows = [...root.querySelectorAll(rowSel)].filter((tr) => !tr.dataset.catDone);
  if (!rows.length) return;
  const now = Date.now();
  cache.prune(now);
  const codes = [...new Set(rows.map(codeOf).filter(Boolean))];
  const missing = codes.filter((c) => !cache.fresh(`${space}|${c}`, now)).slice(0, 500);
  if (missing.length) {
    try {
      const r = await api.catalog.lookup(space, missing);
      for (const c of missing) cache.set(`${space}|${c}`, r?.version ? (r.items?.[c] || null) : null, now);
    } catch { return; }                // description facultative : le tableau reste intact
  }
  for (const tr of rows) {
    const item = cache.item(`${space}|${codeOf(tr)}`);
    tr.dataset.catDone = "1";
    if (render) { if (item) render(tr, item); continue; }     // M06-L10-BIS : présentation propre à l'appelant
    const text = describe(item);
    const cell = cellOf(tr);
    if (text && cell && !cell.querySelector(".cat-desc")) cell.insertAdjacentHTML("beforeend", `<span class="cat-desc xs muted">${esc(text)}</span>`);
  }
}
