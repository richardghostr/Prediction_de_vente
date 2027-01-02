// M06-L10-F : filtres descriptifs par classification (référentiel produits actif) pour Prévisions et Stocks.
// Filtre d'AFFICHAGE : le serveur restreint la population complète avant pagination ; aucune prévision, aucun seuil,
// aucune recommandation ne change. « Non classé » (code absent du référentiel ou niveau vide) reste sélectionnable.
// Module pur (testé par `tests/web/class_filter.test.mjs`) : les formateurs de `ui.js` sont passés par l'appelant.

export const CLASS_DIMS = ["department", "aisle", "family", "category", "brand"];
export const UNCLASSIFIED = "__non_classe__";
export const valueText = (v) => (v === UNCLASSIFIED ? "Non classé" : v);

/** Filtres présents dans l'URL (une valeur par dimension). */
export function readCls(params = {}) {
  const out = {};
  for (const d of CLASS_DIMS) if (params[d]) out[d] = params[d];
  return out;
}

/** Barre de filtres. `facets` = réponse `classification_facets` ; `applied` = réponse `classification` (ou null). */
export function barHtml(facets, cls, applied, { unit = "séries", id = "cls", fmt, open = true }) {
  const { esc, num, plural } = fmt;
  const dims = Object.entries(facets?.dimensions || {});
  // M06-L10-D : sans niveau de classification disponible, la barre le DIT au lieu de disparaître (impasse muette)
  if (!dims.length && !Object.keys(cls).length) {
    return `<p class="small muted cls-scope">${facets?.catalog_version
      ? "Le référentiel produits publié ne renseigne ni rayon, ni famille, ni catégorie, ni marque : aucun filtre par classification."
      : "Aucun référentiel produits publié : les filtres par rayon, famille, catégorie ou marque ne sont pas disponibles (voir Référentiel produits)."}</p>`;
  }
  const sel = ([d, f]) => {
    const cur = cls[d] || "";
    const known = f.values.some((v) => v.value === cur);
    return `<label class="small">${esc(f.label)}<select class="select" data-cls="${d}"><option value="">Tous</option>
      ${cur && !known ? `<option value="${esc(cur)}" selected>${esc(valueText(cur))} (absent de la version active)</option>` : ""}
      ${f.values.map((v) => `<option value="${esc(v.value)}" ${v.value === cur ? "selected" : ""}>${esc(valueText(v.value))} (${plural(v.count, "produit", "produits")})</option>`).join("")}
      </select></label>`;
  };
  const scope = applied
    ? `${plural(applied.kept ?? applied.kept_series, unit.replace(/s$/, ""), unit)} sur ${num(applied.population ?? applied.population_series, 0)} · ${
      applied.filters.map((f) => `${esc(f.label)} : ${esc(f.value_text)}`).join(" · ")}`
    : "Aucun filtre de classification.";
  const ver = facets?.catalog_version ? "" : ' <span class="muted">Aucun référentiel publié : tous les produits sont « Non classé ».</span>';
  // M06-L10-BIS (lot E) : les listes sont regroupées dans un panneau repliable (replié par défaut sur petit écran),
  // le nombre de filtres actifs reste visible dans son titre, la réinitialisation et le périmètre restent hors du panneau.
  const n = Object.keys(cls).length;
  return `<details class="cls-panel" data-cls-panel ${open ? "open" : ""}>
      <summary class="small">Classification${n ? ` <span class="cls-n">${plural(n, "filtre actif", "filtres actifs")}</span>` : ""}</summary>
      <div class="cls-bar" id="${id}" role="group" aria-label="Filtrer par classification">${dims.map(sel).join("")}</div>
    </details>
    <div class="cls-foot"><p class="small muted cls-scope" role="status">${scope}${ver}</p>
      ${n ? `<button type="button" class="btn ghost sm" data-cls-reset>Retirer les filtres</button>` : ""}</div>
`;
}

/** Branche la barre : chaque choix devient un paramètre d'URL (retour arrière, lien direct, rechargement). */
export function wireBar(root, c) {
  root.querySelectorAll("[data-cls]").forEach((s) => s.addEventListener("change", () =>
    c.setParams({ [s.dataset.cls]: s.value || undefined, page: undefined })));
  root.querySelector("[data-cls-reset]")?.addEventListener("click", () =>
    c.setParams(Object.fromEntries(CLASS_DIMS.map((d) => [d, undefined]))));
}
