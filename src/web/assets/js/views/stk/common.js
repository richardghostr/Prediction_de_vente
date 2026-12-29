// M06-L05 : éléments communs de l'espace Approvisionner (repris de M05-L09/L10, sans changement de règle).
// Tout chiffre vient du serveur ; une valeur inconnue s'affiche « inconnue » avec son motif, jamais 0 ; aucune somme
// d'unités ni de devises ; un relevé réel n'est jamais confondu avec une projection.
import { date, dateTime, esc, num } from "../../ui.js";
import { LEVELS } from "../../motifs.js";

export const TABLE_LABEL = {
  stock_snapshot: "Relevé de stock", lead_time: "Délai fournisseur", purchase_order_line: "Commande fournisseur",
  receipt: "Réception", order_constraint: "Contrainte de commande", item_setting: "Réglage d'article",
  calendar: "Calendrier", cost: "Coût", perishability: "Péremption (lots)", promotion: "Promotion annoncée",
};

// L10-C §9 : unités en clair et accordées ; une unité inconnue est reprise telle quelle, jamais convertie.
const UNIT_WORDS = { piece: ["pièce", "pièces"], "pièce": ["pièce", "pièces"], pieces: ["pièce", "pièces"],
  unite: ["unité", "unités"], "unité": ["unité", "unités"], carton: ["carton", "cartons"], colis: ["colis", "colis"],
  lot: ["lot", "lots"], sachet: ["sachet", "sachets"], bouteille: ["bouteille", "bouteilles"], kg: ["kg", "kg"],
  g: ["g", "g"], l: ["L", "L"], litre: ["litre", "litres"], ml: ["mL", "mL"] };
export const unitWord = (v, unit) => { const w = UNIT_WORDS[String(unit).trim().toLowerCase()]; return w ? (Math.abs(v) >= 2 ? w[1] : w[0]) : String(unit); };
export const isNum = (v) => typeof v === "number" && Number.isFinite(v);
export const qty = (v, unit) => !isNum(v) ? '<span class="muted">inconnue</span>'
  : `<span class="num">${num(v)}</span>${unit ? `\u00a0<span class="muted">${esc(unitWord(v, unit))}</span>` : ""}`;
export const qtyText = (v, unit) => (!isNum(v) ? "inconnue" : `${num(v)}${unit ? `\u00a0${unitWord(v, unit)}` : ""}`);
export const qtyWhy = (qn, f, unit) => isNum(qn?.[f]) ? qty(qn[f], unit)
  : `<span class="muted">inconnue</span>${qn?.unknown?.[f] ? ` <span class="xs muted">— ${esc(qn.unknown[f])}</span>` : ""}`;
export const plur = (v, w) => `${num(v, Number.isInteger(v) ? 0 : 1)} ${w}${Math.abs(v) >= 2 ? "s" : ""}`;

export function admissibleHtml(qn, unit) {
  const uniq = [...new Set([qn.admissible_down, qn.admissible_up].filter(isNum))];
  const step = isNum(qn.step) ? ` <span class="xs muted">(par multiples de ${num(qn.step)})</span>`
    : ` <span class="xs muted">— ${esc(qn.unknown?.step || "pas de commande inconnu")}</span>`;
  if (!uniq.length) return `<span class="muted">non déterminées</span>${step}`;
  return uniq.map((x) => qty(x, unit)).join(" ou ") + step;
}

const LEAD_SOURCE = { declare: "déclaré", mesure: "mesuré sur vos commandes", hypothese: "hypothèse", scenarios_declares: "scénarios déclarés" };
export function leadText(p) {
  if (!p) return "délai inconnu";
  if (isNum(p.lead_days)) return `délai de livraison retenu : ${plur(p.lead_days, "jour")}${p.lead_source ? ` (${esc(LEAD_SOURCE[p.lead_source] || p.lead_source)})` : ""}`;
  if (Array.isArray(p.lead_days_values) && p.lead_days_values.length) return `délais possibles : ${p.lead_days_values.map((x) => plur(x, "jour")).join(", ")} (${esc(LEAD_SOURCE[p.lead_source] || "plusieurs délais, source non précisée")})`;
  return esc(p.lead_unknown || "délai inconnu");
}

// L10-B : promotions annoncées (déclarées, connues à la date de décision) ; jamais déduites, jamais chiffrées
export function promoHtml(r, c) {
  const p = r.promotions;
  const late = p?.announced_after_decision || [];
  const lateHtml = late.length ? `<details open data-promotions-late><summary>Promotions annoncées après la date de décision (${late.length})</summary><ul class="small">${late.map((x) => `<li><b>${esc(x.description || x.promotion_id)}</b> : du ${date(x.start_date)} au ${date(x.end_date)}${x.active ? "" : " — <i>annulée</i>"}<span class="xs muted"> · connue le ${dateTime(x.known_at)}</span></li>`).join("")}</ul><p class="small">${esc(p.after_decision_note)}</p></details>` : "";
  if (!p || !p.declared?.length) return lateHtml;
  const rows = p.declared.map((x) => `<li><b>${esc(x.description || x.promotion_id)}</b> : du ${date(x.start_date)} au ${date(x.end_date)} (${esc(x.scope)})${x.active ? "" : " — <i>annulée, sans effet</i>"}${x.overlaps_closure ? " — chevauche une fermeture déclarée" : ""}<span class="xs muted"> · connue le ${dateTime(x.known_at)}</span></li>`).join("");
  const active = p.declared.some((x) => x.active);
  const nActive = p.declared.filter((x) => x.active).length;
  // L10-BIS §7 : six situations distinctes, jamais une optimisation de l'effet des promotions
  const status = `<dl class="dl small" data-promo-status>
      <dt>Annoncées et connues au moment de la décision</dt><dd>${num(nActive, 0)}${p.declared.length > nActive ? ` (et ${num(p.declared.length - nActive, 0)} annulée(s))` : ""}</dd>
      <dt>Détectées dans les ventes</dt><dd>jamais : aucune promotion n'est déduite d'un pic de ventes</dd>
      <dt>Utilisées par la prévision</dt><dd>aucune : la prévision suppose des ventes sans promotion</dd>
      <dt>Signalées seulement</dt><dd>${active ? "oui : affichées ici et dans les priorités" : "aucune promotion active"}</dd>
      <dt>Lues par le modèle</dt><dd>${p.model_reads_promotions === true ? "le modèle sait lire un plan, mais aucun ne lui est transmis" : p.model_reads_promotions === false ? "non : le modèle ignore les promotions" : "selon les modèles combinés ; aucun plan ne leur est transmis"}</dd>
      <dt>Effet sur la quantité</dt><dd>non évalué : aucune quantité n'est ajustée pour une promotion</dd></dl>`;
  return `<details open data-promotions><summary>Promotions annoncées (${p.declared.length})</summary><ul class="small">${rows}</ul>${status}
    ${active ? `<p class="small"><b>Non prise en compte par la prévision :</b> la quantité suppose des ventes sans promotion. Aucun effet de promotion n'est estimé ; une quantité supplémentaire reste votre décision.</p>` : ""}
    ${c.expert ? `<p class="xs muted">Scénario de prévision : ${esc(p.forecast_scenario)} · modèle : ${esc(p.model || "inconnu")} (${p.model_reads_promotions === true ? "sait lire un plan, non transmis : étalonnage sans plan" : p.model_reads_promotions === false ? "ne lit pas les promotions" : "selon ses membres"}) · ${esc(p.limit)}</p>` : ""}</details>${lateHtml}`;
}

export const levelBadge = (lv) => lv && LEVELS[lv]
  ? `<span class="badge ${LEVELS[lv].cls}" title="${esc(LEVELS[lv].text)}">${esc(LEVELS[lv].short)}</span>`
  : '<span class="badge info" title="Recommandation non calculée">—</span>';
export const indisponible = (motif) => `<span class="muted" title="${esc(motif || "")}">indisponible</span>`;

/** Motif publié par le serveur (catalogue M05) : texte métier, information manquante, action suivante. */
export const reasonHtml = (c) => (x) => `<div class="alert ${x.level === "C" ? "serious" : "warning"}" style="margin:6px 0"><div>
  <div class="t">${esc(x.text)}</div>
  ${x.missing ? `<div class="small">Information manquante : ${esc(x.missing)}</div>` : ""}
  ${x.action ? `<div class="small">Action suivante : ${esc(x.action)}${c.canWrite ? ` · <a href="${c.href("stocks", { tab: "preparation" })}">compléter</a>` : ""}</div>` : ""}
  <div class="xs muted">Compléter rend le calcul possible ; cela ne garantit pas une proposition A.${c.expert && x.code ? ` <span class="mono">${esc(x.code)}</span>` : ""}</div></div></div>`;

/** Paramètres d'URL propres (valeurs vides et défauts retirés). */
export const clean = (o) => Object.fromEntries(Object.entries(o).filter(([k, v]) => v !== "" && v != null && !(k === "page" && (v === 1 || v === "1")) && !(k === "sort" && v === "attention")));
