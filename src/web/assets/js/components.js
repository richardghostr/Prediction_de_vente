// Composants d'interface de production (M06-L03, design system Pilotage). Fonctions pures qui rendent du HTML
// échappé : aucune donnée de l'utilisateur n'est insérée sans `esc`. Utilisés par la Synthèse, réutilisables
// par les autres vues à leurs lots. Les styles correspondants sont dans app.css (section « Composants L03 »).
import { esc, icon, LEVEL_ICON, LEVEL_LABEL, isExpert } from "./ui.js";

/** Variation signée avec flèche et texte. `sense` = sens favorable pour le métier : "up" (ventes), "down"
 *  (ruptures, retards) ou null (neutre : aucune couleur). La couleur n'est jamais le seul signal. */
export function variation(v, { sense = null, digits = 1, label = "" } = {}) {
  if (v == null || !Number.isFinite(v)) return "";
  const flat = Math.abs(v) < 0.005;
  const dir = flat ? "flat" : v > 0 ? "up" : "down";
  const tone = flat || !sense ? "neutral" : (dir === sense ? "favorable" : "defavorable");
  if (flat) return `<span class="var neutral">${icon("flat")}<span>stable</span></span>${label ? `<span class="var-l">${esc(label)}</span>` : ""}`;
  const txt = `${v > 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(digits).replace(".", ",")}\u00a0%`;
  const sr = tone === "favorable" ? " (évolution favorable)" : tone === "defavorable" ? " (évolution défavorable)" : "";
  return `<span class="var ${tone}">${icon(dir)}<span>${txt}</span><span class="sr-only">${sr}</span></span>${label ? `<span class="var-l">${esc(label)}</span>` : ""}`;
}

/** Ligne de situation : niveau (icône + libellé caché), titre, détail, action facultative (lien interne).
 *  `fold` (M06-L04, mode simple) : le détail reste accessible dans un élément repliable natif, jamais supprimé. */
export function statusItem({ level = "info", title, detail = "", expert = "", action = null, fold = false }) {
  return `<li class="st-item ${esc(level)}">
    <span class="st-ic">${icon(LEVEL_ICON[level] || "info")}</span>
    <div class="st-txt"><div class="st-t"><span class="sr-only">${LEVEL_LABEL[level] || ""} : </span>${esc(title)}</div>
      ${detail && fold ? `<details class="st-fold"><summary>Détail</summary><div class="st-d">${esc(detail)}</div></details>`
        : detail ? `<div class="st-d">${esc(detail)}</div>` : ""}
      ${expert && isExpert() ? `<div class="st-x mono">${esc(expert)}</div>` : ""}</div>
    ${action ? `<a class="st-a" href="${esc(action.href)}">${esc(action.label)}</a>` : ""}
  </li>`;
}

/** Cellule de la bande d'indicateurs. `value` est du HTML déjà construit avec des valeurs échappées. */
export function kpiCell({ label, value, meta = [], foot = "", state = "", id = "" }) {
  return `<div class="kc ${state}"${id ? ` data-kpi="${esc(id)}"` : ""}>
    <div class="kc-l">${esc(label)}</div>
    <div class="kc-v">${value}</div>
    ${meta.length ? `<div class="kc-m">${meta.filter(Boolean).map((m) => `<span>${esc(m)}</span>`).join("")}</div>` : ""}
    ${foot ? `<div class="kc-f">${foot}</div>` : ""}
  </div>`;
}

/** Cellule « action utile » à la place d'un indicateur non calculable (jamais une carte « — »). */
export function kpiAction({ label, reason, action = null, id = "" }) {
  return `<div class="kc kc-act"${id ? ` data-kpi="${esc(id)}"` : ""}>
    <div class="kc-l">${esc(label)}</div>
    <div class="kc-r">${esc(reason)}</div>
    ${action ? `<a class="kc-link" href="${esc(action.href)}">${esc(action.label)}</a>` : ""}
  </div>`;
}

/** En-tête de section sobre : titre, ligne de description, contrôles à droite. */
export function sectionHead(title, sub = "", controls = "", level = 2) {
  return `<div class="sec-head"><div class="sec-t"><h${level}>${esc(title)}</h${level}>${sub ? `<p class="sec-sub">${sub}</p>` : ""}</div>
    ${controls ? `<div class="sec-c">${controls}</div>` : ""}</div>`;
}

/** Bascule Graphique / Tableau (même information, deux formes ; le tableau est l'alternative accessible). */
export function viewToggle(name, current = "chart") {
  return `<div class="seg" role="group" aria-label="Forme d'affichage">
    <button type="button" class="${current === "chart" ? "on" : ""}" data-${name}="chart" aria-pressed="${current === "chart"}">Graphique</button>
    <button type="button" class="${current === "table" ? "on" : ""}" data-${name}="table" aria-pressed="${current === "table"}">Tableau</button></div>`;
}
