// Utilitaires d'interface : échappement, icônes, formats français, toasts,
// tiroir, fenêtre modale, mini-courbes, badges d'état.
import { describeError, sanitize } from "./errors.js";
import { unavailableText } from "./capabilities.js";

export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/** Nom affiché d'un magasin : le magasin implicite d'une entreprise sans colonne magasin (identifiant
 *  réservé `__single__`, décision D01) n'est jamais montré sous sa forme technique. */
export const storeName = (s) => (s === "__single__" ? "Votre magasin" : String(s ?? ""));
/** Clé de série « magasin / produit » affichée : le magasin implicite disparaît. */
export const seriesLabel = (k) => String(k ?? "").replace(/^__single__ \/ /, "");

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

// ---------------------------------------------------------------- Icônes
const P = {
  dashboard: '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
  forecast: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 6-7"/><path d="M16 7h4v4"/>',
  data: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
  models: '<path d="M12 2l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
  download: '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/>',
  upload: '<path d="M12 21V9"/><path d="M7 14l5-5 5 5"/><path d="M5 3h14"/>',
  refresh: '<path d="M20 11a8 8 0 1 0-2.3 5.7"/><path d="M20 4v7h-7"/>',
  chevron: '<path d="M6 9l6 6 6-6"/>',
  right: '<path d="M9 6l6 6-6 6"/>',
  left: '<path d="M15 6l-6 6 6 6"/>',
  x: '<path d="M18 6L6 18"/><path d="M6 6l12 12"/>',
  plus: '<path d="M12 5v14"/><path d="M5 12h14"/>',
  check: '<path d="M20 6L9 17l-5-5"/>',
  warning: '<path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
  critical: '<polygon points="7.9 2 16.1 2 22 7.9 22 16.1 16.1 22 7.9 22 2 16.1 2 7.9"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
  good: '<circle cx="12" cy="12" r="10"/><path d="M8 12l3 3 5-6"/>',
  up: '<path d="M12 19V5"/><path d="M5 12l7-7 7 7"/>',
  down: '<path d="M12 5v14"/><path d="M19 12l-7 7-7-7"/>',
  flat: '<path d="M5 12h14"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  play: '<polygon points="6 4 20 12 6 20 6 4"/>',
  calendar: '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
  store: '<path d="M3 9l1.5-5h15L21 9"/><path d="M3 9h18v2a3 3 0 0 1-6 0 3 3 0 0 1-6 0 3 3 0 0 1-6 0z"/><path d="M5 13v8h14v-8"/>',
  box: '<path d="M21 8l-9-5-9 5 9 5 9-5z"/><path d="M3 8v8l9 5 9-5V8"/><path d="M12 13v8"/>',
  spark: '<path d="M12 3l1.9 5.6L19.5 10l-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.4L12 3z"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
  shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
  target: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  coins: '<circle cx="9" cy="9" r="6"/><path d="M15.5 9.5A6 6 0 1 1 9.5 15.5"/>',
  layers: '<path d="M12 2l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/>',
  table: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16"/>',
  chart: '<path d="M3 3v18h18"/><rect x="7" y="12" width="3" height="5"/><rect x="12" y="8" width="3" height="9"/><rect x="17" y="5" width="3" height="12"/>',
  keyboard: '<rect x="2" y="6" width="20" height="12" rx="2"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 14h10"/>',
  undo: '<path d="M9 14L4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
  logout: '<path d="M10 17l5-5-5-5"/><path d="M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/>',
  logo: '<path d="M4 17l5-5 4 3 7-7"/><path d="M15 8h5v5"/>',
};
/** Symbole Horizon (M06-L02, direction « Pilotage ») : décoratif, le nom est toujours écrit à côté. */
export const brandMark = (cls = "") => `<svg class="brand-symbol ${cls}" viewBox="0 0 52 48" aria-hidden="true" focusable="false">
  <path fill="#18aa97" d="M2 32V13L14 6V25Z"/><path fill="#70ddc9" d="M2 36L25 22L37 29L14 43Z"/>
  <path fill="#117e77" d="M14 43V29L25 22L37 29Z"/><path fill="#18aa97" d="M38 43V24L50 17V36Z"/>
  <path fill="#70ddc9" d="M15 19L38 5L50 12L27 26Z"/><path fill="#31bbab" d="M15 19L38 5V19L27 26Z"/></svg>`;
export const icon = (name, cls = "") =>
  `<svg class="i ${cls}" viewBox="0 0 24 24" aria-hidden="true">${P[name] || ""}</svg>`;

// ---------------------------------------------------------------- Formats
const nf = (d) => new Intl.NumberFormat("fr-FR", { maximumFractionDigits: d, minimumFractionDigits: 0 });
const NF0 = nf(0), NF1 = nf(1);
export const num = (v, d) => {
  // L10-A : jamais « NaN », « Infinity » ni un objet formaté comme un nombre ; texte numérique accepté
  if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) v = Number(v);
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  return (d != null ? nf(d) : a >= 100 ? NF0 : NF1).format(v).replace(/\u202f/g, "\u00a0");   // M06-L10-BIS : milliers lisibles
};
export const compact = (v) => v == null ? "—" :
  new Intl.NumberFormat("fr-FR", { notation: "compact", maximumFractionDigits: 1 }).format(v);
// M04-L10 (ML-38) : la devise vient des données, jamais l'euro supposé. M06-L08 (D-M06-79) : une devise absente est
// ANNONCÉE en toutes lettres (« devise non précisée »), plus par le signe générique « ¤ » qui passait pour une devise.
/** Montant en deux parties : `value` (nombre, avec symbole si la devise est un code ISO reconnu), `note` (texte à
 *  afficher à côté quand la devise est absente ; vide sinon). Une devise écrite autrement qu'en code ISO reste écrite
 *  telle quelle, jamais convertie. */
export const moneyParts = (v, compactForm = false, cur = null) => {
  if (v == null) return { value: "—", note: "" };
  const opts = { maximumFractionDigits: compactForm ? 1 : 0, notation: compactForm ? "compact" : "standard" };
  const c = cur == null ? "" : String(cur).trim();
  if (/^[A-Za-z]{3}$/.test(c)) {
    // D-M06-40 : espace insécable normale avant le symbole ; M06-L10-BIS : et entre les milliers
    try { return { value: new Intl.NumberFormat("fr-FR", { ...opts, style: "currency", currency: c.toUpperCase() }).format(v).replace(/\u202f/g, "\u00a0"), note: "" }; } catch { /* code non reconnu */ }
  }
  const n = new Intl.NumberFormat("fr-FR", opts).format(v).replace(/\u202f/g, "\u00a0");
  return c ? { value: `${n}\u00a0${c}`, note: "" } : { value: n, note: "devise non précisée" };
};
export const money = (v, compactForm = false, cur = null) => {
  const p = moneyParts(v, compactForm, cur);
  return p.note ? `${p.value} (${p.note})` : p.value;
};
// D-M06-40 : espace insécable normale avant « % » (l'espace fine d'Intl disparaît en gras avec Inter)
export const pct = (v, d = 1) => v == null ? "—" :
  new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: d, minimumFractionDigits: 0 }).format(v).replace("\u202f%", "\u00a0%");
export const spct = (v, d = 1) => v == null ? "—" : (v > 0 ? "+" : v < 0 ? "−" : "") + pct(Math.abs(v), d);
const DF = new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "short", year: "numeric" });
const DFS = new Intl.DateTimeFormat("fr-FR", { day: "numeric", month: "short" });
const DFW = new Intl.DateTimeFormat("fr-FR", { weekday: "short", day: "numeric", month: "short" });
const parse = (s) => (s instanceof Date ? s : new Date(String(s).slice(0, 10) + "T00:00:00"));
export const date = (s) => s ? DF.format(parse(s)) : "—";
export const dateShort = (s) => s ? DFS.format(parse(s)) : "—";
export const dateWeek = (s) => s ? DFW.format(parse(s)) : "—";
export const dateTime = (s) => s ? new Intl.DateTimeFormat("fr-FR", { dateStyle: "medium", timeStyle: "short" }).format(new Date(s)) : "—";
export const ago = (s) => {
  if (!s) return "—";
  const m = Math.round((Date.now() - new Date(s).getTime()) / 60000);
  if (m < 1) return "à l'instant";
  if (m < 60) return `il y a ${m} min`;
  const h = Math.round(m / 60);
  if (h < 24) return `il y a ${h} h`;
  return `il y a ${Math.round(h / 24)} j`;
};
export const duration = (sec) => {
  if (sec == null) return "—";
  sec = Math.round(sec);
  if (sec < 60) return `${sec} s`;
  const m = Math.floor(sec / 60), s = sec % 60;
  if (m < 60) return `${m} min ${String(s).padStart(2, "0")}`;
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")}`;
};
export const plural = (n, one, many) => `${num(n, 0)} ${n > 1 ? many : one}`;

// ---------------------------------------------------------------- Composants
export const delta = (v, d = 1) => {
  if (v == null) return `<span class="delta">—</span>`;
  const ic = Math.abs(v) < 0.005 ? "flat" : v > 0 ? "up" : "down";
  return `<span class="delta">${icon(ic)}${spct(v, d)}</span>`;
};

export const RELIA = {
  bonne: { cls: "good", icon: "good", label: "Bonne" },
  moyenne: { cls: "warning", icon: "warning", label: "Moyenne" },
  faible: { cls: "critical", icon: "critical", label: "Faible" },
  insuffisante: { cls: "critical", icon: "critical", label: "Insuffisante" },
  inconnue: { cls: "info", icon: "info", label: "Inconnue" },
};
export const reliaBadge = (r, title = "") => {
  const x = RELIA[r] || RELIA.inconnue;
  return `<span class="badge ${x.cls}" title="${esc(title)}">${icon(x.icon)}${x.label}</span>`;
};
// Profil de demande (classé sur l'historique d'apprentissage) : comment lire la prévision.
export const PROFILE = {
  smooth: { label: "Régulier", cls: "good", text: "Se vend presque tous les jours, en quantités assez stables : la prévision jour par jour est utilisable." },
  erratic: { label: "Variable", cls: "warning", text: "Se vend presque tous les jours, mais en quantités très variables : fiez-vous plutôt au total de la semaine." },
  intermittent: { label: "Intermittent", cls: "warning", text: "Ne se vend pas tous les jours : le jour exact d'une vente est imprévisible, le total de la semaine l'est beaucoup moins." },
  lumpy: { label: "Rare, gros volumes", cls: "critical", text: "Se vend rarement, parfois en grosses quantités (commandes) : raisonnez à la semaine ; la fourchette haute aide à juger le risque, elle ne fixe pas une quantité à commander." },
  sparse: { label: "Trop peu de ventes", cls: "info", text: "Trop peu de ventes dans l'historique pour juger de sa régularité." },
  new: { label: "Nouveau", cls: "info", text: "Absent de l'historique utilisé pour apprendre : prévision fondée sur peu de données." },
};
export const PROFILE_EXPERT = {
  smooth: "ADI < 1,32 et CV² < 0,49", erratic: "ADI < 1,32 et CV² ≥ 0,49", intermittent: "ADI ≥ 1,32 et CV² < 0,49",
  lumpy: "ADI ≥ 1,32 et CV² ≥ 0,49", sparse: "moins de 5 jours de vente au train", new: "série absente du train",
};
export const profileBadge = (p, expert = false) => {
  const x = PROFILE[p];
  if (!x) return "";
  return `<span class="badge ${x.cls}" title="${esc(x.text + (expert ? ` (${PROFILE_EXPERT[p]}, classement Syntetos-Boylan)` : ""))}">${x.label}</span>`;
};
export const LEVEL_ICON = { warning: "warning", serious: "warning", critical: "critical", info: "info", good: "good" };
export const LEVEL_LABEL = { warning: "Attention", serious: "Important", critical: "Critique", info: "Info", good: "OK" };

export const alertItem = (a) => `
  <div class="alert ${esc(a.level)}">
    <span class="ic">${icon(LEVEL_ICON[a.level] || "info")}</span>
    <div><div class="t"><span class="sr-only">${LEVEL_LABEL[a.level] || ""} : </span>${esc(a.title)}</div>
    <div class="d">${esc(a.detail)}</div>${a.expert && isExpert() ? `<div class="mono xs muted" style="margin-top:2px">${esc(a.expert)}</div>` : ""}</div>
  </div>`;

// `level` : 1 quand l'état vide est le contenu principal de la vue (erreur, échec) — M06-L01, UX-07
export const empty = ({ ic = "info", title, text = "", action = "", level = 2 }) => `
  <div class="empty"><div class="ill">${icon(ic, "xl")}</div><h${level}>${esc(title)}</h${level}>
  ${text ? `<p>${text}</p>` : ""}${action}</div>`;

export const skeleton = (rows = 3) => `
  <div class="kpis">${'<div class="card kpi"><div class="skel" style="height:14px;width:50%"></div><div class="skel" style="height:30px;width:70%;margin-top:12px"></div><div class="skel" style="height:12px;width:40%;margin-top:12px"></div></div>'.repeat(4)}</div>
  ${'<div class="card" style="margin-bottom:16px;padding:18px"><div class="skel" style="height:16px;width:30%"></div><div class="skel" style="height:240px;margin-top:16px"></div></div>'.repeat(rows > 1 ? 1 : 0)}`;

export const errorBox = (e, retry = true) => `
  <div class="card">${empty({ ic: "critical", title: "Impossible de charger cette vue",
    text: esc(e?.message || e), action: retry ? `<button class="btn" data-action="reload">${icon("refresh")}Réessayer</button>` : "" })}</div>`;

/** Mini-courbe SVG : historique (série 1) puis prévision (série 2). */
export function sparkline(hist = [], fc = [], w = 120, h = 30) {
  const all = [...hist, ...fc].filter((v) => v != null);
  if (!all.length) return `<svg width="${w}" height="${h}"></svg>`;
  const max = Math.max(...all, 1e-9), min = Math.min(0, ...all), n = hist.length + fc.length;
  const x = (i) => (n <= 1 ? 0 : (i / (n - 1)) * (w - 4)) + 2;
  const y = (v) => h - 3 - ((v - min) / (max - min || 1)) * (h - 6);
  const path = (arr, off) => {
    let d = "", pen = false;
    arr.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(i + off).toFixed(1)},${y(v).toFixed(1)}`; pen = true;
    });
    return d;
  };
  const lastH = [...hist].reverse().find((v) => v != null);
  const join = hist.length && fc.length && lastH != null && fc[0] != null
    ? `<path d="M${x(hist.length - 1).toFixed(1)},${y(lastH).toFixed(1)}L${x(hist.length).toFixed(1)},${y(fc[0]).toFixed(1)}" stroke="var(--series-2)" stroke-width="1.5" fill="none" stroke-dasharray="2 2"/>` : "";
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true">
    <path d="${path(hist, 0)}" stroke="var(--series-1)" stroke-width="1.5" fill="none" stroke-linejoin="round"/>${join}
    <path d="${path(fc, hist.length)}" stroke="var(--series-2)" stroke-width="1.75" fill="none" stroke-linejoin="round"/></svg>`;
}

// ---------------------------------------------------------------- Toasts
export function toast(title, detail = "", ms = 4200, kind = "info") {
  const box = document.getElementById("toasts");
  const t = document.createElement("div");
  t.className = "toast" + (kind === "critical" ? " critical" : "");
  if (kind === "critical") t.setAttribute("role", "alert");
  t.innerHTML = `${icon(kind)}<div><div class="strong">${esc(title)}</div>${detail ? `<div class="d">${esc(detail)}</div>` : ""}</div>`;
  box.appendChild(t);
  setTimeout(() => t.remove(), ms);
}

// ---------------------------------------------------------------- Erreurs

/** Une erreur expliquée selon le mode : `{title, text, todo, tech}`.
 *  Simple : ce qui s'est passé et quoi faire, sans jargon. Expert : statut HTTP, code, message brut du serveur.
 *  `what` : l'action en cours, à l'infinitif (« déposer vos fichiers »). */
export function explainError(e, what = "faire cette opération", expert = isExpert()) {
  // M06-L01 (UX-07) : présentation centralisée (errors.js) ; seuls les cas propres à l'import restent ici
  const st = e?.status ?? -1, code = e?.code;
  const x = describeError(e, { what, expert });
  if (expert) return { title: `Échec : ${what}`, text: sanitize(e?.message ?? e), todo: "", tech: x.detail };
  if (code === "no_sales") {
    return { title: "Nous n'avons pas trouvé vos ventes dans ces fichiers",
      text: "Pour prévoir, il faut au moins un fichier où chaque ligne donne une date, un produit et une quantité vendue. Aucun de ceux-ci ne ressemble à cela.",
      todo: "Si l'un d'eux contient bien vos ventes, indiquez-le ci-dessous (« Ce que c'est » → « Ventes »). Sinon, déposez les exports de ventes de votre caisse.", tech: "" };
  }
  if (st === 404 && /\/(uploads?|imports?)(\/|\?|$)/.test(e?.path || "")) {
    return { title: "Ce dépôt a expiré", text: "Les fichiers déposés ne sont gardés que 24 heures tant qu'ils ne sont pas importés.",
      todo: "Déposez vos fichiers à nouveau.", tech: "" };
  }
  return { title: x.title, text: [x.explain, x.consequence].filter(Boolean).join(" "), todo: x.action, tech: "" };
}

/** Bouton d'export proposé seulement si le rôle le permet (`c.can`, capabilities.js) ; sinon, l'explication.
 *  Le serveur reste seul juge (403) : masquer un bouton n'est pas une protection (M06-L01, UX-02). */
export function exportButton(c, url, name, label = "Exporter CSV") {
  if (c.can?.export) {
    return `<button type="button" class="btn" data-action="export" data-url="${esc(url)}" data-name="${esc(name)}">${icon("download")}${esc(label)}</button>`;
  }
  return `<span class="small muted export-off" style="max-width:300px">${icon("shield")} ${esc(unavailableText("export", c.can))}</span>`;
}

/** Carte d'erreur persistante (reste affichée jusqu'à la prochaine action), rédigée selon le mode. */
export function errorCard(e, what, { extra = "", expert = isExpert() } = {}) {
  const x = explainError(e, what, expert);
  return `<div class="card err-card" role="alert" style="margin-bottom:16px"><div class="card-body row" style="align-items:flex-start;gap:12px">
    <span class="ic" style="color:var(--critical-ink)">${icon("critical", "lg")}</span>
    <div class="stack tight" style="min-width:0;flex:1">
      <div class="strong">${esc(x.title)}</div>
      ${x.text ? `<div class="small" style="color:var(--ink-2)${expert ? ";white-space:pre-wrap" : ""}">${esc(x.text)}</div>` : ""}
      ${x.todo ? `<div class="small"><span class="strong">Que faire ?</span> ${esc(x.todo)}</div>` : ""}
      ${x.tech ? `<div class="mono xs muted">${esc(x.tech)}</div>` : ""}
      ${extra}
    </div></div></div>`;
}

/** Toast d'erreur rédigé selon le mode. */
export function toastError(e, what) {
  if (e?.aborted) return;          // M06-L02 : lecture annulée par un changement de page, jamais une panne
  const x = explainError(e, what);
  toast(x.title, [x.text, x.todo, x.tech].filter(Boolean).join(" "), 10000, "critical");
}

// ---------------------------------------------------------------- Couches (tiroir, modale)
let layer = null;
/** Ferme la couche ouverte ; `replaced` : fermée pour en ouvrir une autre (pas de rappel). */
export function closeLayer(replaced = false) {
  if (!layer) return;
  const { ov, panel, onClose, prevFocus } = layer;
  layer = null;
  ov.classList.remove("open"); panel.classList.remove("open");
  setTimeout(() => { ov.remove(); panel.remove(); }, replaced ? 0 : 220);
  if (replaced) return;
  onClose?.();
  prevFocus?.focus?.();
}
function openLayer(cls, html, onClose) {
  closeLayer(true);
  const ov = document.createElement("div");
  ov.className = "overlay";
  const panel = document.createElement("div");
  panel.className = cls;
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-modal", "true");
  panel.innerHTML = html;
  document.body.append(ov, panel);
  ov.addEventListener("click", () => closeLayer());
  panel.addEventListener("click", (e) => { if (e.target.closest("[data-close]")) closeLayer(); });
  // M03-L10 (accessibilité) : le focus clavier reste dans la fenêtre tant qu'elle est ouverte
  panel.addEventListener("keydown", (e) => {
    if (e.key !== "Tab") return;
    const items = [...panel.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]):not([type=hidden]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])')]
      .filter((x) => x.offsetParent !== null);
    if (!items.length) { e.preventDefault(); return; }
    const first = items[0], last = items[items.length - 1];
    if (e.shiftKey && (document.activeElement === first || !panel.contains(document.activeElement))) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && (document.activeElement === last || !panel.contains(document.activeElement))) { e.preventDefault(); first.focus(); }
  });
  // M06-L04 (UX-12) : nom de la fenêtre = son titre ; focus placé dans la fenêtre si l'appelant ne l'a pas fait
  const title = panel.querySelector("h1, h2, h3");
  if (title && !panel.hasAttribute("aria-label") && !panel.hasAttribute("aria-labelledby")) {
    title.id ||= `layer-t-${Date.now()}`;
    panel.setAttribute("aria-labelledby", title.id);
  }
  panel.tabIndex = -1;
  layer = { ov, panel, onClose, prevFocus: document.activeElement };
  requestAnimationFrame(() => {
    ov.classList.add("open"); panel.classList.add("open");
    if (layer?.panel === panel && !panel.contains(document.activeElement)) panel.focus({ preventScroll: true });
  });
  return panel;
}
export const openDrawer = (html, onClose) => openLayer("drawer", html, onClose);
export const openModal = (html, onClose) => openLayer("modal", html, onClose);
export const openPalette = (html, onClose) => openLayer("palette", html, onClose);
export const layerOpen = () => !!layer;

// ---------------------------------------------------------------- Stockage local (confort uniquement)
export const store = {
  get(k, d = null) { try { const v = localStorage.getItem("horizon." + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("horizon." + k, JSON.stringify(v)); } catch { /* navigation privée */ } },
};
// M06-L05 (UX-45, WCAG 2.1.4) : les raccourcis à une touche (1-4, /, ?, t, h, j, k) se désactivent ; préférence
// persistante du navigateur. Ctrl/Cmd+K et Échap restent actifs (combinaison ou fermeture, hors critère).
export const singleKeys = { enabled: () => store.get("single_keys", true) !== false, set: (on) => store.set("single_keys", !!on) };

// ---------------------------------------------------------------- Préparation des prévisions (tâche)
const STEP_RE = [
  [/^validation (\d+)\/(\d+)/, (m) => ({ i: +m[1] - 1, n: +m[2], phase: 0 }), (m) => `Comparaison des méthodes de prévision (${m[1]}/${m[2]})`],
  [/^ré-entraînement/, () => ({ phase: 1 }), () => "Consolidation sur tout l'historique sauf les derniers mois"],
  [/^test (\d+)\/(\d+)/, (m) => ({ i: +m[1] - 1, n: +m[2], phase: 2 }), (m) => `Vérification sur des mois jamais vus (${m[1]}/${m[2]})`],
  [/^modèle de production/, () => ({ phase: 3 }), () => "Mise en service des prévisions"],
  [/^terminé/, () => ({ phase: 4 }), () => "Terminé"],
];
export function plainStep(step) {
  for (const [re, , lbl] of STEP_RE) { const m = re.exec(step || ""); if (m) return lbl(m); }
  return step === "démarrage" || !step ? "Démarrage" : step;
}
/** Durée réelle et phase rapportées; aucune estimation de pourcentage ou de fin. */
export function jobProgress(job) {
  const started = Date.parse(job?.started_at || "");
  const elapsed = Number.isFinite(started) ? Math.max(0, (Date.now() - started) / 1000) : 0;
  for (const [re, describe] of STEP_RE) {
    const match = re.exec(job?.step || "");
    if (!match) continue;
    const phase = describe(match);
    return { phase: phase.phase, index: phase.i == null ? null : phase.i + 1, total: phase.n ?? null, elapsed };
  }
  return { phase: -1, index: null, total: null, elapsed };
}
export const clock = (d) => d ? new Intl.DateTimeFormat("fr-FR", { hour: "2-digit", minute: "2-digit" }).format(d) : "";

// ---------------------------------------------------------------- Mode d'affichage
export const isExpert = () => store.get("mode", "simple") === "expert";

// ---------------------------------------------------------------- Indicateur de chargement
// Barre fine en haut dès qu'une lecture est en cours ; au-delà de 0,6 s, une fenêtre
// « Chargement en cours… » avec le temps écoulé et, si l'attente se prolonge, son explication.
const BAR_AFTER_MS = 120, POP_AFTER_MS = 600;
let busyN = 0, since = 0, barT = 0, popT = 0, tickT = 0;

function busyEls() {
  let bar = document.getElementById("busy-bar");
  if (!bar) {
    bar = document.createElement("div");
    bar.id = "busy-bar";
    bar.className = "busy-bar";
    bar.innerHTML = "<span></span>";
    const pop = document.createElement("div");
    pop.id = "busy-pop";
    pop.className = "busy-pop";
    pop.setAttribute("role", "status");
    pop.setAttribute("aria-live", "polite");
    pop.innerHTML = `<span class="spinner"></span><div><div class="t">Chargement en cours…</div><div class="d"></div></div>`;
    document.body.append(bar, pop);
  }
  return { bar, pop: document.getElementById("busy-pop") };
}

function busyText() {
  const s = Math.floor((Date.now() - since) / 1000);
  const { pop } = busyEls();
  const d = pop.querySelector(".d");
  if (s < 2) d.textContent = "";
  else if (s < 8) d.textContent = `${s} s`;
  else d.textContent = `${s} s · Première ouverture de ces chiffres : nous les calculons une fois, ` +
    "les visites suivantes seront immédiates.";
}

function busyShow(on) {
  const { bar, pop } = busyEls();
  clearTimeout(barT); clearTimeout(popT); clearInterval(tickT);
  if (on) {
    barT = setTimeout(() => bar.classList.add("on"), BAR_AFTER_MS);
    popT = setTimeout(() => { busyText(); pop.classList.add("on"); tickT = setInterval(busyText, 1000); }, POP_AFTER_MS);
  } else {
    bar.classList.remove("on");
    pop.classList.remove("on");
  }
}

document.addEventListener("api-busy", (e) => {
  const n = e.detail;
  if (n > 0 && busyN === 0) { since = Date.now(); busyShow(true); }
  if (n === 0 && busyN > 0) busyShow(false);
  busyN = n;
});
