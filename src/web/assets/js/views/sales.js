// M06-L06 : rubrique « Analyses des ventes » (Piloter). Toutes les mesures viennent du serveur (`/analytics/sales`,
// contrat `docs/module_06/CONTRAT_ANALYSES_COMMERCIALES.md`) ; l'interface met en forme, n'additionne rien entre unités
// ni devises et n'affiche jamais 0 pour une valeur inconnue. Filtres dans l'URL (retour, partage de lien, vues).
import { api } from "../api.js";
import { $, $$, date, empty, esc, exportButton, icon, money, num, openModal, closeLayer, skeleton, storeName, toast, toastError } from "../ui.js";
import { chartAlt, divergingBars, NA, periodLines } from "../charts.js";
import * as SA from "../sales_analysis.js";
import { latest } from "../stock_queue.js";
import { unitWord } from "./stk/common.js";

const seq = latest();
const NO_UNIT = "__aucune__";
const unitName = (u) => (u === NO_UNIT ? "unité non précisée" : unitWord(2, u));
const curName = (c) => (c === NO_UNIT ? "devise non précisée" : c);

function fmtFor(a, measure = a.measure) {
  if (measure === "revenue") {
    const cur = a.filters.currency;
    return (v) => (v == null ? NA : cur && cur !== NO_UNIT ? money(v, false, cur) : `${num(v)} (devise non précisée)`);
  }
  const u = a.filters.unit;
  return (v) => (v == null ? NA : `${num(v)}${u && u !== NO_UNIT ? `\u00a0${unitWord(v, u)}` : ""}`);
}
const perText = (p) => `du ${date(p.start)} au ${date(p.end)} (${p.days} jour${p.days >= 2 ? "s" : ""})`;
const statusBadge = (s) => (s === "complet" || !s ? "" : `<span class="badge ${s === "partiel" ? "warning" : ""}">${esc(SA.STATUS_TEXT[s] || s)}</span>`);

export async function render(el, c, alive) {
  const st = SA.analysisState(c.params);
  el.innerHTML = `<div class="sa" id="sa">${headHtml(c, st)}<div id="sa-body">${skeleton(2)}</div></div>`;
  wireTabs(el, c, st);
  if (st.tab === "views") return renderViews(el, c, st, alive);
  const t = seq.next();
  // M06-L09-BIS : « Par classification » sans niveau choisi → plus haut niveau renseigné du référentiel de l'espace
  if (st.tab === "classif" && !st.dim) {
    let dims = [];
    try { dims = (await api.catalog.list(c.space, [["size", "1"]])).dimensions || []; } catch (e) { if (e?.aborted) return; }
    if (!alive() || !seq.is(t)) return;
    const first = SA.firstLevel(dims);
    if (!first) {
      $("#sa-body", el).innerHTML = `<div class="card">${empty({ ic: "table", title: "Aucune classification publiée",
        text: "Importez votre référentiel produits (rayons, familles, marques) pour analyser vos ventes par classification. Un code et un libellé suffisent pour commencer ; les niveaux s'ajoutent quand vous les avez.",
        action: c.can?.write ? `<a class="btn" href="${c.href("catalog", { tab: "importer" })}">${icon("upload")}Importer le référentiel produits</a>` : "" })}</div>`;   // M06-L10-D (UX-107)
      return;
    }
    st.dim = first; st.dimension = first;
  }
  let a;
  try {
    a = await api.analytics.sales(c.space, SA.apiQuery(st));
  } catch (e) {
    if (!alive() || !seq.is(t) || e?.aborted) return;
    const demo = e?.status === 409;
    $("#sa-body", el).innerHTML = `<div class="card">${empty({ ic: demo ? "info" : "critical", title: demo ? "Analyses indisponibles" : "Analyse impossible",
      text: esc(typeof e.message === "string" ? e.message : e?.message?.message || "Erreur"), action: demo && c.can?.write ? `<a class="btn" href="${c.href("data")}">${icon("upload")}Importer des ventes</a>` : "" })}</div>`;
    return;
  }
  if (!alive() || !seq.is(t)) return;
  $("#sa-body", el).innerHTML = bodyHtml(c, st, a);
  wireBody(el, c, st, a);
}

// ------------------------------------------------------------------------------------------------ en-tête
function headHtml(c, st) {
  const tabs = [["general", "Vue générale"], ["store", "Par magasin"], ["product", "Par produit"], ["classif", "Par classification"], ["views", "Vues enregistrées"]];
  return `<div class="sa-head"><h1>Analyses des ventes</h1>
      <p class="small muted">Ventes observées seulement : aucune prévision ni valeur imputée n'est comptée. Comparez deux périodes, puis descendez jusqu'au produit.</p></div>
    <nav class="sa-tabs seg" aria-label="Rubriques des analyses">${tabs.map(([id, l]) =>
      `<a class="sa-tab ${st.tab === id ? "on" : ""}" href="${c.href("sales", SA.stateParams({ ...st, tab: id, dim: null, page: 1 }))}" ${st.tab === id ? 'aria-current="page"' : ""}>${esc(l)}</a>`).join("")}</nav>`;
}

function wireTabs() { /* liens simples : l'URL porte l'état */ }

const opt = (v, l, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;

function filtersHtml(c, st, a) {
  const f = a.facets;
  const one = st.stores.length <= 1 ? (st.stores[0] || "") : "__plusieurs__";
  const stores = f.stores_total > f.stores.length
    ? `<input class="input" name="store" value="${esc(st.stores.join(","))}" aria-label="Magasins (codes séparés par des virgules)" placeholder="Codes magasins">`
    : `<select class="select" name="store" aria-label="Magasin">${opt("", "Tous les magasins", one)}${st.stores.length > 1 ? opt("__plusieurs__", `${st.stores.length} magasins choisis`, one) : ""}${f.stores.map((x) => opt(x.id, x.label ? `${storeName(x.id)} · ${x.label}` : storeName(x.id), one)).join("")}</select>`;
  const units = f.units.length > 1 ? `<select class="select" name="unit" aria-label="Unité">${f.units.map((u) => opt(u, `Unité : ${unitName(u)}`, a.filters.unit)).join("")}</select>` : "";
  const curs = a.data.has_price && f.currencies.length > 1 ? `<select class="select" name="currency" aria-label="Devise">${f.currencies.map((u) => opt(u, `Devise : ${curName(u)}`, a.filters.currency)).join("")}</select>` : "";
  const active = SA.activeFilters(st, { storeName });
  return `<form class="sa-filters card" id="sa-f" role="search" aria-label="Période, comparaison et filtres">
      <div class="sa-row">
        <label class="small">Période<select class="select" name="period">${SA.PERIODS.map((p) => opt(p, SA.PERIOD_LABEL[p], st.period)).join("")}</select></label>
        <span class="sa-custom" ${st.period === "custom" ? "" : "hidden"}><label class="small">Du<input class="input" type="date" name="start" value="${esc(st.start || a.period.start)}"></label>
          <label class="small">au<input class="input" type="date" name="end" value="${esc(st.end || a.period.end)}"></label></span>
        <label class="small">Comparer à<select class="select" name="compare">${SA.COMPARES.map((p) => opt(p, SA.COMPARE_LABEL[p], st.compare)).join("")}</select></label>
        <span class="sa-ccustom" ${st.compare === "custom" ? "" : "hidden"}><label class="small">Du<input class="input" type="date" name="cstart" value="${esc(st.cstart || a.reference?.start || "")}"></label>
          <label class="small">au<input class="input" type="date" name="cend" value="${esc(st.cend || a.reference?.end || "")}"></label></span>
      </div>
      <details class="sa-more" data-sa-more ${st.stores.length || st.q || st.measure !== "quantity" || st.unit || st.currency ? "data-active" : ""}>
      <summary class="small"><span>Magasin, recherche, mesure</span>${SA.activeFilters(st, { storeName }).length ? ` <span class="badge info">${SA.activeFilters(st, { storeName }).length} actif${SA.activeFilters(st, { storeName }).length >= 2 ? "s" : ""}</span>` : ""}</summary>
      <div class="sa-row">
        ${stores}
        <div class="search sa-q">${icon("search")}<input class="input" name="q" value="${esc(st.q)}" placeholder="Produit ou magasin…" aria-label="Rechercher un produit ou un magasin (toute la population)"></div>
        ${a.data.has_price ? `<select class="select" name="measure" aria-label="Mesure">${SA.MEASURES.map((m) => opt(m, SA.MEASURE_LABEL[m], st.measure)).join("")}</select>` : ""}
        ${units}${curs}
        <button class="btn sm" type="submit">${icon("search")}Appliquer</button>
        ${active.length || st.period !== "last28" || st.compare !== "previous" ? `<button class="btn ghost sm" type="button" data-reset>Réinitialiser</button>` : ""}
        ${st.tab !== "views" ? `<button class="btn ghost sm" type="button" data-save-view>${icon("plus")}Enregistrer cette vue</button>` : ""}
      </div></details>
      ${active.length ? `<div class="wq-chips" aria-label="Filtres actifs"><span class="small muted">Filtres actifs :</span>
        ${active.map((x) => `<button type="button" class="chip" data-unfilter="${x.key}" aria-label="Retirer le filtre ${esc(x.name)} : ${esc(x.text)}">${esc(x.name)} : ${esc(x.text)} ${icon("x")}</button>`).join("")}</div>` : ""}
      ${a.filters.unknown_stores?.length ? `<p class="small" role="alert">Magasin inconnu dans cet espace : ${a.filters.unknown_stores.map(esc).join(", ")} (aucune vente).</p>` : ""}
    </form>`;
}

// ------------------------------------------------------------------------------------------------ corps
function bodyHtml(c, st, a) {
  const fmt = fmtFor(a);
  const notes = [...a.period.notes, ...(a.reference?.notes || [])].map((n) => SA.NOTE_TEXT[n]).filter(Boolean);
  const others = [];
  if (a.filters.units_present.length > 1) others.push(`quantités en ${esc(unitName(a.filters.unit))} seulement (${a.filters.units_present.filter((u) => u !== a.filters.unit).map((u) => esc(unitName(u))).join(", ")} : choisissez l'unité, jamais additionnées)`);
  if (a.measure === "revenue" && a.filters.currencies_present.length > 1) others.push(`chiffre d'affaires en ${esc(curName(a.filters.currency))} seulement (aucune conversion)`);
  // M06-L10-BIS (lot D) : dans une vue par magasin, produit ou classification, « qui explique la variation » vient
  // avant l'évolution dans le temps ; la vue générale garde l'évolution d'abord.
  const contribFirst = !!a.reference && st.tab !== "general";
  const summary = SA.analysisSummary(a, { q: fmt, d: date, label: (x) => (SA.CAT_DIMENSIONS.includes(a.contributions?.dimension) ? SA.catValue(x.key)
    : x.label && x.label !== x.key ? `${x.key} (${x.label})` : x.key) });
  return `${filtersHtml(c, st, a)}
    <section class="sa-context" aria-label="Périodes comparées">
      <p class="sa-periods"><b>Période</b> ${perText(a.period)}${a.reference ? ` · <b>comparée à</b> ${perText(a.reference)} <span class="muted">(${esc(SA.COMPARE_LABEL[a.reference.kind])})</span>` : ' · <span class="muted">sans comparaison</span>'}</p>
      ${notes.length ? `<p class="small sa-notes">${icon("info")} ${notes.map(esc).join(" ; ")}.</p>` : ""}
      ${others.length ? `<p class="small sa-notes">${icon("info")} ${others.join(" ; ")}.</p>` : ""}
      <p class="xs muted">Ventes connues du ${date(a.data.start)} au ${date(a.data.end)} · ${num(a.filters.series_selected, 0)} référence${a.filters.series_selected >= 2 ? "s" : ""} magasin × produit retenue${a.filters.series_selected >= 2 ? "s" : ""} sur ${num(a.filters.series_total, 0)}${a.data.target === "quantity_net" ? " · ventes nettes (retours déjà soustraits)" : ""}${classifShort(c, a)}.</p>
    </section>
    ${summary.length ? `<section class="sa-summary card" aria-label="En bref" data-sa-summary><p>${summary.map(esc).join(" ")}</p></section>` : ""}
    ${kpisHtml(a)}
    ${contribFirst ? contribHtml(a, fmt) : ""}
    ${chartHtml(st, a)}
    ${a.reference && !contribFirst ? contribHtml(a, fmt) : ""}
    ${a.reference && a.price_volume && a.measure === "revenue" ? pvHtml(a) : ""}
    ${a.reference ? perimeterHtml(a, fmt) : ""}
    ${SA.CAT_DIMENSIONS.includes(a.dimension) || Object.keys(st.cats).length ? crumbsHtml(c, st, a) : ""}
    ${tableHtml(c, st, a, fmt)}
    ${methodHtml(c, a)}`;
}

// M06-L10-BIS (lot D) : version du référentiel appliquée dite en une mention courte dans le périmètre ; la règle
// (« une reclassification ne crée aucune variation ») est dans « Méthode et définitions ».
function classifShort(c, a) {
  const k = a.data.classification;
  if (!k) return "";
  return ` · <span data-classif-version>classifications du référentiel produits publié le ${esc(date(k.published_at))}${k.active ? "" : " (version antérieure, figée par cette vue)"}, identiques pour les deux périodes${c.expert ? ` (version ${esc(k.id)})` : ""}</span>`;
}

// M06-L09-BIS : chemin de navigation agrégé → détail
function crumbsHtml(c, st, a) {
  const path = SA.CAT_DIMENSIONS.filter((d) => st.cats[d]);
  const parts = [`<li><a href="${c.href("sales", SA.stateParams({ ...st, cats: {}, dim: SA.firstLevel(a.data.categories || []) || st.dim, page: 1, tq: "" }))}">Toutes les ventes</a></li>`];
  path.forEach((d, i) => {
    const keep = Object.fromEntries(path.slice(0, i + 1).map((x) => [x, st.cats[x]]));
    const last = i === path.length - 1 && !SA.CAT_DIMENSIONS.includes(a.dimension);
    const hrefI = c.href("sales", SA.stateParams({ ...st, cats: keep, dim: SA.nextLevel(d, a.data.categories || []), page: 1, tq: "" }));
    parts.push(`<li>${last ? `<span aria-current="location">${esc(SA.DIM_LABEL[d])} : ${esc(SA.catValue(st.cats[d]))}</span>` : `<a href="${hrefI}">${esc(SA.DIM_LABEL[d])} : ${esc(SA.catValue(st.cats[d]))}</a>`}</li>`);
  });
  if (SA.CAT_DIMENSIONS.includes(a.dimension)) parts.push(`<li><span aria-current="location">par ${esc(SA.DIM_LABEL[a.dimension].toLowerCase())}</span></li>`);
  return `<nav class="sa-crumbs small" aria-label="Chemin dans les classifications"><ol>${parts.join("")}</ol></nav>`;
}

const KPI_LABEL = { quantity: "Quantités vendues", revenue: "Chiffre d'affaires", references_sold: "Références vendues",
  per_day: "Moyenne par jour", returns: "Retours" };

// M06-L10-BIS (lot D) : les indicateurs disponibles forment une seule ligne ; les indisponibles sont nommés ensemble,
// motif complet lisible (jamais tronqué), au lieu de cartes presque vides sur une deuxième ligne.
const lowerFirst = (t) => (t && /^[A-ZÀ-Ý][a-zà-ÿ]/.test(t) ? t.charAt(0).toLowerCase() + t.slice(1) : t);
function kpisHtml(a) {
  const ok = a.kpis.filter((k) => k.available), na = a.kpis.filter((k) => !k.available);
  const tiles = ok.map((k) => {
    const f = k.id === "references_sold" ? (v) => (v == null ? NA : num(v, 0)) : k.id === "revenue" ? fmtFor(a, "revenue") : fmtFor(a, "quantity");
    const cur = k.current, ref = k.reference;
    const val = cur?.value == null ? `<span class="muted" style="font-size:18px">${esc(cur?.status === "non_calculable" ? "—" : SA.STATUS_TEXT[cur?.status] || "inconnu")}</span>` : esc(f(cur.value).replace(/\u202f/g, "\u00a0"));   // espace fine illisible en grand corps
    return `<div class="card kpi sa-kpi" data-kpi="${k.id}"><div class="label">${esc(KPI_LABEL[k.id])} ${statusBadge(cur?.status)}</div>
      <div class="value">${val}</div>
      <div class="foot">${ref ? `<span class="delta">${esc(SA.variationText(k.variation, (v) => (k.id === "references_sold" ? num(v, 0) : f(v))))}</span>
        <span>référence : ${ref.value == null ? esc(SA.STATUS_TEXT[ref.status] || "inconnue") : esc(f(ref.value))}${ref.status === "partiel" ? " (partiel)" : ""}</span>` : '<span class="muted">sans comparaison</span>'}
        ${k.id === "revenue" && cur?.priced_share != null && cur.priced_share < 1 ? `<span>prix connus : ${num(cur.priced_share * 100, 0)}\u00a0% des jours de vente</span>` : ""}
        ${k.id === "revenue" && cur?.estimated_days ? `<span>dont ${num(cur.estimated_days, 0)} jour${cur.estimated_days >= 2 ? "s" : ""} valorisés à un prix reporté (estimé)</span>` : ""}
        ${k.id === "per_day" && cur?.value == null ? `<span>total incomplet</span>` : ""}</div></div>`;
  }).join("");
  const naLine = na.length ? `<p class="small sa-na" data-kpi-na>${icon("info")}<span><b>Indisponible${na.length >= 2 ? "s" : ""} :</b> ${na.map((k) =>
    `<span class="sa-na-it" data-kpi="${k.id}">${esc(KPI_LABEL[k.id])}${k.reason ? ` <span class="muted">(${esc(lowerFirst(k.reason.replace(/\.$/, "")))})</span>` : ""}</span>`).join(" · ")}.</span></p>` : "";
  return `<section class="sa-kpis-wrap" aria-label="Indicateurs principaux"><div class="kpis sa-kpis" style="--n:${Math.max(ok.length, 1)}">${tiles}</div>${naLine}</section>`;
}

function chartHtml(st, a) {
  return `<section class="card sa-chart" aria-labelledby="sa-ch-t"><div class="card-head row between"><h2 id="sa-ch-t">Évolution : ${esc(SA.MEASURE_LABEL[a.measure].toLowerCase())}</h2>
      <div class="row"><div class="seg" role="group" aria-label="Granularité">${SA.GRAINS.map((g) => `<button type="button" data-grain="${g}" class="${st.grain === g ? "on" : ""}" aria-pressed="${st.grain === g}">${SA.GRAIN_LABEL[g]}</button>`).join("")}</div>
      <button class="btn ghost sm" type="button" data-zoom-reset hidden>${icon("refresh")}Vue initiale</button></div></div>
    <div class="card-body"><div id="sa-ts" class="chart sa-ts" tabindex="0"></div>
      <ul class="legend"><li><i class="swatch" style="background:var(--obs)"></i>Période</li>${a.reference ? '<li><i class="swatch dash" style="border-top-color:var(--cmp)"></i>Référence (tirets)</li>' : ""}
        <li><i class="swatch dot" style="background:transparent;border:2px solid var(--ink-3)"></i>Point creux : valeur partielle</li><li>Trou dans la courbe : valeur inconnue ou hors historique (jamais 0)</li></ul>
      ${a.timeseries.align === "position" && a.reference && st.grain !== "day" ? '<p class="xs muted">Les seaux sont alignés par position (1re semaine avec 1re semaine…) ; les dates exactes sont dans l\'infobulle et le tableau.</p>' : ""}</div></section>`;
}

function contribHtml(a, fmt) {
  const c = a.contributions;
  const name = (x) => (SA.CAT_DIMENSIONS.includes(c.dimension) ? SA.catValue(x.key) : x.label && x.label !== x.key ? `${x.key} · ${x.label}` : x.key);
  const items = [...c.positive, ...c.negative];
  const pts = (p) => (p == null ? "" : ` · ${p > 0 ? "+" : p < 0 ? "\u2212" : ""}${num(Math.abs(p), 1)}\u00a0point${Math.abs(p) >= 2 ? "s" : ""}`);
  const signed = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${fmt(Math.abs(v))}`;
  const bc = c.by_class, bp = c.by_class_points || {};
  // M06-L07 : réconciliation en composantes NOMMÉES ; seules les composantes non nulles sont listées (la comparable toujours)
  const comps = ["comparable", "nouvelle", "absente", "non_comparable"].filter((k) => k === "comparable" || bc[k]);
  return `<section class="card sa-contrib" aria-labelledby="sa-co-t"><div class="card-head"><h2 id="sa-co-t">Contributions à la variation (${esc(SA.DIM_LABEL[c.dimension].toLowerCase())})</h2>
      <p class="small muted">Hausses et baisses à périmètre comparable (références observées dans les deux périodes). Écarts arithmétiques : aucune cause n'est établie.</p></div>
    <div class="card-body sa-contrib-grid">
      <div>${items.length ? `<div id="sa-div" class="chart sa-div" style="height:${Math.max(120, items.length * 30 + 20)}px"></div>
        <ul class="small plain sa-top">${items.map((x) => `<li>${esc(name(x))} : ${esc(signed(x.delta))}${esc(pts(x.points))}${x.non_comparable_series ? ` <span class="xs muted">(${num(x.non_comparable_series, 0)} série${x.non_comparable_series >= 2 ? "s" : ""} hors comparaison)</span>` : ""}</li>`).join("")}
          ${c.others_count ? `<li class="muted">Autres comparables (${num(c.others_count, 0)}) : ${esc(signed(c.others))}${esc(pts(c.others_points))}</li>` : ""}</ul>`
        : '<p class="small muted">Aucune hausse ni baisse à périmètre comparable.</p>'}</div>
      <table class="t sa-recon"><caption>${c.reconciled ? "Des totaux connus à leurs composantes" : "Écart de réconciliation (à signaler)"}</caption>
        <tbody>${comps.map((k) => `<tr data-recon="${k}"><th scope="row">${esc(SA.RECON_TEXT[k])}</th><td class="r num">${esc(signed(bc[k]))}<span class="xs muted">${esc(pts(bp[k]))}</span></td></tr>`).join("")}
        <tr class="strong"><th scope="row">Variation des totaux connus</th><td class="r num">${esc(signed(c.total_delta))}<span class="xs muted">${esc(pts(c.total_points))}</span></td></tr></tbody></table>
      ${c.points_available ? "" : `<p class="xs muted">Points non affichés : ${esc(c.points_reason || "")}.</p>`}</div></section>`;
}

function pvHtml(a) {
  const p = a.price_volume;
  const f = fmtFor(a, "revenue");
  const s = (v) => `${v > 0 ? "+" : v < 0 ? "\u2212" : ""}${f(Math.abs(v))}`;
  const rows = [["Effet volume", p.volume], ["Effet prix", p.price], ["Interaction prix × volume", p.interaction],
    ["Non décomposables (prix non observé tous les jours)", p.non_decomposable], ["Nouvellement observées", p.new], ["Sans ligne sur la période", p.absent],
    ["Non comparables", p.non_comparable]].filter(([l, v], i) => i < 3 || v);
  const av = p.available;
  return `<section class="card sa-pv" aria-labelledby="sa-pv-t"><div class="card-head"><h2 id="sa-pv-t">Prix et volume</h2>
      <p class="small muted">${num(p.series.decomposable, 0)} référence${p.series.decomposable >= 2 ? "s" : ""} décomposable${p.series.decomposable >= 2 ? "s" : ""} (prix observé chaque jour de vente des deux périodes). Aucune cause n'est établie.</p></div>
    <div class="card-body"><table class="t"><caption class="sr-only">Décomposition prix-volume</caption><tbody>
      ${rows.map(([l, v]) => `<tr><th scope="row">${esc(l)}</th><td class="r num">${esc(s(v))}</td></tr>`).join("")}
      <tr class="strong"><th scope="row">Écart sur les références valorisables dans les deux périodes</th><td class="r num">${esc(s(p.total_known))}</td></tr>
      ${av && !p.complete ? `<tr data-pv-residual><th scope="row">Résidu non attribuable (${num(p.series.unknown_price, 0)} référence${p.series.unknown_price >= 2 ? "s" : ""} à prix inconnu sur une période)</th><td class="r num">${esc(s(p.residual_unattributable))}</td></tr>
      <tr class="strong"><th scope="row">Écart des montants disponibles (${esc(f(av.current))} contre ${esc(f(av.reference))})</th><td class="r num">${esc(s(av.delta))}</td></tr>` : ""}</tbody></table>
      <details class="xs muted"><summary>Formule</summary>${esc(p.formula)}</details></div></section>`;
}

function perimeterHtml(a, fmt) {
  const p = a.perimeter, cm = p.common;
  return `<section class="card sa-perim" aria-labelledby="sa-pe-t"><div class="card-head"><h2 id="sa-pe-t">Périmètre total et périmètre comparable</h2></div>
    <div class="card-body"><dl class="sa-dl">
      <div><dt>Références retenues</dt><dd>${num(p.total_series, 0)}</dd></div>
      <div><dt>Comparables (observées dans les deux périodes)</dt><dd>${num(p.comparable, 0)}</dd></div>
      <div><dt>Nouvellement observées</dt><dd>${num(p.nouvelle, 0)}</dd></div><div><dt>Sans ligne sur la période</dt><dd>${num(p.absente, 0)}</dd></div>
      <div><dt>Non comparables (une période sans observation)</dt><dd>${num((p.actuelle_inconnue || 0) + (p.reference_inconnue || 0), 0)}</dd></div>
      <div><dt>Inconnues (aucun jour observé)</dt><dd>${num(p.inconnue, 0)}</dd></div></dl>
      ${cm ? `<p class="small"><b>Périmètre comparable</b> : ${esc(fmt(cm.current))} contre ${esc(fmt(cm.reference))}, ${esc(SA.variationText(cm.variation, fmt))}${cm.status === "partiel" ? ` · partiel (${num(cm.unknown_days, 0)} jours inconnus)` : ""}.</p>` : ""}
      <p class="xs muted">${esc(p.explanation || "")}</p></div></section>`;
}

function tableHtml(c, st, a, fmt) {
  const t = a.table;
  const hasRef = !!a.reference;
  const link = (x) => {
    if (t.dimension === "store") return `<a href="${c.href("sales", SA.stateParams({ ...st, tab: "product", stores: [x.key], dim: null, page: 1, tq: "" }))}">${esc(storeName(x.key))}</a>`;
    if (t.dimension === "product") return `<a href="${c.href("sales", SA.stateParams({ ...st, products: [x.key], dim: "series", page: 1, tq: "" }))}">${esc(x.key)}</a>`;
    if (SA.CAT_DIMENSIONS.includes(t.dimension)) {
      const next = SA.nextLevel(t.dimension, a.data.categories || []);
      return `<a href="${c.href("sales", SA.stateParams({ ...st, cats: { ...st.cats, [t.dimension]: x.key }, dim: next, page: 1, tq: "" }))}"
        aria-label="${esc(SA.catValue(x.key))} : détail par ${esc(SA.DIM_LABEL[next].toLowerCase())}">${esc(SA.catValue(x.key))}</a>`;
    }
    return esc(x.key);
  };
  const extra = (x) => {
    if (t.dimension !== "series") return "";
    const [s, p] = String(x.key).split(" / ");
    return `<span class="sa-links"><a class="xs sa-lnk" href="${c.href("stocks", { tab: "produits", p: `${s}|${p}` })}">fiche stock</a><a class="xs sa-lnk" href="${c.href("forecasts", { serie: `${s}|${p}` })}">prévision</a></span>`;
  };
  const dims = SA.DIMENSIONS.filter((d) => !SA.CAT_DIMENSIONS.includes(d) || (a.data.categories || []).includes(d)).map((d) => `<button type="button" data-dim="${d}" class="${t.dimension === d ? "on" : ""}" aria-pressed="${t.dimension === d}">${esc(SA.DIM_LABEL[d])}</button>`).join("");
  const csvName = `analyse_ventes_${t.dimension}.csv`;
  return `<section class="card sa-table" aria-labelledby="sa-tb-t" id="sa-table"><div class="card-head row between"><h2 id="sa-tb-t">Détail par ${esc(SA.DIM_LABEL[t.dimension].toLowerCase())}</h2>
      <div class="row">${exportButton(c, api.analytics.exportUrl(c.space, SA.apiQuery(st)), csvName, "Exporter tout (CSV)")}</div></div>
    <div class="card-body"><div class="row sa-tools"><div class="seg" role="group" aria-label="Niveau de détail">${dims}</div>
      <label class="small">Tri <select class="select" data-sort>${SA.SORTS.map((s) => opt(s, SA.SORT_LABEL[s], st.sort)).join("")}</select></label>
      <form data-tq role="search"><input class="input" name="tq" value="${esc(st.tq)}" placeholder="Filtrer ce tableau…" aria-label="Filtrer ce tableau (toutes les pages)"></form></div>
      <p class="small muted" role="status">${num(t.total, 0)} ligne${t.total >= 2 ? "s" : ""}${t.unknown_rows ? ` · ${num(t.unknown_rows, 0)} à valeur inconnue, placée${t.unknown_rows >= 2 ? "s" : ""} en fin de liste (jamais classée${t.unknown_rows >= 2 ? "s" : ""} comme une petite valeur)` : ""}.</p>
      <div class="table-wrap"><table class="t"><caption class="sr-only">Ventes par ${esc(SA.DIM_LABEL[t.dimension].toLowerCase())}, page ${t.page} sur ${t.pages}</caption>
      <thead><tr><th scope="col">${esc(SA.DIM_LABEL[t.dimension])}</th><th scope="col" class="r">Période</th>${hasRef ? '<th scope="col" class="r">Référence</th><th scope="col" class="r">Écart <span class="xs muted">(comparable)</span></th>' : ""}<th scope="col">Statut</th>${t.dimension === "series" ? '<th scope="col">Liens</th>' : ""}</tr></thead>
      <tbody>${t.rows.map((x) => `<tr><th scope="row">${link(x)}${x.label && !SA.CAT_DIMENSIONS.includes(t.dimension) ? `<div class="xs muted">${esc(x.label)}</div>` : ""}</th>
        <td class="r num">${esc(fmt(x.current))}</td>${hasRef ? `<td class="r num">${esc(fmt(x.reference))}</td><td class="r num">${esc(SA.variationText(x.variation, fmt))}</td>` : ""}
        <td class="small">${esc(SA.CLASS_TEXT[x.status] || x.status)}${x.status === "partiellement_comparable" ? ` <span class="xs muted">(${num(x.comparable_series, 0)}/${num(x.series, 0)})</span>` : ""}${x.partial && (x.current != null || x.reference != null) ? ' <span class="badge warning">partiel</span>' : ""}${x.stockout_days ? ` <span class="xs muted">${num(x.stockout_days, 0)} j de rupture</span>` : ""}</td>
        ${t.dimension === "series" ? `<td>${extra(x)}</td>` : ""}</tr>`).join("") || `<tr><td colspan="6">${empty({ ic: "search", title: "Aucune ligne", text: "Retirez un filtre." })}</td></tr>`}</tbody></table></div>
      ${t.pages > 1 ? `<nav class="pager" aria-label="Pages du tableau"><span class="small muted">Page ${t.page} sur ${t.pages}</span><div class="row">
        ${t.page > 1 ? `<a class="btn sm" href="${c.href("sales", SA.stateParams({ ...st, page: t.page - 1 }))}">${icon("left")}Précédente</a>` : ""}
        ${t.page < t.pages ? `<a class="btn sm" href="${c.href("sales", SA.stateParams({ ...st, page: t.page + 1 }))}">Suivante${icon("right")}</a>` : ""}</div></nav>` : ""}
    </div></section>`;
}

function methodHtml(c, a) {
  return `<details class="card sa-method"><summary><b>Méthode et définitions</b></summary><div class="card-body small">
    <dl class="sa-defs">
      <dt>Vente observée</dt><dd>Jour publié avec une quantité connue (vente, zéro déclaré ou jour de rupture). Une prévision, une valeur imputée ou un jour inconnu n'est jamais une vente ; un jour fermé sort des calculs.</dd>
      <dt>Quantités</dt><dd>${a.data.target === "quantity_net" ? "Ventes nettes (retours soustraits à l'import)." : "Ventes brutes ; les retours sont comptés à part."} Jamais additionnées entre unités.</dd>
      <dt>Chiffre d'affaires</dt><dd>Quantité × prix du jour. Prix observé ce jour-là, ou reporté d'un jour passé (« estimé »). Prix inconnu : montant inconnu, jamais 0. Aucune conversion entre devises. Ce n'est ni une marge ni un montant encaissé.</dd>
      <dt>Variation</dt><dd>Écart = période − référence, calculé à périmètre comparable : seules les références observées dans les deux périodes. Pourcentage seulement si la référence est strictement positive. Une référence sans observation sur l'une des périodes n'est jamais comptée comme une baisse : son effet sur les totaux connus est nommé à part (« données non comparables »).</dd>
      <dt>Partiel</dt><dd>Des jours sont inconnus ou hors de l'historique, ou, pour le chiffre d'affaires, des ventes n'ont aucun prix connu : le total publié n'est pas exhaustif. Une ligne dont aucune vente n'a de prix n'a pas de chiffre d'affaires (« non disponible »), jamais 0.</dd>
      <dt>Moyenne par jour</dt><dd>Total ÷ nombre de jours de la période, seulement si le total est complet.</dd>
      <dt>Classifications</dt><dd>${a.data.classification ? "Rayons, familles, marques… lus dans le référentiel produits de l'espace, à l'identique du code produit (aucun rapprochement par libellé). La même version s'applique aux deux périodes : changer un produit de famille ne crée aucune variation. Produit absent du référentiel ou niveau non renseigné : « Non classé », ses ventes sont comptées." : esc(a.data.categories_reason)}</dd>
    </dl>
    ${c.expert ? `<p class="xs muted">Contrat ${esc(a.contract)} · version de données ${esc(a.dataset_version_id)} · ${num(a.filters.series_measured, 0)} séries mesurées · jours observés / inconnus (période) : ${a.kpis[0].current ? `${num(a.kpis[0].current.observed_days, 0)} / ${num(a.kpis[0].current.unknown_days, 0)}` : "—"} · hors historique : ${a.kpis[0].current?.out_of_history_days ?? "—"} j.</p>` : ""}
  </div></details>`;
}

// ------------------------------------------------------------------------------------------------ câblage
function go(c, st) { c.go("sales", SA.stateParams(st)); }

function readForm(f, st) {
  const v = Object.fromEntries(new FormData(f).entries());
  const n = { ...st, period: v.period, compare: v.compare, q: (v.q || "").trim(), page: 1,
    start: v.start || "", end: v.end || "", cstart: v.cstart || "", cend: v.cend || "" };
  if (v.measure) n.measure = v.measure;
  if (v.unit != null) n.unit = v.unit;
  if (v.currency != null) n.currency = v.currency;
  if (v.store !== undefined && v.store !== "__plusieurs__") n.stores = String(v.store).split(",").map((x) => x.trim()).filter(Boolean);
  return SA.analysisState(SA.stateParams(n));
}

function wireBody(el, c, st, a) {
  const f = $("#sa-f", el);
  // M06-L07 : filtres secondaires dépliés sur grand écran, repliés sur mobile (les indicateurs restent en tête)
  const more = $("[data-sa-more]", f);
  if (more && (window.matchMedia?.("(min-width: 768px)").matches || more.hasAttribute("data-active"))) more.open = true;
  f.addEventListener("submit", (e) => { e.preventDefault(); go(c, readForm(f, st)); });
  $$("select", f).forEach((s) => s.addEventListener("change", () => {
    if ((s.name === "period" && s.value === "custom") || (s.name === "compare" && s.value === "custom")) {
      $(s.name === "period" ? ".sa-custom" : ".sa-ccustom", f).hidden = false;
      $(`input[name=${s.name === "period" ? "start" : "cstart"}]`, f)?.focus();
      return;
    }
    f.requestSubmit();
  }));
  $$("[data-unfilter]", f).forEach((b) => b.addEventListener("click", () => go(c, SA.without(st, b.dataset.unfilter))));
  $("[data-reset]", f)?.addEventListener("click", () => c.go("sales", st.tab !== "general" ? { tab: st.tab } : {}));
  $("[data-save-view]", f)?.addEventListener("click", () => saveDialog(c, SA.pinClassification(st, a?.data?.classification)));
  $$("[data-grain]", el).forEach((b) => b.addEventListener("click", () => c.setParams({ grain: b.dataset.grain === "day" ? null : b.dataset.grain }, { replace: true })));
  $$("[data-dim]", el).forEach((b) => b.addEventListener("click", () => go(c, { ...st, dim: b.dataset.dim, page: 1 })));
  $("[data-sort]", el)?.addEventListener("change", (e) => go(c, { ...st, sort: e.target.value, page: 1 }));
  $("form[data-tq]", el)?.addEventListener("submit", (e) => { e.preventDefault(); go(c, { ...st, tq: new FormData(e.target).get("tq").trim(), page: 1 }); });
  drawCharts(el, st, a);
}

function drawCharts(el, st, a) {
  const fmt = fmtFor(a);
  const ts = a.timeseries;
  const period = (x) => (x.start === x.end ? date(x.start) : `${date(x.start)} – ${date(x.end)}`);
  const box = $("#sa-ts", el);
  if (box) {
    const head = ["Période", "Valeur", ...(ts.reference ? ["Référence", "Valeur de référence"] : [])];
    const val = (x) => (!x ? "aucun homologue" : x.value == null ? (x.status === "hors_historique" ? "hors historique" : "inconnu") : `${fmt(x.value)}${x.status === "partiel" ? " (partiel)" : ""}`);
    chartAlt(box, { title: `${SA.MEASURE_LABEL[a.measure]} par ${SA.GRAIN_LABEL[ts.grain].toLowerCase()}, ${perText(a.period)}${a.reference ? `, comparé à ${perText(a.reference)}` : ""}`,
      head, rows: ts.current.map((x, i) => [period(x), val(x), ...(ts.reference ? [ts.reference[i] ? period(ts.reference[i]) : "—", val(ts.reference[i])] : [])]) });
    const reset = $("[data-zoom-reset]", el);
    const chart = periodLines(box, { cur: ts.current, ref: ts.reference, fmt, period, curName: "Période", refName: "Référence", onReset: () => { if (reset) reset.hidden = false; } });
    reset?.addEventListener("click", () => {
      const inst = chart || window.echarts?.getInstanceByDom(box);
      inst?.dispatchAction({ type: "dataZoom", start: 0, end: 100 });
      reset.hidden = true;
    });
  }
  const dv = $("#sa-div", el);
  if (dv && a.contributions) {
    const c = a.contributions;
    // classification : la valeur EST le libellé (jamais « Laits · Laits ») ; « Non classé » jamais sous son code interne
    const nm = (x) => (SA.CAT_DIMENSIONS.includes(c.dimension) ? SA.catValue(x.key) : x.label && x.label !== x.key ? `${x.key} · ${x.label}` : x.key);
    const rows = [...c.positive, ...c.negative].map((x) => ({ name: nm(x), value: x.delta }));
    chartAlt(dv, { title: "Contributions à la variation, plus fortes hausses et baisses", head: ["Référence", "Contribution"],
      rows: rows.map((x) => [x.name, `${x.value > 0 ? "+" : x.value < 0 ? "\u2212" : ""}${fmt(Math.abs(x.value))}`]) });
    divergingBars(dv, rows, { fmt });
  }
}

// ------------------------------------------------------------------------------------------------ vues enregistrées
function saveDialog(c, st, existing = null) {
  openModal(`<div class="modal-head"><h2>${existing ? "Renommer la vue" : "Enregistrer cette vue"}</h2></div>
    <form class="modal-body stack" id="sv-f"><label class="small" for="sv-n">Nom de la vue</label>
      <input class="input" id="sv-n" name="name" maxlength="80" required value="${esc(existing?.name || "")}" autocomplete="off">
      <p class="xs muted">Seuls les réglages sont enregistrés (période, comparaison, filtres), jamais les chiffres. ${st.period === "custom" ? "Période fixe : les mêmes dates à chaque ouverture." : "Période relative : recalculée sur les dernières données à chaque ouverture."} Vue personnelle, non partagée.${st.cv ? " La version du référentiel produits utilisée est conservée : les regroupements ne changeront pas après une nouvelle publication." : ""}</p>
      <p class="small field-err" id="sv-e" role="alert"></p>
      <div class="row"><button class="btn primary" type="submit">${icon("check")}${existing ? "Renommer" : "Enregistrer"}</button><button class="btn ghost" type="button" data-close>Annuler</button></div></form>`);
  const f = document.getElementById("sv-f");
  setTimeout(() => document.getElementById("sv-n")?.focus(), 30);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = new FormData(f).get("name").trim();
    try {
      if (existing) await api.analytics.updateView(c.space, existing.id, { name });
      else await api.analytics.createView(c.space, { name, params: SA.viewParams(st) });
      closeLayer();
      toast(existing ? "Vue renommée" : "Vue enregistrée", name, 3500, "good");
      if (existing) c.refresh();
    } catch (err) {
      document.getElementById("sv-e").textContent = typeof err.message === "string" ? err.message : err?.message?.message || "Enregistrement impossible.";
    }
  });
}

async function renderViews(el, c, st, alive) {
  const body = $("#sa-body", el);
  let d;
  try { d = await api.analytics.views(c.space); } catch (e) {
    if (!alive() || e?.aborted) return;
    body.innerHTML = `<div class="card">${empty({ ic: "critical", title: "Vues indisponibles", text: esc(typeof e.message === "string" ? e.message : "Erreur") })}</div>`;
    return;
  }
  if (!alive()) return;
  const views = d.views;
  body.innerHTML = `<section class="card" aria-labelledby="sv-t"><div class="card-head"><h2 id="sv-t">Vos vues enregistrées</h2>
      <p class="small muted">${num(views.length, 0)} sur ${num(d.limit, 0)} · personnelles, non partagées. Pour en créer une, réglez une analyse puis « Enregistrer cette vue ».</p></div>
    <div class="card-body">${views.length ? `<ul class="plain sv-list">${views.map((v) => {
      const p = v.params;
      const per = p.period === "custom" ? `du ${date(p.start)} au ${date(p.end)}` : SA.PERIOD_LABEL[p.period || "last28"];
      return `<li class="sv-item" data-view="${esc(v.id)}"><div><a class="strong" href="${c.href("sales", SA.paramsOfView(p))}">${esc(v.name)}</a>
        <div class="xs muted">${esc(per)} · ${esc(SA.COMPARE_LABEL[p.compare || "previous"])}${p.stores?.length ? ` · ${p.stores.length} magasin${p.stores.length >= 2 ? "s" : ""}` : ""}${v.relative ? " · période relative" : " · dates fixes"}</div></div>
        <div class="row"><button class="btn ghost sm" type="button" data-rename="${esc(v.id)}">Renommer</button><button class="btn ghost sm" type="button" data-del="${esc(v.id)}">${icon("x")}Supprimer</button></div></li>`;
    }).join("")}</ul>` : empty({ ic: "info", title: "Aucune vue enregistrée", text: "Réglez une analyse (période, comparaison, filtres), puis choisissez « Enregistrer cette vue »." })}</div></section>`;
  $$("[data-rename]", body).forEach((b) => b.addEventListener("click", () => saveDialog(c, st, views.find((v) => v.id === b.dataset.rename))));
  $$("[data-del]", body).forEach((b) => b.addEventListener("click", () => {
    const v = views.find((x) => x.id === b.dataset.del);
    openModal(`<div class="modal-head"><h2>Supprimer la vue ?</h2></div><div class="modal-body stack"><p>« ${esc(v.name)} » sera supprimée. Aucune donnée de vente n'est touchée.</p>
      <div class="row"><button class="btn danger" type="button" data-confirm>Supprimer</button><button class="btn ghost" type="button" data-close>Annuler</button></div></div>`);
    document.querySelector("[data-confirm]")?.addEventListener("click", async () => {
      try { await api.analytics.deleteView(c.space, v.id); closeLayer(); toast("Vue supprimée", v.name, 3000, "good"); c.refresh(); }
      catch (err) { toastError(err, "supprimer la vue"); }
    });
  }));
}
