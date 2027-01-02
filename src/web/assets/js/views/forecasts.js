// M06-L07 : page Prévisions de l'univers Prévoir, en six zones : 1 contexte compact, 2 synthèse décisionnelle,
// 3 indicateurs, 4 graphique signature, 5 produits à examiner (groupes nommés, aucun score de risque), 6 tableau détaillé.
// Données : `GET /forecasts/overview` (contrat `previsions-interface/1`) + `GET /forecasts` (lignes). Aucune valeur
// recalculée côté client hors sommes affichées par unité ; une absence reste « non disponible », jamais 0.
// Contrat : docs/module_06/CONTRAT_INTERFACE_PREVISIONS.md.
import { api } from "../api.js";
import { decorate } from "../catalog_label.js";
import {
  $, $$, dateShort, dateWeek, delta, errorCard, esc, exportButton, icon, money, moneyParts, num, pct, spct, PROFILE, profileBadge,
  reliaBadge, RELIA, plural, sparkline, storeName
} from "../ui.js";
import { formatQty, unitKey, unitLabel } from "../format.js";
import { chartAlt, NA } from "../charts.js";
import { barHtml as clsBar, readCls, wireBar as wireCls } from "../class_filter.js";

// M06-L10-BIS (lot E) : panneau de classification ouvert sur grand écran, replié sur téléphone ; le choix de la personne
// (ouvert ou replié) est conservé pendant la session.
const CLS_KEY = "horizon.cls-open";
function clsOpen() {
  try { const v = sessionStorage.getItem(CLS_KEY); if (v != null) return v === "1"; } catch { /* */ }
  return matchMedia("(min-width: 821px)").matches;
}
import { signatureChart } from "../charts_fc.js";
import {
  decisionSummary, freshnessNote, measuredThrough, horizonChoices, mainMethod, METHOD, METHOD_FILTER_LABEL, methodFilterValues,
  modelState, planReading, QUICK, REVIEW, rowMatchesMethod, signatureModel, signatureRows, trendOf
} from "../fc_logic.js";

// Colonnes de quantité : jamais classées globalement entre unités différentes (UX-04)
const QTY_COLS = new Set(["forecast", "previous", "stock_90", "delta"]);
const fem = (u) => ["pièce", "unité"].includes(unitLabel(u, 1));

const PAGE = 50;
const COLS = [
  { k: "store", label: "Magasin" },
  { k: "product", label: "Produit" },
  { k: "spark", label: "28 derniers jours → prévision", nosort: true },
  { k: "forecast", label: "Prévu", r: true, title: "Prévision ponctuelle des ventes (pas la demande, pas une quantité à commander)" },
  { k: "previous", label: "Avant", r: true, title: "Ventes observées sur la même durée juste avant" },
  { k: "delta_pct", label: "Variation", r: true },
  { k: "method", label: "Méthode", nosort: true },
  { k: "revenue", label: "CA prévu", r: true, opt: "revenue" },
  { k: "stock_90", label: "Quantile 90 % ventes 7 j", r: true, opt: "stock" },
  { k: "profile", label: "Ventes", opt: "profile" },
  { k: "wape_shown", label: "Écart", r: true },
  { k: "rel_shown", label: "Fiabilité" },
];

/** Horizon de la page : paramètre `h` de l'URL (contexte conservé), sinon celui de la coque, sinon 7. */
export const pageHorizon = (c) => (QUICK.includes(+c.params.h) ? +c.params.h : QUICK.includes(c.horizon) ? c.horizon : 7);

export async function render(el, c, alive) {
  const s = c.summary;
  if (!s.has_data || !s.run) {
    el.innerHTML = `<div class="card"><div class="empty"><div class="ill">${icon("forecast", "xl")}</div><h1>${s.model_error ? "Prévisions indisponibles" : "Pas encore de prévisions"}</h1>
      <p>${!s.has_data ? "Importez d'abord l'historique des ventes." : s.model_error ? esc(s.model_error) : "Préparez les prévisions : un premier entraînement est nécessaire."}</p>
      ${(!s.has_data ? c.can?.write : c.can?.train) ? `<a class="btn primary" href="${!s.has_data ? c.href("data") : c.href("models", { tab: "preparer" })}">${!s.has_data ? "Importer les données" : "Préparer les prévisions"}</a>`
        : `<p class="small muted">${icon("shield")} Un analyste ou un administrateur de l'organisation doit ${!s.has_data ? "importer l'historique des ventes" : "préparer les prévisions"}. Votre rôle permet la consultation.</p>`}</div></div>`;
    return;
  }
  const H = pageHorizon(c);
  const store = c.params.store || "";
  const cls = readCls(c.params);                  // M06-L10-F : filtre descriptif (population complète, serveur)
  el.innerHTML = `<div class="card" style="padding:18px"><div class="skel" style="height:34px;width:60%"></div>
    <div class="skel" style="height:60px;margin-top:12px"></div><div class="skel" style="height:280px;margin-top:12px"></div></div>`;
  let o, d;
  try {
    [o, d] = await Promise.all([api.forecastOverview(c.space, H, store, undefined, cls), api.forecasts(c.space, H, undefined, cls, true)]);
  } catch (e) {
    if (!alive()) return;
    el.innerHTML = errorCard(e, "charger les prévisions");
    return;
  }
  if (!alive()) return;
  c.setSeriesIndex(d.rows);
  const cx = o.context;
  // même arrondi que les indicateurs (num) ; l'unité est écrite en toutes lettres quand elle est connue
  const q = (v, u) => (unitKey(u) ? `${num(v)} ${unitLabel(u, v)}` : num(v));
  const dd = (x) => dateWeek(x);

  // M06-L10-F : périmètre du filtre (séries retenues / population ; le magasin reste le périmètre de la coque)
  const clsApplied = o.context.classification ? { ...o.context.classification, kept: o.context.classification.kept_series,
    population: o.context.classification.population_series } : null;
  const emptySel = clsApplied && !clsApplied.kept;
  el.innerHTML = `
    ${contextHtml(c, o, H)}
    ${clsBar(d.classification_facets, cls, clsApplied, { unit: "séries", id: "fc-cls", fmt: { esc, num, plural }, open: clsOpen() })}
    ${emptySel ? `<div class="card">${`<div class="empty"><h2>Aucune série pour ce filtre</h2><p>Aucun produit de ce périmètre ne correspond à la classification choisie : aucune prévision n'est affichée (ce n'est pas une prévision nulle).</p></div>`}</div>` : `
    ${summaryHtml(o, q, dd)}
    ${kpisHtml(c, o)}
    ${chartZoneHtml(o)}
    ${reviewHtml(o)}
    <section aria-labelledby="fc-t-h" class="fc-zone">
      <div class="row between wrap" style="margin:24px 0 8px"><h2 id="fc-t-h" class="h2">Toutes les prévisions</h2>
        <div class="row wrap">${exportButton(c, api.csvUrl(c.space, H, cls), `previsions-${c.space}${Object.keys(cls).length ? "-filtre" : ""}.csv`)}</div></div>
      <p class="small muted" style="margin:0 0 10px">Remplir votre propre liste de produits avec ces prévisions : <a href="${c.href("fill", store ? { store } : {})}">Données et modèles › Compléter un fichier</a>.</p>
      <div class="card" id="fc-table-card"></div>
    </section>`}`;
  wireCls(el, c);
  el.querySelector("[data-cls-panel]")?.addEventListener("toggle", (e) => { try { sessionStorage.setItem(CLS_KEY, e.target.open ? "1" : "0"); } catch { /* */ } });
  if (emptySel) return;

  // horizons : paramètre d'URL (historique conservé)
  $("#fc-hz", el)?.addEventListener("click", (e) => {
    const b = e.target.closest("[data-h]");
    if (b && +b.dataset.h !== H) c.setParams({ h: b.dataset.h });
  });
  // graphique signature (une unité à la fois : quantités de nature différente jamais sur un même axe)
  const units = Object.keys(o.charts || {});
  let unit = units.includes(c.params.u) ? c.params.u : units[0];
  const drawChart = () => {
    const ch = o.charts[unit];
    const box = $("#fc-chart", el);
    if (!ch || !box) return;
    const mt = measuredThrough(cx);
    const m = signatureModel(ch, { evaluated: mt, events: o.events, closed: o.closed_days });
    const u = ch.unit;
    signatureChart(box, m, { fmt: (v) => q(v, u), showLy: $("#fc-ly", el)?.checked ?? false, compact: box.clientWidth < 520 });
    chartAlt(box, { title: `Ventes observées et prévues${unitKey(u) ? ` (${unitLabel(u, 2)})` : " (unité non précisée)"}, du ${dd(m.hist[0]?.date || cx.start)} au ${dd(cx.end)}`,
      head: ["Date", "Nature", "Quantité", "Fourchette 80 %", "Même période l'an dernier"],
      rows: signatureRows(m, { q: (v) => q(v, u), d: dateWeek, NA, evaluated: mt }).map((r) => (m.ly ? r : r.slice(0, 4))) });
    if (!m.ly) {
      const th = box.nextElementSibling?.querySelectorAll("th[scope=col]");
      if (th?.length === 5) th[4].remove();
    }
    $("#fc-band-note", el).textContent = m.hasBand ? "Fourchette à 80 % (nominal) : dans 8 jours sur 10 environ en moyenne, pas une garantie pour un jour donné."
      : `Aucune fourchette affichée : ${m.bandMotif || "non publiée pour ce périmètre"}.`;
  };
  $("#fc-unit", el)?.addEventListener("change", (e) => { unit = e.target.value; c.setParams({ u: unit }, { replace: true }); });
  $("#fc-ly", el)?.addEventListener("change", drawChart);
  drawChart();

  // produits à examiner → fiche
  $(".fc-review", el)?.addEventListener("click", (e) => {
    const a = e.target.closest("[data-open-s]");
    if (a) { e.preventDefault(); c.openSeries(a.dataset.openS, a.dataset.openP); }
  });

  tableZone($("#fc-table-card", el), c, d, o, H);
}

// --------------------------------------------------------------------------------------------- zone 1 : contexte
function contextHtml(c, o, H) {
  const cx = o.context;
  const hz = horizonChoices(cx, H);
  const ms = modelState(cx.model);
  const fresh = freshnessNote(cx, { d: dateWeek });
  const ds = cx.dataset || {};
  const st = cx.store ? ` · magasin ${esc(storeName(cx.store))}` : "";
  return `<header class="page-head fc-head">
      <div><h1>Prévisions</h1>
        <p>Du <b>${esc(dateWeek(cx.start))}</b> au <b>${esc(dateWeek(cx.end))}</b> · ${H} jours ${(() => { const e = hz.served.find((x) => x.on)?.ev; return e ? `<span class="badge ${e.tone}">${esc(e.label)}</span>` : ""; })()}${st} · modèle ${esc(cx.model?.label || cx.model?.selected || "—")}
          ${ms ? `<span class="badge ${ms.tone}">${esc(ms.text)}</span>` : ""}</p></div>
      <div class="fc-hz-box"><span class="scope-k" id="fc-hz-k">Horizon</span>
        <span class="seg" role="group" aria-labelledby="fc-hz-k" id="fc-hz">${hz.served.map((x) => `<button type="button" data-h="${x.days}" class="${x.on ? "on" : ""}" aria-pressed="${x.on}"
          title="${esc(x.ev.label + ((x.plain || x.motif) ? ` : ${x.plain || x.motif}` : ""))}">${x.days} j${x.ev.label !== "évalué" ? '<span class="fc-hz-ne" aria-hidden="true">·</span>' : ""}<span class="sr-only"> (${esc(x.ev.label)})</span></button>`).join("")}</span>
        <span class="xs muted fc-hz-legend">${hz.served.filter((x) => x.ev.label !== "évalué").length ? "· = non évalué" : ""}${hz.off.length ? `${hz.served.some((x) => x.ev.label !== "évalué") ? " · " : ""}90 j non proposé` : ""}</span></div>
    </header>
    ${fresh ? `<p class="banner accent small" role="note">${icon("info")}<span>${esc(fresh)}</span></p>` : ""}
    ${ds.aligned === false ? `<p class="banner warning small" role="note">${icon("warning")}<span>Le modèle a été entraîné sur une version antérieure de vos données. Les prévisions partent des données actuelles ; <a href="${c.href("models", { tab: "preparer" })}">préparer les prévisions</a> pour réentraîner.</span></p>` : ""}`;
}

// ------------------------------------------------------------------------------------- zone 2 : synthèse décisionnelle
function summaryHtml(o, q, d) {
  const lines = decisionSummary(o, { q: (v, u) => (unitKey(u) ? q(v, u) : `${num(v)} (unité non précisée)`), d });
  if (!lines.length) return "";
  return `<section class="card fc-summary" aria-label="En bref">${lines.map((l) => `<p>${esc(l)}</p>`).join("")}</section>`;
}

// ---------------------------------------------------------------------------------------------- zone 3 : indicateurs
function kpisHtml(c, o) {
  const k = o.kpis || {}, cx = o.context;
  const cards = [];
  for (const u of k.by_unit || []) {
    const lbl = unitKey(u.unit) ? unitLabel(u.unit, u.forecast) : "unité non précisée";
    // D-M06-79 : une unité absente est annoncée (jamais un nombre nu qui passerait pour une unité connue)
    const uMotif = !unitKey(u.unit) ? (c.expert && cx.units?.motif ? cx.units.motif : "vos données ne précisent pas l'unité de ces quantités") : "";
    cards.push(`<div class="card kpi"><div class="label">Ventes prévues${(k.by_unit.length > 1) ? ` (${esc(lbl)})` : ""}</div>
      <div class="value num">${esc(num(u.forecast))}<span class="unit">${esc(unitKey(u.unit) ? lbl : "unité non précisée")}</span></div>
      ${uMotif ? `<div class="xs muted" data-unit-unknown>${esc(uMotif.charAt(0).toUpperCase() + uMotif.slice(1))}.</div>` : ""}
      <div class="foot">${u.previous_days && !u.previous_days.complete && u.previous != null
        ? `<span class="badge warning">comparaison partielle</span> ${esc(num(u.previous))} connus les ${cx.horizon} jours précédents (${esc(num(u.previous_days.observed, 0))} jours-séries sur ${esc(num(u.previous_days.expected, 0))})${c.expert && u.delta_pct_available != null ? ` · écart arithmétique ${esc(spct(u.delta_pct_available))}, non comparable` : ""}`
        : u.previous != null ? `${delta(u.delta_pct)} vs ${esc(num(u.previous))} les ${cx.horizon} jours précédents` : "période précédente non disponible"}
        ${u.last_year != null ? `<span>· ${esc(num(u.last_year))} l'an dernier</span>` : ""}${k.totals?.partial ? '<span class="badge warning">partiel</span>' : ""}</div></div>`);
  }
  const rev = k.revenue;
  if (rev?.by_currency?.length) {
    cards.push(`<div class="card kpi"><div class="label">Chiffre d'affaires prévu</div>
      <div class="value num">${rev.by_currency.map((r) => { const p = moneyParts(r.known, false, r.currency); return `${esc(p.value)}${p.note ? `<span class="unit">${esc(p.note)}</span>` : ""}`; }).join(" · ")}</div>
      ${rev.by_currency.some((r) => !r.currency) ? '<div class="xs muted" data-currency-unknown>Vos données ne précisent pas la devise de ces prix : le montant est affiché sans symbole monétaire.</div>' : ""}
      <div class="foot">${rev.partial ? `<span class="badge warning">partiel</span> ${plural(rev.by_currency.reduce((a, r) => a + r.series_unpriced, 0), "série sans prix connu", "séries sans prix connu")}` : "prix connus de toutes les séries"}
        ${rev.by_currency.length > 1 ? " · devises jamais additionnées" : ""}</div></div>`);
  }
  const sr = k.series || {};
  cards.push(`<div class="card kpi"><div class="label">Séries prévues</div>
    <div class="value num">${esc(num(sr.forecast, 0))}</div>
    <div class="foot">${sr.abstained ? `<span class="badge critical">${sr.abstained} sans prévision</span>` : ""}${sr.fallback ? `<span class="badge warning">${sr.fallback} en repli</span>` : ""}${sr.zero_rule ? `<span class="badge info">${c.expert ? plural(sr.zero_rule, "nulle (Z1)", "nulles (Z1)") : plural(sr.zero_rule, "nulle : longue absence de vente", "nulles : longue absence de vente")}</span>` : ""}${!sr.abstained && !sr.fallback && !sr.zero_rule ? "toutes prévues par le modèle" : ""}</div></div>`);
  const er = k.error;
  if (er) {
    cards.push(`<div class="card kpi"><div class="label">Erreur mesurée (semaine)</div>
      <div class="value num">${er.weekly_WAPE != null ? esc(pct(er.weekly_WAPE)) : NA}</div>
      <div class="foot">${esc(er.meaning)}.${measuredThrough(cx) === 0 ? ' <span class="badge warning">effectif insuffisant pour qualifier l\'horizon : indicatif</span>' : ""}${c.expert ? ` WAPE jour ${esc(pct(er.WAPE))} · biais ${esc(pct(er.bias_pct))}${er.MASE != null ? ` · MASE ${esc(num(er.MASE, 2))}` : ""}` : ""}
        <a href="${c.href("models")}">Fiabilité</a></div></div>`);
  }
  return `<section class="kpis fc-kpis" aria-label="Indicateurs">${cards.join("")}</section>`;
}

// ------------------------------------------------------------------------------------- zone 4 : graphique signature
function chartZoneHtml(o) {
  const units = Object.keys(o.charts || {});
  if (!units.length) return "";
  const lyAvail = units.some((u) => o.charts[u].last_year);
  const pl = planReading(o.context.plan);
  return `<section class="card fc-chart-card" aria-labelledby="fc-c-h">
    <div class="row between wrap" style="gap:8px"><h2 id="fc-c-h" class="h2">Ventes observées et prévues${o.context.store ? "" : " · tout le réseau"}</h2>
      <div class="row wrap" style="gap:12px">
        ${units.length > 1 ? `<label class="small">Unité <select class="select" id="fc-unit">${units.map((u) => `<option value="${esc(u)}">${esc(unitKey(u) ? unitLabel(u, 2) : "unité non précisée")}</option>`).join("")}</select></label>` : ""}
        ${lyAvail ? '<label class="small row" style="gap:6px"><input type="checkbox" id="fc-ly"> Comparer à l\'an dernier</label>' : ""}
      </div></div>
    ${units.length > 1 ? '<p class="xs muted" style="margin:4px 0 0">Une unité à la fois : des quantités de nature différente ne partagent jamais un axe.</p>' : ""}
    <div class="chart tall" id="fc-chart"></div>
    <p class="xs muted" id="fc-band-note" style="margin:6px 0 0"></p>
    ${o.events?.length && pl ? `<p class="xs muted" style="margin:4px 0 0">Promotions déclarées : le modèle actif ${esc(pl.promo)}.</p>` : ""}
  </section>`;
}

// ------------------------------------------------------------------------------------- zone 5 : produits à examiner
function reviewHtml(o) {
  const gs = o.review?.groups || [];
  if (!gs.length) return `<section class="fc-review card" aria-labelledby="fc-r-h"><h2 id="fc-r-h" class="h2">Produits à examiner</h2>
    <p class="small muted">Aucun produit sans prévision, en repli, à prévision nulle, à forte évolution ou en promotion déclarée sur la période.</p></section>`;
  return `<section class="fc-review" aria-labelledby="fc-r-h"><h2 id="fc-r-h" class="h2" style="margin:24px 0 4px">Produits à examiner</h2>
    <p class="small muted" style="margin:0 0 10px">Regroupés par motif ; aucun classement par « risque ». Ordre dans chaque groupe : ${"code produit, ou variation relative pour les fortes évolutions"}.</p>
    <div class="fc-review-grid">${gs.map((g) => {
      const R = REVIEW[g.id] || { title: g.id, text: "" };
      const more = g.count > g.items.length ? `<p class="xs muted">${g.items.length} premiers sur ${g.count} : utilisez le filtre « Méthode » du tableau.</p>` : "";
      return `<details class="card fc-group" data-group="${esc(g.id)}" ${g.id === "abstention" ? "open" : ""}>
        <summary><b>${esc(R.title)}</b> <span class="n">${num(g.count, 0)}</span></summary>
        <p class="xs muted">${esc(R.text)}</p>
        <ul class="fc-items">${g.items.map((it) => `<li><a href="#" data-open-s="${esc(it.store)}" data-open-p="${esc(it.product)}">${esc(it.product)}</a>
          <span class="xs muted">${esc(storeName(it.store))}${it.delta_pct != null ? ` · ${it.delta_pct > 0 ? "+" : "−"}${Math.abs(it.delta_pct * 100).toFixed(0)} %` : ""}${it.promo_days ? ` · ${it.promo_days} j de promotion` : ""}</span></li>`).join("")}</ul>${more}
      </details>`;
    }).join("")}</div></section>`;
}

// ------------------------------------------------------------------------------------- zone 6 : tableau détaillé
function tableZone(box, c, d, o, H) {
  const p = c.params;
  const ab = o.abstained || [];                 // déjà restreintes au magasin par le serveur
  const abRows = ab.map((x) => {
    const k = String(x.key), i = k.indexOf(" / ");
    return { key: k, store: i < 0 ? "" : k.slice(0, i), product: i < 0 ? k : k.slice(i + 3), abstained: true, motif: x.motif,
      methods: ["abstention"] };
  });
  const st = { q: p.q || "", product: p.product || "", rel: p.rel || "", prof: p.prof || "", unit: p.unit || "",
    cur: p.cur || "", trend: p.trend || "", meth: p.meth || "", sort: p.sort || "forecast", dir: p.dir || "desc", page: 0 };
  const products = [...new Set(d.rows.map((r) => r.product))].sort(cmp);
  const hasRev = d.rows.some((r) => r.revenue != null);
  const hasStock = d.rows.some((r) => r.stock_90 != null);
  const hasProfile = d.rows.some((r) => r.profile);
  for (const r of d.rows) {
    const wk = r.read_weekly && r.weekly_wape != null;
    r.wape_shown = wk ? r.weekly_wape : r.wape;
    r.rel_shown = wk ? r.reliability_week : r.reliability;
    r.per_week = wk;
  }
  const units = [...new Set(d.rows.map((r) => r.unit ?? ""))];
  const curs = [...new Set(d.rows.filter((r) => r.revenue != null).map((r) => r.currency ?? ""))];
  const meths = methodFilterValues(d.rows, ab);
  const cols = COLS.filter((x) => (x.opt !== "revenue" || hasRev) && (x.opt !== "stock" || (hasStock && c.expert)) && (x.opt !== "profile" || hasProfile));
  const profiles = Object.keys(PROFILE).filter((k) => d.rows.some((r) => r.profile === k));
  const sel = (id, label, cur, opts) => `<select class="select" id="${id}" aria-label="${label}"><option value="">${label} : toutes</option>${opts.map(([v, l]) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>`;
  box.innerHTML = `
      <div class="toolbar">
        <div class="search grow" style="max-width:320px">${icon("search")}<input class="input" id="f-q" placeholder="Rechercher magasin ou produit…" value="${esc(st.q)}" aria-label="Rechercher"></div>
        <button class="btn ghost sm fc-more-btn" type="button" id="f-morebtn" aria-controls="f-more" aria-expanded="false">${icon("plus")}Filtres<span id="f-nact"></span></button>
        <div class="fc-more" id="f-more">
        <select class="select" id="f-product" aria-label="Produit"><option value="">Tous les produits</option>${products.map((x) => `<option ${x === st.product ? "selected" : ""}>${esc(x)}</option>`).join("")}</select>
        ${meths.length > 1 ? sel("f-meth", "Méthode", st.meth, meths.map((m) => [m, METHOD_FILTER_LABEL[m]])) : ""}
        ${sel("f-trend", "Variation", st.trend, [["hausse", "En hausse (> +5 %)"], ["baisse", "En baisse (< −5 %)"], ["stable", "Stable (±5 %)"], ["inconnue", "Non calculable"]])}
        ${units.length > 1 ? sel("f-unit", "Unité", st.unit, units.map((u) => [u, unitKey(u) ? unitLabel(u, 2) : "non précisée"])) : ""}
        ${curs.length > 1 ? sel("f-cur", "Devise", st.cur, curs.map((x) => [x, x || "non précisée"])) : ""}
        ${profiles.length > 1 ? `<select class="select" id="f-prof" aria-label="Type de ventes"><option value="">Tous les types de ventes</option>${profiles.map((x) => `<option value="${x}" ${x === st.prof ? "selected" : ""}>${PROFILE[x].label}</option>`).join("")}</select>` : ""}
        </div>
        <div class="chips" id="f-rel" role="group" aria-label="Fiabilité"></div>
        <button class="btn ghost sm" id="f-clear">${icon("x")}Effacer</button>
      </div>
      <div class="row between" style="padding:10px 14px;border-bottom:1px solid var(--border);gap:12px;flex-wrap:wrap">
        <span class="small" id="f-sum" aria-live="polite"></span><span class="xs muted">Écart : erreur mesurée sur des mois jamais vus, par jour, ou par semaine (« /sem. ») pour les ventes irrégulières${c.expert ? " (WAPE test jour ou hebdo)" : ""}.${hasStock && c.expert ? ` Quantile 90 % ventes 7 j : quantile nominal des ventes prévues sur 7 jours, étalonné en commun sur tous vos produits ; ni un niveau de service garanti par produit, ni une quantité à commander ; décisions de commande : onglet Stocks.` : ""}</span>
      </div>
      <div class="table-wrap" style="max-height:calc(100vh - 260px);min-height:320px"><table class="t" id="f-table"><caption class="sr-only">Prévisions par magasin et par produit, du ${esc(dateShort(o.context.start))} au ${esc(dateShort(o.context.end))}</caption>
        <thead><tr>${cols.map((x) => `<th scope="col" class="${x.r ? "r" : ""} ${x.nosort ? "" : "sortable"}" data-k="${x.k}" ${x.title ? `title="${x.title}"` : ""} ${x.nosort ? "" : 'tabindex="0"'}>${x.label}${x.nosort ? "" : '<span class="arrow"></span>'}</th>`).join("")}</tr></thead>
        <tbody></tbody></table></div>
      <div class="pager"><span class="small muted" id="f-pageinfo"></span>
        <div class="row"><button class="btn sm icon" id="f-prev" aria-label="Page précédente">${icon("left")}</button>
        <button class="btn sm icon" id="f-next" aria-label="Page suivante">${icon("right")}</button></div></div>`;

  const tbody = $("#f-table tbody", box);
  let filtered = [];
  const sync = () => {
    const qq = { ...c.params, q: st.q, product: st.product, rel: st.rel, prof: st.prof, unit: st.unit, cur: st.cur,
      trend: st.trend, meth: st.meth, sort: st.sort, dir: st.dir };
    for (const k of Object.keys(qq)) if (!qq[k] || (k === "sort" && qq[k] === "forecast") || (k === "dir" && qq[k] === "desc")) delete qq[k];
    delete qq.serie;
    history.replaceState(null, "", c.href("forecasts", qq));
    c.params = qq;
  };
  const apply = () => {
    const words = st.q.toLowerCase().split(/\s+/).filter(Boolean);
    const all = [...d.rows, ...abRows];
    const base = all.filter((r) => (!p.store || r.store === p.store) && (!st.product || r.product === st.product) &&
      (!st.prof || r.profile === st.prof) && (!st.unit || (r.unit ?? "") === st.unit) && (!st.cur || (r.currency ?? "") === st.cur) &&
      (!st.trend || (r.abstained ? false : (trendOf(r) ?? "inconnue") === st.trend)) && rowMatchesMethod(r, st.meth) &&
      words.every((w) => r.key.toLowerCase().includes(w)));
    const counts = Object.fromEntries(Object.keys(RELIA).map((k) => [k, base.filter((r) => r.rel_shown === k).length]));
    const nSec = ["product", "prof", "unit", "cur", "trend", "meth"].filter((k) => st[k]).length;   // M06-L11 (UX-132) : une restriction repliée reste comptée
    $("#f-nact", box).textContent = nSec ? ` (${nSec} actif${nSec > 1 ? "s" : ""})` : "";
    $("#f-rel", box).innerHTML = [["", "Toutes", base.length], ...Object.entries(RELIA).filter(([k]) => counts[k]).map(([k, v]) => [k, v.label, counts[k]])]
      .map(([k, l, n]) => `<button class="chip ${st.rel === k ? "on" : ""}" data-rel="${k}" aria-pressed="${st.rel === k}">${l} <span class="n">${num(n, 0)}</span></button>`).join("");
    filtered = base.filter((r) => !st.rel || r.rel_shown === st.rel);
    const dir = st.dir === "asc" ? 1 : -1;
    const RO = { insuffisante: 0, faible: 1, moyenne: 2, bonne: 3, inconnue: 4 };
    const gk = QTY_COLS.has(st.sort) ? "unit" : st.sort === "revenue" ? "currency" : null;
    const grouped = gk && new Set(filtered.map((r) => r[gk] ?? "")).size > 1;
    filtered.sort((a, b) => {
      if (a.abstained !== b.abstained) return a.abstained ? 1 : -1;       // sans prévision : en fin, jamais classées comme 0
      if (grouped && (a[gk] ?? "") !== (b[gk] ?? "")) return cmp(a[gk] ?? "", b[gk] ?? "");
      let x = a[st.sort], y = b[st.sort];
      if (st.sort === "rel_shown") { x = RO[x]; y = RO[y]; }
      if (x == null && y == null) return cmp(a.key, b.key);
      if (x == null) return 1;
      if (y == null) return -1;
      return (typeof x === "string" ? cmp(x, y) : x - y) * dir;
    });
    const group = (rows, k) => rows.reduce((m, r) => { const g = r[k] ?? ""; (m[g] = m[g] || []).push(r); return m; }, {});
    const fr = filtered.filter((r) => !r.abstained);
    const byUnit = Object.entries(group(fr, "unit"));
    const qtyTxt = byUnit.map(([u, rs]) => {
      const tot = rs.reduce((a, r) => a + (r.forecast || 0), 0), prev = rs.reduce((a, r) => a + (r.previous || 0), 0);
      // D-M06-81 : variation de la sélection seulement si la période précédente est complète pour toutes ses séries
      const partial = rs.some((r) => r.previous_days != null && r.previous_days < H);
      return `<b class="num">${num(tot)}</b> ${esc(unitKey(u) ? unitLabel(u, tot) : "(unité non précisée)")} ${fem(u) ? "prévue" : "prévu"}${Math.abs(tot) >= 2 ? "s" : ""} ${byUnit.length === 1 ? (partial ? '<span class="badge warning" title="Des jours de la période précédente sont inconnus pour certaines séries : aucune évolution comparable">comparaison partielle</span>' : delta(prev ? (tot - prev) / prev : null)) : ""}`;
    }).join(" · ") + (byUnit.length > 1 ? ` <span class="muted">(plusieurs unités : jamais additionnées)</span>` : "");
    const byCur = Object.entries(group(fr.filter((r) => r.revenue != null), "currency"));
    const noPrice = fr.filter((r) => r.revenue == null).length;
    const revAmt = byCur.map(([cur, rs]) => `<b class="num">${money(rs.reduce((a, r) => a + r.revenue, 0), false, cur || null)}</b>`).join(" · ")
      + (byCur.length > 1 ? ` <span class="muted">(plusieurs devises : jamais additionnées)</span>` : "");
    const revTxt = !byCur.length ? (noPrice ? ` · CA prévu inconnu : ${plural(noPrice, "série sans prix", "séries sans prix")}` : "")
      : noPrice ? ` · CA prévu <b>partiel</b> : ${revAmt} connu, ${plural(noPrice, "série sans prix", "séries sans prix")}` : ` · ${revAmt} de CA prévu`;
    const nAb = filtered.length - fr.length;
    $("#f-sum", box).innerHTML = `<b>${num(filtered.length, 0)}</b> ${filtered.length > 1 ? "séries" : "série"}${nAb ? ` dont ${nAb} sans prévision (total partiel)` : ""} · ${qtyTxt}${hasRev ? revTxt : ""}${grouped
      ? ` <span class="muted" data-sort-grouped="${gk}">· tri par ${gk === "unit" ? "unité" : "devise"} puis par valeur : les ${gk === "unit" ? "quantités d'unités" : "montants de devises"} différentes ne sont pas classées ensemble</span>` : ""}`;
    $$("#f-table th", box).forEach((th) => {
      const on = th.dataset.k === st.sort;
      th.classList.toggle("sorted", on);
      if (th.classList.contains("sortable")) th.setAttribute("aria-sort", on ? (st.dir === "asc" ? "ascending" : "descending") : "none");
      const a = th.querySelector(".arrow");
      if (a) a.textContent = on ? (st.dir === "asc" ? " ↑" : " ↓") : " ↕";
    });
    st.page = Math.min(st.page, Math.max(0, Math.ceil(filtered.length / PAGE) - 1));
    draw();
    sync();
  };
  const draw = () => {
    const rows = filtered.slice(st.page * PAGE, st.page * PAGE + PAGE);
    tbody.innerHTML = rows.length ? rows.map((r) => `<tr class="click${r.abstained ? " fc-ab" : ""}" tabindex="0" data-s="${esc(r.store)}" data-p="${esc(r.product)}">
      ${cols.map((x) => cell(x.k, r, c, H)).join("")}</tr>`).join("")
      : `<tr><td colspan="${cols.length}"><div class="empty" style="padding:32px">${icon("search", "xl")}<h3>Aucune série ne correspond</h3><p>Modifiez la recherche ou les filtres.</p></div></td></tr>`;
    // M06-L09-BIS : libellé et classification du référentiel sous le code (description seulement)
    decorate(tbody, c.space, { rowSel: "tr[data-p]", codeOf: (tr) => tr.dataset.p, cellOf: (tr) => tr.firstElementChild });
    const n = filtered.length;
    $("#f-pageinfo", box).textContent = n ? `${num(st.page * PAGE + 1, 0)}–${num(Math.min(n, (st.page + 1) * PAGE), 0)} sur ${num(n, 0)}` : "";
    $("#f-prev", box).disabled = st.page === 0;
    $("#f-next", box).disabled = (st.page + 1) * PAGE >= n;
  };
  let tq;
  $("#f-q", box).addEventListener("input", (e) => { clearTimeout(tq); tq = setTimeout(() => { st.q = e.target.value.trim(); st.page = 0; apply(); }, 120); });
  for (const [id, k] of [["f-prof", "prof"], ["f-product", "product"], ["f-unit", "unit"], ["f-cur", "cur"], ["f-trend", "trend"], ["f-meth", "meth"]]) {
    $(`#${id}`, box)?.addEventListener("change", (e) => { st[k] = e.target.value; st.page = 0; apply(); });
  }
  const more = $("#f-more", box), moreBtn = $("#f-morebtn", box);
  const setMore = (open) => { more.classList.toggle("open", open); moreBtn.setAttribute("aria-expanded", String(open)); };
  setMore(["product", "prof", "unit", "cur", "trend", "meth"].some((k) => st[k]));
  moreBtn.addEventListener("click", () => setMore(!more.classList.contains("open")));
  $("#f-rel", box).addEventListener("click", (e) => { const b = e.target.closest("[data-rel]"); if (b) { st.rel = b.dataset.rel; st.page = 0; apply(); } });
  $("#f-clear", box).addEventListener("click", () => {
    Object.assign(st, { q: "", product: "", rel: "", prof: "", unit: "", cur: "", trend: "", meth: "", page: 0 });   // le magasin appartient au périmètre (coque)
    $("#f-q", box).value = "";
    for (const id of ["f-product", "f-prof", "f-unit", "f-cur", "f-trend", "f-meth"]) if ($(`#${id}`, box)) $(`#${id}`, box).value = "";
    apply();
  });
  const sortBy = (th) => {
    const k = th.dataset.k;
    if (st.sort === k) st.dir = st.dir === "asc" ? "desc" : "asc";
    else { st.sort = k; st.dir = ["store", "product"].includes(k) ? "asc" : "desc"; }
    apply();
  };
  $("#f-table thead", box).addEventListener("click", (e) => { const th = e.target.closest("th.sortable"); if (th) sortBy(th); });
  $("#f-table thead", box).addEventListener("keydown", (e) => { const th = e.target.closest("th.sortable"); if (th && e.key === "Enter") sortBy(th); });
  $("#f-prev", box).addEventListener("click", () => { st.page--; draw(); $(".table-wrap", box).scrollTop = 0; });
  $("#f-next", box).addEventListener("click", () => { st.page++; draw(); $(".table-wrap", box).scrollTop = 0; });
  const open = (tr) => c.openSeries(tr.dataset.s, tr.dataset.p);
  tbody.addEventListener("click", (e) => { const tr = e.target.closest("tr[data-s]"); if (tr) open(tr); });
  tbody.addEventListener("keydown", (e) => {
    const tr = e.target.closest("tr[data-s]");
    if (!tr) return;
    if (e.key === "Enter") open(tr);
    if (e.key === "ArrowDown") { tr.nextElementSibling?.focus(); e.preventDefault(); }
    if (e.key === "ArrowUp") { tr.previousElementSibling?.focus(); e.preventDefault(); }
  });
  apply();
}

const cmp = (a, b) => String(a).localeCompare(String(b), "fr", { numeric: true });

function cell(k, r) {
  if (r.abstained) {
    switch (k) {
      case "store": return `<td class="nowrap">${esc(storeName(r.store))}</td>`;
      case "product": return `<td class="strong">${esc(r.product)}</td>`;
      case "forecast": return `<td class="r"><span class="muted">${NA}</span></td>`;
      case "method": return `<td><span class="badge critical" title="${esc(r.motif)}">Indisponible</span></td>`;
      default: return '<td class="muted">—</td>';
    }
  }
  switch (k) {
    case "store": return `<td class="nowrap">${esc(storeName(r.store))}</td>`;
    // M06-L07 (UX-61) : un prix saisi dans un plan n'est PAS lu par la prévision (dernier prix connu prolongé,
    // D-M04-21) ; une promotion n'est prise en compte que si le modèle actif lit les variables planifiées
    case "product": return `<td class="strong">${esc(r.product)}${r.plan_promo_days ? ` <span class="badge info" title="Promotion déclarée dans votre plan : ${plural(r.plan_promo_days, "jour", "jours")} sur la période. Voir « Événements à venir » pour savoir si le modèle actif la lit.">Promo</span>` : ""}${r.plan_price_days ? ` <span class="badge" title="Prix saisi dans votre plan : ${plural(r.plan_price_days, "jour", "jours")}. Il n'est pas utilisé par la prévision : le dernier prix connu est prolongé.">Prix non utilisé</span>` : ""}</td>`;
    case "spark": return `<td>${sparkline(r.spark, r.spark_fc, 132, 28)}</td>`;
    case "forecast": return `<td class="r strong">${esc(formatQty(r.forecast, r.unit))}</td>`;
    case "previous": return `<td class="r muted">${num(r.previous)}</td>`;
    case "delta_pct": return r.delta_pct == null && r.previous_days != null && r.delta_pct_available !== undefined && r.delta_pct_available !== null
      ? `<td class="r"><span class="badge warning" title="${esc(`Période précédente incomplète : ${r.previous_days} jours connus. Aucune évolution comparable.`)}">partielle</span></td>`
      : `<td class="r">${delta(r.delta_pct)}</td>`;
    case "method": {
      const m = mainMethod(r.methods);
      const M = METHOD[m];
      return `<td>${M && m !== "modele" ? `<span class="badge ${M.tone}" title="${esc((r.methods || []).map((x) => METHOD[x]?.short || x).join(", "))}">${esc(M.short)}</span>` : '<span class="xs muted">Modèle</span>'}</td>`;
    }
    case "revenue": return `<td class="r">${money(r.revenue, false, r.currency)}</td>`;
    case "stock_90": return `<td class="r">${num(r.stock_90)}</td>`;
    case "profile": return `<td>${profileBadge(r.profile)}</td>`;
    case "wape_shown": return `<td class="r">${pct(r.wape_shown)}${r.per_week ? '<span class="xs muted"> /sem.</span>' : ""}</td>`;
    case "rel_shown": return `<td>${reliaBadge(r.rel_shown, (r.per_week ? "Mesurée sur le total de la semaine. " : "") + (r.bias != null ? `Biais au test : ${(r.bias * 100).toFixed(1)} %` : ""))}</td>`;
    default: return "<td></td>";
  }
}
