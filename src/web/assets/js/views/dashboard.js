// Synthèse, accueil de « Piloter » (M06-L03, D-M06-33). Six zones, dans l'ordre de lecture :
//   1. contexte (période prévue, périmètre, dernières ventes, date de référence du serveur, actions autorisées) ;
//   2. situation (faits déterministes : alertes du serveur, horizon non évalué, tâche en cours ; jamais « saine ») ;
//   3. indicateurs (peu nombreux, unité, période, périmètre et provenance ; action utile s'ils ne sont pas calculables) ;
//   4. graphique dominant (observé et prévision distincts, fourchette seulement si elle existe, une unité à la fois) ;
//   5. priorités opérationnelles (résultats DÉJÀ calculés : stocks M05 lus, variations attendues ; aucun score) ;
//   6. analyses secondaires (repliées : lecture des prévisions, répartitions, informations).
// Aucune valeur n'est inventée : absente = dite absente ; partielle = dite partielle ; jamais d'addition d'unités
// ou de devises différentes ; un écart moyen (WAPE) n'est jamais présenté comme une « précision » ou une probabilité.
import { api } from "../api.js";
import { trainWithConsent } from "./consent.js";
import { altTableHtml, compareBars, forecastChart } from "../charts.js";
import {
  $, $$, exportButton, clock, date, dateShort, dateWeek, duration, empty, esc, icon, jobProgress, money, moneyParts, num, pct, plainStep,
  plural, PROFILE, profileBadge, skeleton, spct, toast, toastError, storeName, seriesLabel,
} from "../ui.js";
import { formatForecastQty, formatNumber, formatQty, unitKey, unitLabel } from "../format.js";
import { totalBandInfo } from "../bands.js";
import { bandMotif } from "../motifs.js";
import { describeJobError } from "../errors.js";
import { kpiAction, kpiCell, sectionHead, statusItem, variation, viewToggle } from "../components.js";

const RUNNING = ["running", "queued", "claimed", "cancelling"];
const unitChoice = new Map();           // unité consultée par espace (le graphique total ne mélange jamais deux unités)

export async function render(el, c, alive) {
  const s = c.summary;
  if (s.error) throw new Error(s.error);
  if (!s.has_data) return onboarding(el, c, "data");
  if (!s.run) return onboarding(el, c, "train");

  el.innerHTML = skeleton(2);
  const d = await api.dashboard(c.space, c.horizon);
  if (!alive()) return;
  const k = d.kpi, run = s.run, t = run.test || {};
  const fr = s.freshness || {};
  const H = k.horizon;
  const evaluated = d.total.evaluated_horizon || run.horizon;

  el.innerHTML = `
    ${head(c, s, k, fr)}
    ${situation(c, s, d, k, fr, evaluated)}
    <section class="sy-kpis" aria-label="Indicateurs de la période">${kpis(c, s, k, t, run)}</section>
    <div class="sy-main">
      <section class="card sy-chart" aria-labelledby="tot-t">${chartSection(c, d, k)}</section>
      <section class="card sy-prio" aria-labelledby="prio-t">
        ${sectionHead("Priorités", "Tirées des résultats déjà calculés, sans score.", "", 2).replace("<h2>", '<h2 id="prio-t">')}
        <div id="prio-body">${priorities(c, d, k, null)}</div>
      </section>
    </div>
    <section class="sy-more" aria-label="Analyses secondaires">${secondary(c, d, k)}</section>`;

  drawTotal(el, c, d, k);
  wireSecondary(el, c, d, H);
  $$("[data-series]", el).forEach((n) => n.addEventListener("click", (e) => {
    e.preventDefault();
    const [st, pr] = n.dataset.series.split(" / ");
    c.openSeries(st, pr);
  }));

  // Stocks (M05) : lecture du résumé DÉJÀ calculé, après l'affichage principal (jamais bloquante, jamais recalculée)
  api.inv.summary(c.space).then((inv) => {
    const pb = $("#prio-body", el);
    if (!alive() || !document.body.contains(el) || !pb) return;      // contenu remplacé entre-temps : rien à compléter
    pb.innerHTML = priorities(c, d, k, inv);
    stockStatus(el, c, inv);
    $$("#prio-body [data-series]", el).forEach((n) => n.addEventListener("click", (e) => {
      e.preventDefault();
      const [st, pr] = n.dataset.series.split(" / ");
      c.openSeries(st, pr);
    }));
  }, (e) => {
    const pb = $("#prio-body", el);
    if (!alive() || e?.name === "AbortError" || !document.body.contains(el) || !pb) return;
    pb.innerHTML = priorities(c, d, k, { error: e?.status === 403 ? "forbidden" : "unavailable" });
    stockStatus(el, c, { error: e?.status === 403 ? "forbidden" : "unavailable" });
  });
}

// M06-L05 (L05-A) : la situation dit de quoi elle parle. « Aucune alerte » porte sur les PRÉVISIONS ; les stocks ont
// leur propre ligne, nombre de produits = priorités publiées (chaque produit une seule fois, aucun double comptage).
// Une situation de stock illisible ou périmée n'est jamais résumée positivement.
function stockStatus(el, c, inv) {
  const box = $("#st-stock", el);
  if (!box) return;
  let html = "", attn = false;
  if (inv?.error === "unavailable") html = `${icon("info")}<span>Situation des stocks non lue pour le moment : cette synthèse ne couvre que les prévisions.</span>`;
  else if (inv && !inv.error && inv.quality?.total) {
    const n = inv.priorities?.total || 0;
    const r = inv.recommendations;
    const fresh = r?.stale?.freshness?.status || (r?.stale?.stale ? "perimee" : null);
    const old = fresh && fresh !== "actuelle";
    if (n) {
      attn = true;
      html = `${icon("warning")}<span>Stocks : ${esc(plural(n, "référence magasin × produit à vérifier", "références magasin × produit à vérifier"))}${old ? " (selon des recommandations qui ne décrivent pas aujourd'hui)" : ""}.
        <a href="${c.href("stocks", { tab: "produits" })}">Ouvrir la file de travail</a></span>`;
    } else if (!r) html = `${icon("info")}<span>Stocks : recommandations non calculées ; aucune vérification de stock n'est évaluée.</span>`;
    else if (old) { attn = true; html = `${icon("warning")}<span>Stocks : les recommandations ne décrivent pas la situation d'aujourd'hui.</span>`; }
    else html = `${icon("info")}<span>Stocks : aucune situation à vérifier selon les règles publiées.</span>`;
  }
  box.innerHTML = html;
  box.hidden = !html;
  const sec = box.closest(".sy-status");
  if (sec && attn) sec.classList.add("attn");          // M06-L10-BIS : reste compacte (ligne des stocks sous la première)
}

// ---------------------------------------------------------------- Zone 1 : contexte
const FRESH = {
  a_jour: { cls: "good", ic: "good", text: "à jour" },
  a_completer: { cls: "warning", ic: "warning", text: "à compléter" },
  ancienne: { cls: "serious", ic: "warning", text: "anciennes" },
  sans_donnees: { cls: "info", ic: "info", text: "aucune" },
};

// M06-L10-BIS (lot A) : contexte sur une ligne (libellé et valeur côte à côte) ; le périmètre distingue produits
// distincts, magasins et références magasin × produit (une « série » = une référence) ; fraîcheur en premier regard.
function head(c, s, k, fr) {
  const ref = fr.reference_date;
  const past = ref && k.end < ref;                      // toute la période prévue est antérieure à la date du serveur
  const started = ref && !past && k.start < ref;
  const nS = s.stats?.n_stores, nP = s.stats?.n_products, nR = s.n_series;
  const scope = [nP != null ? plural(nP, "produit distinct", "produits distincts") : null,
    nS != null ? plural(nS, "magasin", "magasins") : null,
    nR != null ? plural(nR, "référence magasin × produit", "références magasin × produit") : null].filter(Boolean).join(", ");
  const f = FRESH[fr.status] || FRESH.sans_donnees;
  const age = fr.age_days == null ? "" : fr.age_days <= 0 ? "dernier jour connu = veille ou jour même" : `il y a ${plural(fr.age_days, "jour", "jours")}`;
  return `<header class="sy-head">
    <div class="sy-title"><h1>Synthèse</h1></div>
    <div class="sy-actions">
      ${exportButton(c, api.csvUrl(c.space, c.horizon), `previsions-${c.space}.csv`)}
      <a class="btn primary" href="${c.href("forecasts")}">${icon("table")}Toutes les prévisions</a>
    </div>
      <dl class="sy-facts">
        <div><dt>Dernières ventes</dt><dd>${esc(date(fr.data_end || s.data_end))} <span class="tag ${f.cls}">${icon(f.ic)}${esc(f.text)}</span>
          ${age ? `<span class="muted nowrap">${esc(age)}</span>` : ""}</dd></div>
        <div><dt>Période prévue</dt><dd>${esc(dateWeek(k.start))} – ${esc(dateWeek(k.end))} <span class="muted">(${k.horizon} jours)</span>
          ${past ? '<span class="tag serious">période passée</span>' : started ? '<span class="tag warning">déjà commencée</span>' : ""}</dd></div>
        <div><dt>Date de référence</dt><dd>${esc(date(ref))} <span class="muted">(serveur)</span></dd></div>
        <div class="sy-scope"><dt>Périmètre</dt><dd>Tout le réseau${scope ? ` <span class="muted">· ${esc(scope)}</span>` : ""}</dd></div>
      </dl>
  </header>`;
}

// ---------------------------------------------------------------- Zone 2 : situation
// Actions proposées selon le rôle (le serveur reste l'autorité) ; un lecteur voit le fait sans bouton inutile.
function alertAction(c, a) {
  const tt = a.title || "";
  if (/^Vos ventes s'arrêtent/.test(tt) && c.can?.write) return { href: c.href("data"), label: "Importer des ventes" };
  if (/^(De nouvelles ventes|Vos données ont changé)/.test(tt) && c.can?.train) return { href: c.href("models"), label: "Mettre à jour" };
  if (/^Totaux partiels/.test(tt)) return { href: c.href("models"), label: "Voir les séries" };
  return null;
}

// M06-L04 (D-M06-42) : ordre de lecture par nature, publié par le serveur (`category`) : 1 données inutilisables ou
// obsolètes, 2 action pour retrouver une situation exploitable, 3 risques opérationnels, 4 limites de fiabilité,
// 5 informations ; puis par gravité. En mode simple, le détail des limites de fiabilité est replié (jamais retiré).
const LEVEL_RANK = { critical: 0, serious: 1, warning: 2, info: 3 };
function situation(c, s, d, k, fr, evaluated) {
  const items = [];
  const job = s.job;
  if (job && RUNNING.includes(job.state)) {
    items.push({ level: "info", category: 2, title: job.state === "queued" ? "Mise à jour des prévisions en attente" : "Mise à jour des prévisions en cours",
      detail: `${plainStep(job.step)}. Les chiffres affichés restent ceux du modèle en service jusqu'à la fin de la tâche.`,
      action: { href: c.href("models"), label: "Suivre" } });
  }
  if (k.horizon > evaluated) {
    items.push({ level: "warning", category: 4, title: `Horizon de ${k.horizon} jours : erreur non mesurée au-delà de ${evaluated} jours`,
      detail: `Le modèle a été vérifié sur ${evaluated} jours ; au-delà, la prévision est indicative.` });
  }
  const serious = (d.alerts || []).filter((a) => a.level !== "info" && a.level !== "good");
  for (const a of serious) items.push({ ...a, action: alertAction(c, a) });
  items.sort((a, b) => ((a.category ?? 3) - (b.category ?? 3)) || ((LEVEL_RANK[a.level] ?? 4) - (LEVEL_RANK[b.level] ?? 4)));
  const nAttn = items.filter((x) => x.level !== "info").length;
  const limits = "Seuls les contrôles publiés sont effectués (fraîcheur des ventes, version des données, écart mesuré, "
    + "biais, suivi depuis la mise en service, totaux partiels) ; ils ne garantissent pas l'absence de problème ni la stabilité des ventes.";
  if (!items.length) {
    return `<section class="sy-status calm" aria-labelledby="st-t">
      <h2 id="st-t" class="sr-only">Situation</h2>
      <p class="sy-lead">${icon("info")}<span>Aucune alerte sur la qualité des prévisions au ${esc(date(fr.reference_date))} (date du serveur).</span></p>
      <p class="sy-lead sy-stock" id="st-stock" hidden></p>
      <details class="sy-limits"><summary>Limites des contrôles</summary><p>${esc(limits)}</p></details>
    </section>`;
  }
  const lead = nAttn ? `Prévisions : ${plural(nAttn, "point demande", "points demandent")} votre attention.` : "Prévisions : information en cours.";
  return `<section class="sy-status${nAttn ? " attn" : ""}" aria-labelledby="st-t">
    <h2 id="st-t" class="sr-only">Situation</h2>
    <p class="sy-lead">${icon(nAttn ? "warning" : "info")}<span>${esc(lead)}</span></p>
    <p class="sy-lead sy-stock" id="st-stock" hidden></p>
    <ul class="st-list">${items.map((x) => statusItem({ ...x, fold: !c.expert && (x.category ?? 3) >= 4 })).join("")}</ul>
    <details class="sy-limits"><summary>Limites des contrôles</summary><p>${esc(limits)}</p></details>
  </section>`;
}

// ---------------------------------------------------------------- Zone 3 : indicateurs
function kpis(c, s, k, t, run) {
  const partial = k.totals?.partial;
  const partialMeta = partial ? `total partiel : ${plural(k.totals.series_excluded || 0, "série", "séries")} sans prévision` : "";
  const prov = c.expert ? `modèle ${run.selected}` : "prévision du modèle en service";
  const cells = [];

  // Ventes prévues : une valeur par unité, jamais additionnées
  if (k.units_by_unit) {
    const lines = Object.entries(k.units_by_unit).map(([u, v]) => `<span class="kc-line"><b>${esc(formatForecastQty(v.forecast, u, { explicit: true }))}</b>
      ${variation(v.previous ? (v.forecast - v.previous) / v.previous : null, { sense: "up", label: `vs ${k.horizon} jours précédents` })}</span>`).join("");
    cells.push(kpiCell({ id: "ventes", label: "Ventes prévues", value: `<span class="kc-multi">${lines}</span>`, state: partial ? "partial" : "",
      meta: ["un total par unité, jamais additionnés", partialMeta, c.expert ? prov : ""] }));
  } else if (k.units != null) {
    const u = (k.units_info?.status === "unique" && k.units_info.units?.[0]) || null;
    const lab = unitLabel(u, k.units);
    const foot = [k.units_prev ? variation((k.units - k.units_prev) / k.units_prev, { sense: "up", label: `vs ${k.horizon} jours précédents (${formatNumber(k.units_prev, { max: k.units_prev >= 100 ? 0 : 1 })})` }) : "",
      k.units_ly ? variation((k.units - k.units_ly) / k.units_ly, { sense: "up", label: "vs même période l'an dernier" }) : ""].filter(Boolean)
      .map((x) => `<div>${x}</div>`).join("");
    cells.push(kpiCell({ id: "ventes", label: "Ventes prévues", state: partial ? "partial" : "",
      value: `${esc(formatNumber(k.units, { max: k.units >= 100 ? 0 : 1 }))}${lab ? `<span class="kc-u">${esc(lab)}</span>` : '<span class="kc-u">(unité non précisée)</span>'}`,
      meta: [partialMeta, c.expert ? prov : ""], foot }));
  }

  // Chiffre d'affaires : devise jamais supposée ; prix inconnu ≠ 0 ; devises jamais additionnées
  const fill = c.can?.write ? { href: c.href("fill"), label: "Compléter les prix" } : null;
  if (k.revenue != null) {
    cells.push(kpiCell({ id: "ca", label: "Chiffre d'affaires prévu", value: (() => { const p = moneyParts(k.revenue, k.revenue > 1e6, k.revenue_currency); return `${esc(p.value)}${p.note ? `<span class="kc-u">(${esc(p.note)})</span>` : ""}`; })(),
      meta: ["prix connus à l'origine"],
      foot: k.revenue_prev ? variation((k.revenue - k.revenue_prev) / k.revenue_prev, { sense: "up", label: `vs ${k.horizon} jours précédents` }) : "" }));
  } else if (k.revenue_by_currency) {
    // M06-L10 (UX-113) : chaque ligne nomme sa devise ; une devise inconnue n'est jamais supposée ni laissée muette
    const curName = (cur) => (cur === "inconnue" || !cur ? "devise non précisée" : cur);
    const lines = Object.entries(k.revenue_by_currency).map(([cur, v]) => `<span class="kc-line"><b>${v == null ? `${esc(curName(cur))} : non calculable` : esc(money(v, v > 1e6, cur))}</b></span>`).join("");
    cells.push(kpiCell({ id: "ca", label: "Chiffre d'affaires prévu", value: `<span class="kc-multi">${lines}</span>`,
      meta: ["un montant par devise, jamais additionnés"] }));
  } else if (k.revenue_rows_without_price) {
    cells.push(kpiAction({ id: "ca", label: "Chiffre d'affaires prévu",
      reason: `Non calculable : prix inconnu pour ${plural(k.revenue_rows_without_price, "jour-série", "jours-séries")}${k.revenue_known == null ? "" : ` (montant partiel connu : ${money(k.revenue_known, false, k.revenue_currency)}, non présenté comme un total)`}.`,
      action: fill }));
  } else {
    cells.push(kpiAction({ id: "ca", label: "Chiffre d'affaires prévu",
      reason: k.revenue_motif || "Non estimé : aucun prix de vente dans les données importées.",
      action: fill }));
  }

  // Écart moyen mesuré (WAPE) : granularité toujours écrite, jamais présenté comme une précision ou une probabilité
  if (t.weekly_WAPE != null || t.WAPE != null) {
    cells.push(kpiCell({ id: "ecart", label: "Écart moyen mesuré",
      value: `${t.weekly_WAPE != null ? `${esc(pct(t.weekly_WAPE, 0))}<span class="kc-u">par semaine</span>` : ""}${t.WAPE != null ? `<span class="kc-sec kc-inl">${t.weekly_WAPE != null ? "· " : ""}${esc(pct(t.WAPE, 0))} par jour</span>` : ""}`,
      meta: ["mesuré sur des mois jamais vus par le modèle", c.expert ? `WAPE test, modèle ${run.selected}` : ""],
      foot: `<a class="kc-link" href="${c.href("models")}">Détail de la fiabilité</a>` }));
  } else {
    cells.push(kpiAction({ id: "ecart", label: "Écart moyen mesuré", reason: "Non mesuré pour le modèle en service.",
      action: { href: c.href("models"), label: "Voir la fiabilité" } }));
  }
  return cells.join("");
}

// ---------------------------------------------------------------- Zone 4 : graphique dominant
function unitsOf(d) { return Object.keys(d.total.by_unit || {}); }
const uName = (u) => (unitKey(u) ? unitLabel(u, 2) : "unité non précisée");

function chartSection(c, d, k) {
  const units = unitsOf(d);
  const sel = units.includes(unitChoice.get(c.space)) ? unitChoice.get(c.space) : units[0];
  const unitSeg = d.total.units_mixed && units.length ? `<div class="seg" role="group" aria-label="Unité consultée">${units.map((u) =>
    `<button type="button" class="${u === sel ? "on" : ""}" data-unit="${esc(u)}" aria-pressed="${u === sel}">${esc(uName(u))}</button>`).join("")}</div>` : "";
  const sub = d.total.units_mixed
    ? "Plusieurs unités : une unité à la fois, jamais additionnées."
    : `Total de tous les produits et magasins, ${dateShort(k.start)} – ${dateShort(k.end)} (${k.horizon} jours prévus).`;
  return `${sectionHead("Ventes observées et prévues", esc(sub), `${unitSeg}${viewToggle("tot", "chart")}`).replace("<h2>", '<h2 id="tot-t">')}
    <div class="card-body">
      <div id="tot-chart" class="chart tall" role="img" aria-label="${esc(`Ventes observées puis prévues, ${d.total.units_mixed ? "une unité à la fois" : "tout le réseau"}, du ${dateShort(k.start)} au ${dateShort(k.end)} pour la prévision ; le bouton Tableau donne les mêmes valeurs`)}"></div>
      <div id="tot-table" class="table-wrap hidden" style="max-height:380px"></div>
      <div id="tot-legend" class="legend sy-legend"></div>
      <p class="xs muted sy-foot">Une prévision n'est pas une quantité à commander. Elle porte sur les ventes enregistrées, pas sur la demande : une rupture passée a limité ce qui a été vendu.</p>
    </div>`;
}

function totalFor(d, unit) {
  const tot = d.total.units_mixed ? d.total.by_unit?.[unit] : d.total;
  return tot || { history: [], forecast: [], band_motif: "total indisponible pour cette unité" };
}

function drawTotal(el, c, d, k) {
  const units = unitsOf(d);
  let sel = units.includes(unitChoice.get(c.space)) ? unitChoice.get(c.space) : units[0];
  const mode = () => ($("[data-tot].on", el)?.dataset.tot || "chart");
  const paint = () => {
    const tot = totalFor(d, sel);
    const fc = (tot.forecast || []).map(([date, y, lo, hi]) => ({ date, y, lo, hi }));
    const hist = (tot.history || []).map(([date, y]) => ({ date, y })).slice(-Math.max(28, k.horizon * 3));
    const u = d.total.units_mixed ? sel : ((k.units_info?.status === "unique" && k.units_info.units?.[0]) || null);
    const tb = totalBandInfo(tot);
    const chart = $("#tot-chart", el), table = $("#tot-table", el);
    const nothing = !hist.length && !fc.length;
    chart.classList.toggle("hidden", mode() !== "chart" || nothing);
    table.classList.toggle("hidden", mode() !== "table" && !nothing);
    if (!nothing && mode() === "chart") {
      // M04-L10 (ML-43) / M06-L03 : plusieurs unités → aucun total commun ; un graphique par unité consultée
      if (d.total.units_mixed) unitTotal(chart, hist, fc, u, tb);
      else forecastChart($("#tot-chart", el), { history: hist, forecast: fc, unit: unitLabel(u, 2) || "", band: tb.status !== "indisponible" });
    }
    const uh = unitLabel(u, 2);
    table.innerHTML = nothing ? `<p class="small muted" style="padding:12px 0">Aucune valeur à afficher pour cette unité.</p>`
      : `<table class="t"><caption class="sr-only">Ventes observées et prévues${uh ? `, en ${esc(uh)}` : ""}</caption>
      <thead><tr><th scope="col">Jour</th><th scope="col" class="r">Observé${uh ? ` (${esc(uh)})` : ""}</th><th scope="col" class="r" title="Prévision ponctuelle du modèle (ce n'est pas la médiane de la fourchette)">Prévision</th>
      <th scope="col" class="r" title="Fourchette étalonnée directement sur le total ; « non disponible » sinon (jamais une somme de fourchettes)">Fourchette (80 % nominal)</th></tr></thead><tbody>
      ${[...hist.slice(-14).map((r) => `<tr><td>${esc(dateWeek(r.date))}</td><td class="r">${esc(formatNumber(r.y))}</td><td></td><td></td></tr>`),
        ...fc.map((r) => `<tr><td>${esc(dateWeek(r.date))}</td><td></td><td class="r strong">${esc(formatNumber(r.y))}</td><td class="r muted">${r.lo == null || r.hi == null ? "non disponible" : `${esc(formatNumber(r.lo))} – ${esc(formatNumber(r.hi))}`}</td></tr>`)].join("")}</tbody></table>`;
    $("#tot-legend", el).innerHTML = `<span><i class="swatch" style="background:var(--obs)"></i>Ventes observées</span>
      <span><i class="swatch" style="background:var(--fc)"></i>Prévision${uh ? ` (${esc(uh)})` : ""}</span>
      ${tb.status === "indisponible" ? bandNote(c, tb.motif)
        : `<span><i class="swatch band" style="background:var(--fc)"></i>Fourchette 80 % nominal, étalonnée sur le total ; pas une garantie</span>${tb.motif ? `<span class="muted">${esc(tb.motif)}</span>` : ""}`}
      ${tot_partial(d) ? '<span class="muted">Total partiel : des séries sans prévision ne sont pas comptées.</span>' : ""}`;
  };
  paint();
  $$("[data-tot]", el).forEach((b) => b.addEventListener("click", () => {
    $$("[data-tot]", el).forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", String(x === b)); });
    paint();
  }));
  $$("[data-unit]", el).forEach((b) => b.addEventListener("click", () => {
    sel = b.dataset.unit; unitChoice.set(c.space, sel);
    $$("[data-unit]", el).forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", String(x === b)); });
    paint();
  }));
}
const tot_partial = (d) => !!d.total.partial;
// M06-L05 : motif traduit en mode simple (motifs.js) ; texte exact du serveur en mode expert
function bandNote(c, motif) {
  const m = bandMotif(motif);
  return `<span class="muted" data-band-motif>Fourchette non disponible : ${esc(c.expert && m.expert ? m.expert : m.simple)}</span>`;
}
function unitTotal(node, hist, fc, u, tb) {
  forecastChart(node, { history: hist, forecast: fc, unit: unitLabel(u, 2) || "", band: tb.status !== "indisponible" });
}

// ---------------------------------------------------------------- Zone 5 : priorités
function priorities(c, d, k, inv) {
  const rows = [];
  // Stocks : catégories et éléments publiés par le serveur (ordre fixe, aucun score, aucun recalcul ici)
  let stockNote = "";
  if (inv == null) stockNote = `<p class="small muted prio-wait">${icon("clock")} Lecture de la situation des stocks…</p>`;
  else if (inv.error === "forbidden") stockNote = "";
  else if (inv.error) stockNote = `<p class="small muted">Situation des stocks indisponible pour le moment.</p>`;
  else {
    const q = inv.quality || {};
    const cats = (inv.priorities?.categories || []).filter((x) => x.count > 0);
    if (!q.total) {
      stockNote = `<p class="small muted">Stocks : aucun produit suivi dans cet espace ; la situation des stocks n'est pas connue.${c.can?.write ? ` <a href="${c.href("stocks", { tab: "imports" })}">Importer des stocks</a>` : ""}</p>`;
    } else {
      // une ligne par situation (ordre fixe du serveur), avec les premiers éléments nommés : liste compacte
      for (const cat of cats) {
        const names = cat.items.slice(0, 3).map((it) => `${storeName(it.store_id)} / ${it.product_id}`);
        rows.push({ kind: "stock", what: names.join(", ") + (cat.count > names.length ? `, et ${cat.count - names.length} autre${cat.count - names.length > 1 ? "s" : ""}` : ""),
          issue: cat.title, count: cat.count, when: "", why: cat.rule,
          href: c.href("stocks", { tab: "produits", flag: cat.key }) });
      }
      const qual = inv.recommendations?.qualification_simple;
      // M06-L04 : le décompte reste visible ; la réserve de qualification (M05, D-M05-116) est dans un repliable natif
      stockNote = `<p class="xs muted">Stocks${inv.reference_date ? ` au ${esc(date(inv.reference_date))}` : " (date inconnue)"} : ${plural(q.total, "référence suivie", "références suivies")}, ${num(q.stock_connu, 0)} avec un relevé${q.recommandation_calculee ? `, ${num(q.recommandation_calculee, 0)} avec une recommandation calculée` : ", aucune recommandation calculée"}.
        ${!cats.length ? "Aucune situation de stock à traiter selon les règles publiées." : ""} Horizon ne passe aucune commande.</p>
        <details class="sy-limits"><summary>Limites des recommandations de stock</summary><p>${qual ? esc(qual) : "Une proposition de commande n'est pas une validation commerciale."}</p></details>`;
    }
  }
  // Variations attendues (prévision vs période précédente, séries à volume significatif)
  const mv = [...(d.movers_up || []).filter((r) => r.delta > 0).slice(0, 2).map((r) => ({ r, up: true })),
    ...(d.movers_down || []).filter((r) => r.delta < 0).slice(0, 2).map((r) => ({ r, up: false }))];
  for (const { r, up } of mv) {
    rows.push({ kind: "var", what: seriesLabel(r.series), series: r.series, issue: up ? "Hausse attendue" : "Baisse attendue",
      when: `${k.horizon} prochains jours vs ${k.horizon} précédents`,
      why: `${formatNumber(r.previous)} → ${formatForecastQty(r.forecast, r.unit, { explicit: true })}`, pct: r.delta_pct, up });
  }
  if (!rows.length) {
    return `${stockNote}<p class="small muted">Aucune priorité selon les règles publiées (stocks et variations attendues).</p>`;
  }
  return `<ul class="prio-list">${rows.map((x) => `<li class="prio-it is-${x.kind}">
      <div class="prio-head"><span class="prio-issue is-${x.kind}">${esc(x.issue)}</span>${x.count != null ? `<span class="prio-n">${esc(plural(x.count, "référence", "références"))}</span>` : ""}${x.kind === "var" ? variation(x.pct, { sense: null }) : ""}</div>
      <div class="prio-what">${esc(x.what)}</div>
      <div class="prio-why"><span>${esc(x.why)}</span>${x.when ? `<span class="muted"> · ${esc(x.when)}</span>` : ""}</div>
      ${x.kind === "stock" ? `<a class="prio-a" href="${esc(x.href)}">Voir les produits<span class="sr-only"> : ${esc(x.issue)}</span></a>`
        : `<a class="prio-a" href="#" data-series="${esc(x.series)}">Voir la série<span class="sr-only"> ${esc(x.what)}</span></a>`}
    </li>`).join("")}</ul>${stockNote}`;
}

// ---------------------------------------------------------------- Zone 6 : analyses secondaires
function secondary(c, d, k) {
  const info = (d.alerts || []).filter((a) => a.level === "info");
  return `${d.profiles ? `<details class="sy-det" data-det="profiles"><summary>Comment lire vos prévisions</summary>${profilesBlock(d, c)}</details>` : ""}
    <details class="sy-det" data-det="breakdown"><summary>Répartition par produit${d.by_store.n > 1 ? " et par magasin" : ""}</summary>
      <div class="sy-det-body grid ${d.by_store.n > 1 ? "g-2" : ""}">${breakdownBlock("Par produit", "product", d.by_product, k.horizon)}
        ${d.by_store.n > 1 ? breakdownBlock("Par magasin", "store", d.by_store, k.horizon) : ""}</div></details>
    ${info.length ? `<details class="sy-det" data-det="info"><summary>Informations sur la mesure de l'écart (${info.length})</summary>
      <ul class="st-list sy-det-body">${info.map(statusItem).join("")}</ul></details>` : ""}`;
}

function wireSecondary(el, c, d, H) {
  const det = $('[data-det="breakdown"]', el);
  let drawn = false;
  det?.addEventListener("toggle", () => {
    if (!det.open || drawn) return;
    drawn = true;
    // M06-L01 (UX-04) : un graphique par unité, jamais deux unités sur un même axe ; dessiné à l'ouverture seulement
    for (const [key, data] of [["product", d.by_product], ["store", d.by_store]]) {
      for (const [i, g] of unitGroups(data).entries()) {
        const node = $(`#bd-${key}-${i}`, el);
        if (!node) continue;
        node.style.height = `${Math.max(140, g.rows.length * 30 + 30)}px`;
        compareBars(node, g.rows, { onClick: (r) => c.go("forecasts", { [key]: r.name }) });
      }
    }
  });
}

function profilesBlock(d, c) {
  const err = Object.fromEntries((d.by_profile || []).map((r) => [r.profile, r]));
  const rows = Object.keys(PROFILE).filter((k) => d.profiles[k]).map((k) => ({ k, ...d.profiles[k] }))
    .sort((a, b) => b.share_volume - a.share_volume);
  const regular = d.profiles.smooth?.share_volume || 0;
  const st = d.store_total;
  return `<div class="sy-det-body"><p class="small">${regular >= 0.5 ? `${pct(regular, 0)} de vos ventes viennent de produits réguliers : la prévision jour par jour est utilisable pour eux.`
      : `${regular < 0.01 ? "Moins de 1 %" : `Seulement ${pct(regular, 0)}`} de vos ventes viennent de produits réguliers : raisonnez surtout à la semaine et avec les fourchettes de ventes.`}</p>
    <div class="table-wrap"><table class="t"><caption class="sr-only">Part des ventes et des prévisions par type de ventes</caption>
      <thead><tr><th scope="col">Type de ventes</th><th scope="col" class="r">Part des ventes</th><th scope="col" class="r">Part des produits</th>
        <th scope="col" class="r">${c.expert ? "WAPE test jour / semaine" : "Écart moyen par semaine"}</th><th scope="col">Lecture</th></tr></thead>
      <tbody>${rows.map((r) => `<tr><td>${profileBadge(r.k, c.expert)}</td>
        <td class="r num">${pct(r.share_volume, 0)}</td><td class="r num muted">${pct(r.share_series, 0)}</td>
        <td class="r num">${err[r.k] ? (c.expert ? `${pct(err[r.k].WAPE, 0)} / ${pct(err[r.k].weekly_WAPE, 0)}` : pct(err[r.k].weekly_WAPE, 0)) : "non mesuré"}</td>
        <td class="small muted">${esc(PROFILE[r.k].text)}</td></tr>`).join("")}</tbody>
    </table></div>
    ${st ? `<p class="small" style="margin-top:8px">Total ${st.n_stores > 1 ? "de chaque magasin" : "du magasin"}, tous produits confondus : écart moyen de ${pct(st.WAPE, 0)} par jour et ${pct(st.weekly_WAPE, 0)} par semaine${c.expert ? ` (WAPE test de la somme des produits, biais ${spct(st.bias_pct, 1)})` : ""}.</p>` : ""}</div>`;
}

/** Lignes d'un découpage groupées par unité (ordre du serveur conservé). Une seule unité → un seul groupe. */
function unitGroups(data) {
  if (!data.by_unit) return [{ unit: data.rows[0]?.unit ?? null, rows: data.rows, others: data.others }];
  const m = new Map();
  for (const r of data.rows) {
    if (!m.has(r.unit)) m.set(r.unit, []);
    m.get(r.unit).push(r);
  }
  return [...m].map(([unit, rows]) => ({ unit, rows, others: data.others_by_unit?.[unit] ?? null }));
}

function breakdownBlock(title, key, data, H) {
  const groups = unitGroups(data);
  const multi = groups.length > 1;
  return `<div>
    <h3>${title}</h3><p class="xs muted">${H} derniers jours et ${H} prochains · ${data.n > data.rows.length ? `${data.rows.length} premiers sur ${data.n}` : `${data.n} au total`} · un clic filtre les prévisions</p>
      ${multi ? `<p class="xs muted">Plusieurs unités : un graphique par unité, les quantités ne sont jamais comparées entre unités.</p>` : ""}
      ${groups.map((g, i) => `<div data-bd-unit="${esc(g.unit ?? "")}" style="margin-top:${i ? 14 : 6}px">
        ${multi ? `<h4 class="small strong">En ${esc(uName(g.unit))}</h4>` : ""}
        <div id="bd-${key}-${i}" class="chart" role="img" aria-label="${esc(`${title}${multi ? `, en ${uName(g.unit)}` : ""} : ${g.rows.map((r) => `${r.name} ${formatQty(r.forecast, g.unit)}`).join(", ")}`)}"></div>
        <details class="chart-alt">${altTableHtml(`${title}${multi ? `, en ${uName(g.unit)}` : ""} : ${H} derniers jours et prévision des ${H} prochains`,
          [key === "store" ? "Magasin" : "Produit", `${H} derniers jours (observé)`, `Prévision ${H} jours`],
          g.rows.map((r) => [r.name, r.previous == null ? null : formatQty(r.previous, g.unit), r.forecast == null ? null : formatQty(r.forecast, g.unit)]))}</details>
        ${g.others ? `<div class="xs muted">Autres : ${esc(formatQty(g.others, g.unit))} prévu${g.others >= 2 ? "s" : ""}</div>` : ""}
      </div>`).join("")}
      <div class="legend" style="margin-top:8px"><span><i class="swatch" style="background:var(--obs)"></i>${H} derniers jours (observé)</span>
      <span><i class="swatch" style="background:var(--fc)"></i>Prévision ${H} jours</span></div></div>`;
}

// ---------------------------------------------------------------- États sans prévision
async function onboarding(el, c, stage) {
  const s = c.summary;
  if (stage === "data") {
    el.innerHTML = `<div class="card sy-empty">${empty({ ic: "upload", level: 1, title: "Aucune vente importée dans cet espace",
      text: c.can?.write ? "Importez l'historique des ventes (export de caisse ou fichier CSV) : chaque étape est vérifiée avant publication."
        : "Un analyste ou un administrateur de l'organisation doit importer l'historique des ventes. Votre rôle permet la consultation.",
      action: c.can?.write ? `<a class="btn primary" href="${c.href("data")}">${icon("upload")}Importer des ventes</a>` : "" })}</div>`;
    return;
  }
  const job = s.job;
  if (job && RUNNING.includes(job.state)) return waiting(el, c, job);
  const failed = job && ["failed", "stale", "interrupted"].includes(job.state);
  const je = failed ? describeJobError(job, { expert: c.expert }) : null;
  const can = c.can?.train && !c.readOnly;
  el.innerHTML = `<div class="card sy-empty">${empty({ ic: failed ? "critical" : "models", level: 1,
    title: failed ? je.title : s.model_error ? "Prévisions indisponibles : modèle illisible" : "Données importées, prévisions non préparées",
    text: failed ? `${esc(je.explain)} ${esc(je.consequence)}</p><p class="err-next">${esc(je.action)}${je.expert ? `</p><p class="mono xs muted">${esc(je.expert)}` : ""}`
      : s.model_error ? esc(s.model_error) : `${esc(plural(s.n_series, "série", "séries"))} du ${esc(date(s.data_start))} au ${esc(date(s.data_end))}. La préparation compare plusieurs méthodes sur votre historique et retient celle dont l'écart mesuré est le plus faible.${can ? "" : " Votre rôle ne permet pas de la lancer."}`,
    action: can ? `<button class="btn primary" id="ob-train">${icon("play")}${failed ? "Relancer la préparation" : "Préparer les prévisions"}</button>` : "" })}</div>`;
  $("#ob-train", el)?.addEventListener("click", async (e) => {
    const b = e.currentTarget;
    b.disabled = true; b.setAttribute("aria-busy", "true");
    try {
      if (!(await trainWithConsent(c, s.data_start ? { start: date(s.data_start), end: date(s.data_end) } : undefined))) {
        b.disabled = false; b.removeAttribute("aria-busy");
        return;
      }
      toast("Préparation lancée", "Vous pouvez continuer à utiliser l'application ; un message s'affiche à la fin.");
      await c.reloadSummary();
      await c.refresh();
    } catch (err) {
      toastError(err, "lancer la préparation des prévisions");
      b.disabled = false; b.removeAttribute("aria-busy");
    }
  });
}

/** Écran d'attente pendant la préparation, avec les étapes réellement rapportées. */
function waiting(el, c, job0) {
  const PHASES = [
    ["Comparaison des méthodes", "Chaque méthode prévoit vos ventes passées semaine après semaine, sans connaître la suite."],
    ["Consolidation", "La méthode retenue réapprend sur l'historique, sauf les derniers mois."],
    ["Vérification", "Son écart est mesuré sur les derniers mois, qu'elle n'a jamais vus."],
    ["Mise en service", "Elle réapprend sur tout l'historique et calcule les prévisions."],
  ];
  const draw = (job) => {
    const p = jobProgress(job);
    const phase = p.phase >= 0 && p.phase < PHASES.length ? p.phase : -1;
    const queued = job.state === "queued";
    const heading = queued ? "Demande de préparation en attente" : "Préparation des prévisions en cours";
    const cancelLabel = queued ? "Annuler l’attente" : job.state === "claimed" ? "Annuler avant démarrage" : "Demander l’annulation";
    return `<div class="card sy-wait"><div class="card-body">
        <div class="row" style="gap:12px;align-items:flex-start"><span class="spinner" style="margin-top:4px" aria-hidden="true"></span>
          <div><h1>${heading}</h1>
          <p class="muted small">La tâche est enregistrée : vous pouvez consulter d'autres pages ou fermer celle-ci.</p>
          ${queued && job.dispatcher_available === false ? `<p class="small" role="status">Aucun worker n’est détecté : la demande démarrera lorsqu’un worker sera disponible.</p>` : ""}</div></div>
        <dl class="sy-wait-facts">
          <div><dt>Étape</dt><dd>${esc(plainStep(job.step))}</dd></div>
          <div><dt>${queued ? "File" : "Durée"}</dt><dd>${queued ? (job.position ? `position ${job.position}` : "en attente d'un worker") : job.state === "claimed" ? "worker réservé" : `<span id="job-elapsed">${duration(p.elapsed)}</span>`}</dd></div>
          <div><dt>Demandée à</dt><dd>${clock(new Date(job.submitted_at || job.started_at))}</dd></div>
        </dl>
        <ol class="sy-phases">
          ${PHASES.map(([t, d], i) => `<li class="${i < phase ? "done" : i === phase ? "on" : ""}">
            <span class="sy-ph-n" aria-hidden="true">${i < phase ? icon("check") : i + 1}</span>
            <div><div class="strong small">${t}${i < phase ? '<span class="sr-only"> (terminée)</span>' : i === phase ? '<span class="sr-only"> (en cours)</span>' : ""}</div><div class="xs muted">${d}</div></div></li>`).join("")}
        </ol>
        ${job.cancelable ? `<button class="btn" style="margin-top:16px" data-cancel-training="${esc(c.space)}">${icon("x")}${cancelLabel}</button>` : ""}
      </div></div>`;
  };
  el.innerHTML = draw(job0);
  let job = job0;
  const tick = setInterval(() => { if (!document.body.contains(el) || !el.querySelector("#job-elapsed")) return clearInterval(tick); el.innerHTML = draw(job); }, 30000);
  // M06-L02 (UX-28) : écouteur retiré au démontage de la vue (signal), plus au prochain évènement seulement
  c.signal?.addEventListener("abort", () => clearInterval(tick), { once: true });
  const onJob = (e) => { if (!document.body.contains(el)) return document.removeEventListener("job", onJob); job = e.detail; el.innerHTML = draw(job); };
  document.addEventListener("job", onJob, c.signal ? { signal: c.signal } : undefined);
}
