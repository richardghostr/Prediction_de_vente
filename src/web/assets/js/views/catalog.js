// M06-L09-BIS : Données › Référentiel produits. Liste paginée côté serveur (jamais le référentiel entier dans le
// navigateur), recherche, filtres par classification, produits vendus non classés, fiche produit (lecture seule : aucun
// calcul de prévision ni de stock n'est déclenché), historique des versions (comparaison, réactivation, export) et
// import en cinq étapes (fichier, association, vérification, aperçu, publication explicite). Contrat :
// `docs/module_06/CONTRAT_REFERENTIEL_PRODUITS.md`. Le serveur reste l'autorité des droits (403) et recalcule tout.
import { api, download } from "../api.js";
import { $, $$, closeLayer, date, dateTime, empty, esc, exportButton, icon, num, openDrawer, plural, skeleton, storeName, toast, toastError } from "../ui.js";
import * as CL from "../catalog_logic.js";
import { unitLabel } from "../format.js";
import { latest } from "../stock_queue.js";

const seq = latest();
let imp = null;                 // import en cours (module : survit à un changement d'onglet, pas à un rechargement)

export async function render(el, c, alive = () => true) {
  const st = CL.listState(c.params);
  el.innerHTML = `<div class="cat" id="cat">${headHtml(c, st)}<div id="cat-body">${skeleton(3)}</div></div>`;
  if (c.readOnly) {
    $("#cat-body", el).innerHTML = `<div class="card">${empty({ ic: "info", title: "Espace de démonstration", text: "Le référentiel produits n'est pas disponible dans l'espace de démonstration." })}</div>`;
    return;
  }
  if (st.tab === "importer") return renderImport(el, c, alive);
  if (st.tab === "historique") return renderHistory(el, c, st, alive);
  await renderList(el, c, st, alive);
  select(c);
}

/** Paramètre `code` seul modifié : la fiche s'ouvre ou se ferme, la liste reste en place. */
export function select(c) {
  const code = c.params.code;
  if (code) openSheet(c, code);
  else if (document.querySelector(".drawer.open[data-cat-sheet]")) closeLayer();
}

function headHtml(c, st) {
  // l'onglet d'import n'est proposé qu'aux rôles qui peuvent importer (l'adresse directe reste expliquée, jamais vide)
  const tabs = [["liste", "Références"], ...(c.can?.write ? [["importer", "Importer"]] : []), ["historique", "Historique des versions"]];
  return `<div class="page-head"><div><h1>Référentiel produits</h1>
      <p>Libellés, rayons, familles et marques de vos produits. Un code et un libellé suffisent ; chaque publication crée une version, l'historique n'est jamais réécrit.</p></div></div>
    <nav class="sa-tabs seg" aria-label="Rubriques du référentiel">${tabs.map(([id, l]) =>
      `<a class="sa-tab ${st.tab === id ? "on" : ""}" href="${c.href("catalog", id === "liste" ? {} : { tab: id })}" ${st.tab === id ? 'aria-current="page"' : ""}>${esc(l)}</a>`).join("")}</nav>`;
}

const errText = (e) => (typeof e?.message === "string" ? e.message : e?.message?.message || "Erreur");

// ------------------------------------------------------------------------------------------------ liste
async function renderList(el, c, st, alive) {
  const t = seq.next();
  let r;
  try { r = await api.catalog.list(c.space, CL.listQuery(st)); } catch (e) {
    if (!alive() || !seq.is(t) || e?.aborted) return;
    $("#cat-body", el).innerHTML = `<div class="card">${empty({ ic: "critical", title: "Référentiel illisible", text: esc(errText(e)) })}</div>`;
    return;
  }
  if (!alive() || !seq.is(t)) return;
  $("#cat-body", el).innerHTML = listHtml(c, st, r);
  wireList(el, c, st);
}

function listHtml(c, st, r) {
  const k = r.counts;
  if (!r.version && !k.sold) {
    return `<div class="card">${empty({ ic: "table", title: "Aucun produit pour l'instant",
      text: "Importez vos ventes ou votre référentiel produits : les produits apparaîtront ici.",
      action: c.can?.write ? `<a class="btn primary" href="${c.href("catalog", { tab: "importer" })}">${icon("upload")}Importer le référentiel produits</a>` : "" })}</div>`;
  }
  const dims = r.dimensions;
  const statuses = [["all", "Tous", k.references + k.sold_unclassified], ["unclassified", "Vendus non classés", k.sold_unclassified],
    ["incomplete", "Classification incomplète", null], ["not_sold", "Sans vente", k.not_sold]];
  const facetSel = (d) => {
    const f = r.facets[d];
    if (!f) return "";
    const cur = st.filters[d] || "";
    return `<label class="small">${esc(r.labels[d])}<select class="select" data-facet="${d}"><option value="">Tous</option>
      ${f.values.map((v) => `<option value="${esc(v.value)}" ${v.value === cur ? "selected" : ""}>${esc(CL.valueText(v.value))} (${num(v.count, 0)})</option>`).join("")}</select></label>`;
  };
  const verLine = r.version
    ? `Version publiée le ${esc(dateTime(r.version.published_at))} · ${plural(k.references, "référence", "références")} au référentiel${c.expert ? ` · ${esc(r.version.id)}` : ""}`
    : "Aucun référentiel publié : les produits vendus sont listés, non classés.";
  const cols = ["Code", "Libellé", ...dims.map((d) => r.labels[d]), "Magasins", "État"];
  const sortable = ["code", "label", ...dims];
  return `<section class="card cat-list" aria-labelledby="cat-t">
    <div class="card-head row between"><div><h2 id="cat-t">Références</h2><div class="sub">${verLine}</div></div>
      <div class="row">${r.version ? exportButton(c, api.catalog.exportUrl(c.space), "referentiel_produits.csv", "Exporter (CSV)") : ""}
        ${c.can?.write ? `<a class="btn" href="${c.href("catalog", { tab: "importer" })}">${icon("upload")}Importer</a>` : ""}</div></div>
    <div class="card-body">
      ${k.sold_unclassified ? `<p class="small cat-warn" role="note">${icon("warning")} ${plural(k.sold_unclassified, "produit vendu n'a", "produits vendus n'ont")} aucune classification : leurs ventes sont comptées dans « Non classé » des analyses. <a href="${c.href("catalog", CL.listParams({ ...st, status: "unclassified", page: 1 }))}">Les voir</a></p>` : ""}
      <form class="cat-tools" role="search" data-cat-form>
        <div class="search">${icon("search")}<input class="input" name="q" value="${esc(st.q)}" placeholder="Code, libellé ou marque…" aria-label="Rechercher une référence (code, libellé, marque)"></div>
        <div class="seg" role="group" aria-label="État">${statuses.map(([id, l, n]) => `<button type="button" data-status="${id}" class="${st.status === id ? "on" : ""}" aria-pressed="${st.status === id}">${esc(l)}${n != null ? ` <span class="n">${num(n, 0)}</span>` : ""}</button>`).join("")}</div>
        ${dims.map(facetSel).join("")}
        <label class="small">Trier par<select class="select" data-sort>${sortable.map((s) => `<option value="${s}" ${st.sort === s ? "selected" : ""}>${esc(s === "code" ? "Code" : s === "label" ? "Libellé" : r.labels[s])}</option>`).join("")}</select></label>
        <button class="btn sm" type="submit">${icon("search")}Rechercher</button>
        ${CL.hasFilters(st) ? `<a class="btn ghost sm" href="${c.href("catalog")}">Réinitialiser</a>` : ""}
      </form>
      <p class="small muted" role="status" data-cat-count>${plural(r.total, "référence", "références")}${r.pages > 1 ? ` · page ${r.page} sur ${r.pages}` : ""}.</p>
    </div>
    <div class="table-wrap"><table class="t t-stack cat-table"><caption class="sr-only">Références du référentiel produits, page ${r.page} sur ${r.pages}</caption>
      <thead><tr>${cols.map((h, i) => `<th scope="col" class="${i === cols.length - 2 ? "r" : ""}">${esc(h)}</th>`).join("")}</tr></thead>
      <tbody>${r.rows.map((x) => `<tr>
        <th scope="row" data-label="Code"><button type="button" class="linklike cat-code" data-code="${esc(x.product_id)}" aria-label="Ouvrir la fiche de ${esc(x.product_id)}">${esc(x.product_id)}</button></th>
        <td data-label="Libellé" class="cat-label">${x.label ? esc(x.label) : x.sales_label ? `<span class="muted">${esc(x.sales_label)}</span> <span class="xs muted">(libellé des ventes)</span>` : '<span class="muted">—</span>'}</td>
        ${dims.map((d) => `<td data-label="${esc(r.labels[d])}">${x[d] ? esc(x[d]) : '<span class="muted">—</span>'}</td>`).join("")}
        <td data-label="Magasins" class="r num">${x.sold ? num(x.stores, 0) : '<span class="muted">—</span>'}</td>
        <td data-label="État">${CL.stateBadges(x).map(([cls, t]) => `<span class="badge ${cls}">${esc(t)}</span>`).join(" ")}</td></tr>`).join("")
        || `<tr><td colspan="${cols.length}">${empty({ ic: "search", title: "Aucune référence", text: "Aucune référence ne correspond : retirez un filtre ou modifiez la recherche." })}</td></tr>`}</tbody></table></div>
    ${r.pages > 1 ? `<nav class="pager" aria-label="Pages des références"><span class="small muted">Page ${r.page} sur ${r.pages}</span><div class="row">
      ${r.page > 1 ? `<a class="btn sm" href="${c.href("catalog", CL.listParams({ ...st, page: r.page - 1 }))}">${icon("left")}Précédente</a>` : ""}
      ${r.page < r.pages ? `<a class="btn sm" href="${c.href("catalog", CL.listParams({ ...st, page: r.page + 1 }))}">Suivante${icon("right")}</a>` : ""}</div></nav>` : ""}
  </section>`;
}

function wireList(el, c, st) {
  const f = $("[data-cat-form]", el);
  f?.addEventListener("submit", (e) => { e.preventDefault(); c.go("catalog", CL.listParams({ ...st, q: f.q.value.trim(), page: 1 })); });
  $$("[data-status]", el).forEach((b) => b.addEventListener("click", () => c.go("catalog", CL.listParams({ ...st, status: b.dataset.status, page: 1 }))));
  $$("[data-facet]", el).forEach((s) => s.addEventListener("change", () =>
    c.go("catalog", CL.listParams({ ...st, filters: { ...st.filters, [s.dataset.facet]: s.value }, page: 1 }))));
  $("[data-sort]", el)?.addEventListener("change", (e) => c.go("catalog", CL.listParams({ ...st, sort: e.target.value, page: 1 })));
  $$("[data-code]", el).forEach((b) => b.addEventListener("click", () => c.setParams({ code: b.dataset.code })));
}

// ------------------------------------------------------------------------------------------------ fiche
async function openSheet(c, code) {
  const existing = document.querySelector(".drawer.open[data-cat-sheet]");
  const panel = existing && existing.dataset.code === code ? existing : openDrawer(`
    <div class="drawer-head"><div style="min-width:0"><h2 id="cs-t" class="cat-sheet-title">${esc(code)}</h2><div class="xs muted">Fiche produit</div></div>
      <button class="icon-btn" data-close aria-label="Fermer la fiche">${icon("x")}</button></div>
    <div class="drawer-body" id="cs-body">${skeleton(3)}</div>`, () => {
      // fermée par l'utilisateur sur le référentiel : on retire `code` de l'adresse ; fermée par un changement de page : rien
      if (c.params.code && /^#\/[^/]+\/catalog(\?|$)/.test(location.hash) && new URLSearchParams(location.hash.split("?")[1] || "").get("code"))
        c.setParams({ code: null }, { replace: true });
    });
  panel.dataset.catSheet = "1";
  panel.dataset.code = code;
  panel.setAttribute("aria-labelledby", "cs-t");
  $("[data-close]", panel)?.addEventListener("click", () => closeLayer());
  let p;
  try { p = await api.catalog.product(c.space, code); } catch (e) {
    if (e?.aborted) return;
    const b = $("#cs-body", panel);
    if (b) b.innerHTML = empty({ ic: e?.status === 404 ? "search" : "critical", title: e?.status === 404 ? "Référence inconnue" : "Fiche illisible", text: esc(errText(e)) });
    return;
  }
  const b = $("#cs-body", panel);
  if (b && panel.dataset.code === code) b.innerHTML = sheetHtml(c, p);
}

function sheetHtml(c, p) {
  const r = p.reference;
  const dd = (v) => (v ? esc(v) : '<span class="muted">non renseigné</span>');
  const classif = ["department", "aisle", "family", "subfamily", "category", "brand"];
  const qty = (u) => (u.quantity.value == null ? `<span class="muted">${esc(CL.STATUS_TEXT[u.quantity.status] || "inconnu")}</span>` : `${num(u.quantity.value)}${u.unit ? ` ${esc(unitLabel(u.unit, u.quantity.value) || u.unit)}` : ""}${u.quantity.status === "partiel" ? ' <span class="badge warning">partiel</span>' : ""}`);
  const rev = (x) => (x.revenue.value == null ? `<span class="muted">${esc(CL.STATUS_TEXT[x.revenue.status] || "inconnu")}</span>` : `${num(x.revenue.value, 2)} ${esc(x.currency || "(devise non précisée)")}${x.revenue.status === "partiel" ? ' <span class="badge warning">partiel</span>' : ""}`);
  const stores = p.stores || [];
  return `
    <section class="cat-sec" aria-labelledby="cs-id"><h3 id="cs-id" class="small strong">Identité</h3>
      <dl class="cat-dl"><div><dt>Code produit</dt><dd class="cat-code-val">${esc(r.product_id)}</dd></div>
        <div><dt>Libellé commercial</dt><dd>${dd(r.label)}</dd></div>
        ${r.sales_label && r.sales_label !== r.label ? `<div><dt>Libellé dans les ventes</dt><dd>${esc(r.sales_label)}</dd></div>` : ""}
        <div><dt>État</dt><dd>${CL.stateBadges(r).map(([cls, t]) => `<span class="badge ${cls}">${esc(t)}</span>`).join(" ")}</dd></div></dl></section>
    <section class="cat-sec" aria-labelledby="cs-cl"><h3 id="cs-cl" class="small strong">Classification</h3>
      ${r.in_catalog ? `<dl class="cat-dl">${classif.map((d) => `<div><dt>${esc(p.labels[d])}</dt><dd>${dd(r[d])}</dd></div>`).join("")}</dl>`
        : '<p class="small">Ce produit est vendu mais absent du référentiel : ses ventes sont comptées dans « Non classé ». Ajoutez son code au fichier du référentiel pour le classer.</p>'}
      ${p.provenance ? `<p class="xs muted">Valeurs en vigueur depuis la version du ${esc(dateTime(p.provenance.published_at))}${c.expert ? ` (${esc(p.provenance.version)})` : ""}.</p>` : ""}</section>
    <section class="cat-sec" aria-labelledby="cs-ve"><h3 id="cs-ve" class="small strong">Ventes observées</h3>
      ${p.sales ? `<p class="xs muted">Du ${esc(date(p.sales.start))} au ${esc(date(p.sales.end))} (28 derniers jours publiés). Aucune prévision ni valeur imputée.</p>
        <dl class="cat-dl">${p.sales.by_unit.map((u) => `<div><dt>Quantités</dt><dd class="num">${qty(u)}</dd></div>`).join("")}
        ${p.sales.by_currency.map((x) => `<div><dt>Chiffre d'affaires</dt><dd class="num">${rev(x)}</dd></div>`).join("")}</dl>
        <p class="small"><a href="${c.href("sales", { tab: "product", products: r.product_id, dim: "series" })}">Analyser ses ventes</a></p>`
        : '<p class="small muted">Aucune vente publiée pour ce code.</p>'}</section>
    <section class="cat-sec" aria-labelledby="cs-ma"><h3 id="cs-ma" class="small strong">Magasins (${num(stores.length, 0)})</h3>
      ${stores.length ? `<ul class="plain cat-stores">${stores.slice(0, 20).map((s) => `<li><span>${esc(storeName(s.id))}${s.label ? ` <span class="xs muted">${esc(s.label)}</span>` : ""}</span>
          <span class="cat-links"><a class="xs" href="${c.href("forecasts", { serie: `${s.id}|${r.product_id}` })}">Prévision</a><a class="xs" href="${c.href("stocks", { tab: "produits", p: `${s.id}|${r.product_id}` })}">Stock</a></span></li>`).join("")}</ul>
        ${stores.length > 20 ? `<p class="xs muted">${num(stores.length - 20, 0)} autres magasins : utilisez les analyses par magasin.</p>` : ""}
        <p class="xs muted">Les liens ouvrent la prévision et la situation de stock déjà publiées ; cette fiche ne lance aucun calcul.</p>`
        : '<p class="small muted">Vendu dans aucun magasin publié.</p>'}</section>
    <section class="cat-sec" aria-labelledby="cs-hi"><h3 id="cs-hi" class="small strong">Historique de la référence</h3>
      ${p.history.length ? `<ol class="plain cat-hist">${p.history.slice().reverse().map((h) => `<li><span class="small">${esc(dateTime(h.published_at))}</span>
        <span class="xs muted">${h.values ? esc(CL.historyText(h.values, p.labels)) : "retirée du référentiel"}${h.intent === "reactivate" ? " · réactivation" : ""}</span></li>`).join("")}</ol>`
        : '<p class="small muted">Jamais publiée au référentiel.</p>'}</section>`;
}

// ------------------------------------------------------------------------------------------------ historique
async function renderHistory(el, c, st, alive) {
  const t = seq.next();
  let h;
  try { h = await api.catalog.history(c.space); } catch (e) {
    if (!alive() || !seq.is(t) || e?.aborted) return;
    $("#cat-body", el).innerHTML = `<div class="card">${empty({ ic: "critical", title: "Historique illisible", text: esc(errText(e)) })}</div>`;
    return;
  }
  if (!alive() || !seq.is(t)) return;
  const vs = h.versions;
  $("#cat-body", el).innerHTML = vs.length ? `<section class="card" aria-labelledby="ch-t"><div class="card-head"><div><h2 id="ch-t">Historique des versions</h2>
      <div class="sub">Chaque publication crée une version immuable. Réactiver une ancienne version crée une nouvelle version au même contenu.</div>${c.can?.export ? "" : `<div class="sub">${exportButton(c, "", "")}</div>`}</div></div>
    <div class="table-wrap"><table class="t t-stack"><caption class="sr-only">Versions du référentiel produits, la plus récente d'abord</caption>
      <thead><tr><th scope="col">Publiée le</th><th scope="col">Origine</th><th scope="col" class="r">Références</th><th scope="col">Changements</th><th scope="col">Actions</th></tr></thead>
      <tbody>${vs.map((v, i) => `<tr data-version="${esc(v.id)}"><th scope="row" data-label="Publiée le">${esc(dateTime(v.published_at))}${v.active ? ' <span class="badge accent">active</span>' : ""}${c.expert ? `<div class="xs muted">${esc(v.id)}</div>` : ""}</th>
        <td data-label="Origine" class="small">${esc(CL.INTENT_TEXT[v.intent] || v.intent)}${v.source?.name ? `<div class="xs muted">${esc(v.source.name)}</div>` : ""}</td>
        <td data-label="Références" class="r num">${num(v.stats?.references_after ?? 0, 0)}</td>
        <td data-label="Changements" class="small">${esc(CL.statsText(v.stats))}</td>
        <td data-label="Actions"><div class="row">
          ${vs[i + 1] ? `<button type="button" class="btn ghost sm" data-compare="${esc(vs[i + 1].id)}|${esc(v.id)}">Comparer à la précédente</button>` : ""}
          ${c.can?.export ? exportButton(c, api.catalog.exportUrl(c.space, v.id), `referentiel_produits_${v.id}.csv`, "Exporter") : ""}
          ${!v.active && c.can?.write ? `<button type="button" class="btn sm" data-reactivate="${esc(v.id)}">Réactiver</button>` : ""}</div></td></tr>`).join("")}</tbody></table></div>
    <div id="ch-compare" aria-live="polite"></div></section>`
    : `<div class="card">${empty({ ic: "clock", title: "Aucune version publiée", text: "Le premier import du référentiel créera la première version.",
      action: c.can?.write ? `<a class="btn" href="${c.href("catalog", { tab: "importer" })}">${icon("upload")}Importer le référentiel produits</a>` : "" })}</div>`;
  $$("[data-compare]", el).forEach((b) => b.addEventListener("click", async () => {
    const [a, bb] = b.dataset.compare.split("|");
    const box = $("#ch-compare", el);
    box.innerHTML = skeleton(2);
    try {
      const r = await api.catalog.compare(c.space, a, bb);
      box.innerHTML = compareHtml(r);
      box.querySelector("h3")?.focus();
    } catch (e) { box.innerHTML = empty({ ic: "critical", title: "Comparaison impossible", text: esc(errText(e)) }); }
  }));
  $$("[data-reactivate]", el).forEach((b) => b.addEventListener("click", async () => {
    const vid = b.dataset.reactivate;
    if (!window.confirm("Réactiver cette version ? Une nouvelle version sera créée avec son contenu ; les analyses par classification utiliseront ce classement.")) return;
    try {
      await api.catalog.reactivate(c.space, vid, { expected_current: h.current });
      toast("Version réactivée", "Une nouvelle version a été créée avec ce contenu.");
      c.refresh();
    } catch (e) { toastError(e, "réactiver cette version"); }
  }));
}

function compareHtml(r) {
  const s = r.stats;
  return `<div class="card-body" style="border-top:1px solid var(--border)"><h3 class="small strong" tabindex="-1">Du ${esc(dateTime(r.from.published_at))} au ${esc(dateTime(r.to.published_at))}</h3>
    <p class="small">${esc(CL.statsText(s))}.</p>
    ${r.rows.length ? `<div class="table-wrap"><table class="t"><caption class="sr-only">Références modifiées entre les deux versions</caption>
      <thead><tr><th scope="col">Code</th><th scope="col">Changement</th><th scope="col">Détail</th></tr></thead>
      <tbody>${r.rows.map((x) => `<tr><th scope="row">${esc(x.product_id)}</th><td>${esc(CL.CHANGE_TEXT[x.change] || x.change)}</td><td class="small">${esc(CL.changeDetail(x))}</td></tr>`).join("")}</tbody></table></div>
      ${r.total > r.rows.length ? `<p class="xs muted">${num(r.rows.length, 0)} premières lignes sur ${num(r.total, 0)} : exportez les deux versions pour tout comparer.</p>` : ""}` : ""}</div>`;
}

// ------------------------------------------------------------------------------------------------ import
const STEPS = ["Fichier", "Colonnes", "Vérification", "Aperçu", "Publication"];

async function renderImport(el, c, alive) {
  const body = $("#cat-body", el);
  if (!c.can?.write) {
    body.innerHTML = `<div class="card">${empty({ ic: "shield", title: "Consultation seulement", text: "L'import du référentiel est réservé aux analystes et aux administrateurs de l'organisation." })}</div>`;
    return;
  }
  if (!imp || imp.space !== c.space) imp = { space: c.space, step: 0 };
  const frame = (html) => {
    body.innerHTML = `<div class="stepper" aria-label="Étapes de l'import">${STEPS.map((x, i) =>
      `<div class="step ${i === imp.step ? "on" : i < imp.step ? "done" : ""}" ${i === imp.step ? 'aria-current="step"' : ""}><span class="n">${i < imp.step ? icon("check") : i + 1}</span><span class="lbl">${x}</span></div>`).join("")}</div>
      <div id="ci" class="cat-import">${html}</div>`;
    const h = $("#ci h2", body);
    if (h) { h.setAttribute("tabindex", "-1"); h.focus({ preventScroll: true }); }
    return $("#ci", body);
  };
  const restart = () => { imp = { space: c.space, step: 0 }; renderImport(el, c, alive); };
  // état d'attente d'une étape serveur (texte seul, aucun pourcentage : la durée n'est pas connue à l'avance)
  const wait = (box, text) => {
    let w = box.querySelector("[data-wait]");
    if (!text) { w?.remove(); return; }
    if (!w) { box.querySelector(".card-body")?.insertAdjacentHTML("beforeend", '<p class="small muted" role="status" data-wait></p>'); w = box.querySelector("[data-wait]"); }
    if (w) w.textContent = text;
  };
  const fail = (box, e) => {
    const d = e?.message?.details?.issues;
    box.querySelector("[data-err]")?.remove();
    box.insertAdjacentHTML("afterbegin", `<div class="card cat-err" role="alert" data-err><div class="card-body"><b>${esc(errText(e))}</b>
      ${d ? `<ul class="small">${d.map((i) => `<li>${esc(i.problem)}</li>`).join("")}</ul>` : ""}</div></div>`);
  };

  if (imp.step === 0) {
    const box = frame(`<div class="card"><div class="card-body">
      <h2>Déposez le fichier de votre référentiel produits</h2>
      <p class="small muted">Une ligne par produit. Seul le code produit est obligatoire ; ajoutez les niveaux que vous avez (libellé, département, rayon, famille, sous-famille, catégorie, marque). Les noms de colonnes sont libres : vous les associerez à l'étape suivante.</p>
      <label class="drop" id="cdrop" tabindex="0"><input type="file" id="cfile" accept=".csv,.txt,.tsv,.xlsx,.xlsm" class="sr-only">
        <div class="ill space-avatar" style="width:52px;height:52px;border-radius:14px">${icon("upload", "xl")}</div>
        <span class="strong">Choisir un fichier</span><span class="xs muted">CSV ou Excel, une seule feuille, 64 Mio au plus</span></label>
      <div id="cprog" class="hidden small" role="status"></div>
      <div class="cat-example"><h3 class="small strong">Exemple</h3>
        <div class="table-wrap"><table class="t"><caption class="sr-only">Exemple de référentiel produits</caption>
          <thead><tr><th scope="col">Code produit</th><th scope="col">Libellé</th><th scope="col">Rayon</th><th scope="col">Famille</th><th scope="col">Marque</th></tr></thead>
          <tbody><tr><td>00123</td><td>Yaourt nature 4x125 g</td><td>Crèmerie</td><td>Yaourts</td><td>Laiterie du Val</td></tr>
            <tr><td>A-778</td><td>Café moulu 250 g</td><td>Épicerie sucrée</td><td>Cafés</td><td>Maison Kora</td></tr></tbody></table></div>
        <p class="xs muted">Les codes sont lus tels quels : « 00123 » et « 123 » sont deux produits différents. Enregistrez la colonne des codes au format Texte pour garder les zéros initiaux.</p>
        <button type="button" class="btn ghost sm" data-template>${icon("download")}Télécharger le modèle de fichier</button></div>
    </div></div>`);
    $("[data-template]", box).addEventListener("click", () => download(api.catalog.templateUrl(c.space), "modele_referentiel_produits.csv").catch((e) => toastError(e, "télécharger le modèle")));
    const input = $("#cfile", box);
    // M06-L10-H : un seul envoi à la fois ; le pourcentage n'est affiché que pour les octets réellement envoyés, la
    // lecture par le serveur (plusieurs secondes pour un grand fichier) est annoncée sans pourcentage
    let sending = false;
    const send = async (file) => {
      if (!file || sending) return;
      sending = true;
      const prog = $("#cprog", box), drop = $("#cdrop", box);
      input.disabled = true; drop.setAttribute("aria-disabled", "true"); drop.setAttribute("aria-busy", "true");
      prog.classList.remove("hidden");
      prog.textContent = `Lecture de ${file.name}…`;
      try {
        const up = await api.catalog.upload(c.space, file, (f) => {
          prog.textContent = f < 1 ? `Envoi du fichier : ${Math.round(f * 100)} %`
            : "Fichier envoyé. Lecture par le serveur en cours : cela peut prendre quelques secondes pour un grand fichier.";
        });
        const mapping = {};
        for (const p of up.proposals) mapping[p.field] = p.column;
        imp = { ...imp, step: 1, up, mapping, intent: "update" };
        renderImport(el, c, alive);
      } catch (e) {
        sending = false; input.disabled = false; drop.removeAttribute("aria-disabled"); drop.removeAttribute("aria-busy");
        prog.classList.add("hidden"); fail(box, e);
      }
    };
    input.addEventListener("change", () => send(input.files[0]));
    const drop = $("#cdrop", box);
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
    drop.addEventListener("dragleave", () => drop.classList.remove("over"));
    drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); send(e.dataTransfer.files[0]); });
    return;
  }

  if (imp.step === 1) {
    const up = imp.up;
    const prop = Object.fromEntries(up.proposals.map((p) => [p.field, p]));
    const box = frame(`<div class="card"><div class="card-body">
      <h2>Associez les colonnes de votre fichier</h2>
      <p class="small muted">${esc(up.file.name)} · ${plural(up.file.rows, "ligne", "lignes")} · ${plural(up.columns.length, "colonne", "colonnes")}. Les propositions viennent du nom des colonnes ; vérifiez-les. Laissez « Aucune » pour un niveau que vous n'avez pas.</p>
      <form id="cmap" class="cat-map">${up.fields.map((f) => `<div class="cat-map-row">
        <label for="m-${f.id}" class="strong small">${esc(f.label)}${f.required ? ' <span class="xs">(obligatoire)</span>' : ""}</label>
        <select class="select" id="m-${f.id}" name="${f.id}" ${f.required ? "required" : ""}><option value="">${f.required ? "Choisir la colonne…" : "Aucune"}</option>
          ${up.columns.map((col) => `<option value="${esc(col)}" ${imp.mapping[f.id] === col ? "selected" : ""}>${esc(col)}</option>`).join("")}</select>
        <span class="xs muted">${prop[f.id] ? `proposé : ${esc(prop[f.id].level)} (${esc(prop[f.id].reason)})` : ""}</span></div>`).join("")}
        <div class="row" style="margin-top:14px"><button type="button" class="btn ghost" data-back>${icon("left")}Changer de fichier</button>
          <button class="btn primary" type="submit">Vérifier le fichier${icon("right")}</button></div></form>
    </div></div>`);
    $("[data-back]", box).addEventListener("click", restart);
    $("#cmap", box).addEventListener("submit", async (e) => {
      e.preventDefault();
      const sb = $("button[type=submit]", box);
      if (sb.disabled) return;                       // M06-L10-H : une vérification à la fois
      const m = Object.fromEntries([...new FormData(e.target).entries()].filter(([, v]) => v));
      imp.mapping = m;
      sb.disabled = true; sb.setAttribute("aria-busy", "true");
      wait(box, "Vérification du fichier en cours : cela peut prendre quelques secondes pour un grand fichier.");
      try {
        imp.pv = await api.catalog.preview(c.space, up.upload_id, { mapping: m, intent: imp.intent });
        imp.step = 2;
        renderImport(el, c, alive);
      } catch (err) { sb.disabled = false; sb.removeAttribute("aria-busy"); wait(box, ""); fail(box, err); }
    });
    return;
  }

  const pv = imp.pv;
  if (imp.step === 2) {
    const groups = CL.issueGroups(pv.issues);
    const box = frame(`<div class="card"><div class="card-body">
      <h2>Vérification du fichier</h2>
      <p class="small">${plural(pv.summary.rows_read, "ligne lue", "lignes lues")} · ${plural(pv.summary.references_in_file, "référence", "références")} · ${plural(pv.summary.matched_sales, "correspond", "correspondent")} à des produits vendus.</p>
      ${pv.issues.length ? groups.map(([lvl, title, list]) => list.length ? `<h3 class="small strong cat-lvl-${esc(lvl)}">${esc(title)} (${num(list.length, 0)})</h3>
        <ul class="plain cat-issues">${list.map((i) => `<li class="cat-issue"><div class="strong small">${esc(i.problem)}</div>
          <dl class="cat-issue-dl"><div><dt>Conséquence</dt><dd>${esc(i.consequence)}</dd></div>
            ${i.rows?.length ? `<div><dt>Lignes</dt><dd>${esc(i.rows.join(", "))}${i.count > i.rows.length ? ` et ${num(i.count - i.rows.length, 0)} autres` : ""}</dd></div>` : ""}
            ${i.examples?.length ? `<div><dt>Exemples</dt><dd>${i.examples.map((x) => `<code>${esc(x)}</code>`).join(", ")}</dd></div>` : ""}
            <div><dt>Correction</dt><dd>${esc(i.fix)}</dd></div><div><dt>Ensuite</dt><dd>${esc(i.next_check)}</dd></div></dl></li>`).join("")}</ul>` : "").join("")
        : `<p class="small">${icon("good")} Aucun problème détecté.</p>`}
      <div class="row" style="margin-top:14px"><button type="button" class="btn ghost" data-back>${icon("left")}Revoir les colonnes</button>
        ${pv.blocking ? `<button type="button" class="btn" data-restart>${icon("upload")}Déposer un fichier corrigé</button>`
          : `<button type="button" class="btn primary" data-next>Voir l'aperçu${icon("right")}</button>`}</div>
      ${pv.blocking ? `<p class="small" role="alert">${plural(pv.blocking, "problème bloquant empêche", "problèmes bloquants empêchent")} la publication : corrigez le fichier, puis déposez-le à nouveau.</p>` : ""}
    </div></div>`);
    $("[data-back]", box).addEventListener("click", () => { imp.step = 1; renderImport(el, c, alive); });
    $("[data-restart]", box)?.addEventListener("click", restart);
    $("[data-next]", box)?.addEventListener("click", () => { imp.step = 3; renderImport(el, c, alive); });
    return;
  }

  if (imp.step === 3 || imp.step === 4) {
    const s = pv.summary;
    const counts = [["Références dans le fichier", s.references_in_file], ["Correspondent à des produits vendus", s.matched_sales],
      ["Nouvelles", s.added], ["Modifiées", s.changed], ["Inchangées", s.unchanged], ["Absentes du fichier, conservées", s.kept_absent_from_file],
      ["Retirées du référentiel", s.removed], ["Changent de classification", s.reclassified], ["Produits vendus qui deviendraient non classés", s.newly_unclassified],
      ["Produits vendus non classés après publication", s.sold_unclassified_after], ["Références après publication", s.references_after]];
    const box = frame(`<div class="card"><div class="card-body">
      <h2>${imp.step === 3 ? "Aperçu de la publication" : "Publier le référentiel"}</h2>
      <fieldset class="cat-intent"><legend class="small strong">Que faire des références déjà publiées ?</legend>
        <label class="small"><input type="radio" name="intent" value="update" ${pv.intent === "update" ? "checked" : ""}> <b>Mettre à jour</b> : les codes du fichier sont ajoutés ou mis à jour ; une cellule vide garde la valeur actuelle ; les références absentes du fichier sont conservées.</label>
        <label class="small"><input type="radio" name="intent" value="replace" ${pv.intent === "replace" ? "checked" : ""}> <b>Remplacer</b> : le fichier devient le référentiel complet ; les références absentes du fichier sont retirées (confirmation demandée).</label></fieldset>
      <div class="table-wrap"><table class="t cat-counts"><caption class="sr-only">Effectifs de la publication</caption><tbody>
        ${counts.map(([l, v]) => `<tr><th scope="row">${esc(l)}</th><td class="r num">${num(v ?? 0, 0)}</td></tr>`).join("")}</tbody></table></div>
      ${pv.identical ? `<p class="small" role="status">${icon("info")} Le contenu est identique à la version active : la publication ne créera pas de nouvelle version.</p>` : ""}
      ${pv.changes.length ? `<details class="cat-changes"><summary class="small strong">Changements (${num(pv.changes_total, 0)})</summary>
        <div class="table-wrap"><table class="t"><caption class="sr-only">Changements de la publication</caption><thead><tr><th scope="col">Code</th><th scope="col">Changement</th><th scope="col">Détail</th></tr></thead>
        <tbody>${pv.changes.map((x) => `<tr><th scope="row">${esc(x.product_id)}</th><td>${esc(CL.CHANGE_TEXT[x.change] || x.change)}</td><td class="small">${esc(CL.changeDetail(x))}</td></tr>`).join("")}</tbody></table></div>
        ${pv.changes_total > pv.changes.length ? `<p class="xs muted">${num(pv.changes.length, 0)} premières lignes sur ${num(pv.changes_total, 0)}.</p>` : ""}</details>` : ""}
      ${imp.step === 4 ? `<div class="cat-confirm">
        ${pv.needs_confirm_replace ? `<label class="small"><input type="checkbox" name="confirm_replace"> Je confirme le remplacement complet : ${plural(s.removed, "référence sera retirée", "références seront retirées")} du référentiel (elles restent dans les versions précédentes).</label>` : ""}
        ${pv.massive ? `<label class="small"><input type="checkbox" name="confirm_massive"> Je confirme le changement de classification de ${plural(s.reclassified, "référence", "références")} : les analyses par classification changeront pour ces produits.</label>` : ""}
        <p class="xs muted">Les ventes, les prévisions et les recommandations de stock ne sont pas modifiées : seuls les libellés et les classifications affichés changent.</p></div>` : ""}
      <div class="row" style="margin-top:14px"><button type="button" class="btn ghost" data-back>${icon("left")}${imp.step === 3 ? "Revoir la vérification" : "Revoir l'aperçu"}</button>
        ${imp.step === 3 ? `<button type="button" class="btn primary" data-next>Continuer${icon("right")}</button>`
          : `<button type="button" class="btn primary" data-publish>${icon("check")}Publier le référentiel</button>`}</div>
    </div></div>`);
    $$("input[name=intent]", box).forEach((r) => r.addEventListener("change", async () => {
      const radios = $$("input[name=intent]", box), go = $("[data-next], [data-publish]", box);
      radios.forEach((x) => { x.disabled = true; }); if (go) go.disabled = true;   // aperçu recalculé : rien d'autre
      wait(box, "Aperçu recalculé en cours…");
      try {
        imp.intent = r.value;
        imp.pv = await api.catalog.preview(c.space, imp.up.upload_id, { mapping: imp.mapping, intent: r.value });
        renderImport(el, c, alive);
      } catch (e) { radios.forEach((x) => { x.disabled = false; }); if (go) go.disabled = false; wait(box, ""); fail(box, e); }
    }));
    $("[data-back]", box).addEventListener("click", () => { imp.step -= 1; renderImport(el, c, alive); });
    $("[data-next]", box)?.addEventListener("click", () => { imp.step = 4; renderImport(el, c, alive); });
    $("[data-publish]", box)?.addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      const cr = $("input[name=confirm_replace]", box), cm = $("input[name=confirm_massive]", box);
      if ((cr && !cr.checked) || (cm && !cm.checked)) { fail(box, { message: "Cochez la confirmation demandée avant de publier." }); return; }
      if (btn.disabled) return;                      // M06-L10-H : une publication à la fois (le serveur reste juge)
      btn.disabled = true; btn.setAttribute("aria-busy", "true");
      wait(box, "Publication en cours : cela peut prendre quelques secondes pour un grand référentiel. Ne fermez pas la page.");
      try {
        const out = await api.catalog.publish(c.space, imp.up.upload_id, { mapping: imp.mapping, intent: imp.intent, token: pv.token,
          confirm_replace: !!cr?.checked, confirm_massive: !!cm?.checked });
        imp = { space: c.space, step: 5, out };
        renderImport(el, c, alive);
      } catch (e) {
        btn.disabled = false; btn.removeAttribute("aria-busy"); wait(box, "");
        if (e?.message?.code === "apercu_perime") fail(box, { message: "Le référentiel a changé depuis cet aperçu (une autre publication a eu lieu) : l'aperçu a été recalculé, vérifiez-le avant de publier." });
        else fail(box, e);
        if (e?.message?.code === "apercu_perime") {
          try { imp.pv = await api.catalog.preview(c.space, imp.up.upload_id, { mapping: imp.mapping, intent: imp.intent }); imp.step = 3; setTimeout(() => renderImport(el, c, alive), 1500); } catch { /* dépôt expiré */ }
        }
      }
    });
    return;
  }

  // étape 5 : résultat
  const out = imp.out;
  frame(`<div class="card"><div class="card-body" role="status">
    <h2>${out.status === "inchange" ? "Aucun changement" : "Référentiel publié"}</h2>
    <p class="small">${out.status === "inchange" ? "Le fichier est identique à la version active : aucune version n'a été créée."
      : `Nouvelle version publiée le ${esc(dateTime(out.version.published_at))} : ${esc(CL.statsText(out.version.stats))}.`}</p>
    <div class="row"><a class="btn primary" href="${c.href("catalog")}">Voir les références</a>
      <a class="btn" href="${c.href("sales", { tab: "classif" })}">Analyser par classification</a>
      <button type="button" class="btn ghost" data-again>${icon("upload")}Importer un autre fichier</button></div></div></div>`);
  $("[data-again]", body).addEventListener("click", restart);
}
