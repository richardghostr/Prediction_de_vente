// Coquille : état, routage (#/espace/vue?param), barre latérale, palette de
// commandes, raccourcis, thème, suivi des entraînements en tâche de fond.
import { api, clearCache, download } from "./api.js";
import { capabilities } from "./capabilities.js";
import { describeError } from "./errors.js";
import { rerenderAll, sweep } from "./charts.js";
import {
  $, $$, clock, closeLayer, date, esc, icon, isExpert, layerOpen, openModal, openPalette, pct, plainStep,
  reliaBadge, skeleton, store, toast, toastError, seriesLabel
} from "./ui.js";
import * as dashboard from "./views/dashboard.js";
import * as forecasts from "./views/forecasts.js";
import * as data from "./views/data.js";
import * as models from "./views/models.js";
import * as stocks from "./views/stocks.js";
import { openSeries } from "./views/series.js";
import { openMemberManager } from "./security.js";

const VIEWS = {
  dashboard: { mod: dashboard, label: "Tableau de bord", icon: "dashboard", key: "1", horizon: true },
  forecasts: { mod: forecasts, label: "Prévisions", icon: "forecast", key: "2", horizon: true },
  data: { mod: data, label: "Données", icon: "data", key: "3" },
  models: { mod: models, label: "Modèles", simpleLabel: "Fiabilité", icon: "models", key: "4" },
  stocks: { mod: stocks, label: "Stocks", icon: "box", key: "5" },
};
const viewLabel = (v) => (!isExpert() && v.simpleLabel) || v.label;
const HORIZONS = [7, 14, 28];

export const state = {
  session: window.horizonSession || null,
  spaces: [], space: null, summary: null, view: "dashboard", params: {},
  horizon: store.get("horizon", 7), seriesIndex: null, poll: null, renderId: 0,
};

// ---------------------------------------------------------------- Routage
export function href(view, params = {}, space = state.space) {
  const qs = new URLSearchParams(params).toString();
  return `#/${encodeURIComponent(space)}/${view}${qs ? "?" + qs : ""}`;
}
export const go = (view, params = {}, space = state.space) => { location.hash = href(view, params, space); };

function renderNoSpaces() {
  const organizations = state.session?.organizations || [];
  const canCreateSpace = organizations.some((org) => org.role === "org_admin");
  const canManageOrganizations = canCreateSpace || state.session?.is_platform_admin;
  const managementLabel = state.session?.is_platform_admin ? "Organisations et membres" : "Gérer les membres";
  $("#app").innerHTML = `
    <main class="auth-screen">
      <section class="auth-panel" aria-labelledby="no-spaces-title">
        <div class="auth-brand"><span class="auth-mark" aria-hidden="true">H</span><span>Horizon</span></div>
        <h1 id="no-spaces-title">Aucun espace disponible</h1>
        <p class="auth-description">Votre compte est actif, mais aucun espace de travail ne vous est accessible pour le moment.</p>
        <p class="auth-note">${canCreateSpace ? "Créez un espace pour commencer." : "Demandez à un administrateur de vous attribuer un espace."}</p>
        ${canCreateSpace ? '<button class="btn primary auth-submit" data-action="new-space">Créer un espace entreprise</button>' : ""}
        ${canManageOrganizations ? `<button class="auth-switch" data-action="manage-members">${managementLabel}</button>` : ""}
        <button class="auth-switch" data-action="logout">Déconnexion</button>
      </section>
    </main>`;
}

function parseHash() {
  const [path, qs] = location.hash.replace(/^#\/?/, "").split("?");
  const [space, view] = path.split("/").map(decodeURIComponent);
  return { space: space || null, view: VIEWS[view] ? view : "dashboard", params: Object.fromEntries(new URLSearchParams(qs || "")) };
}

async function route() {
  const r = parseHash();
  const known = state.spaces.find((s) => s.id === r.space);
  if (!known && !state.spaces.length) {
    state.space = null;
    state.summary = null;
    state.seriesIndex = null;
    state.view = "dashboard";
    state.params = {};
    state.pkey = "";
    if (state.poll) clearInterval(state.poll);
    state.poll = null;
    store.set("space", null);
    history.replaceState(null, "", `${location.pathname}${location.search}`);
    renderNoSpaces();
    return;
  }
  if (!known) {
    const fallback = store.get("space");
    const id = state.spaces.find((s) => s.id === fallback) ? fallback : (state.spaces.find((s) => s.kind === "workspace" && s.has_data) || state.spaces[0]).id;
    location.replace(href(r.space ? "dashboard" : r.view, {}, id));
    return;
  }
  const spaceChanged = r.space !== state.space;
  const viewChanged = r.view !== state.view;
  const { serie: _s, ...rest } = r.params;
  const pkey = JSON.stringify(rest);
  const paramsChanged = pkey !== state.pkey;
  state.pkey = pkey;
  state.space = r.space; state.view = r.view; state.params = r.params;
  store.set("space", r.space);
  if (spaceChanged || !state.summary) {
    state.seriesIndex = null;
    // la coquille s'affiche tout de suite (nom de l'espace connu) : jamais d'écran vide
    state.summary = { ...known, loading: true };
    renderShell();
    const el = $("#view");
    el.dataset.ready = "";
    el.innerHTML = skeleton(2);
    await loadSummary();
    if (state.space !== r.space) return;          // l'utilisateur est déjà passé ailleurs
  }
  renderShell();
  const serie = r.params.serie;
  if (spaceChanged || viewChanged || paramsChanged || !$("#view").dataset.ready) await renderView();
  if (serie) {
    const [s, p] = serie.split("|");
    openSeries(ctx(), s, p);
  } else if (layerOpen() && $(".drawer") && !(r.view === "stocks" && r.params.p)) closeLayer();   // fiche de stock (M05-L09)
}

async function loadSummary() {
  const space = state.space;
  let s;
  try {
    s = await api.summary(space);
  } catch (e) {
    s = { id: space, name: space, error: e.message };
  }
  if (space !== state.space) return;      // réponse d'un espace quitté entre-temps : ignorée
  state.summary = s;
  watchJob();
}

export const ctx = () => ({
  // paramètres lus dans l'URL : une vue peut les avoir mis à jour (filtres) sans re-routage
  space: state.space, summary: state.summary, horizon: state.horizon, params: parseHash().params,
  readOnly: state.summary?.kind === "demo", expert: isExpert(),
  // M06-L01 (UX-02) : capacités dérivées du rôle d'espace renvoyé par le serveur (miroir de ACTION_ROLES) ;
  // elles évitent de proposer une action refusée, le serveur reste la seule autorité (403)
  can: capabilities(state.spaces.find((s) => s.id === state.space)?.role, { demo: state.summary?.kind === "demo" }),
  canWrite: capabilities(state.spaces.find((s) => s.id === state.space)?.role, { demo: state.summary?.kind === "demo" }).write, go, href, refresh, reloadSummary, openSeries: (s, p) => setSerie(s, p),
  seriesIndex: () => state.seriesIndex, setSeriesIndex: (rows) => { state.seriesIndex = rows; },
});

export function setSerie(storeId, product) {
  // part des paramètres réellement dans l'URL (les filtres peuvent avoir changé)
  const p = { ...parseHash().params };
  if (storeId) p.serie = `${storeId}|${product}`; else delete p.serie;
  const { serie: _s, ...rest } = p;
  state.pkey = JSON.stringify(rest);
  history.pushState(null, "", href(state.view, p));
  route();
}

export async function refresh() { await renderView(); }
export async function reloadSummary() {
  clearCache();
  try { state.spaces = await api.spaces(); } catch { /* garde la liste actuelle */ }
  if (!state.spaces.some((item) => item.id === state.space)) {
    await route();
    return;
  }
  await loadSummary();
  renderShell();
}

async function renderView() {
  const id = ++state.renderId;
  const v = VIEWS[state.view];
  const el = $("#view");
  sweep(true);
  el.dataset.ready = "1";
  el.scrollTop = 0;
  document.title = `${viewLabel(v)} · ${state.summary?.name || ""} · Horizon`;
  try {
    await v.mod.render(el, ctx(), () => id === state.renderId);
    if (id === state.renderId) prefetch();
  } catch (e) {
    if (id !== state.renderId) return;
    console.error(e);
    // M06-L01 (UX-07) : erreur présentée (titre, explication, conséquence, action), détail nettoyé en expert
    const x = describeError(e, { what: "afficher cette vue", expert: isExpert() });
    el.innerHTML = `<div class="card"><div class="empty" role="alert"><div class="ill">${icon("critical", "xl")}</div>
      <h1 class="empty-title">${esc(x.title)}</h1><p>${esc(x.explain)} ${esc(x.consequence)}</p><p>${esc(x.action)}</p>
      ${x.expert ? `<p class="xs muted">${esc(x.expert)}</p>` : ""}
      ${x.retry ? `<button class="btn" data-action="reload">${icon("refresh")}Réessayer</button>` : ""}</div></div>`;
  }
}

// Préchargement discret des autres vues de l'espace (après l'affichage de la vue courante) :
// passer d'une rubrique à l'autre est alors immédiat.
let prefetchT = 0;
function prefetch() {
  clearTimeout(prefetchT);
  const s = state.summary;
  if (!s?.has_data || s.error) return;
  const space = state.space, h = state.horizon, quiet = { quiet: true };
  prefetchT = setTimeout(() => {
    if (space !== state.space) return;
    const calls = [() => api.quality(space, quiet)];
    if (s.run) {
      calls.unshift(() => api.dashboard(space, h, quiet), () => api.forecasts(space, h, quiet),
        () => api.performance(space, undefined, quiet));
      if (s.kind !== "demo") calls.push(() => api.plan(space, quiet));
    }
    // l'un après l'autre : ne pas concurrencer ce que l'utilisateur demande
    calls.reduce((p, f) => p.then(() => (space === state.space ? f().catch(() => {}) : null)), Promise.resolve());
  }, 400);
}

// ---------------------------------------------------------------- Coquille
function initials(name) {
  return name.split(/[\s\-—()]+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase();
}

function modelChip(s) {
  const job = s?.job;
  if (job && ["running", "queued", "claimed", "cancelling"].includes(job.state)) {
    const queued = job.state === "queued" || job.state === "claimed";
    return `<a class="model-chip" href="${href("models")}" style="text-decoration:none;color:inherit">
      <div class="t">${queued ? "Demande en attente" : "Préparation des prévisions"}</div>
      <div class="row" style="margin-top:6px"><span class="spinner" style="color:var(--accent)"></span>
      <span class="small strong" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(plainStep(job.step))}">${esc(plainStep(job.step))}</span></div>
      <div class="xs muted" style="margin-top:6px">${job.state === "queued" ? "Dans la file d'attente" : job.state === "claimed" ? "Worker réservé" : "Tâche de fond en cours"}</div></a>`;
  }
  const run = s?.run;
  if (!run) return "";
  const w = run.test?.WAPE;
  const rel = w == null ? "inconnue" : w < 0.15 ? "bonne" : w < 0.3 ? "moyenne" : w < 1 ? "faible" : "insuffisante";
  return `<a class="model-chip" href="${href("models")}" style="text-decoration:none;color:inherit">
    <div class="t">${isExpert() ? "Modèle en service" : "Fiabilité des prévisions"}</div>
    <div class="row between" style="margin-top:4px"><span class="strong">${isExpert() ? esc(run.selected) : `± ${pct(w, 0)} par jour`}</span>${reliaBadge(rel, "Mesurée sur des mois que le modèle n'avait jamais vus")}</div>
    <div class="xs muted" style="margin-top:4px">${isExpert() ? `Erreur test ${pct(w)} · ` : "Ventes prises en compte jusqu'au "}${isExpert() ? "données au " : ""}${date(run.trained_through)}</div></a>`;
}

function renderShell() {
  const s = state.summary || {};
  const v = VIEWS[state.view];
  const app = $("#app");
  if (!$("#view")) {
    app.innerHTML = `
      <aside class="sidebar" id="sidebar" aria-label="Navigation principale"></aside>
      <div class="main">
        <header class="topbar" id="topbar"></header>
        <main class="content" id="view" tabindex="-1"></main>
      </div>`;
  }
  const cur = state.spaces.find((x) => x.id === state.space) || {};
  $("#sidebar").innerHTML = `
    <div class="brand"><div class="brand-mark">${icon("logo")}</div>
      <div><div class="brand-name">Horizon</div><div class="brand-sub">Prévision des ventes</div></div></div>
    <div class="space-switch">
      <button class="space-btn" id="space-btn" aria-haspopup="menu" aria-expanded="false">
        <span class="space-avatar ${cur.kind === "demo" ? "demo" : ""}">${esc(initials(cur.name || "?"))}</span>
        <span class="space-meta"><span class="space-name" style="display:block">${esc(cur.name || "")}</span>
        <span class="space-kind">${cur.kind === "demo" ? "Démonstration · lecture seule" : "Espace entreprise"}</span></span>
        ${icon("chevron")}
      </button>
      <div class="menu hidden" id="space-menu" role="menu"></div>
    </div>
    <nav class="nav">
      ${Object.entries(VIEWS).map(([k, x]) => `<a href="${href(k)}" class="${k === state.view ? "active" : ""}" ${k === state.view ? 'aria-current="page"' : ""}>
        ${icon(x.icon)}<span>${viewLabel(x)}</span><span class="kbd hide-sm">${x.key}</span></a>`).join("")}
    </nav>
    <div class="sidebar-foot">
      ${modelChip(s)}
      <div class="seg" role="group" aria-label="Niveau de détail" title="Simple : sans jargon. Expert : détails techniques (méthodes, métriques)." style="width:100%">
        <button style="flex:1" class="${isExpert() ? "" : "on"}" data-mode="simple" aria-pressed="${!isExpert()}">Simple</button>
        <button style="flex:1" class="${isExpert() ? "on" : ""}" data-mode="expert" aria-pressed="${isExpert()}">Expert</button></div>
      <div class="row" style="padding:0 4px">
        <button class="btn ghost sm" data-action="theme" title="Changer de thème">${icon(isDark() ? "sun" : "moon")}<span>${isDark() ? "Thème clair" : "Thème sombre"}</span></button>
        <button class="btn ghost sm icon" data-action="shortcuts" title="Raccourcis clavier" style="margin-left:auto">${icon("keyboard")}</button>
      </div>
    </div>`;

  const hs = v.horizon && s.run ? `<div class="seg" role="group" aria-label="Horizon de prévision">
      ${HORIZONS.map((h) => `<button class="${h === state.horizon ? "on" : ""}" data-horizon="${h}" aria-pressed="${h === state.horizon}">${h} j</button>`).join("")}</div>` : "";
  $("#topbar").innerHTML = `
    <button class="btn ghost icon menu-toggle" data-action="nav" aria-label="Menu">${icon("menu")}</button>
    <div class="grow" style="min-width:0">
      <div class="title">${viewLabel(v)}</div>
      <div class="crumb hide-sm" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(s.name || "")}${s.data_end ? ` · données jusqu'au ${date(s.data_end)}` : ""}</div>
    </div>
    ${hs}
    <span class="account-name hide-sm" title="${esc(state.session?.email || "")}">${esc(state.session?.display_name || "")}</span>
    <button class="btn ghost sm" data-action="logout" aria-label="Déconnexion">${icon("logout")}<span class="hide-sm">Déconnexion</span></button>
    <button class="btn" data-action="palette" title="Rechercher (Ctrl + K)">${icon("search")}<span class="hide-sm">Rechercher</span><span class="kbd hide-sm">Ctrl K</span></button>`;
}

function renderSpaceMenu() {
  const m = $("#space-menu");
  const demo = state.spaces.filter((s) => s.kind === "demo");
  const ws = state.spaces.filter((s) => s.kind !== "demo");
  const organizations = state.session?.organizations || [];
  const canCreate = organizations.some((org) => org.role === "org_admin");
  const canManage = organizations.some((org) => org.role === "org_admin") || state.session?.is_platform_admin;
  const item = (s) => `<button class="menu-item ${s.id === state.space ? "active" : ""}" role="menuitem" data-space="${esc(s.id)}">
      <span class="space-avatar ${s.kind === "demo" ? "demo" : ""}">${esc(initials(s.name))}</span>
      <span class="space-meta"><span class="space-name" style="display:block">${esc(s.name)}</span>
      <span class="space-kind">${s.kind === "demo" ? "Données de référence · admin plateforme" : `${esc(s.organization_name || "Organisation")} · ${s.has_data ? "Données importées" : "À configurer"}`}</span></span>
      ${s.id === state.space ? icon("check") : ""}</button>`;
  m.innerHTML = `<div class="menu-label">Espaces autorisés</div>${ws.map(item).join("") || '<div class="small muted" style="padding:4px 8px 8px">Aucun espace attribué.</div>'}
    ${demo.length ? `<div class="menu-sep"></div><div class="menu-label">Référence plateforme</div>${demo.map(item).join("")}` : ""}
    ${canCreate || canManage ? '<div class="menu-sep"></div>' : ""}
    ${canCreate ? `<button class="menu-item" data-action="new-space">${icon("plus")}<span>Nouvel espace entreprise</span></button>` : ""}
    ${canManage ? `<button class="menu-item" data-action="manage-members"><span>${state.session?.is_platform_admin ? "Organisations et membres" : "Gérer les membres"}</span></button>` : ""}
    ${state.spaces.find((item) => item.id === state.space)?.role === "org_admin" ? `<button class="menu-item danger" data-action="delete-space" style="color:var(--critical-ink)">${icon("x")}<span>Supprimer cet espace…</span></button>` : ""}`;
}

function deleteSpaceModal() {
  const s = state.spaces.find((x) => x.id === state.space);
  if (!s || s.kind !== "workspace") return;
  const p = openModal(`
    <form id="del-space">
      <div class="modal-head"><h2>Supprimer « ${esc(s.name)} » ?</h2>
        <p class="muted small" style="margin-top:4px">Cette action est <b>définitive</b> : rien ne pourra être récupéré.</p></div>
      <div class="modal-body">
        <div class="alert critical"><span class="ic">${icon("warning")}</span><div><div class="t">Tout ce qui concerne cette entreprise sera effacé</div>
          <div class="d">Fichiers de ventes déposés et importés, réglages, modèles entraînés, prévisions et rapports, plans de promotions,
          fichiers complétés. Les autres entreprises ne sont pas touchées.</div></div></div>
        <p class="small" style="margin-top:12px">Pensez à exporter ce que vous voulez garder (prévisions en CSV) avant de continuer.</p>
        <label class="field" style="margin-top:12px">Pour confirmer, tapez le nom de l'entreprise : <b>${esc(s.name)}</b>
          <input class="input" name="confirm" required maxlength="200" autocomplete="off" spellcheck="false"></label></div>
      <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
        <button class="btn danger" type="submit" disabled style="background:var(--critical);color:#fff;border-color:var(--critical)">${icon("x")}Supprimer définitivement</button></div>
    </form>`);
  const f = $("#del-space", p), btn = $("button[type=submit]", f);
  setTimeout(() => f.confirm.focus(), 50);
  f.confirm.addEventListener("input", () => { btn.disabled = f.confirm.value.trim() !== s.name.trim(); });
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      const r = await api.deleteSpace(s.id, f.confirm.value.trim());
      state.spaces = await api.spaces();
      closeLayer();
      if (r.left?.length) toast("Espace supprimé, avec une réserve", `${r.left.length} fichier(s) ouvert(s) dans un autre programme n'ont pas pu être effacés ; ils le seront au prochain démarrage de l'application.`, 9000, "warning");
      else toast("Espace supprimé", `« ${r.name} » et toutes ses données ont été effacés.`, 5000, "good");
      const next = state.spaces.find((x) => x.kind === "workspace") || state.spaces[0];
      if (next) go("dashboard", {}, next.id);
      else await route();
    } catch (err) {
      btn.disabled = false;
      toastError(err, "supprimer cet espace");
    }
  });
}

function toggleSpaceMenu(open) {
  const m = $("#space-menu"), b = $("#space-btn");
  if (!m) return;
  const on = open ?? m.classList.contains("hidden");
  if (on) renderSpaceMenu();
  m.classList.toggle("hidden", !on);
  b.setAttribute("aria-expanded", String(on));
}

function newSpaceModal() {
  const organizations = (state.session?.organizations || []).filter((org) => org.role === "org_admin");
  if (!organizations.length) return;
  const organizationField = organizations.length === 1
    ? `<input type="hidden" name="organization_id" value="${esc(organizations[0].organization_id)}">`
    : `<label class="field">Organisation
        <select class="input" name="organization_id" required>${organizations.map((org) =>
          `<option value="${esc(org.organization_id)}">${esc(org.organization_name)}</option>`
        ).join("")}</select></label>`;
  const p = openModal(`
    <form id="new-space">
      <div class="modal-head"><h2>Nouvel espace entreprise</h2>
        <p class="muted small" style="margin-top:4px">L’espace sera rattaché à une seule organisation. Ses données resteront privées pour ses membres.</p></div>
      <div class="modal-body"><label class="field">Nom de l'entreprise
        <input class="input" name="name" required maxlength="80" placeholder="ex. Supermarché du Centre" autocomplete="off"></label>
        ${organizationField}</div>
      <div class="modal-foot"><button type="button" class="btn" data-close>Annuler</button>
        <button class="btn primary" type="submit">${icon("plus")}Créer l'espace</button></div>
    </form>`);
  const f = $("#new-space", p);
  setTimeout(() => f.name.focus(), 50);
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("button[type=submit]", f);
    btn.disabled = true;
    try {
      const r = await api.createSpace(f.name.value.trim(), f.elements.organization_id.value);
      state.spaces = await api.spaces();
      closeLayer();
      toast("Espace créé", "Importez maintenant l'historique des ventes.");
      go("data", {}, r.id);
    } catch (err) {
      btn.disabled = false;
      toastError(err, "créer cet espace");
    }
  });
}

// ---------------------------------------------------------------- Palette de commandes
async function palette() {
  const p = openPalette(`
    <div class="search">${icon("search", "lg")}<input class="input" id="pal-q" placeholder="Rechercher une série, une vue, un espace…" autocomplete="off" aria-label="Rechercher"></div>
    <div class="palette-list" id="pal-list" role="listbox"></div>
    <div class="palette-foot"><span><span class="kbd">↑</span> <span class="kbd">↓</span> naviguer</span><span><span class="kbd">Entrée</span> ouvrir</span><span><span class="kbd">Échap</span> fermer</span></div>`);
  const inp = $("#pal-q", p), list = $("#pal-list", p);
  const base = [
    ...Object.entries(VIEWS).map(([k, v]) => ({ kind: "Vue", label: v.label, ic: v.icon, run: () => go(k) })),
    ...state.spaces.filter((s) => s.id !== state.space).map((s) => ({ kind: "Espace", label: s.name, ic: "store", run: () => go("dashboard", {}, s.id) })),
    { kind: "Action", label: "Exporter les prévisions (CSV)", ic: "download", run: () => { location.href = api.csvUrl(state.space, state.horizon); } },
    { kind: "Action", label: "Nouvel espace entreprise", ic: "plus", run: () => setTimeout(newSpaceModal, 50) },
    { kind: "Action", label: isDark() ? "Passer en thème clair" : "Passer en thème sombre", ic: "moon", run: toggleTheme },
  ];
  let series = [];
  let sel = 0, items = [];
  const draw = () => {
    const q = inp.value.trim().toLowerCase();
    const words = q.split(/\s+/).filter(Boolean);
    const match = (s) => words.every((w) => s.toLowerCase().includes(w));
    const ser = series.filter((r) => !q || match(r.key)).slice(0, q ? 30 : 6)
      .map((r) => ({ kind: "Série", label: seriesLabel(r.key), ic: "box", sub: `${Math.round(r.forecast).toLocaleString("fr-FR")} u. prévues`, run: () => setSerie(r.store, r.product) }));
    items = [...base.filter((b) => !q || match(b.label)), ...ser];
    sel = Math.min(sel, Math.max(0, items.length - 1));
    list.innerHTML = items.length ? items.map((it, i) => `<div class="palette-item ${i === sel ? "on" : ""}" role="option" data-i="${i}" aria-selected="${i === sel}">
        ${icon(it.ic)}<span>${esc(it.label)}</span>${it.sub ? `<span class="muted small">${esc(it.sub)}</span>` : ""}<span class="k">${it.kind}</span></div>`).join("")
      : `<div class="small muted" style="padding:16px">Aucun résultat.</div>`;
    list.querySelector(".on")?.scrollIntoView({ block: "nearest" });
  };
  const runSel = () => { const it = items[sel]; if (it) { closeLayer(); it.run(); } };
  inp.addEventListener("input", () => { sel = 0; draw(); });
  inp.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { sel = Math.min(items.length - 1, sel + 1); draw(); e.preventDefault(); }
    if (e.key === "ArrowUp") { sel = Math.max(0, sel - 1); draw(); e.preventDefault(); }
    if (e.key === "Enter") runSel();
  });
  list.addEventListener("click", (e) => { const it = e.target.closest("[data-i]"); if (it) { sel = +it.dataset.i; runSel(); } });
  draw();
  inp.focus();
  if (state.summary?.run) {
    try {
      series = state.seriesIndex || (await api.forecasts(state.space, state.horizon)).rows;
      state.seriesIndex = series;
      draw();
    } catch { /* la palette reste utilisable sans les séries */ }
  }
}

function shortcuts() {
  const rows = [["Ctrl K  ou  /", "Rechercher une série, une vue, un espace"], ["1 · 2 · 3 · 4", "Tableau de bord · Prévisions · Données · Modèles"],
    ["H", "Changer d'horizon (7 → 14 → 28 jours)"], ["T", "Basculer le thème clair / sombre"], ["Échap", "Fermer le panneau ouvert"]];
  openModal(`<div class="modal-head"><h2>Raccourcis clavier</h2></div>
    <div class="modal-body"><table class="t">${rows.map(([k, d]) => `<tr><td class="nowrap"><span class="kbd">${esc(k)}</span></td><td>${esc(d)}</td></tr>`).join("")}</table></div>
    <div class="modal-foot"><button class="btn" data-close>Fermer</button></div>`);
}

// ---------------------------------------------------------------- Thème
function isDark() {
  const t = document.documentElement.dataset.theme;
  return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}
function toggleTheme() {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  store.set("theme", next);
  try { localStorage.setItem("horizon.theme", next); } catch { /* */ }
  renderShell();
  rerenderAll();
}

// ---------------------------------------------------------------- Suivi des entraînements
function watchJob() {
  clearInterval(state.poll);
  const j = state.summary?.job;
  if (!j || !["running", "queued", "claimed", "cancelling"].includes(j.state)) return;
  const space = state.space;
  state.poll = setInterval(async () => {
    if (space !== state.space) return clearInterval(state.poll);
    let st;
    try { st = await api.job(space); } catch { return; }
    const previous = state.summary.job || {};
    state.summary.job = st;
    if (["running", "queued", "claimed", "cancelling"].includes(st.state)) {
      if (st.step !== previous.step || st.state !== previous.state ||
          st.cancelable !== previous.cancelable || st.position !== previous.position) {
        renderShell();
        document.dispatchEvent(new CustomEvent("job", { detail: st }));
      }
      return;
    }
    clearInterval(state.poll);
  if (st.state === "done") toast("Entraînement terminé", "Le nouveau modèle est en service. Les prévisions sont à jour.", 7000);
  else if (st.state === "cancelled") toast("Demande annulée", "L'entraînement n'a pas été lancé.", 6000);
  else toast("Entraînement interrompu", st.error || "Consultez le journal dans Modèles.", 9000);
    state.seriesIndex = null;
    await reloadSummary();
    await renderView();
  }, 4000);
}
export function startWatching() { watchJob(); }

document.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-cancel-training]");
  if (!button || button.disabled || button.dataset.cancelTraining !== state.space) return;
  button.disabled = true;
  clearInterval(state.poll);
  try {
    const result = await api.cancelJob(state.space);
    toast(result.state === "cancelled" ? "Demande annulée" : "Annulation demandée",
      result.state === "cancelled" ? "L'entraînement n'a pas été lancé." : "L’arrêt interviendra à la prochaine étape sûre.", 6000);
    await reloadSummary();
    await renderView();
  } catch (error) {
    button.disabled = false;
    toastError(error, "Impossible d'annuler l'entraînement.");
  }
});

// ---------------------------------------------------------------- Événements globaux
document.addEventListener("click", async (e) => {
  const a = e.target.closest("[data-action]");
  const sp = e.target.closest("[data-space]");
  const hz = e.target.closest("[data-horizon]");
  const md = e.target.closest(".sidebar [data-mode]");
  if (md) {
    if ((md.dataset.mode === "expert") !== isExpert()) {
      store.set("mode", md.dataset.mode);
      toast(md.dataset.mode === "expert" ? "Mode expert" : "Mode simple",
        md.dataset.mode === "expert" ? "Détails techniques affichés : méthodes, métriques, tableaux complets." : "Vocabulaire courant, détails techniques repliés.");
      renderShell();
      renderView();
    }
    return;
  }
  if (!e.target.closest(".space-switch")) toggleSpaceMenu(false);
  if (sp) { toggleSpaceMenu(false); go("dashboard", {}, sp.dataset.space); return; }
  if (hz) { setHorizon(+hz.dataset.horizon); return; }
  if (e.target.closest("#space-btn")) { toggleSpaceMenu(); return; }
  if (e.target.closest(".nav a")) $("#app").classList.remove("nav-open");
  if (!a) return;
  const act = a.dataset.action;
  if (act === "theme") toggleTheme();
  else if (act === "palette") palette();
  else if (act === "shortcuts") shortcuts();
  else if (act === "new-space") { toggleSpaceMenu(false); newSpaceModal(); }
  else if (act === "manage-members") {
    toggleSpaceMenu(false);
    const currentSpace = state.spaces.find((item) => item.id === state.space);
    openMemberManager(state.session?.organizations, currentSpace?.organization_id);
  }
  else if (act === "logout") {
    a.disabled = true;
    try { await api.logout(); location.reload(); }
    catch (error) { a.disabled = false; toastError(error, "se déconnecter"); }
  }
  else if (act === "delete-space") { toggleSpaceMenu(false); deleteSpaceModal(); }
  else if (act === "nav") $("#app").classList.toggle("nav-open");
  else if (act === "reload") renderView();
  else if (act === "export") {
    // M06-L01 (UX-02) : export par requête ; un refus (droit retiré, session expirée…) est expliqué, puis les
    // droits sont relus et la vue redessinée sans le bouton
    a.disabled = true;
    try { await download(a.dataset.url, a.dataset.name); }
    catch (error) {
      toastError(error, "exporter ces données");
      if (error?.status === 403) { await reloadSummary(); await renderView(); }
    } finally { a.disabled = false; }
  }
});

function setHorizon(h) {
  if (h === state.horizon) return;
  state.horizon = h;
  state.seriesIndex = null;
  store.set("horizon", h);
  renderShell();
  renderView();
}

document.addEventListener("keydown", (e) => {
  const typing = e.target.closest?.("input, textarea, select, [contenteditable]");
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); palette(); return; }
  if (e.key === "Escape") {
    if (layerOpen()) {
      const wasDrawer = !!$(".drawer");
      closeLayer();
      if (wasDrawer && state.params.serie) setSerie(null);
    } else toggleSpaceMenu(false);
    return;
  }
  if (typing || e.ctrlKey || e.metaKey || e.altKey || layerOpen()) return;
  const v = Object.entries(VIEWS).find(([, x]) => x.key === e.key);
  if (v) { go(v[0]); return; }
  if (e.key === "/") { e.preventDefault(); palette(); }
  else if (e.key.toLowerCase() === "t") toggleTheme();
  else if (e.key.toLowerCase() === "h" && VIEWS[state.view].horizon && state.summary?.run) {
    setHorizon(HORIZONS[(HORIZONS.indexOf(state.horizon) + 1) % HORIZONS.length]);
  }
});

window.addEventListener("hashchange", route);
window.addEventListener("popstate", route);

// ---------------------------------------------------------------- Démarrage
(async function boot() {
  const wait = () => new Promise((r) => (window.echarts ? r() : window.addEventListener("load", r, { once: true })));
  try {
    [state.spaces] = await Promise.all([api.spaces(), wait()]);
  } catch (e) {
    $("#app").innerHTML = `<div class="content"><div class="card"><div class="empty"><div class="ill">${icon("critical", "xl")}</div>
      <h2>Serveur injoignable</h2><p>${esc(e.message)}</p><button class="btn" data-action="reload">Réessayer</button></div></div></div>`;
    return;
  }
  await route();
})();

