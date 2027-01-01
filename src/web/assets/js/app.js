// Coquille : état, routage (#/espace/vue?param), navigation par univers (M06-L02), périmètre partagé,
// palette de commandes, raccourcis, thème, suivi des entraînements en tâche de fond.
import { api, abortSpace, abortView, download } from "./api.js";
import { announce } from "./session.js";
import { capabilities } from "./capabilities.js";
import { describeError } from "./errors.js";
import { rerenderAll, sweep } from "./charts.js";
import {
  ACCOUNT_ITEMS, ADMIN_ITEMS, ITEMS, SHORTCUTS, UNIVERSES, activeItem, destinationParams, legacyRedirect, pushRecent, sanitizeParams,
  storeChoices, universeOf
} from "./nav.js";
import {
  $, brandMark, closeLayer, date, esc, icon, isExpert, layerOpen, num, openModal, openPalette, plainStep,
  singleKeys, skeleton, store, storeName, toast, toastError, seriesLabel
} from "./ui.js";
import * as dashboard from "./views/dashboard.js";
// M06-L06 (UX-21) : seules la coque et la Synthèse (page d'accueil) sont chargées au démarrage ; les autres vues et le
// tiroir de série sont des modules chargés à leur première ouverture (`import()` dynamique, CSP 'self' inchangée).
const openSeries = (...a) => import("./views/series.js").then((m) => m.openSeries(...a));
import { openMemberManager } from "./security.js";

// Vues de M01-M05 (inchangées) + deux pages d'accueil de cartes déplacées (L02). Libellés : `nav.js`.
// M06-L06 (UX-21) : la rubrique « Analyses des ventes » est chargée à la demande (aucun poids au premier affichage)
const lazyView = (load) => { let m = null; const get = async () => (m ||= await load());
  // `select` (sélection seule, sans nouveau rendu) n'est appelée qu'après un premier rendu : module déjà chargé
  // M06-L10 (UX-99) : si l'utilisateur est déjà ailleurs quand le module arrive, la vue n'est PAS rendue (sinon elle
  // écrit dans #view par-dessus la page affichée : page figée sur un squelette)
  return { render: async (el, c, alive) => { const mod = await get(); if (alive && !alive()) return; return mod.render(el, c, alive); },
    select: (...a) => m?.select?.(...a) }; };
const VIEWS = {
  dashboard: { mod: dashboard, horizon: true },
  sales: { mod: lazyView(() => import("./views/sales.js")) },
  // M06-L07 : la page Prévisions porte son propre sélecteur (7/14/28/56 j, statut mesuré de chacun, paramètre `h`)
  forecasts: { mod: lazyView(() => import("./views/forecasts.js")) },
  events: { mod: lazyView(() => import("./views/events.js")) },
  models: { mod: lazyView(() => import("./views/models.js")) },
  stocks: { mod: lazyView(() => import("./views/stocks.js")) },
  data: { mod: lazyView(() => import("./views/data.js")) },
  fill: { mod: lazyView(() => import("./views/fill.js")) },
  // M06-L09-BIS : référentiel produits (Données) ; la fiche (`code`) s'ouvre sans recharger la liste
  catalog: { mod: lazyView(() => import("./views/catalog.js")) },
  // M06-L09 : compte (tout utilisateur) et administration (droits vérifiés par le serveur à chaque lecture)
  // M06-L09-SEC : `perimeter` = ces pages ne portent ni sur un magasin ni sur une période de ventes
  account: { mod: lazyView(() => import("./views/account.js")), perimeter: "account" },
  admin: { mod: lazyView(() => import("./views/admin.js")), perimeter: "organization" },
};
const HORIZONS = [7, 14, 28];
const SCOPE_SHOWN = 6;          // magasins listés sans recherche (jamais de liste illimitée)

export const state = {
  session: window.horizonSession || null,
  spaces: [], space: null, summary: null, view: "dashboard", params: {},
  horizon: store.get("horizon", 7), seriesIndex: null, poll: null, renderId: 0,
  notice: "", scopeQuery: "", viewSignal: null, hasRendered: false,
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
        <div class="auth-brand"><span class="auth-mark" aria-hidden="true">${brandMark()}</span><span>Horizon</span></div>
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
  const [space, view] = path.split("/").map((x) => { try { return decodeURIComponent(x); } catch { return ""; } });
  const raw = Object.fromEntries(new URLSearchParams(qs || ""));
  const sm = state.summary;
  // liste complète seulement (le serveur la borne à 2 000) : sinon le magasin est laissé au serveur, jamais écarté
  const stores = sm && !sm.loading && space === state.space && sm.stores?.length && sm.n_stores === sm.stores.length ? sm.stores : null;
  const { params, dropped } = sanitizeParams(raw, { stores });
  return { space: space || null, view: VIEWS[view] ? view : "dashboard", params, dropped, unknownView: !!view && !VIEWS[view] };
}

/** Changement d'espace, d'organisation ou de session : lectures annulées, cache, tiroirs et sélections purgés. */
function resetForSpace() {
  state.viewSignal = abortSpace();
  closeLayer();
  state.seriesIndex = null;
  state.notice = "";
  state.scopeQuery = "";
  state.remoteStores = null;
  clearTimeout(prefetchT);
  if (state.poll) clearInterval(state.poll);
  state.poll = null;
  document.getElementById("app")?.classList.remove("nav-open");
}

async function route() {
  const r = parseHash();
  const known = state.spaces.find((s) => s.id === r.space);
  if (!known && !state.spaces.length) {
    resetForSpace();
    state.space = null;
    state.summary = null;
    state.view = "dashboard";
    state.params = {};
    state.pkey = "";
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
  // anciennes ancres : la destination a déménagé en L02, l'ancre reste valide
  const moved = legacyRedirect(r.view, r.params);
  if (moved) { location.replace(href(moved.view, moved.params, r.space)); return; }
  const spaceChanged = r.space !== state.space;
  if (spaceChanged) resetForSpace();
  const viewChanged = r.view !== state.view;
  const tabChanged = (r.params.tab || "") !== (state.params?.tab || "");
  if (r.dropped.length || r.unknownView) {
    state.notice = r.unknownView ? "Adresse inconnue : la synthèse est affichée à la place."
      : "Une partie de l'adresse était invalide ; elle a été ignorée.";
    history.replaceState(null, "", href(r.view, r.params, r.space));
  } else if (viewChanged) state.notice = "";
  if (state.pendingNotice) { state.notice = state.pendingNotice; state.pendingNotice = ""; }
  const pkey = paramKey(r.view, r.params);
  const paramsChanged = pkey !== state.pkey;
  state.pkey = pkey;
  state.space = r.space; state.view = r.view; state.params = r.params;
  store.set("space", r.space);
  if (spaceChanged || !state.summary) {
    // la coquille s'affiche tout de suite (nom de l'espace connu) : jamais d'écran vide
    state.summary = { ...known, loading: true };
    renderShell();
    const el = $("#view");
    el.dataset.ready = "";
    el.innerHTML = skeleton(2);
    await loadSummary();
    if (state.space !== r.space) return;          // l'utilisateur est déjà passé ailleurs
    // le magasin demandé doit exister dans CET espace (validation après lecture du résumé)
    const fresh = parseHash();
    // liste partielle : magasin vérifié par le serveur
    if (fresh.params.store && scopeState().partial) {
      const ok = await api.storeSearch(r.space, fresh.params.store, 1).then((x) => x.exact, () => true);
      if (state.space !== r.space) return;
      if (!ok) { fresh.dropped.push("store"); delete fresh.params.store; }
    }
    if (fresh.dropped.includes("store")) {
      state.notice = "Le magasin demandé n'existe pas dans cet espace : le périmètre revient à tout le réseau.";
      state.params = fresh.params;
      state.pkey = paramKey(fresh.view, fresh.params);
      history.replaceState(null, "", href(fresh.view, fresh.params, fresh.space));
    }
  }
  // résumé encore en lecture (routage précédent en cours) : c'est lui qui affichera la vue demandée
  if (state.summary?.loading) { renderShell(); return; }
  renderShell();
  const serie = state.params.serie;
  // M06-L09 (UX-75) : sur téléphone c'est la fenêtre qui défile (pas #view) ; une autre page ou un autre onglet
  // s'ouvre en haut, au lieu de garder le défilement de la page précédente. Un filtre de la même page ne bouge rien.
  if (spaceChanged || viewChanged || tabChanged) window.scrollTo(0, 0);
  // M06-L09-BIS (UX-96) : la fiche produit du référentiel ne survit pas à un changement de page (liens Prévision / Stock)
  if ((spaceChanged || viewChanged) && $(".drawer.open[data-cat-sheet]")) closeLayer();
  if (spaceChanged || viewChanged || paramsChanged || !$("#view").dataset.ready) await renderView();
  else VIEWS[r.view].mod.select?.(ctx());          // M06-L05 : seule la sélection a changé (liste conservée)
  if (serie) {
    const [s, p] = serie.split("|");
    openSeries(ctx(), s, p);
  } else if (layerOpen() && $(".drawer") && !(r.view === "stocks" && r.params.p)
    && !(r.view === "catalog" && r.params.code)) closeLayer();   // fiches de stock (M05-L09) et produit (M06-L09-BIS, UX-91)
}

/** UX-32 : un 404 sur l'espace courant peut signifier un accès retiré ; vérification dans `space_admin.js`. */
let goneCheck = null;
function spaceGone(space) {
  goneCheck ||= import("./space_admin.js").then((m) => m.checkSpaceGone(space, { resetForSpace, route }))
    .catch(() => false).finally(() => { goneCheck = null; });
  return goneCheck;
}

let summarySeq = 0;
async function loadSummary() {
  const seq = ++summarySeq, space = state.space;
  let s;
  try {
    s = await api.summary(space);
  } catch (e) {
    if (e?.aborted) return;
    if (e?.status === 404 && (await spaceGone(space))) return;
    s = { id: space, name: space, error: e.message };
  }
  // réponse tardive (espace quitté, ou rouvert depuis) : ignorée, seule la DERNIÈRE demande s'applique
  if (seq !== summarySeq || space !== state.space) return;
  state.summary = s;
  watchJob();
}

// Paramètres « de sélection » : leur changement ne recharge pas la vue (la fiche ouverte n'efface pas la file).
const TRANSIENT = { stocks: ["p"], catalog: ["code"] };
function paramKey(view, params) {
  const { serie: _s, ...rest } = params;
  for (const k of TRANSIENT[view] || []) delete rest[k];
  return JSON.stringify(rest);
}

const currentSpace = () => state.spaces.find((s) => s.id === state.space) || {};

export const ctx = () => {
  const cur = currentSpace();
  const cap = capabilities(cur.role, { demo: state.summary?.kind === "demo" });
  return {
    // paramètres lus dans l'URL : une vue peut les avoir mis à jour (filtres) sans re-routage
    space: state.space, summary: state.summary, horizon: state.horizon, params: parseHash().params,
    readOnly: state.summary?.kind === "demo", expert: isExpert(),
    // M06-L09 : organisation de l'espace ouvert (contexte affiché) ; jamais une source d'autorisation
    org: cur.organization_id ? { id: cur.organization_id, name: cur.organization_name } : null,
    // M06-L09 : espaces déjà lus par la coquille (liens « Ouvrir ») ; évite de relire toute la liste à chaque page
    knowsSpace: (id) => state.spaces.some((x) => x.id === id),
    // M06-L01 (UX-02) : capacités dérivées du rôle d'espace (miroir de ACTION_ROLES) ; le serveur reste l'autorité
    can: cap, canWrite: cap.write, go, href, refresh, reloadSummary, openSeries: (s, p) => setSerie(s, p),
    // M06-L05 : change des paramètres de la vue courante (historique conservé) ; `replace` : sans nouvelle entrée
    setParams, singleKeys: singleKeys.enabled(),
    seriesIndex: () => state.seriesIndex, setSeriesIndex: (rows) => { state.seriesIndex = rows; },
    // M06-L02 (UX-28) : signal de la vue affichée ; un écouteur posé hors de la vue s'y abonne pour être retiré
    signal: state.viewSignal,
  };
};

export function setParams(patch, { replace = false } = {}) {
  const p = { ...parseHash().params, ...patch };
  for (const [k, v] of Object.entries(patch)) if (v == null || v === "") delete p[k];
  history[replace ? "replaceState" : "pushState"](null, "", href(state.view, p));
  route();
}

export function setSerie(storeId, product) {
  // part des paramètres réellement dans l'URL (les filtres peuvent avoir changé)
  const p = { ...parseHash().params };
  if (storeId) p.serie = `${storeId}|${product}`; else delete p.serie;
  state.pkey = paramKey(state.view, p);
  history.pushState(null, "", href(state.view, p));
  route();
}

export async function refresh() { await renderView(); }
export async function reloadSummary() {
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
  // M06-L10 (UX-111) : au premier rendu après le chargement de la page, le focus reste au début du document pour que
  // la première tabulation atteigne « Aller au contenu » (UX-14) ; UX-74 ne s'applique qu'aux navigations internes.
  const inApp = state.hasRendered === true;
  state.hasRendered = true;
  const v = VIEWS[state.view];
  const el = $("#view");
  state.viewSignal = abortView();        // lectures et écouteurs de la vue précédente : annulés / retirés
  sweep(true);
  el.dataset.ready = "1";
  el.scrollTop = 0;
  const item = activeItem(state.view, state.params);
  document.title = `${item?.label || "Horizon"} · ${state.summary?.name || ""} · Horizon`;
  try {
    await v.mod.render(el, ctx(), () => id === state.renderId);
    // M06-L09 (UX-74) : le lien activé dans la barre latérale est reconstruit ; le focus, perdu (body), va au contenu
    // principal au lieu de repartir du haut du document. Un focus encore placé (onglet, champ, fenêtre) n'est pas déplacé.
    if (inApp && id === state.renderId && (!document.activeElement || document.activeElement === document.body)) el.focus({ preventScroll: true });
    if (id === state.renderId) prefetch();
  } catch (e) {
    if (id !== state.renderId || e?.aborted) return;
    // M06-L10-BIS (UX-125) : session expirée pendant un rendu (401) : déjà prise en charge par « session perdue »
    // (page purgée, écran de connexion) ; ni journal d'erreur ni carte d'erreur par-dessus
    if (e?.status === 401) return;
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
// passer d'une rubrique à l'autre est alors immédiat. Annulé au changement d'espace.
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

// ---------------------------------------------------------------- Périmètre (magasins)
// Récents par personne et par espace, dans la session de l'onglet seulement ; purgés à la déconnexion.
const RECENT = "horizon.recent.";
const recentKey = () => `${RECENT}${state.session?.id ?? "u"}.${state.space}`;
function recents() {
  try { return JSON.parse(sessionStorage.getItem(recentKey()) || "[]").filter((x) => typeof x === "string"); } catch { return []; }
}
function rememberStore(code) {
  try { sessionStorage.setItem(recentKey(), JSON.stringify(pushRecent(recents(), code))); } catch { /* stockage indisponible */ }
}
export function purgeRecents() {
  try { Object.keys(sessionStorage).filter((k) => k.startsWith(RECENT)).forEach((k) => sessionStorage.removeItem(k)); } catch { /* */ }
}

function scopeState() {
  const s = state.summary || {};
  const stores = s.stores || [];
  const item = activeItem(state.view, state.params);
  const selected = state.params.store || "";
  // au-delà de 2 000 magasins, liste partielle (D-M06-29)
  const partial = (s.n_stores || 0) > stores.length;
  return { s, stores, item, selected, multi: stores.length > 1, applies: !!item?.scoped, partial };
}

// Recherche serveur si la liste est partielle, 250 ms après la dernière frappe
let storeSearchT = 0, storeSearchSeq = 0;
function searchStoresRemote() {
  clearTimeout(storeSearchT);
  const space = state.space, query = state.scopeQuery.trim(), seq = ++storeSearchSeq;
  if (!query) { state.remoteStores = null; refreshScopeItems(); return; }
  storeSearchT = setTimeout(async () => {
    try {
      const r = await api.storeSearch(space, query, SCOPE_SHOWN);
      if (seq !== storeSearchSeq || space !== state.space) return;
      state.remoteStores = r;
      refreshScopeItems();
    } catch { /* lecture annulée ou refusée : la liste locale reste affichée */ }
  }, 250);
}

function scopeItems() {
  const { stores, selected, partial } = scopeState();
  const remote = partial && state.scopeQuery.trim() && state.remoteStores?.query === state.scopeQuery.trim() ? state.remoteStores : null;
  const local = storeChoices(stores, { recent: recents(), query: state.scopeQuery, max: SCOPE_SHOWN });
  const { shown, more, searched } = remote
    ? { shown: remote.stores, more: Math.max(0, remote.n_matches - remote.stores.length), searched: true } : local;
  const list = selected && !shown.includes(selected) && !searched ? [selected, ...shown.slice(0, SCOPE_SHOWN - 1)] : shown;
  const opt = (code, label) => `<button type="button" class="scope-opt ${code === selected ? "on" : ""}" data-store="${esc(code)}"
    aria-pressed="${code === selected}" title="${esc(label)}"><span>${esc(label)}</span></button>`;
  return `${searched ? "" : opt("", "Tout le réseau")}${list.map((x) => opt(x, storeName(x))).join("")}
    ${searched && !list.length ? '<p class="scope-note">Aucun magasin ne correspond.</p>' : ""}
    ${more ? `<p class="scope-note">${more} autre${more > 1 ? "s" : ""} : précisez la recherche.</p>` : ""}`;
}

function scopePanel(where) {
  const { s, stores, multi } = scopeState();
  if (s.loading) return `<p class="scope-note">Chargement…</p>`;
  if (!s.has_data) return `<p class="scope-note">Aucune donnée de ventes importée.</p>`;
  if (!multi) return `<p class="scope-note">${stores.length === 1 ? `Un seul magasin : ${esc(storeName(stores[0]))}` : "Pas de magasin distinct dans cet espace."}</p>`;
  const { partial } = scopeState();
  const total = partial ? s.n_stores : stores.length;
  return `${stores.length > SCOPE_SHOWN ? `<label class="scope-search"><span class="sr-only">Rechercher un magasin</span>
      <input type="search" class="input" data-scope-q="${where}" placeholder="Rechercher parmi ${num(total, 0)} magasins" value="${esc(state.scopeQuery)}" autocomplete="off" spellcheck="false"></label>` : ""}
    ${partial ? `<p class="scope-note">Liste partielle : ${num(stores.length, 0)} premiers codes sur ${num(total, 0)} ; la recherche porte sur tous les magasins.</p>` : ""}
    <div class="scope-items" role="group" aria-label="Magasin">${scopeItems()}</div>`;
}

function refreshScopeItems() {
  document.querySelectorAll(".scope-items").forEach((n) => { n.innerHTML = scopeItems(); });
}

function selectStore(code) {
  const p = { ...parseHash().params };
  delete p.page; delete p.serie;
  if (code) { p.store = code; rememberStore(code); } else delete p.store;
  state.scopeQuery = "";
  state.remoteStores = null;
  closeScopePop();
  location.hash = href(state.view, p);
}

/** Périmètre réel des pages de compte et d'administration (SEC-E) : jamais de magasin ni de date de ventes, qui
 *  laisseraient croire qu'une action d'organisation est limitée au magasin sélectionné. */
function perimeterStatus(kind) {
  if (kind === "account") {
    return `<div class="scope-row"><p class="scope-field adm-scope" role="note">${icon("info")}<span>Périmètre : votre compte personnel, dans toutes vos organisations. Le magasin et les dates de ventes ne s'appliquent pas ici.</span></p></div>`;
  }
  // organisation demandée, sinon celle de l'espace ouvert (c'est celle que la page d'administration affiche)
  const sp = state.spaces.find((x) => x.id === state.space);
  const id = state.params.org || sp?.organization_id;
  const name = (state.session?.organizations || []).find((o) => o.organization_id === id)?.organization_name
    || state.spaces.find((x) => x.organization_id === id)?.organization_name;
  const who = name ? `l'organisation « ${esc(name)} » entière` : "l'organisation choisie, entière";
  return `<div class="scope-row"><p class="scope-field adm-scope" role="note">${icon("info")}<span>Périmètre : ${who}, tous ses espaces et tous ses magasins. Le magasin sélectionné et les dates de ventes ne s'appliquent pas à l'administration.</span></p></div>`;
}

function scopeStatus() {
  const v = VIEWS[state.view];
  if (v?.perimeter) return perimeterStatus(v.perimeter);
  const { s, item, selected, multi, applies } = scopeState();
  const label = selected ? storeName(selected) : "Tout le réseau";
  const parts = [];
  if (s.has_data && multi) {
    parts.push(`<span class="scope-field"><span class="scope-k">Magasin</span>
      <button type="button" class="scope-btn" data-action="scope" aria-expanded="false" aria-controls="scope-pop">${esc(label)}${icon("chevron")}</button>
      <span class="scope-val">${esc(label)}</span></span>`);
  }
  if (v.horizon && s.run) {
    parts.push(`<span class="scope-field"><span class="scope-k" id="hz-k">Horizon</span><span class="seg" role="group" aria-labelledby="hz-k">
      ${HORIZONS.map((h) => `<button class="${h === state.horizon ? "on" : ""}" data-horizon="${h}" aria-pressed="${h === state.horizon}">${h} jours</button>`).join("")}</span></span>`);
  }
  // fraîcheur détaillée dans l'en-tête de la Synthèse
  if (s.data_end && state.view !== "dashboard") {
    const f = s.freshness || {};
    const age = f.status === "ancienne" || f.status === "a_completer" ? ` (il y a ${num(f.age_days, 0)} jours)` : "";
    parts.push(`<span class="scope-field scope-fresh">Ventes connues jusqu'au ${date(s.data_end)}${age}</span>`);
  }
  const warn = selected && multi && !applies
    ? `<p class="scope-warn" role="note">${icon("info")}<span>Le magasin « ${esc(storeName(selected))} » reste sélectionné, mais <b>${esc(item?.label || "cette page")}</b> affiche tout le réseau : ce filtre ne s'applique pas ici.</span></p>` : "";
  const notice = state.notice ? `<p class="scope-warn" role="status">${icon("warning")}<span>${esc(state.notice)}</span></p>` : "";
  return `<div class="scope-row">${parts.join("")}</div>${warn}${notice}
    <div class="scope-pop" id="scope-pop" hidden>${scopePanel("pop")}</div>`;
}

function closeScopePop() {
  const p = $("#scope-pop"), b = $(".scope-btn");
  if (p && !p.hidden) { p.hidden = true; b?.setAttribute("aria-expanded", "false"); }
}

// ---------------------------------------------------------------- Coquille
function initials(name) {
  return String(name || "?").split(/[\s\-—()@.]+/).filter(Boolean).slice(0, 2).map((w) => w[0]).join("").toUpperCase() || "?";
}

function modelChip(s) {
  const job = s?.job;
  if (job && ["running", "queued", "claimed", "cancelling"].includes(job.state)) {
    const queued = job.state === "queued" || job.state === "claimed";
    return `<a class="model-chip" href="${href("models")}">
      <div class="t">${queued ? "Demande en attente" : "Préparation des prévisions"}</div>
      <div class="row" style="margin-top:6px"><span class="spinner"></span>
      <span class="small strong" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(plainStep(job.step))}">${esc(plainStep(job.step))}</span></div>
      <div class="xs" style="margin-top:6px">${job.state === "queued" ? "Dans la file d'attente" : job.state === "claimed" ? "Worker réservé" : "Tâche de fond en cours"}</div></a>`;
  }
  // M06-L04 (D-M06-41) : la fiabilité n'est plus répétée en permanence dans la barre latérale ; elle est sur la
  // Synthèse (indicateur) et dans Fiabilité des modèles ; le retard du modèle est signalé dans la situation.
  return "";
}

function canAdminister() {
  return (state.session?.organizations || []).some((org) => org.role === "org_admin") || !!state.session?.is_platform_admin;
}

function navHtml(active) {
  const keep = state.params;
  // M06-L09 : compte et administration n'emportent pas le périmètre (aucune donnée commerciale)
  const plain = (it) => `<a href="${href(it.view, it.params)}" class="nav-link ${active?.id === it.id ? "active" : ""}"
      ${active?.id === it.id ? 'aria-current="page"' : ""} data-nav="${it.id}">${icon(it.icon)}<span>${esc(it.label)}</span></a>`;
  const link = (it) => `<a href="${href(it.view, destinationParams(it, keep))}" class="nav-link ${active?.id === it.id ? "active" : ""}"
      ${active?.id === it.id ? 'aria-current="page"' : ""} data-nav="${it.id}">${icon(it.icon)}<span>${esc(it.label)}</span></a>`;
  return `${UNIVERSES.map((u) => `<div class="nav-group" role="group" aria-labelledby="nav-u-${u.id}">
      <div class="nav-label" id="nav-u-${u.id}">${esc(u.label)}</div>${u.items.map(link).join("")}</div>`).join("")}
    ${canAdminister() ? `<div class="nav-group" role="group" aria-labelledby="nav-u-admin"><div class="nav-label" id="nav-u-admin">Administration</div>
      ${ADMIN_ITEMS.map(plain).join("")}</div>` : ""}`;
}

function renderShell() {
  const s = state.summary || {};
  const app = $("#app");
  if (!$("#view")) {
    app.innerHTML = `
      <a class="skip-link" href="#view" data-action="skip">Aller au contenu</a>
      <aside class="sidebar" id="sidebar" aria-label="Navigation principale"></aside>
      <div class="scrim" data-action="nav-close" aria-hidden="true"></div>
      <div class="main">
        <header class="topbar" id="topbar"></header>
        <nav class="unibar" id="unibar" aria-label="Univers"></nav>
        <div class="scopebar" id="scopebar" aria-label="Périmètre et période" role="region"></div>
        <main class="content" id="view" tabindex="-1"></main>
      </div>`;
  }
  const cur = currentSpace();
  const active = activeItem(state.view, state.params);
  const uni = universeOf(active);
  const cap = capabilities(cur.role, { demo: cur.kind === "demo" });
  const org = cur.kind === "demo" ? "Référence plateforme" : cur.organization_name || "Organisation";
  const who = state.session?.display_name || "";
  const searching = document.activeElement?.matches?.("[data-scope-q]") ? document.activeElement.dataset.scopeQ : null;

  $("#sidebar").innerHTML = `
    <a class="brand" href="${href("dashboard", destinationParams(ITEMS[0], state.params))}" aria-label="Horizon, synthèse">${brandMark()}<span>Horizon</span></a>
    <div class="side-scroll">
      <nav class="nav" aria-label="Rubriques">${navHtml(active)}</nav>
      <section class="scope-side" aria-labelledby="scope-t"><div class="nav-label" id="scope-t">Périmètre</div>${scopePanel("side")}</section>
    </div>
    <div class="sidebar-foot">
      ${modelChip(s)}
      <button type="button" class="nav-link side-mode" data-mode="${isExpert() ? "simple" : "expert"}">${icon("layers")}<span>${isExpert() ? "Passer en mode simple" : "Passer en mode expert"}</span></button>
      <button type="button" class="nav-link side-theme" data-action="theme">${icon(isDark() ? "sun" : "moon")}<span>${isDark() ? "Mode clair" : "Mode sombre"}</span></button>
      <div class="ident">
        <span class="monogram" aria-hidden="true">${esc(initials(who))}</span>
        <div class="ident-meta"><a class="ident-name" href="${href("account", { tab: "profil" })}" title="Mon compte : ${esc(who)}">${esc(who)}</a>
          <small>${esc(cap.role ? cap.roleLabel.charAt(0).toUpperCase() + cap.roleLabel.slice(1) : "Rôle inconnu")} · ${esc(org)}</small></div>
        <button class="ident-out" data-action="logout" title="Se déconnecter" aria-label="Se déconnecter">${icon("logout")}</button>
      </div>
    </div>`;

  $("#topbar").innerHTML = `
    <button class="menu-toggle" data-action="nav" aria-label="Toutes les rubriques" aria-expanded="${app.classList.contains("nav-open")}" aria-controls="sidebar">${icon("menu")}</button>
    <a class="brand brand-compact" href="${href("dashboard", destinationParams(ITEMS[0], state.params))}" aria-label="Horizon, synthèse">${brandMark()}<span>Horizon</span></a>
    <nav class="crumb" aria-label="Fil d'Ariane">
      <span class="crumb-org" title="Organisation : ${esc(org)}">${esc(org)}</span><span class="crumb-sep" aria-hidden="true">/</span>
      <div class="space-switch">
        <button class="space-btn" id="space-btn" aria-haspopup="true" aria-expanded="false" aria-controls="space-menu"
          title="Espace : ${esc(cur.name || "")} — ${esc(org)}"><span class="space-name">${esc(cur.name || "")}</span>${icon("chevron")}</button>
        <div class="menu hidden" id="space-menu" aria-label="Changer d'espace"></div>
      </div>
      ${active ? `<span class="crumb-sep crumb-here-sep" aria-hidden="true">/</span><span class="crumb-here">${esc(uni?.label || "")}</span>` : ""}
    </nav>
    <div class="session">
      ${cur.kind === "demo" ? '<span class="session-note"><span class="long">Données de démonstration</span><span class="short" aria-hidden="true">Démo</span></span>' : ""}
      <div class="seg mode-seg" role="group" aria-label="Niveau de détail" title="Mêmes pages et mêmes noms ; l'expert ajoute colonnes, codes et métriques.">
        <button class="${isExpert() ? "" : "on"}" data-mode="simple" aria-pressed="${!isExpert()}">Simple</button>
        <button class="${isExpert() ? "on" : ""}" data-mode="expert" aria-pressed="${isExpert()}">Expert</button></div>
      <button class="link-btn" data-action="theme">${isDark() ? "Mode clair" : "Mode sombre"}</button>
      <button class="btn ghost sm icon" data-action="palette" title="Rechercher (Ctrl + K ou /)" aria-label="Rechercher">${icon("search")}</button>
      <button class="btn ghost sm icon hide-sm" data-action="shortcuts" title="Raccourcis clavier" aria-label="Raccourcis clavier">${icon("keyboard")}</button>
    </div>`;

  $("#unibar").innerHTML = UNIVERSES.map((u) => {
    const first = u.items[0];
    const on = uni?.id === u.id;
    return `<a href="${href(first.view, destinationParams(first, state.params))}" class="${on ? "on" : ""}" ${on ? 'aria-current="true"' : ""}>${esc(u.short || u.label)}</a>`;
  }).join("");

  $("#scopebar").innerHTML = scopeStatus();
  if (searching) {
    const inp = document.querySelector(`[data-scope-q="${searching}"]`);
    if (inp) { inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length); }
  }
}

// Menu des espaces : nom complet et organisation ; jamais de liste illimitée (recherche au-delà de 8)
const SPACES_SHOWN = 8;
let spaceQuery = "";
function renderSpaceMenu() {
  const m = $("#space-menu");
  const q = spaceQuery.trim().toLowerCase();
  const all = state.spaces;
  const match = (s) => !q || `${s.name} ${s.organization_name || ""}`.toLowerCase().includes(q);
  const ws = all.filter((s) => s.kind !== "demo" && match(s));
  const demo = all.filter((s) => s.kind === "demo" && match(s));
  const shownWs = ws.slice(0, SPACES_SHOWN), more = ws.length - shownWs.length;
  const organizations = state.session?.organizations || [];
  const canCreate = organizations.some((org) => org.role === "org_admin");
  const item = (s) => `<button class="menu-item ${s.id === state.space ? "active" : ""}" data-space="${esc(s.id)}" ${s.id === state.space ? 'aria-current="true"' : ""}>
      <span class="space-meta"><span class="space-name" style="display:block">${esc(s.name)}</span>
      <span class="space-kind">${s.kind === "demo" ? "Données de référence · lecture seule" : `${esc(s.organization_name || "Organisation")} · ${s.has_data ? "Données importées" : "À configurer"}`}</span></span>
      ${s.id === state.space ? icon("check") : ""}</button>`;
  const searchBox = all.length > SPACES_SHOWN ? `<label class="menu-search"><span class="sr-only">Rechercher un espace</span>
      <input type="search" class="input" id="space-q" placeholder="Rechercher parmi ${all.length} espaces" value="${esc(spaceQuery)}" autocomplete="off"></label>` : "";
  m.innerHTML = `${searchBox}<div class="menu-label">Espaces autorisés</div>
    <div id="space-items">${shownWs.map(item).join("") || `<div class="small muted" style="padding:4px 8px 8px">${q ? "Aucun espace ne correspond." : "Aucun espace attribué."}</div>`}
    ${more > 0 ? `<div class="small muted" style="padding:4px 8px">${more} autre${more > 1 ? "s" : ""} : précisez la recherche.</div>` : ""}
    ${demo.length ? `<div class="menu-sep"></div><div class="menu-label">Référence plateforme</div>${demo.slice(0, 3).map(item).join("")}` : ""}</div>
    ${canCreate ? `<div class="menu-sep"></div><button class="menu-item" data-action="new-space">${icon("plus")}<span>Nouvel espace entreprise</span></button>` : ""}
    ${currentSpace().role === "org_admin" ? `<button class="menu-item danger" data-action="delete-space" style="color:var(--critical-ink)">${icon("x")}<span>Supprimer cet espace…</span></button>` : ""}`;
}

// Création, suppression d'espace : chargées à la demande (M06-L03)
const spaceAdmin = (name) => import("./space_admin.js").then((m) => m[name]({ route }))
  .catch((e) => toastError(e, "ouvrir cette fenêtre"));

function toggleSpaceMenu(open) {
  const m = $("#space-menu"), b = $("#space-btn");
  if (!m) return;
  const on = open ?? m.classList.contains("hidden");
  if (on) { spaceQuery = ""; renderSpaceMenu(); }
  m.classList.toggle("hidden", !on);
  b.setAttribute("aria-expanded", String(on));
  if (on) ($("#space-q", m) || $(".menu-item.active", m) || $(".menu-item", m))?.focus();
}

// ---------------------------------------------------------------- Palette de commandes
async function palette() {
  const p = openPalette(`
    <div class="search">${icon("search", "lg")}<input class="input" id="pal-q" placeholder="Rechercher une série, une rubrique, un espace…" autocomplete="off" aria-label="Rechercher"></div>
    <div class="palette-list" id="pal-list" role="listbox"></div>
    <div class="palette-foot"><span><span class="kbd">↑</span> <span class="kbd">↓</span> naviguer</span><span><span class="kbd">Entrée</span> ouvrir</span><span><span class="kbd">Échap</span> fermer</span></div>`);
  const inp = $("#pal-q", p), list = $("#pal-list", p);
  const cap = ctx().can;
  const base = [
    ...ITEMS.map((it) => ({ kind: "Rubrique", label: it.label, sub: universeOf(it)?.label, ic: it.icon, run: () => go(it.view, destinationParams(it, state.params)) })),
    ...[...ACCOUNT_ITEMS, ...(canAdminister() ? ADMIN_ITEMS : [])].map((it) => ({ kind: "Rubrique", label: it.label, sub: universeOf(it)?.label, ic: it.icon, run: () => go(it.view, it.params) })),
    ...state.spaces.filter((s) => s.id !== state.space).slice(0, 30).map((s) => ({ kind: "Espace", label: s.name, sub: s.organization_name, ic: "store", run: () => go("dashboard", {}, s.id) })),
    ...(cap.export && state.summary?.run ? [{ kind: "Action", label: "Exporter les prévisions (CSV)", ic: "download", run: () => download(api.csvUrl(state.space, state.horizon), `previsions-${state.space}.csv`).catch((e) => toastError(e, "exporter ces données")) }] : []),
    ...((state.session?.organizations || []).some((o) => o.role === "org_admin") ? [{ kind: "Action", label: "Nouvel espace entreprise", ic: "plus", run: () => setTimeout(() => spaceAdmin("newSpaceModal"), 50) }] : []),
    { kind: "Action", label: isDark() ? "Passer en mode clair" : "Passer en mode sombre", ic: "moon", run: toggleTheme },
  ];
  let series = [];
  let sel = 0, items = [];
  const draw = () => {
    const q = inp.value.trim().toLowerCase();
    const words = q.split(/\s+/).filter(Boolean);
    const match = (s) => words.every((w) => s.toLowerCase().includes(w));
    const ser = series.filter((r) => !q || match(r.key)).slice(0, q ? 30 : 6)
      .map((r) => ({ kind: "Série", label: seriesLabel(r.key), ic: "box", sub: `${Math.round(r.forecast).toLocaleString("fr-FR")} u. prévues`, run: () => setSerie(r.store, r.product) }));
    items = [...base.filter((b) => !q || match(`${b.label} ${b.sub || ""}`)), ...ser];
    sel = Math.min(sel, Math.max(0, items.length - 1));
    list.innerHTML = items.length ? items.map((it, i) => `<div class="palette-item ${i === sel ? "on" : ""}" role="option" data-i="${i}" aria-selected="${i === sel}">
        ${icon(it.ic)}<span>${esc(it.label)}</span>${it.sub ? `<span class="muted small">${esc(it.sub)}</span>` : ""}<span class="k">${esc(it.kind)}</span></div>`).join("")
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
    const space = state.space;
    try {
      series = state.seriesIndex || (await api.forecasts(space, state.horizon)).rows;
      if (space !== state.space) return;          // espace changé pendant la lecture : rien n'est gardé
      state.seriesIndex = series;
      draw();
    } catch { /* la palette reste utilisable sans les séries */ }
  }
}

// UX-19 : liste générée depuis l'arborescence (aucune touche oubliée)
function shortcuts() {
  const rows = [["Ctrl K  ou  /", "Rechercher une série, une rubrique, un espace"],
    ...SHORTCUTS.map((s) => [s.key, `${s.label} (${ITEMS.find((it) => it.id === s.item).label})`]),
    ["H", "Changer d'horizon (7 → 14 → 28 jours) quand la page en propose un"], ["T", "Basculer entre mode clair et mode sombre"],
    ["?", "Afficher cette aide"], ["J  /  K", "Approvisionner : référence suivante / précédente de la file"],
    ["Échap", "Fermer le panneau ou le menu ouvert"]];
  // M06-L05 (UX-45) : les touches seules se désactivent ; Ctrl K et Échap restent actifs
  const m = openModal(`<div class="modal-head"><h2>Raccourcis clavier</h2></div>
    <div class="modal-body"><label class="check-row"><input type="checkbox" id="sk-on" ${singleKeys.enabled() ? "checked" : ""}>
      <span>Activer les raccourcis à une touche<span class="xs muted"> — désactivez-les si vous utilisez une commande vocale ou si une touche vous échappe ; Ctrl K et Échap restent actifs</span></span></label>
      <p class="xs muted" id="sk-state" role="status" aria-live="polite"></p>
      <table class="t"><caption class="sr-only">Raccourcis clavier</caption><thead><tr><th scope="col">Touche</th><th scope="col">Action</th></tr></thead><tbody>${rows.map(([k, d]) => `<tr><th scope="row" class="nowrap"><kbd class="kbd">${esc(k)}</kbd></th><td>${esc(d)}</td></tr>`).join("")}</tbody></table></div>
    <div class="modal-foot"><button class="btn" data-close>Fermer</button></div>`);
  const cb = (m || document).querySelector("#sk-on");
  cb?.addEventListener("change", () => {
    singleKeys.set(cb.checked);
    const out = (m || document).querySelector("#sk-state");
    if (out) out.textContent = cb.checked ? "Raccourcis à une touche activés." : "Raccourcis à une touche désactivés (préférence enregistrée dans ce navigateur).";
  });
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

// ---------------------------------------------------------------- Menu compact (tiroir)
function setNav(open) {
  const app = $("#app");
  if (!app) return;
  app.classList.toggle("nav-open", open);
  $(".menu-toggle")?.setAttribute("aria-expanded", String(open));
  if (open) $("#sidebar .nav-link.active, #sidebar .nav-link")?.focus();
  else $(".menu-toggle")?.focus();
}
const compact = () => matchMedia("(max-width: 1080px)").matches;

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

// ---------------------------------------------------------------- Événements globaux (posés une seule fois)
document.addEventListener("click", async (e) => {
  const a = e.target.closest("[data-action]");
  const sp = e.target.closest("[data-space]");
  const hz = e.target.closest("[data-horizon]");
  const st = e.target.closest("[data-store]");
  const md = e.target.closest(".topbar [data-mode], .sidebar [data-mode]");
  if (md) {
    if ((md.dataset.mode === "expert") !== isExpert()) {
      store.set("mode", md.dataset.mode);
      // UX-25 : ce qui change, dit explicitement ; pages et noms identiques dans les deux modes
      toast(md.dataset.mode === "expert" ? "Mode expert" : "Mode simple",
        md.dataset.mode === "expert" ? "Mêmes pages et mêmes noms : colonnes, codes et métriques techniques ajoutés."
          : "Mêmes pages et mêmes noms : vocabulaire courant, détails techniques repliés.");
      renderShell();
      renderView();
    }
    return;
  }
  if (!e.target.closest(".space-switch")) toggleSpaceMenu(false);
  if (!e.target.closest(".scope-field, .scope-pop")) closeScopePop();
  if (st) { selectStore(st.dataset.store); return; }
  if (sp) { toggleSpaceMenu(false); go("dashboard", {}, sp.dataset.space); return; }
  if (hz) { setHorizon(+hz.dataset.horizon); return; }
  if (e.target.closest("#space-btn")) { toggleSpaceMenu(); return; }
  if (e.target.closest("#sidebar .nav-link") && compact()) $("#app").classList.remove("nav-open");
  if (!a) return;
  const act = a.dataset.action;
  if (act === "skip") { e.preventDefault(); $("#view")?.focus(); return; }
  if (act === "theme") toggleTheme();
  else if (act === "palette") palette();
  else if (act === "shortcuts") shortcuts();
  else if (act === "new-space") { toggleSpaceMenu(false); spaceAdmin("newSpaceModal"); }
  else if (act === "manage-members") {
    toggleSpaceMenu(false);
    if (compact()) $("#app")?.classList.remove("nav-open");
    if (state.space && state.spaces.length) go("admin", { tab: "membres" });
    else openMemberManager(state.session?.organizations, currentSpace()?.organization_id);
  }
  else if (act === "logout") {
    a.disabled = true;
    try {
      purgeRecents();
      await api.logout();
      try { localStorage.removeItem("horizon.space"); } catch { /* */ }   // M06-L09 : dernier espace ouvert (propre à la personne)
      announce("logout");                     // UX-32 : les autres onglets retirent aussitôt leurs données
      $("#app")?.replaceChildren();
      location.reload();
    }
    catch (error) { a.disabled = false; toastError(error, "se déconnecter"); }
  }
  else if (act === "delete-space") { toggleSpaceMenu(false); spaceAdmin("deleteSpaceModal"); }
  else if (act === "nav") setNav(!$("#app").classList.contains("nav-open"));
  else if (act === "nav-close") setNav(false);
  else if (act === "scope") {
    const p = $("#scope-pop"), open = p.hidden;
    p.hidden = !open;
    a.setAttribute("aria-expanded", String(open));
    if (open) ($("[data-scope-q]", p) || $(".scope-opt.on", p) || $(".scope-opt", p))?.focus();
  }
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

document.addEventListener("input", (e) => {
  const q = e.target.closest?.("[data-scope-q]");
  if (q) { state.scopeQuery = q.value; refreshScopeItems(); if (scopeState().partial) searchStoresRemote(); return; }
  if (e.target.id === "space-q") {
    spaceQuery = e.target.value;
    renderSpaceMenu();
    const inp = $("#space-q");
    inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length);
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
    } else if ($("#scope-pop") && !$("#scope-pop").hidden) { closeScopePop(); $(".scope-btn")?.focus(); }
    else if ($("#space-menu") && !$("#space-menu").classList.contains("hidden")) { toggleSpaceMenu(false); $("#space-btn")?.focus(); }
    else if ($("#app")?.classList.contains("nav-open")) setNav(false);
    return;
  }
  if (typing || e.ctrlKey || e.metaKey || e.altKey || layerOpen() || !singleKeys.enabled()) return;
  const sc = SHORTCUTS.find((x) => x.key === e.key);
  if (sc) { const it = ITEMS.find((x) => x.id === sc.item); go(it.view, destinationParams(it, state.params)); return; }
  if (e.key === "/") { e.preventDefault(); palette(); }
  else if (e.key === "?") shortcuts();
  else if (e.key.toLowerCase() === "t") toggleTheme();
  else if (e.key.toLowerCase() === "h" && VIEWS[state.view].horizon && state.summary?.run) {
    setHorizon(HORIZONS[(HORIZONS.indexOf(state.horizon) + 1) % HORIZONS.length]);
  }
});

// `hashchange` et `popstate` arrivent ensemble pour une même navigation : un seul routage (M06-L02, la recette a
// montré qu'un second routage concurrent pouvait afficher la vue avec le résumé provisoire).
let routeQueued = false;
function onNavigate() {
  if (routeQueued) return;
  routeQueued = true;
  setTimeout(() => { routeQueued = false; route(); }, 0);
}
// 403 ponctuel : la page reste ; les rôles sont relus (un rôle a pu changer sans fermer cette session)
window.addEventListener("horizon-forbidden", async () => {
  try { state.spaces = await api.spaces(); renderShell(); } catch { /* le message d'erreur de l'action suffit */ }
});
window.addEventListener("horizon-space-missing", (e) => { if (e.detail?.space === state.space) spaceGone(state.space); });
// M06-L09 : préférences changées depuis Mon compte ; liste des espaces changée depuis l'administration
window.addEventListener("horizon-prefs", () => { renderShell(); rerenderAll(); });
// liste des espaces relue, puis (detail.refresh) vue redessinée avec la liste à jour : l'ordre évite un lien manquant
window.addEventListener("horizon-spaces-changed", async (e) => { try { state.spaces = await api.spaces(); renderShell(); } catch { /* */ } if (e.detail?.refresh) renderView(); });
window.addEventListener("hashchange", onNavigate);
window.addEventListener("popstate", onNavigate);

// ---------------------------------------------------------------- Démarrage
(async function boot() {
  try {
    state.spaces = await api.spaces();
  } catch (e) {
    $("#app").innerHTML = `<div class="content"><div class="card"><div class="empty"><div class="ill">${icon("critical", "xl")}</div>
      <h1 class="empty-title">Serveur injoignable</h1><p>${esc(e.message)}</p><button class="btn" data-action="reload">Réessayer</button></div></div></div>`;
    return;
  }
  await route();
})();
