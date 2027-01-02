// Client de l'API `/api` : erreurs lisibles, dépôt de fichier avec progression.
import { confirmed, confirmSession, isLost, onLost, sessionLost } from "./session.js";

/** Erreur du serveur : `status` HTTP (0 = pas de réponse), `detail` brut (texte ou objet
 *  `{code, message, ...}`), `path` de l'appel. `message` est toujours un texte. */
export class ApiError extends Error {
  constructor(status, detail, path = "") {
    const msg = Array.isArray(detail) ? detail.map((d) => d.msg).join(" ; ")
      : detail && typeof detail === "object" ? detail.message || JSON.stringify(detail) : String(detail ?? "");
    super(msg);
    this.status = status;
    this.detail = detail;
    this.code = detail && typeof detail === "object" && !Array.isArray(detail) ? detail.code : undefined;
    this.path = path;
  }
}

// ---------------------------------------------------------------- Chargements en cours
// Nombre d'appels en attente (hors appels discrets) : l'indicateur « Chargement en cours… »
// de l'interface (ui.js) écoute l'événement `api-busy`.
let pending = 0;
const busy = (d) => {
  pending += d;
  document.dispatchEvent(new CustomEvent("api-busy", { detail: pending }));
};

// ---------------------------------------------------------------- Cache des lectures
// Les lectures des pages sont gardées une minute : revenir sur une vue est immédiat, et une
// vue préchargée en arrière-plan s'ouvre sans attente. Toute modification (import, plan,
// entraînement…) vide le cache ; la fin d'un entraînement aussi (clearCache, app.js).
const TTL_MS = 60_000;
const CACHEABLE = /^\/spaces\/[^/?]+(\/(dashboard|forecasts|forecasts\/overview|forecasts\/card|performance|plan|quality|series))?(\?|$)/;
const cache = new Map();
const MAX_ENTRIES = 120;                  // M06-L10 (UX-100) : borne (ordre d'insertion = plus ancien d'abord)
export function clearCache() { cache.clear(); }
function remember(path, entry) {
  const now = Date.now();
  for (const [k, v] of cache) if (now - v.t >= TTL_MS && !v.pending) cache.delete(k);   // expirées : jamais relues
  cache.delete(path);
  cache.set(path, entry);
  while (cache.size > MAX_ENTRIES) cache.delete(cache.keys().next().value);
}

// ---------------------------------------------------------------- Annulation (M06-L02)
// Deux portées : la vue affichée (annulée à chaque nouveau rendu) et l'espace (annulée au changement d'espace,
// d'organisation ou de session, avec purge du cache). Seules les LECTURES sont annulées : un import, une
// décision ou un entraînement en cours ne le sont jamais. Une réponse arrivée après l'annulation est ignorée.
let spaceCtl = new AbortController();
let viewCtl = new AbortController();
/** Signal de la vue affichée : les écouteurs posés hors de la vue l'utilisent pour être retirés au démontage. */
export const viewSignal = () => viewCtl.signal;
export function abortView() { viewCtl.abort(); viewCtl = new AbortController(); return viewCtl.signal; }
export function abortSpace() { spaceCtl.abort(); spaceCtl = new AbortController(); cache.clear(); return abortView(); }
// M06-L03 (UX-32) : session perdue → toutes les lectures annulées, cache vidé (aucune réponse tardive appliquée)
onLost(() => { spaceCtl.abort(); viewCtl.abort(); cache.clear(); });
const anySignal = (a, b) => (typeof AbortSignal.any === "function" ? AbortSignal.any([a, b]) : a);

async function request(method, path, body, { quiet = false, scope = "view" } = {}) {
  // préchargement discret et résumé de l'espace : liés à l'espace seulement (ils survivent à un nouveau rendu de
  // vue) ; lecture d'une vue : aux deux
  const spaceOnly = quiet || scope === "space";
  const signal = method === "GET" ? (spaceOnly ? spaceCtl.signal : anySignal(spaceCtl.signal, viewCtl.signal)) : undefined;
  if (method !== "GET" && !path.endsWith("/simulate")) cache.clear();   // une simulation ne modifie rien
  else if (CACHEABLE.test(path)) {
    const hit = cache.get(path);
    if (hit && Date.now() - hit.t < TTL_MS) {
      // UX-32 : une lecture en cache n'est rendue qu'après confirmation récente de la session (fenêtre de 300 ms, session.js)
      if (!quiet && !(await confirmSession())) throw aborted(path);
      if (!quiet && hit.pending) {        // préchargement pas encore arrivé : l'attente est visible
        busy(1);
        hit.p.finally(() => busy(-1)).catch(() => {});
      }
      return hit.p.then((d) => structuredClone(d));
    }
    const entry = { t: Date.now(), pending: true };
    entry.p = send(method, path, body, quiet, signal);
    entry.p.then(() => { entry.pending = false; }, () => cache.delete(path));
    remember(path, entry);
    return entry.p.then((d) => structuredClone(d));
  }
  return send(method, path, body, quiet, signal);
}

async function send(method, path, body, quiet, signal) {
  if (!quiet) busy(1);
  try {
    return await fetchJson(method, path, body, signal);
  } finally {
    if (!quiet) busy(-1);
  }
}

function csrfToken() {
  const item = document.cookie.split(";").map((part) => part.trim())
    .find((part) => part.startsWith("horizon_csrf="));
  return item ? decodeURIComponent(item.slice("horizon_csrf=".length)) : "";
}
const csrfHeaders = () => csrfToken() ? { "X-CSRF-Token": csrfToken() } : {};
// 401 = session invalide (fin de session, page purgée) ; 403 = action refusée ponctuellement (page conservée)
const notifyUnauthorized = (status) => {
  if (status === 401) sessionLost("expired");
  else if (status === 403) window.dispatchEvent(new Event("horizon-forbidden"));
};
// 404 sur un espace : peut-être un accès retiré (espace supprimé ou rattaché ailleurs) ; app.js relit la liste
const SPACE_PATH = /^\/spaces\/([^/?]+)/;
const notifyMissing = (status, path) => {
  const m = status === 404 && SPACE_PATH.exec(path || "");
  if (m) window.dispatchEvent(new CustomEvent("horizon-space-missing", { detail: { space: decodeURIComponent(m[1]) } }));
};

async function fetchJson(method, path, body, signal) {
  const opt = { method, headers: { ...(method === "GET" ? {} : csrfHeaders()) }, signal };
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch("/api" + path, opt);
  } catch {
    if (signal?.aborted) throw aborted(path);
    throw new ApiError(0, "Serveur injoignable : vérifiez que l'application est lancée.", path);
  }
  let text;
  try { text = await r.text(); } catch (cause) { if (signal?.aborted) throw aborted(path); throw cause; }
  if (signal?.aborted || isLost()) throw aborted(path);   // réponse tardive : jamais appliquée
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!r.ok) {
    notifyUnauthorized(r.status);
    notifyMissing(r.status, path);
    throw new ApiError(r.status, data?.detail ?? data ?? r.statusText, path);
  }
  confirmed();
  return data;
}

/** Lecture annulée parce que la vue, l'espace ou la session a changé : jamais présentée comme une panne. */
function aborted(path) {
  const e = new ApiError(0, "Lecture annulée : la page a changé.", path);
  e.aborted = true;
  return e;
}

/** Téléchargement d'un export (M06-L01, UX-02) : un refus du serveur (401, 403, 409…) devient une ApiError
 *  présentée par l'interface, jamais une page JSON brute ouverte dans le navigateur. */
export async function download(url, filename = "export.csv") {
  let r;
  busy(1);
  try {
    try { r = await fetch(url, { credentials: "same-origin", cache: "no-store" }); }
    catch { throw new ApiError(0, "Serveur injoignable : vérifiez que l'application est lancée.", url); }
    if (!r.ok) {
      const text = await r.text();
      let data = null;
      try { data = text ? JSON.parse(text) : null; } catch { data = text; }
      notifyUnauthorized(r.status);
      throw new ApiError(r.status, data?.detail ?? data ?? r.statusText, url.replace(/^\/api/, ""));
    }
    const cd = r.headers.get("Content-Disposition") || "";
    const name = (/filename="([^"]+)"/.exec(cd) || [])[1] || filename;
    const href = URL.createObjectURL(await r.blob());
    const a = Object.assign(document.createElement("a"), { href, download: name });
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(href), 2000);
    return name;
  } finally {
    busy(-1);
  }
}

const q = (o) => {
  const s = new URLSearchParams(Object.entries(o).filter(([, v]) => v != null && v !== "")).toString();
  return s ? "?" + s : "";
};
const sp = (id) => "/spaces/" + encodeURIComponent(id);
const q_ = (o) => q(o);

export const api = {
  me: () => request("GET", "/auth/me"),
  logout: () => request("POST", "/auth/logout", {}),
  changePassword: (body) => request("POST", "/auth/change-password", body),
  acceptInvitation: (body) => request("POST", "/auth/invitations/accept", body),
  organizations: () => request("GET", "/security/organizations"),
  createOrganization: (name) => request("POST", "/security/organizations", { name }),
  members: (organizationId) => request("GET", `/security/organizations/${encodeURIComponent(organizationId)}/members`),
  inviteMember: (organizationId, body) => request("POST", `/security/organizations/${encodeURIComponent(organizationId)}/invitations`, body),
  changeMemberRole: (organizationId, userId, role) => request("PATCH", `/security/organizations/${encodeURIComponent(organizationId)}/members/${encodeURIComponent(userId)}`, { role }),
  removeMember: (organizationId, userId) => request("DELETE", `/security/organizations/${encodeURIComponent(organizationId)}/members/${encodeURIComponent(userId)}`),
  // M06-L09 : compte et administration (lectures seules, jamais mises en cache ; écritures = routes M02 ci-dessus)
  account: () => request("GET", "/account"),
  permissions: () => request("GET", "/account/permissions"),
  adminOverview: (org) => request("GET", `/admin/organizations/${encodeURIComponent(org)}/overview`),
  adminSpaces: (org, page = 1, size = 25) => request("GET", `/admin/organizations/${encodeURIComponent(org)}/spaces` + q({ page, size })),
  adminInvitations: (org, opts = {}) => request("GET", `/admin/organizations/${encodeURIComponent(org)}/invitations` + q(opts)),
  /** SEC-C : révoque une invitation en attente (le lien devient inutilisable) ; ne retire aucun accès existant. */
  revokeInvitation: (org, id) => request("POST", `/security/organizations/${encodeURIComponent(org)}/invitations/${encodeURIComponent(id)}/revoke`),
  adminActivity: (org, limit = 50) => request("GET", `/admin/organizations/${encodeURIComponent(org)}/activity` + q({ limit })),
  spaces: () => request("GET", "/spaces"),
  createSpace: (name, organizationId) => request("POST", "/spaces", { name, organization_id: organizationId }),
  /** Efface l'espace et toutes ses données ; `confirm` = nom exact de l'entreprise. */
  deleteSpace: (id, confirm) => request("DELETE", sp(id), { confirm }),
  summary: (id) => request("GET", sp(id), undefined, { scope: "space" }),
  storeSearch: (id, q, limit = 50) => request("GET", sp(id) + "/stores" + q_({ q, limit }), undefined, { scope: "space" }),
  /** Versions de données (M03-L06) : liste, version active, modèles liés, intégrité. */
  versions: (id) => request("GET", sp(id) + "/versions"),
  // M06-L08 : centre de données (lectures seules, jamais mises en cache : l'état change à chaque publication)
  dataOverview: (id) => request("GET", sp(id) + "/data/overview"),
  dataImports: (id) => request("GET", sp(id) + "/data/imports"),
  dataCompare: (id, a, b) => request("GET", sp(id) + "/data/compare?a=" + encodeURIComponent(a) + "&b=" + encodeURIComponent(b)),
  /** Retour à une version conservée ; `expected` = version active affichée (refus si elle a changé). */
  activateVersion: (id, vid, expected) => request("POST", sp(id) + "/versions/" + encodeURIComponent(vid) + "/activate",
    { expected_current: expected, confirm: true }),
  dashboard: (id, horizon, opt) => request("GET", sp(id) + "/dashboard" + q({ horizon }), undefined, opt),
  // M06-L10-F : `cls` = filtres descriptifs par classification ({ family: "…" }) ; `facets` = valeurs proposées
  forecasts: (id, horizon, opt, cls = {}, facets = false) => request("GET", sp(id) + "/forecasts" + q({ horizon, ...cls, facets: facets ? 1 : undefined }), undefined, opt),
  csvUrl: (id, horizon, cls = {}) => "/api" + sp(id) + "/forecasts.csv" + q({ horizon, ...cls }),
  series: (id, store, product, horizon) => request("GET", sp(id) + "/series" + q({ store, product, horizon })),
  // M06-L07 : lectures de présentation de l'univers Prévoir (aucun calcul scientifique nouveau)
  forecastOverview: (id, horizon, store, opt, cls = {}) => request("GET", sp(id) + "/forecasts/overview" + q({ horizon, store: store || undefined, ...cls }), undefined, opt),
  forecastCard: (id, store, product, horizon, opt) => request("GET", sp(id) + "/forecasts/card" + q({ store, product, horizon }), undefined, opt),
  forecastIssued: (id, opt) => request("GET", sp(id) + "/forecasts/issued", undefined, opt),
  simulate: (id, body) => request("POST", sp(id) + "/simulate", body),
  performance: (id, run, opt) => request("GET", sp(id) + "/performance" + q({ run }), undefined, opt),
  tracking: (id) => request("GET", sp(id) + "/tracking"),
  explain: (id, run, opt) => request("GET", sp(id) + "/explain" + q({ run }), undefined, opt),
  plan: (id, opt) => request("GET", sp(id) + "/plan", undefined, opt),
  removePlan: (id, sourceId) => request("DELETE", sp(id) + "/plan" + (sourceId ? "/" + encodeURIComponent(sourceId) : "")),
  planTemplateUrl: (id) => "/api" + sp(id) + "/plan/modele.csv",
  /** Dépôt d'un plan de promotions / prix (`[{file, path}]`). */
  async uploadPlan(id, items) {
    clearCache();
    const f = new FormData();
    items.forEach((it) => f.append("files", it.file, it.path || it.file.name));
    let r;
    try { r = await fetch("/api" + sp(id) + "/plan", { method: "POST", headers: csrfHeaders(), body: f }); }
    catch { throw new ApiError(0, "Serveur injoignable : vérifiez que l'application est lancée.", "/plan"); }
    const text = await r.text();
    let d = null;
    try { d = text ? JSON.parse(text) : null; } catch { d = text; }
    if (!r.ok) { notifyUnauthorized(r.status); throw new ApiError(r.status, d?.detail ?? d ?? r.statusText, "/plan"); }
    return d;
  },
  fillTemplateUrl: (id, horizon) => "/api" + sp(id) + "/fill/modele.csv" + q({ horizon }),
  fillDownloadUrl: (id, fid) => "/api" + sp(id) + "/fill/" + encodeURIComponent(fid) + "/download",
  /** Fichier de l'entreprise à compléter avec nos prévisions (`[{file, path}]`) : compte rendu. */
  async uploadFill(id, items, horizon) {
    const f = new FormData();
    items.forEach((it) => f.append("files", it.file, it.path || it.file.name));
    const path = sp(id) + "/fill" + q({ horizon });
    let r;
    try { r = await fetch("/api" + path, { method: "POST", headers: csrfHeaders(), body: f }); }
    catch { throw new ApiError(0, "Serveur injoignable : vérifiez que l'application est lancée.", "/fill"); }
    const text = await r.text();
    let d = null;
    try { d = text ? JSON.parse(text) : null; } catch { d = text; }
    if (!r.ok) { notifyUnauthorized(r.status); throw new ApiError(r.status, d?.detail ?? d ?? r.statusText, "/fill"); }
    return d;
  },
  quality: (id, opt) => request("GET", sp(id) + "/quality", undefined, opt),
  dataQuality: (id) => request("GET", sp(id) + "/data-quality", undefined, { quiet: true }),
  setExclusions: (id, keys) => request("PUT", sp(id) + "/exclusions", { keys }),
  setUnreliable: (id, apply) => request("PUT", sp(id) + "/unreliable", { apply }),
  // Consolidation métier M04 (ML-55) : calendrier d'activité déclaré (fermetures jamais devinées)
  calendar: (id) => request("GET", sp(id) + "/calendar", undefined, { quiet: true }),
  setCalendar: (id, calendar) => request("PUT", sp(id) + "/calendar", { calendar }),
  train: (id) => request("POST", sp(id) + "/train"),
  cancelJob: (id) => request("POST", sp(id) + "/job/cancel"),
  job: (id) => request("GET", sp(id) + "/job", undefined, { quiet: true }),

  holidayCountries: () => request("GET", "/holidays/countries"),

  // M03-L09 : import guidé, porté par une session serveur (états, révision, reprise après rechargement).
  /** Historique des imports de l'espace et import en cours éventuel (`open`). */
  imports: (id) => request("GET", sp(id) + "/imports", undefined, { quiet: true }),
  /** Un import : état, actions permises pour mon rôle, vues de reprise (`upload`, `check`). */
  importDetail: (id, iid, opt) => request("GET", sp(id) + "/imports/" + encodeURIComponent(iid), undefined, opt),
  /** Étape d'un import (`assembly`, `mapping`, `check`, `publish`, `rollback`) ; `body.revision` = révision vue. */
  importStep: (id, iid, step, body) => request("POST", sp(id) + "/imports/" + encodeURIComponent(iid) + "/" + step, body),
  abandonImport: (id, iid) => request("DELETE", sp(id) + "/imports/" + encodeURIComponent(iid)),
  /** File d'attente des imports (mes espaces seulement) ; annulation d'un traitement EN ATTENTE. */
  importQueue: () => request("GET", "/imports/queue", undefined, { quiet: true }),
  cancelQueued: (ticket) => request("DELETE", "/imports/queue/" + encodeURIComponent(ticket)),
  /** Autorisation d'entraînement, liée à UNE version de données (jamais reportée sur une autre). */
  trainingConsent: (id) => request("GET", sp(id) + "/training-consent", undefined, { quiet: true }),
  grantTrainingConsent: (id, vid) => request("POST", sp(id) + "/training-consent",
    vid ? { dataset_version_id: vid, confirm: true } : { dataset_version_id: null, confirm: true, initialize_historical: true }),

  // M03-L10 (D76) : l'interface n'utilise plus les anciennes routes /upload, /assemble, /import (façades
  // dépréciées conservées côté serveur pour les clients API, scripts et tests).
  /** Dépôt qui ouvre un import guidé (M03-L09) : rend `{import, upload}`. */
  startImport(id, file, onProgress) { return sendFiles(sp(id) + "/imports", file, onProgress); },

  // M05-L09 : stocks et réapprovisionnement. Tout est recalculé côté serveur ; l'interface n'envoie jamais un
  // niveau, une qualification, un quantile ni une quantité retenue (seulement des hypothèses de simulation).
  inv: {
    summary: (id) => request("GET", sp(id) + "/inventory/summary"),
    items: (id, params) => request("GET", sp(id) + "/inventory/items" + q(params || {})),
    item: (id, store, product) => request("GET", sp(id) + "/inventory/items/" + encodeURIComponent(store) + "/" + encodeURIComponent(product)),
    suppliers: (id) => request("GET", sp(id) + "/inventory/suppliers"),
    readiness: (id) => request("GET", sp(id) + "/inventory/readiness"),
    schema: (id) => request("GET", sp(id) + "/inventory/schema"),
    settings: (id) => request("GET", sp(id) + "/inventory/settings"),
    saveSettings: (id, body) => request("PUT", sp(id) + "/inventory/settings", body),
    imports: (id) => request("GET", sp(id) + "/inventory/imports"),
    preview(id, kind, file, onProgress) { return sendFiles(sp(id) + "/inventory/imports/preview" + q({ kind }), file, onProgress); },
    publish: (id, body) => request("POST", sp(id) + "/inventory/imports/publish", body),
    entry: (id, body) => request("POST", sp(id) + "/inventory/entries", body),
    compute: (id, decisionDate) => request("POST", sp(id) + "/inventory/recommendations/compute", { decision_date: decisionDate || null }),
    recommendations: (id) => request("GET", sp(id) + "/inventory/recommendations"),
    verify: (id, body) => request("POST", sp(id) + "/inventory/recommendations/verify", body),
    simulate: (id, body) => request("POST", sp(id) + "/inventory/simulate", body),
    exportUrl: (id, kind) => "/api" + sp(id) + "/inventory/export.csv" + q({ kind }),
    computeBackground: (id) => request("POST", sp(id) + "/inventory/recommendations/compute", { background: true }),
    job: (id) => request("GET", sp(id) + "/inventory/recommendations/job", undefined, { quiet: true }),
    cancelJob: (id) => request("POST", sp(id) + "/inventory/recommendations/job/cancel", {}),
    journal: (id, params) => request("GET", sp(id) + "/inventory/journal" + q(params || {})),
    journalItem: (id, store, product) => request("GET", sp(id) + "/inventory/journal/items/" + encodeURIComponent(store) + "/" + encodeURIComponent(product)),
    metrics: (id, params) => request("GET", sp(id) + "/inventory/journal/metrics" + q(params || {})),
    alerts: (id, params) => request("GET", sp(id) + "/inventory/journal/alerts" + q(params || {})),
    feedback: (id, body) => request("POST", sp(id) + "/inventory/journal/feedback", body),
    link: (id, body) => request("POST", sp(id) + "/inventory/journal/links", body),
    unlink: (id, body) => request("POST", sp(id) + "/inventory/journal/links/cancel", body),
  },

  // M06-L09-BIS : référentiel produits (versions immuables, import en cinq étapes, publication explicite)
  catalog: {
    list: (id, query) => request("GET", sp(id) + "/catalog?" + new URLSearchParams(query).toString()),
    product: (id, code, version) => request("GET", sp(id) + "/catalog/product" + q({ code, version })),
    lookup: (id, codes) => request("GET", sp(id) + "/catalog/lookup?" + new URLSearchParams(codes.map((x) => ["code", x])).toString(), undefined, { quiet: true }),
    history: (id) => request("GET", sp(id) + "/catalog/history"),
    compare: (id, a, b, page = 1) => request("GET", sp(id) + "/catalog/compare" + q({ a, b, page })),
    exportUrl: (id, version) => "/api" + sp(id) + "/catalog/export.csv" + q({ version }),
    templateUrl: (id) => "/api" + sp(id) + "/catalog/template.csv",
    upload: (id, file, onProgress) => sendFiles(sp(id) + "/catalog/imports", file, onProgress),
    preview: (id, uid, body) => request("POST", sp(id) + "/catalog/imports/" + encodeURIComponent(uid) + "/preview", body),
    publish: (id, uid, body) => request("POST", sp(id) + "/catalog/imports/" + encodeURIComponent(uid) + "/publish", body),
    reactivate: (id, vid, body) => request("POST", sp(id) + "/catalog/versions/" + encodeURIComponent(vid) + "/reactivate", body),
  },

  // M06-L06 : analyses commerciales (lecture seule) et vues enregistrées (paramètres seulement, personnelles).
  // `query` : liste de paires [clé, valeur] (magasins et produits répétés).
  analytics: {
    sales: (id, query) => request("GET", sp(id) + "/analytics/sales?" + new URLSearchParams(query).toString()),
    exportUrl: (id, query) => "/api" + sp(id) + "/analytics/sales/export.csv?" + new URLSearchParams(query.filter(([k]) => !["page", "size", "grain"].includes(k))).toString(),
    views: (id) => request("GET", sp(id) + "/analytics/views"),
    createView: (id, body) => request("POST", sp(id) + "/analytics/views", body),
    updateView: (id, vid, body) => request("PUT", sp(id) + "/analytics/views/" + encodeURIComponent(vid), body),
    deleteView: (id, vid) => request("DELETE", sp(id) + "/analytics/views/" + encodeURIComponent(vid)),
  },
};

/** Envoi de fichiers avec progression (XMLHttpRequest : `fetch` ne donne pas l'avancement de l'envoi). */
function sendFiles(path, file, onProgress) {
    clearCache();
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open("POST", "/api" + path);
      const csrf = csrfToken();
      if (csrf) x.setRequestHeader("X-CSRF-Token", csrf);
      x.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
      x.onload = () => {
        let d = null;
        try { d = JSON.parse(x.responseText); } catch { /* */ }
        if (x.status >= 200 && x.status < 300) resolve(d);
        else {
          notifyUnauthorized(x.status);
          reject(new ApiError(x.status, d?.detail || x.responseText?.slice(0, 300) || x.statusText || "Échec du dépôt", path));
        }
      };
      x.onerror = () => reject(new ApiError(0, "Connexion interrompue pendant le dépôt.", path));
      const f = new FormData();
      if (Array.isArray(file)) file.forEach((it) => f.append("files", it.file, it.path || it.file.name));
      else f.append("file", file);
      x.send(f);
    });
}
