// Recette navigateur M04-L10 : affichage de l'explication du modèle, des avertissements M04 (L01-L10), des fourchettes,
// des totaux partiels et par unité ; erreurs JS, accessibilité de base, affichage mobile. Edge headless (CDP), Node natif.
// Usage : node browser_recette_m04_l10.mjs <port app> <creds.json> <dossier preuves> <recette_m04_l10.json>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [PORT, CREDS, OUT, HTTP_RESULT] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9336;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const spaces = JSON.parse(readFileSync(HTTP_RESULT, "utf8")).spaces;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-edge-m04l10-${process.pid}-${Date.now()}`);   // supprimé en fin de recette
const checks = [], jsErrors = [], consoleErrors = [], network = [];
const check = (name, ok, detail = "") => { checks.push({ check: name, ok: !!ok, detail: String(detail).slice(0, 400) }); console.log(ok ? "OK  " : "KO  ", name, ok ? "" : detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });
writeFileSync(join(OUT, "..", "edge-m04l10.pid"), String(edge.pid));

let ws, seq = 0;
const pending = new Map();
async function connect() {
  for (let i = 0; i < 50; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${DBG}/json/new?about:blank`, { method: "PUT" });
      if (r.ok) return (await r.json()).webSocketDebuggerUrl;
    } catch { /* pas encore prêt */ }
    await sleep(200);
  }
  throw new Error("Edge ne répond pas");
}
function send(method, params = {}) {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((res, rej) => pending.set(id, { res, rej, method }));
}
async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(`${expression.slice(0, 80)} : ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
  return r.result.value;
}
async function waitFor(expr, timeout = 30000, what = expr) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    try { const v = await evaluate(expr); if (v) return v; } catch { /* page en cours de chargement */ }
    await sleep(250);
  }
  throw new Error(`attente dépassée : ${what}`);
}
let shotN = 0;
async function shot(name) {
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  const f = join(OUT, `${String(++shotN).padStart(2, "0")}-${name}.png`);
  writeFileSync(f, Buffer.from(r.data, "base64"));
  writeFileSync(f.replace(/\.png$/, ".txt"), await evaluate("document.body.innerText"));
}
const body = () => evaluate("document.body.innerText");
const has = (sel) => evaluate(`!!document.querySelector(${JSON.stringify(sel)})`);
const click = (sel) => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; e.click(); return true; })()`);
let navN = 0;
async function goto(url) {
  const u = new URL(url); u.search = `r=${++navN}`;
  await send("Page.navigate", { url: u.toString() }); await sleep(800);
  await waitFor("document.readyState === 'complete' && !document.querySelector('#boot')", 20000, "chargement");
}
async function login(tag) {
  await goto(`${BASE}/`);
  await waitFor("!!document.querySelector('#auth-form')", 20000, "formulaire de connexion");
  await evaluate(`(() => { const f = document.querySelector('#auth-form');
    const set = (n, v) => { const i = f.querySelector('[name=' + n + ']'); i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); };
    set('email', ${JSON.stringify(creds[tag].email)}); set('password', ${JSON.stringify(creds[tag].password)});
    f.requestSubmit(); return true; })()`);
  await waitFor("!document.querySelector('#auth-form') && !document.querySelector('#boot')", 20000, `connexion ${tag}`);
}
async function logout() {
  await evaluate(`fetch('/api/auth/logout', {method: 'POST', credentials: 'same-origin', headers: {'X-CSRF-Token': (document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || ''}}).then(r => r.status)`);
  await send("Network.clearBrowserCookies");
}
const api = (method, path, payload) => evaluate(`fetch(${JSON.stringify(path)}, {method: ${JSON.stringify(method)}, credentials: 'same-origin',
  headers: {'Content-Type': 'application/json', 'X-CSRF-Token': (document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || ''},
  ${payload ? `body: JSON.stringify(${JSON.stringify(payload)})` : ""}}).then(async r => ({status: r.status, body: await r.json().catch(() => null)}))`);

const JARGON = /WAPE|MASE|quantile|pinball|lightgbm|xgboost|seasonal_naive|dsv-|run_id|NaN|undefined|null\b|\[object/i;

async function view(space, page, wait, extra = "") {
  await goto(`${BASE}/#/${space}/${page}${extra}`);
  await waitFor(wait, 60000, `${page} de ${space}`);
  await sleep(600);
}
async function a11y(label) {
  const r = await evaluate(`(() => {
    const noAlt = [...document.querySelectorAll('img:not([alt])')].length;
    const unnamed = [...document.querySelectorAll('button, a[href], [role=button]')].filter((e) => !(e.innerText.trim() || e.getAttribute('aria-label') || e.getAttribute('title'))).length;
    const inputs = [...document.querySelectorAll('input:not([type=hidden]), select, textarea')].filter((e) => !(e.labels?.length || e.getAttribute('aria-label') || e.getAttribute('title') || e.closest('label'))).length;
    const h = [...document.querySelectorAll('h1, h2')].length;
    return { noAlt, unnamed, inputs, h, lang: document.documentElement.lang };
  })()`);
  check(`${label} : accessibilité de base (alt, noms accessibles, étiquettes, titres, langue)`,
    r.noAlt === 0 && r.unnamed === 0 && r.inputs === 0 && r.h > 0 && r.lang === "fr", JSON.stringify(r));
}
const overflowX = () => evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth");

async function main() {
  ws = new WebSocket(await connect());
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) {
      const p = pending.get(d.id); pending.delete(d.id);
      d.error ? p.rej(new Error(`${p.method} : ${d.error.message}`)) : p.res(d.result);
    } else if (d.method === "Runtime.exceptionThrown") {
      jsErrors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
    } else if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") {
      consoleErrors.push(d.params.args.map((a) => a.value ?? a.description).join(" "));
    } else if (d.method === "Log.entryAdded" && d.params.entry.level === "error") {
      (d.params.entry.source === "network" ? network : consoleErrors).push(`${d.params.entry.text} ${d.params.entry.url || ""}`);
    }
  };
  for (const m of ["Page.enable", "Runtime.enable", "Log.enable", "DOM.enable", "Network.enable"]) await send(m);
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });
  await login("a");
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('simple')), true");
  const L = spaces.long, S = spaces.court, I = spaces.intermittent;

  // ------------------------------------------------ Fiabilité (simple) : fiche métier
  await view(L, "models", "!!document.querySelector('#explain-card')");
  await shot("long-01-fiabilite-simple");
  let t = await body();
  const card = await evaluate("document.querySelector('#explain-card').innerText");
  check("Long : fiche « explication » affichée en mode simple", /Ce que nous prévoyons/.test(card) && /Méthode retenue/.test(card), card.slice(0, 300));
  check("Long : badge d'alignement « aligné » et méthode actuelle", await evaluate(
    "document.querySelector('[data-alignment]')?.dataset.alignment === 'aligne' && document.querySelector('[data-methodology]')?.dataset.methodology === 'm04'"), "");
  check("Long : fiche métier sans jargon ni valeur technique", !JARGON.test(card), card.match(JARGON)?.[0]);
  check("Long : stock lu comme des ventes, pas comme la demande", !/demande réelle/i.test(t) || /pas la demande|ventes, pas la demande/i.test(t), "");
  check("Long : aucune valeur « NaN » / « undefined » à l'écran", !/\bNaN\b|undefined/.test(t), t.match(/[^\n]*(NaN|undefined)[^\n]*/)?.[0]);
  check("Long : fiche lecture experte absente en mode simple", !(await has("#explain-expert")), "");
  const gains = [...t.matchAll(/(\d+)\s%\sd'erreur en moins/g)].map((m) => m[1]);
  check("ML-44 : un seul gain face à la méthode de bon sens sur la page (fiche = lecture simple)",
    gains.length >= 2 && new Set(gains).size === 1, gains.join(" / "));
  await a11y("Fiabilité (simple)");

  // ------------------------------------------------ Fiabilité (expert) : fiche technique
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('expert')), true");
  await view(L, "models", "!!document.querySelector('#explain-expert')");
  await shot("long-02-fiabilite-expert");
  t = await evaluate("document.querySelector('#explain-expert').innerText");
  check("Expert : tableau des horizons (statut par horizon)", await evaluate("document.querySelectorAll('#explain-expert [data-horizon]').length > 0"), t.slice(0, 200));
  check("Expert : critère 95 % = intervalle central", /central/i.test(t), t.match(/[^\n]*95[^\n]*/)?.[0]);
  check("Expert : version des données du modèle affichée", /version/i.test(t), "");
  const fi = await body();
  check("Expert : importance des variables présentée comme association, pas comme cause", !/importance/i.test(fi) || /pas une cause/i.test(fi), "");
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('simple')), true");

  // ------------------------------------------------ Tableau de bord : devise, fourchettes, horizons
  await view(L, "dashboard", "!!document.querySelector('#tot-table')", "?h=28");
  await shot("long-03-tableau-de-bord");
  t = await body();
  check("Tableau de bord : aucun symbole euro pour un espace en XOF", !/€/.test(t), t.match(/[^\n]*€[^\n]*/)?.[0]);
  check("Tableau de bord : en-tête « Prévision » explicite (prévision ponctuelle ≠ médiane)", await evaluate(
    "[...document.querySelectorAll('#tot-table th')].some((h) => /médiane/.test(h.title))"), "");
  // M06 : le tableau du total montre aussi 14 jours observés (sans prévision, donc sans fourchette) ; la règle porte sur
  // chaque ligne de prévision : fourchette publiée ou « non disponible », jamais vide ni 0 – 0
  check("Tableau de bord : fourchette étalonnée ou « non étalonnée » (jamais vide ni 0 – 0)", !/\b0 – 0\b/.test(t)
    && await evaluate(`(() => { const rows = [...document.querySelectorAll('#tot-table tbody tr')].filter((r) => r.cells[2]?.innerText.trim());
      return rows.length > 0 && rows.every((r) => /non disponible|\\d – \\d/.test(r.cells[3]?.innerText || '')); })()`), "");
  check("Tableau de bord : aucune valeur « NaN » / « undefined »", !/\bNaN\b|undefined/.test(t), "");
  // M06-L03 : plusieurs unités → un graphique PAR unité consultée (sélecteur), jamais un total commun
  check("ML-43 : plusieurs unités, aucun graphique total ni « 0 dernières semaines »",
    !/0 dernières semaines/.test(t) && await evaluate(`(() => { const u = [...document.querySelectorAll('[data-unit]')];
      const on = u.filter((b) => b.getAttribute('aria-pressed') === 'true');
      return u.length >= 2 && on.length === 1 && /Prévision \\(/.test(document.querySelector('#tot-legend')?.innerText || ''); })()`), "");
  await a11y("Tableau de bord");

  // ------------------------------------------------ Prévisions : totaux par unité (ML-41)
  await view(L, "forecasts", "document.querySelectorAll('table tbody tr').length > 0", "?h=28");
  await shot("long-04-previsions");
  t = await body();
  check("ML-41 : totaux séparés par unité, mention « jamais additionnées »", /plusieurs unités : jamais additionnées/.test(t)
    && /kg/.test(t) && /pièce/.test(t), t.match(/[^\n]*unités[^\n]*/)?.[0]);
  check("Prévisions : aucun symbole euro pour un espace en XOF", !/€/.test(t), t.match(/[^\n]*€[^\n]*/)?.[0]);

  // ------------------------------------------------ Mobile
  await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
  for (const [page, wait] of [["dashboard", "!!document.querySelector('#tot-table')"], ["models", "!!document.querySelector('#explain-card')"]]) {
    await view(L, page, wait);
    await shot(`mobile-${page}`);
    const ov = await overflowX();
    check(`Mobile (390 px) : ${page} sans défilement horizontal de la page`, ov <= 1, `${ov} px`);
  }
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });

  // ------------------------------------------------ Historique court, intermittent : avertissements, devise mêlée
  if (S) {
    await view(S, "models", "!!document.querySelector('#explain-card')");
    await shot("court-01-fiabilite");
    t = await evaluate("document.querySelector('#explain-card').innerText");
    check("Court : fiche affichée avec ses limites (horizons ou fourchettes signalés)", /horizon|fourchette|se fier/i.test(t), t.slice(0, 300));
    await view(S, "dashboard", "!!document.querySelector('#tot-table')");
    t = await body();
    check("Court : aucune valeur « NaN » / « undefined »", !/\bNaN\b|undefined/.test(t), "");
  }
  if (I) {
    await view(I, "dashboard", "!!document.querySelector('#tot-table')");
    await shot("intermittent-01-tableau-de-bord");
    t = await body();
    // M06 : le CA est donné par devise ; un montant en € n'est admis que pour une devise EUR publiée par le serveur, et
    // la part en devise inconnue est nommée « devise non précisée » (jamais l'euro par défaut)
    const rbc = await evaluate(`fetch('/api/spaces/${I}/dashboard?horizon=7').then((r) => r.json()).then((d) => d.kpi?.revenue_by_currency || null)`);
    const euroOk = !/€/.test(t) || (rbc && Object.prototype.hasOwnProperty.call(rbc, "EUR") && rbc.EUR != null);
    const unknownOk = !rbc || !Object.prototype.hasOwnProperty.call(rbc, "inconnue") || /devise non précisée/.test(t);
    check("Intermittent : devises mêlées -> « devise non précisée », jamais l'euro par défaut", euroOk && unknownOk
      && /devise non précisée|plusieurs devises|prix absents|partiel/.test(t), `${JSON.stringify(rbc)} | ${t.match(/[^\n]*(devise|€)[^\n]*/)?.[0]}`);
    await view(I, "forecasts", "document.querySelectorAll('table tbody tr').length > 0");
    const sum = await evaluate("document.querySelector('#f-sum')?.innerText || ''");
    check("Intermittent : CA prévu déclaré partiel (série sans prix exploitable), jamais complété",
      /partiel/.test(sum) && /sans prix/.test(sum), sum);
    check("Intermittent : lecture hebdomadaire conseillée pour les ventes irrégulières", /semaine|hebdomadaire/i.test(await body()), "");
  }

  // ------------------------------------------------ Autre organisation, lecteur
  await logout();
  await login("b");
  const other = await api("GET", `/api/spaces/${L}/explain`);
  check("Autre organisation : fiche explicative invisible (404)", other.status === 404, other.status);
  // M04-L14 (suivi L13) : espace de l'organisation B, ventes d'avril importées après la prévision émise
  if (spaces.suivi) {
    const ready = "(() => { const c = document.querySelector('#track-card'); return !!c && /Suivi depuis la mise en service/.test(c.innerText) && !c.querySelector('.spinner'); })()";
    await view(spaces.suivi, "models", ready);
    await shot("suivi-01-fiabilite");
    const tc = await evaluate("document.querySelector('#track-card').innerText");
    check("Suivi (navigateur) : semaines « émise » et « rejouée » distinguées, note des sources",
      /réellement émise/.test(tc) && /(^|\s)émise(\s|$)/m.test(tc) && /(^|\s)rejouée(\s|$)/m.test(tc), tc.slice(0, 400));
    check("Suivi (navigateur) : ni score de confiance ni « précision », aucune valeur NaN / undefined",
      !/précision|confiance\s*:?\s*\d|\bNaN\b|undefined/i.test(tc), tc.match(/[^\n]*(précision|confiance|NaN|undefined)[^\n]*/i)?.[0]);
    await a11y("Fiabilité avec suivi");
    await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await view(spaces.suivi, "models", ready);
    await shot("suivi-02-mobile");
    const ov = await overflowX();
    check("Suivi (mobile 390 px) : carte de suivi sans défilement horizontal de la page", ov <= 1, `${ov} px`);
    await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });
  }
  await logout();
  await login("v");
  await view(L, "models", "!!document.querySelector('#explain-card')");
  check("Lecteur : fiche explicative lisible", true);

  check("Aucune exception JavaScript", jsErrors.length === 0, jsErrors.join(" | "));
  check("Aucune erreur console hors réseau", consoleErrors.length === 0, consoleErrors.join(" | "));
}

main().catch((e) => { check("Déroulé complet", false, e.stack || e.message); return shot("echec").catch(() => {}); })
  .finally(async () => {
    writeFileSync(join(OUT, "resultat.json"), JSON.stringify({ base: BASE, browser: "Microsoft Edge headless (CDP)", checks,
      js_errors: jsErrors, console_errors: consoleErrors, network_errors: network }, null, 1));
    try { await send("Browser.close"); } catch { /* déjà fermé */ }
    setTimeout(() => {
      try { edge.kill(); } catch { /* fermé */ }
      setTimeout(() => {
        try { rmSync(profile, { recursive: true, force: true }); } catch { /* fichier encore ouvert : signalé par l'inventaire */ }
        process.exit(checks.every((c) => c.ok) ? 0 : 1);
      }, 1500);
    }, 800);
  });
