// Recette navigateur M05-L09-C : rubrique Stocks (vue d'ensemble, produits, fiche et graphique, réapprovisionnement,
// simulateur, fournisseurs, préparation, imports), lecteur, autre organisation ; largeurs 375, 768 et 1 366 px ;
// clavier, focus, contrastes, étiquettes, débordements, erreurs JS ; captures et textes conservés. Edge headless (CDP).
// M06-L05 : sélecteurs adaptés à l'espace Approvisionner refondu (situation, file #wq-table, fiche #stk-detail) ;
// mêmes contrôles, équivalents documentés là où le texte a changé.
// Usage : node browser_recette_m05_l09.mjs <port app> <creds.json> <dossier preuves> <recette_m05_l09.json>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [PORT, CREDS, OUT, HTTP_RESULT] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9341;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const spaces = JSON.parse(readFileSync(HTTP_RESULT, "utf8")).spaces;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-edge-m05l09-${process.pid}-${Date.now()}`);   // supprimé en fin de recette
const checks = [], jsErrors = [], consoleErrors = [], network = [];
const check = (name, ok, detail = "") => { checks.push({ check: name, ok: !!ok, detail: String(detail).slice(0, 400) }); console.log(ok ? "OK  " : "KO  ", name, ok ? "" : detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });
writeFileSync(join(OUT, "..", "edge-m05l09.pid"), String(edge.pid));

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

const JARGON = /NaN|undefined|null\b|\[object|Infinity/;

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
  const S = spaces.principal, B = spaces.ventes_seules, J = spaces.org_b;
  const t0 = Date.now();
  const timeView = async (label, page, wait, extra = "") => { const t = Date.now(); await view(S, page, wait, extra); check(`${label} : affichée en moins de 5 s`, Date.now() - t < 5000, `${Date.now() - t} ms`); };

  // ------------------------------------------------ vue d'ensemble (1 366 px)
  await timeView("Vue d'ensemble", "stocks", "!!document.querySelector('#sit-i')");
  await shot("1366-01-vue-ensemble");
  let t = await body();
  check("Vue d'ensemble : questions métier lisibles (indicateurs, niveaux, relevés de stock)",
    /Références suivies/.test(t) && /Niveaux du calcul/.test(t) && /Relevés de stock/.test(t), t.slice(0, 300));
  check("Vue d'ensemble : aucun « NaN / undefined / null » affiché", !JARGON.test(t), (t.match(JARGON) || [])[0]);
  // L05 : périmètre et date sont donnés une fois pour toute la situation ; chaque indicateur porte son unité de compte
  check("Vue d'ensemble : périmètre et date affichés, chaque indicateur porte son unité", /Périmètre/.test(t) && /Date de décision/.test(t) && (t.match(/\d+ (références?|lignes? de commande|lots?)\b/g) || []).length >= 4, "");
  check("Vue d'ensemble : niveaux A/B/C traduits en mots, sans score", /Proposition calculée/.test(t) && /Simulation sous hypothèses/.test(t) && /Décision humaine/.test(t) && !/score\s*[:=]?\s*\d|\d+\s*\/\s*100|probabilit/i.test(t));
  await a11y("Vue d'ensemble");
  check("Vue d'ensemble : aucun débordement horizontal (1 366 px)", (await overflowX()) <= 0, await overflowX());

  // ------------------------------------------------ carte cliquable → liste filtrée
  const flagHref = await evaluate("(document.querySelector('#stk-main a[href*=\"flag=retard\"]') || {}).getAttribute?.('href') || ''");
  check("Indicateur « Réceptions en retard » cliquable vers la liste filtrée", flagHref.includes("flag=retard"), flagHref);
  await timeView("Liste filtrée", "stocks", "!!document.querySelector('#wq-table, .empty')", "?tab=produits&flag=retard");
  t = await body();
  // L05 : contrôle rendu indépendant du jeu (L09 : YAOURT ; L10 : LAIT-001 M2) — chaque référence que le serveur classe
  // « en retard » est affichée, avec la mention « en retard », et seulement elles
  const late = await api("GET", `/api/spaces/${S}/inventory/items?flag=retard&size=200`);
  const lateIds = (late.body?.rows || []).map((r) => r.product_id);
  const shown = await evaluate("[...document.querySelectorAll('#wq-table tbody tr')].length");
  check("Liste filtrée : références en retard du serveur affichées (« en retard »)", lateIds.length > 0 && shown === lateIds.length && lateIds.every((x) => t.includes(x)) && /en retard/i.test(t), `${lateIds.join(",")} / ${shown} lignes`);
  await shot("1366-02-produits-retard");

  // ------------------------------------------------ produits : recherche, tri, clavier
  await timeView("Produits", "stocks", "!!document.querySelector('#wq-table')", "?tab=produits&q=007");
  t = await body();
  check("Recherche serveur : identifiant « 007 » conservé avec ses zéros", /\b007\b/.test(t) && !/LAIT-001/.test(t), t.slice(0, 300));
  await view(S, "stocks", "!!document.querySelector('#wq-table')", "?tab=produits");
  await shot("1366-03-produits");
  t = await body();
  check("Produits : stock inconnu affiché « inconnue », jamais 0", /inconnue/.test(t), "");
  // clavier : focus sur la première ligne, Entrée ouvre la fiche
  // L05 : la ligne porte un lien produit (élément natif) ; Entrée est une vraie frappe clavier (CDP)
  await evaluate("document.querySelector('#wq-table tbody tr a').focus(), true");
  const focused = await evaluate("document.activeElement?.tagName === 'A' && !!document.activeElement.closest('tr')");
  check("Clavier : une ligne de produit reçoit le focus", focused);
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
  await waitFor("!!document.querySelector('#stk-detail .fi-sec')", 20000, "fiche produit");
  await sleep(800);
  await shot("1366-04-fiche");
  t = await evaluate("document.querySelector('#stk-detail').innerText");
  check("Fiche : questions « pourquoi / risque / connu / proposition »", /Pourquoi cette référence/.test(t) && /Quel risque/.test(t) && /Ce qui est connu/.test(t) && /Ce que propose Horizon/.test(t), t.slice(0, 300));
  check("Fiche : relevés réels distincts de la projection (légende)", /Relevé réel/.test(t) && /Stock projeté/.test(t) || /rien à tracer/.test(t), "");
  check("Fiche : niveau traduit et explications (pourquoi, date, risque, ignoré)", /Pourquoi cette quantité/.test(t) && /Pourquoi cette date/.test(t) && /Ce que le système ignore/.test(t), "");
  check("Fiche : aide à la décision, rien transmis", /rien n'est transmis/.test(t), "");

  // ------------------------------------------------ fiche LAIT-001 : simulateur
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|LAIT-001");
  const hasSim = await has("#stk-sim");
  check("Simulateur présent sur la fiche (projection disponible)", hasSim);
  if (hasSim) {
    await evaluate(`(() => { const f = document.querySelector('#stk-sim'); f.quantity.value = '40'; f.lead_days.value = '3'; f.receipt_delay_days.value = '2'; f.pack_size.value = '6'; f.minimum_stock.value = '10'; f.requestSubmit(); return true; })()`);
    await waitFor("!!document.querySelector('#stk-sim-out table, #stk-sim-out .banner')", 20000, "résultat de simulation");
    await sleep(600);
    await shot("1366-05-simulation");
    t = await evaluate("document.querySelector('#stk-sim-out').innerText");
    check("Simulation : hypothèses visibles et comparaison référence / scénario", /Hypothèses/.test(t) && /Référence/.test(t) && /Scénario/.test(t), t.slice(0, 300));
    check("Simulation : « aucune donnée n'est modifiée » affiché", /aucune donnée/i.test(t), "");
    check("Simulation : gaspillage « non calculable », jamais 0", /non calculable/.test(t), "");
  }
  await a11y("Fiche produit");

  // ------------------------------------------------ fournisseurs, préparation, imports
  await timeView("Fournisseurs", "stocks", "!!document.querySelector('table.t, .empty')", "?tab=fournisseurs");
  t = await body();
  check("Fournisseurs : faits et effectifs, aucune note", /F1/.test(t) && /Aucune note/.test(t) && !/note \d|★/.test(t), t.slice(0, 300));
  await shot("1366-06-fournisseurs");
  await timeView("Préparation", "stocks", "!!document.querySelector('#stk-entry, .card')", "?tab=preparation");
  t = await body();
  check("Préparation : « ne garantit pas » une proposition A", /ne garantit pas/.test(t), "");
  await shot("1366-07-preparation");
  await a11y("Préparation");
  await timeView("Imports", "stocks", "!!document.querySelector('#stk-up')", "?tab=imports");
  t = await body();
  check("Imports : historique avec auteur et un fichier de ventes jamais lu comme inventaire", /Historique/.test(t) && /ventes ne devient jamais un inventaire/.test(t), "");
  await shot("1366-08-imports");
  await a11y("Imports");

  // ------------------------------------------------ largeurs 768 et 375 px
  for (const [w, h, mob] of [[768, 1024, false], [375, 812, true]]) {
    await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: mob ? 2 : 1, mobile: mob });
    await view(S, "stocks", "!!document.querySelector('#sit-i, .empty')");
    await shot(`${w}-01-vue-ensemble`);
    check(`${w} px : vue d'ensemble sans débordement horizontal`, (await overflowX()) <= 0, await overflowX());
    await view(S, "stocks", "!!document.querySelector('#wq-table')", "?tab=produits");
    await shot(`${w}-02-produits`);
    check(`${w} px : page produits sans débordement de la page`, (await overflowX()) <= 0, await overflowX());
    await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|LAIT-001");
    await shot(`${w}-03-fiche`);
  }
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });

  // ------------------------------------------------ espace « ventes seules » : indisponible ≠ 0
  await view(B, "stocks", "!!document.querySelector('#sit-i, .empty')");
  t = await body();
  check("Ventes seules : indicateurs « indisponible » (jamais 0 inventé)", /indisponible/.test(t), t.slice(0, 300));
  await shot("1366-09-ventes-seules");

  // ------------------------------------------------ autre organisation : refus
  // L05 : si « a » est administrateur de plateforme (jeu QA M06), le refus est vérifié dans l'autre sens (admin de B).
  const me = await api("GET", "/api/auth/me");
  if (me.body?.user?.is_platform_admin && creds.b) {
    await logout();
    await login("b");
    const meB = await api("GET", "/api/auth/me");
    const other = await api("GET", `/api/spaces/${S}/inventory/summary`);
    check("Organisation B (hors plateforme) : espace de A introuvable (404)", !meB.body?.user?.is_platform_admin && other.status === 404, other.status);
  } else {
    const other = await api("GET", `/api/spaces/${J}/inventory/summary`);
    check("Organisation A : espace de B introuvable (404)", other.status === 404, other.status);
  }

  // ------------------------------------------------ lecteur
  await logout();
  await login("v");
  await view(S, "stocks", "!!document.querySelector('#sit-i, .empty')");
  t = await body();
  check("Lecteur : pas de bouton de calcul", !(await has('[data-act="compute"]')), "");
  await view(S, "stocks", "!!document.querySelector('.card')", "?tab=imports");
  t = await body();
  check("Lecteur : import réservé, message explicite", /Consultation seule/.test(t) && !(await has("#stk-up")), "");
  const sim = await api("POST", `/api/spaces/${S}/inventory/simulate`, { store: "M1", product: "LAIT-001" });
  check("Lecteur : simulation refusée par le serveur (403)", sim.status === 403, sim.status);
  await shot("1366-10-lecteur");
  check(`Durée totale de la recette navigateur`, true, `${Math.round((Date.now() - t0) / 1000)} s`);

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
