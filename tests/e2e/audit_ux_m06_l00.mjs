// Audit UX/UI M06-L00 : captures de l'application RÉELLE (avant refonte) et mesures automatiques, sur un serveur
// isolé peuplé de données synthétiques (recette M05-L10, rejeu technique). Edge headless piloté par CDP, sans
// dépendance. Ne modifie aucune donnée : lecture seule (aucun import, calcul, entraînement ni décision).
// Usage : node tests/e2e/audit_ux_m06_l00.mjs <port> <creds.json> <recette_http.json> <dossier captures> <mesures.json>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [PORT, CREDS, HTTP_RESULT, OUT, METRICS] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9361;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const spaces = JSON.parse(readFileSync(HTTP_RESULT, "utf8")).spaces;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-audit-m06-${process.pid}-${Date.now()}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });

let ws, seq = 0;
const pending = new Map();
const jsErrors = [];
async function connect() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${DBG}/json/new?about:blank`, { method: "PUT" });
      if (r.ok) return (await r.json()).webSocketDebuggerUrl;
    } catch { /* démarrage */ }
    await sleep(250);
  }
  throw new Error("Edge ne répond pas");
}
function send(method, params = {}) {
  const id = ++seq;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((res, rej) => pending.set(id, { res, rej }));
}
async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
async function waitFor(expr, timeout = 30000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) {
    try { if (await evaluate(expr)) return Date.now() - t0; } catch { /* chargement */ }
    await sleep(100);
  }
  throw new Error(`attente dépassée : ${expr}`);
}
let navN = 0;
async function goto(url) {
  const u = new URL(url); u.search = `r=${++navN}`;
  await send("Page.navigate", { url: u.toString() });
  await sleep(300);
  await waitFor("document.readyState === 'complete' && !document.querySelector('#boot')", 30000);
}
async function login(tag) {
  await send("Network.clearBrowserCookies");
  await goto(`${BASE}/`);
  await waitFor("!!document.querySelector('#auth-form')");
  await evaluate(`(() => { const f = document.querySelector('#auth-form');
    const set = (n, v) => { const i = f.querySelector('[name=' + n + ']'); i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); };
    set('email', ${JSON.stringify(creds[tag].email)}); set('password', ${JSON.stringify(creds[tag].password)});
    f.requestSubmit(); return true; })()`);
  await waitFor("!document.querySelector('#auth-form') && !document.querySelector('#boot')", 30000);
}
const size = (w, h, mobile = false) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile });
const prefs = (mode, theme) => evaluate(`localStorage.setItem('horizon.mode', JSON.stringify('${mode}')), localStorage.setItem('horizon.theme', '${theme}'), true`);

// Mesures automatiques sur la page affichée (heuristiques : elles orientent l'audit, elles ne remplacent pas un test manuel).
const MEASURE = `(() => {
  const vis = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const parse = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(',').map(Number); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const bgOf = (e) => { for (let n = e; n; n = n.parentElement) { const c = parse(getComputedStyle(n).backgroundColor); if (c && c.a > 0.9) return c; } return parse(getComputedStyle(document.body).backgroundColor) || { r: 255, g: 255, b: 255, a: 1 }; };
  const low = []; let texts = 0;
  for (const e of document.querySelectorAll('body *')) {
    if (!vis(e) || e.closest('svg, canvas')) continue;
    const own = [...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 1);
    if (!own) continue;
    texts++;
    const s = getComputedStyle(e); const fg = parse(s.color); if (!fg) continue;
    const bg = bgOf(e); const L1 = lum(fg), L2 = lum(bg); const ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
    const px = parseFloat(s.fontSize); const large = px >= 24 || (px >= 18.66 && +s.fontWeight >= 700);
    if (ratio < (large ? 3 : 4.5) && fg.a > 0.5) low.push({ t: e.textContent.trim().slice(0, 40), ratio: +ratio.toFixed(2), px });
  }
  const inter = [...document.querySelectorAll('button, a[href], input:not([type=hidden]), select, textarea, [role=button], [role=tab]')].filter(vis);
  const small = inter.filter((e) => { const r = e.getBoundingClientRect(); return r.width < 24 || r.height < 24; }).map((e) => (e.innerText || e.getAttribute('aria-label') || e.tagName).trim().slice(0, 30));
  const unnamed = inter.filter((e) => !((e.innerText || '').trim() || e.getAttribute('aria-label') || e.getAttribute('title') || e.labels?.length || e.closest('label') || e.getAttribute('placeholder'))).length;
  const unlabeled = [...document.querySelectorAll('input:not([type=hidden]), select, textarea')].filter((e) => vis(e) && !(e.labels?.length || e.getAttribute('aria-label') || e.getAttribute('aria-labelledby') || e.closest('label'))).length;
  const charts = [...document.querySelectorAll('[_echarts_instance_], canvas')].filter(vis);
  const chartsNamed = charts.filter((c) => { const h = c.closest('[role=img], [aria-label], figure'); return !!h; }).length;
  const de = document.documentElement;
  const wide = [...document.querySelectorAll('body *')].filter((e) => vis(e) && e.getBoundingClientRect().right > de.clientWidth + 1 && !e.closest('.table-wrap, .scroll-x, [style*=overflow]')).length;
  return {
    overflowX: de.scrollWidth - de.clientWidth, pageHeight: de.scrollHeight, dom: document.getElementsByTagName('*').length,
    texts, lowContrast: low.length, lowContrastSample: low.slice(0, 6), interactive: inter.length, smallTargets: small.length,
    smallSample: small.slice(0, 6), unnamed, unlabeled, h1: document.querySelectorAll('h1').length, h2: document.querySelectorAll('h2').length,
    tables: document.querySelectorAll('table').length, tablesWithCaption: document.querySelectorAll('table caption, table[aria-label]').length,
    charts: charts.length, chartsNamed, badges: document.querySelectorAll('.badge').length, cards: document.querySelectorAll('.card').length,
    buttons: document.querySelectorAll('button, .btn').length, wideElements: wide, landmarks: document.querySelectorAll('main, nav, aside, header').length,
    skipLink: !!document.querySelector('a[href^="#"][class*=skip], .skip-link'),
  };
})()`;

const results = [];
let shotN = 0;
async function capture(name, meta = {}, full = false) {
  await sleep(500);
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full });
  const file = `${String(++shotN).padStart(2, "0")}-${name}.png`;
  writeFileSync(join(OUT, file), Buffer.from(r.data, "base64"));
  let m = {};
  try { m = await evaluate(MEASURE); } catch (e) { m = { error: String(e) }; }
  results.push({ file, ...meta, ...m });
  console.log("capture", file);
}
async function view(space, page, extra = "") {
  const t0 = Date.now();
  await goto(`${BASE}/#/${space}/${page}${extra}`);
  await waitFor("document.querySelector('#view')?.dataset.ready === '1'", 90000);
  return Date.now() - t0;
}

// Performance : navigation complète (rechargement) vers chaque vue, 1 366 px, ressources et mémoire du navigateur.
async function perf(space, page, extra = "") {
  await evaluate("performance.clearResourceTimings(), true");
  const ms = await view(space, page, extra);
  await sleep(400);
  const res = await evaluate(`(() => { const e = performance.getEntriesByType('resource'); const nav = performance.getEntriesByType('navigation')[0];
    const api = e.filter((x) => x.name.includes('/api/'));
    return { requests: e.length + 1, api: api.length, apiUnique: new Set(api.map((x) => x.name.replace(/[?&]r=\\d+/, ''))).size,
      kbTransferred: Math.round((e.reduce((s, x) => s + (x.transferSize || 0), 0) + (nav?.transferSize || 0)) / 1024),
      kbDecoded: Math.round(e.reduce((s, x) => s + (x.decodedBodySize || 0), 0) / 1024),
      slowestApiMs: Math.round(Math.max(0, ...api.map((x) => x.duration))), domContentLoadedMs: Math.round(nav?.domContentLoadedEventEnd || 0) }; })()`);
  const pm = await send("Performance.getMetrics");
  const g = (n) => pm.metrics.find((x) => x.name === n)?.value;
  return { page: page + extra, readyMs: ms, ...res, heapMb: +(g("JSHeapUsedSize") / 1048576).toFixed(1), nodes: g("Nodes"), listeners: g("JSEventListeners") };
}

async function keyboard() {
  await evaluate("document.activeElement && document.activeElement.blur(), window.scrollTo(0, 0), true");
  const seen = [];
  for (let i = 0; i < 25; i++) {
    await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
    await send("Input.dispatchKeyEvent", { type: "keyUp", key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
    await sleep(60);
    seen.push(await evaluate(`(() => { const e = document.activeElement; if (!e || e === document.body) return null; const s = getComputedStyle(e);
      const r = e.getBoundingClientRect();
      return { el: e.tagName.toLowerCase() + (e.className && typeof e.className === 'string' ? '.' + e.className.split(' ')[0] : ''),
        text: (e.innerText || e.getAttribute('aria-label') || e.value || '').trim().slice(0, 30),
        visibleFocus: (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0) || s.boxShadow !== 'none',
        inViewport: r.top >= 0 && r.bottom <= innerHeight }; })()`));
  }
  return seen;
}

async function main() {
  ws = new WebSocket(await connect());
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); }
    if (m.method === "Runtime.exceptionThrown") jsErrors.push(m.params.exceptionDetails?.exception?.description?.slice(0, 200));
  };
  await new Promise((r) => { ws.onopen = r; });
  await send("Page.enable"); await send("Runtime.enable"); await send("Network.enable"); await send("Performance.enable");
  const S = spaces.principal;
  const MAIN = ["dashboard", "forecasts", "stocks", "data", "models"];
  const out = { perf: [], keyboard: null, jsErrors };

  // 1. Connexion (déconnecté)
  for (const [w, h] of [[1366, 900], [375, 800]]) {
    await size(w, h, w < 768); await goto(`${BASE}/`); await waitFor("!!document.querySelector('#auth-form')");
    await capture(`connexion-${w}`, { view: "connexion", width: w, role: "anonyme" });
  }
  // 2. Administrateur : vues principales à 5 largeurs, clair, simple
  await size(1366, 900); await login("a"); await prefs("simple", "light");
  for (const w of [320, 375, 768, 1366, 1920]) {
    await size(w, w < 768 ? 800 : 1000, w < 768);
    for (const p of MAIN) { await view(S, p); await capture(`${p}-${w}-clair-simple`, { view: p, width: w, theme: "clair", mode: "simple", role: "org_admin" }); }
  }
  await size(1366, 900);
  // 3. Sous-vues et couches à 1 366 px
  for (const t of ["produits", "suivi", "fournisseurs", "preparation", "imports"]) {
    await view(S, "stocks", `?tab=${t}`); await capture(`stocks-${t}-1366`, { view: `stocks/${t}`, width: 1366, role: "org_admin" });
  }
  // fiche série : premier élément cliquable de la liste des prévisions ; fiche stock : premier produit
  const openFirst = async () => { await evaluate("(document.querySelector('#view tr.click, #view [data-serie], #view tbody tr a') || {click(){}}).click(), true"); await sleep(1800); };
  await view(S, "forecasts"); await openFirst(); await capture("fiche-serie-1366", { view: "fiche série", width: 1366 });
  await size(375, 800, true); await view(S, "forecasts"); await openFirst(); await capture("fiche-serie-375", { view: "fiche série", width: 375 });
  await size(1366, 900);
  await view(S, "stocks", "?tab=produits"); await openFirst(); await capture("fiche-stock-1366", { view: "fiche stock", width: 1366 });
  await view(S, "dashboard");
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "k", code: "KeyK", modifiers: 2, windowsVirtualKeyCode: 75 });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: "k", code: "KeyK", modifiers: 2, windowsVirtualKeyCode: 75 });
  await sleep(600); await capture("palette-commandes-1366", { view: "palette", width: 1366 });
  await view(S, "dashboard"); await evaluate("document.querySelector('[data-action=shortcuts]')?.click(), true"); await sleep(500);
  await capture("raccourcis-1366", { view: "raccourcis", width: 1366 });
  await view(S, "dashboard"); await evaluate("document.querySelector('[data-action=manage-members]')?.click(), true"); await sleep(1200);
  await capture("membres-1366", { view: "membres", width: 1366 });
  await view(S, "dashboard"); await evaluate("document.querySelector('[data-action=new-space]')?.click(), true"); await sleep(600);
  await capture("nouvel-espace-1366", { view: "nouvel espace", width: 1366 });
  // 4. Mode expert
  await prefs("expert", "light");
  for (const p of ["dashboard", "forecasts", "models", "stocks"]) { await view(S, p); await capture(`${p}-1366-clair-expert`, { view: p, width: 1366, mode: "expert" }); }
  await size(375, 800, true); await view(S, "models"); await capture("models-375-clair-expert", { view: "models", width: 375, mode: "expert" });
  // 5. Thème sombre
  await prefs("simple", "dark"); await size(1366, 900);
  for (const p of ["dashboard", "forecasts", "stocks", "models", "data"]) { await view(S, p); await capture(`${p}-1366-sombre-simple`, { view: p, width: 1366, theme: "sombre" }); }
  await size(375, 800, true); await view(S, "dashboard"); await capture("dashboard-375-sombre-simple", { view: "dashboard", width: 375, theme: "sombre" });
  await prefs("simple", "light"); await size(1366, 900);
  // 6. États vides / espaces particuliers
  await view(spaces.sans_inventaire, "stocks"); await capture("stocks-sans-inventaire-1366", { view: "stocks vide", width: 1366 });
  const others = await evaluate("fetch('/api/spaces').then(r => r.json()).then(d => (d.spaces || d).map(s => s.id))");
  const empty = others.find((id) => ![S, spaces.sans_inventaire, spaces.org_b].includes(id) && !String(id).startsWith("demo"));
  if (empty) { await view(empty, "dashboard"); await capture("dashboard-espace-incomplet-1366", { view: "espace sans modèle", width: 1366 }); await view(empty, "forecasts"); await capture("forecasts-espace-incomplet-1366", { view: "prévisions sans modèle", width: 1366 }); }
  // 7. Performance (1 366 px, rechargement complet par vue)
  for (const p of MAIN) out.perf.push(await perf(S, p));
  for (const t of ["produits", "suivi"]) out.perf.push(await perf(S, "stocks", `?tab=${t}`));
  // navigation interne sans rechargement (changement de vue par le menu)
  await view(S, "dashboard");
  for (const p of ["forecasts", "stocks", "models", "data", "dashboard"]) {
    const t0 = Date.now();
    await evaluate(`location.hash = '#/${S}/${p}', true`);
    await waitFor(`document.querySelector('#view')?.dataset.ready === '1' && location.hash.includes('/${p}')`, 60000);
    out.perf.push({ page: `${p} (navigation interne)`, readyMs: Date.now() - t0 });
  }
  // 8. Clavier (tableau de bord, 1 366 px)
  await view(S, "dashboard"); out.keyboard = await keyboard();
  // 9. Rôles : lecteur et analyste
  for (const tag of ["v", "n"]) {
    const role = tag === "v" ? "lecteur" : "analyste";
    await login(tag); await prefs("simple", "light");
    for (const p of ["dashboard", "data", "stocks", "models"]) { await view(S, p); await capture(`${p}-1366-${role}`, { view: p, width: 1366, role }); }
  }
  await login("b"); await prefs("simple", "light"); await view(spaces.org_b, "dashboard");
  await capture("dashboard-1366-organisation-b", { view: "dashboard", width: 1366, role: "org_admin B" });
  out.captures = results;
  writeFileSync(METRICS, JSON.stringify(out, null, 1));
}

try { await main(); } catch (e) { console.error("ÉCHEC", e); process.exitCode = 1; writeFileSync(METRICS, JSON.stringify({ error: String(e), captures: results, jsErrors }, null, 1)); }
finally {
  try { ws?.close(); } catch { /* fermé */ }
  edge.kill();
  await sleep(800);
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* verrou Edge */ }
}
