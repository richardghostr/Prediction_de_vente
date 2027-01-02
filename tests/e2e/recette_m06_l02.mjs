// Recette navigateur M06-L02 : coque Horizon Pilotage, navigation par univers, contexte partagé et isolation
// (UX-08, 09, 14, 17, 19, 20, 25, 28 ; V-ISO-02) sur l'application RÉELLE servie par un uvicorn isolé (données
// synthétiques, jamais le port 8000). Edge headless par CDP, sans dépendance npm. Écritures : rôle d'un compte de
// test passé à « lecteur » puis rétabli. Usage :
//   node tests/e2e/recette_m06_l02.mjs <port> <creds.json> <dossier captures> <rapport.json>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [PORT, CREDS, OUT, REPORT] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9382;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2";        // organisation A, 2 magasins, modèle entraîné
const NET = "recette-l02-reseau-de-40-magasins"; // organisation A, 40 magasins, sans modèle
const B = "recette-l10-org-b";                 // organisation B (lecteur)
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-m06-l02-${process.pid}-${Date.now()}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });

let ws, seq = 0;
const pending = new Map();
const jsErrors = [];
const checks = [];
const measures = {};
const paused = [];
const check = (id, ok, detail = "") => { checks.push({ id, ok: !!ok, detail }); console.log(`${ok ? "OK " : "KO "} ${id}${detail ? " — " + detail : ""}`); };

async function connect() {
  for (let i = 0; i < 60; i++) {
    try { const r = await fetch(`http://127.0.0.1:${DBG}/json/new?about:blank`, { method: "PUT" }); if (r.ok) return (await r.json()).webSocketDebuggerUrl; } catch { /* démarrage */ }
    await sleep(250);
  }
  throw new Error("Edge ne répond pas");
}
function send(method, params = {}) { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise((res, rej) => pending.set(id, { res, rej })); }
async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
async function waitFor(expr, timeout = 30000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeout) { try { if (await evaluate(expr)) return true; } catch { /* chargement */ } await sleep(100); }
  return false;
}
const settled = () => waitFor("!!document.querySelector('#view') && !document.querySelector('#view .skel') && !document.querySelector('#boot')", 30000);
let navN = 0;
async function goto(url) {
  const u = new URL(url); u.search = `r=${++navN}`;
  await send("Page.navigate", { url: u.toString() });
  await sleep(300);
  await waitFor("document.readyState === 'complete' && !document.querySelector('#boot')");
}
async function hash(h) { await evaluate(`(location.hash = ${JSON.stringify(h)}, true)`); await sleep(250); await settled(); await sleep(300); }
async function login(tag) {
  await send("Network.clearBrowserCookies");
  await goto(`${BASE}/`);
  await waitFor("!!document.querySelector('#auth-form')");
  await evaluate(`(() => { const f = document.querySelector('#auth-form');
    const set = (n, v) => { const i = f.querySelector('[name=' + n + ']'); i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); };
    set('email', ${JSON.stringify(creds[tag].email)}); set('password', ${JSON.stringify(creds[tag].password)});
    f.requestSubmit(); return true; })()`);
  await waitFor("!document.querySelector('#auth-form') && !document.querySelector('#boot')");
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('simple')), localStorage.setItem('horizon.theme', 'light'), true");
}
async function view(space, v, params = "") {
  await goto(`${BASE}/#/${encodeURIComponent(space)}/${v}${params}`);
  await settled();
  await sleep(500);
}
async function size(width, height, scale = 1) {
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: width < 800 });
  await sleep(350);
}
async function shot(name) {
  await sleep(350);
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT, `${name}.png`), Buffer.from(r.data, "base64"));
}
async function key(k, code, extra = {}) {
  const base = { key: k, code, windowsVirtualKeyCode: extra.vk || k.toUpperCase().charCodeAt(0), ...extra };
  await send("Input.dispatchKeyEvent", { type: "keyDown", ...base, text: extra.text });
  await send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
  await sleep(150);
}
const tab = () => key("Tab", "Tab", { vk: 9 });
const loc = () => evaluate("location.hash");
const text = (sel = "#view") => evaluate(`(document.querySelector(${JSON.stringify(sel)})?.innerText || "")`);
const visible = (sel) => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false;
  const r = e.getBoundingClientRect(), cs = getComputedStyle(e); return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none' && r.right > 0 && r.left < innerWidth; })()`);
const overflow = () => evaluate("document.documentElement.scrollWidth - innerWidth");
const click = (sel) => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; e.click(); return true; })()`);
async function theme(t) { await evaluate(`(document.documentElement.dataset.theme = ${JSON.stringify(t)}, localStorage.setItem('horizon.theme', ${JSON.stringify(t)}), true)`); await sleep(200); }

// Contraste WCAG d'un texte sur son fond (couleurs calculées, fond opaque le plus proche).
const CONTRAST = `(sel) => { const e = document.querySelector(sel); if (!e) return null;
  const rgb = (s) => (s.match(/[\\d.]+/g) || []).map(Number);
  const lum = ([r, g, b]) => { const f = (c) => { c /= 255; return c <= .03928 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4; }; return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
  let n = e, bg = null; while (n) { const cs = getComputedStyle(n); const c = rgb(cs.backgroundColor);
    if (c.length >= 3 && (c[3] === undefined || c[3] > .9)) { bg = c; break; }
    if (cs.backgroundImage && cs.backgroundImage.includes('gradient')) { bg = rgb(cs.backgroundImage.match(/rgba?\\([^)]*\\)/)[0]); break; }
    n = n.parentElement; }
  bg = bg || [255, 255, 255]; const fg = rgb(getComputedStyle(e).color);
  const a = lum(fg), b = lum(bg); return Math.round((Math.max(a, b) + .05) / (Math.min(a, b) + .05) * 100) / 100; }`;
const contrast = (sel) => evaluate(`(${CONTRAST})(${JSON.stringify(sel)})`);

// Écouteurs `job` du document (UX-28) et tas après ramasse-miettes.
async function docListeners() {
  const { result } = await send("Runtime.evaluate", { expression: "document" });
  const { listeners } = await send("DOMDebugger.getEventListeners", { objectId: result.objectId });
  return { job: listeners.filter((l) => l.type === "job").length, all: listeners.length };
}
async function heap() { await send("HeapProfiler.collectGarbage"); await sleep(200); return (await send("Runtime.getHeapUsage")).usedSize; }

// Admin dans une session Node séparée (changement de rôle pendant la consultation).
async function adminSession() {
  const r = await fetch(`${BASE}/api/auth/login`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email: creds.a.email, password: creds.a.password }) });
  const cookies = (r.headers.getSetCookie?.() || []).map((c) => c.split(";")[0]);
  const csrf = decodeURIComponent((cookies.find((c) => c.startsWith("horizon_csrf=")) || "=").split("=")[1] || "");
  const call = (method, path, body) => fetch(`${BASE}/api${path}`, { method, headers: { Cookie: cookies.join("; "),
    "Content-Type": "application/json", ...(method === "GET" ? {} : { "X-CSRF-Token": csrf }) }, body: body ? JSON.stringify(body) : undefined });
  return { ok: r.ok, call };
}

async function main() {
  ws = new WebSocket(await connect());
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); }
    if (m.method === "Runtime.exceptionThrown") jsErrors.push(m.params.exceptionDetails?.exception?.description?.slice(0, 200));
    if (m.method === "Fetch.requestPaused") paused.push(m.params);
  };
  await new Promise((r) => { ws.onopen = r; });
  await send("Page.enable"); await send("Runtime.enable"); await send("Network.enable"); await send("DOM.enable");
  await size(1366, 900);

  // ================= Structure et noms (UX-08, 14, 17, 19)
  await login("a");
  await view(S, "dashboard");
  const labels = await evaluate("[...document.querySelectorAll('#sidebar .nav-label')].map((e) => e.textContent.trim())");
  check("4 univers + administration + périmètre", ["Piloter", "Prévoir", "Approvisionner", "Données et modèles", "Administration", "Périmètre"].every((l) => labels.includes(l)), labels.join(", "));
  const names = await evaluate("[...document.querySelectorAll('#sidebar a.nav-link')].map((e) => e.textContent.trim())");
  check("UX-08 un seul nom « Fiabilité des modèles », noms uniques", names.includes("Fiabilité des modèles") && !names.includes("Modèles") && new Set(names).size === names.length, `${names.length} rubriques`);
  check("rubrique active signalée (aria-current)", await evaluate("document.querySelector('#sidebar [aria-current=page]')?.dataset.nav === 'synthese'"));
  const spaceTitle = await evaluate("document.querySelector('#space-btn')?.title || ''");
  check("UX-17 nom complet de l'espace et organisation", /Espace : .+ — Synthetic L03 Org A/.test(spaceTitle) && /Synthetic L03 Org A/.test(await text(".crumb")), spaceTitle);
  check("symbole SVG dans la marque", await evaluate("!!document.querySelector('#sidebar .brand svg.brand-symbol')"));
  check("police Inter locale chargée", await evaluate("document.fonts.ready.then(() => document.fonts.check('14px Inter'))"));
  await shot("01-synthese-1366-clair");

  // Lien d'évitement (UX-14) et clavier
  await evaluate("(document.activeElement?.blur(), window.scrollTo(0, 0), document.body.focus(), true)");
  await goto(`${BASE}/#/${S}/dashboard`); await settled();
  await tab();
  const first = await evaluate("document.activeElement?.className || ''");
  check("UX-14 premier arrêt clavier = « Aller au contenu »", /skip-link/.test(first), first);
  check("UX-14 lien d'évitement visible au focus", await visible(".skip-link"));
  await shot("02-lien-evitement");
  await key("Enter", "Enter", { vk: 13, text: "\r" });
  await sleep(200);
  check("UX-14 le focus passe au contenu", await evaluate("document.activeElement?.id === 'view'"));
  const ring = await evaluate("(() => { const a = document.querySelector('#sidebar a.nav-link'); a.focus(); const cs = getComputedStyle(a); return cs.outlineStyle + ' ' + cs.outlineWidth; })()");
  check("focus visible dans la barre latérale", /solid 2px/.test(ring), ring);
  await evaluate("document.activeElement.blur(), true");

  // Raccourcis générés (UX-19) et historique
  await key("2", "Digit2", { vk: 50, text: "2" }); await settled(); await sleep(300);
  check("UX-19 touche 2 → Prévisions", /\/forecasts/.test(await loc()), await loc());
  await key("3", "Digit3", { vk: 51, text: "3" }); await settled(); await sleep(300);
  check("UX-19 touche 3 → Approvisionner", /\/stocks/.test(await loc()), await loc());
  await evaluate("history.back(), true"); await sleep(400); await settled();
  check("retour navigateur → Prévisions", /\/forecasts/.test(await loc()));
  await evaluate("history.back(), true"); await sleep(400); await settled();
  check("retour navigateur → Synthèse", /\/dashboard/.test(await loc()));
  await key("?", "Slash", { vk: 191, text: "?", modifiers: 8 });
  await sleep(300);
  const sc = await text(".modal");
  check("UX-19 aide des raccourcis générée (kbd 1 à 4)", ["Piloter", "Prévoir", "Approvisionner", "Données et modèles"].every((u) => sc.includes(u)) && await evaluate("document.querySelectorAll('.modal kbd, .modal .kbd').length >= 4"), sc.slice(0, 120).replace(/\s+/g, " "));
  await shot("03-raccourcis");
  await key("Escape", "Escape", { vk: 27 });

  // Bascule simple / expert (UX-25)
  const before = await evaluate("[...document.querySelectorAll('#sidebar a.nav-link')].map((e) => e.textContent.trim()).join('|')");
  await click(".topbar [data-mode=expert]"); await sleep(600);
  const toast = await text("#toasts");
  const afterNames = await evaluate("[...document.querySelectorAll('#sidebar a.nav-link')].map((e) => e.textContent.trim()).join('|')");
  check("UX-25 message à la bascule et mêmes rubriques", /Mêmes pages et mêmes noms/.test(toast) && before === afterNames, toast.slice(0, 100));
  await click(".topbar [data-mode=simple]"); await sleep(400);

  // ================= Anciens liens (UX-09) et paramètres invalides
  await view(S, "forecasts", "?fill=1");
  check("UX-09 ancien lien forecasts?fill → Compléter un fichier", /\/fill(\?|$)/.test(await loc()) && /Compléter un fichier/.test(await text()), await loc());
  await view(S, "data", "?plan=1");
  check("UX-09 ancien lien data?plan → Événements à venir", /\/events(\?|$)/.test(await loc()) && /Événements à venir/.test(await text()), await loc());
  check("UX-09 Événements à venir rangé sous Prévoir", await evaluate("document.querySelector('#sidebar [aria-current=page]')?.closest('.nav-group')?.querySelector('.nav-label')?.textContent === 'Prévoir'"));
  await view(S, "stocks", "?tab=fournisseurs");
  check("ancien lien d'onglet Stocks conservé", await evaluate("document.querySelector('#sidebar [aria-current=page]')?.dataset.nav === 'fournisseurs'"));
  await view(S, "forecasts", "?store=INCONNU-XYZ");
  await sleep(600);
  const n1 = await text("#scopebar");
  check("magasin inconnu : retiré de l'URL et signalé sans recopie", !/store=/.test(await loc()) && /n'existe pas/.test(n1) && !n1.includes("INCONNU-XYZ"), n1.slice(0, 140).replace(/\s+/g, " "));
  await shot("04-parametre-invalide");
  await goto(`${BASE}/#/${S}/forecasts?Bad%20Key=%3Cscript%3Ealert(1)%3C%2Fscript%3E&page=%00`); await settled(); await sleep(400);
  const n2 = await evaluate("document.body.innerHTML");
  check("paramètres invalides écartés, aucun HTML injecté", !/<script>alert/.test(n2) && !/Bad/.test(await loc()), await loc());
  await view(S, "inconnue");
  check("vue inconnue → Synthèse avec avis", /\/dashboard/.test(await loc()) && /n'existe pas|introuvable|inconnue/i.test(await text("#scopebar")), await loc());
  await view(S, "dashboard", "?x=%E0%A4%A");
  check("URL mal encodée : aucune erreur JavaScript", jsErrors.length === 0, jsErrors.join(" | ").slice(0, 200));

  // ================= Périmètre magasin (UX-20)
  await view(S, "forecasts");
  await click("#sidebar .scope-opt[data-store='M2']"); await sleep(300); await settled(); await sleep(300);
  check("sélection du magasin → URL partagée", /store=M2/.test(await loc()), await loc());
  check("Prévisions : filtre appliqué, aucun avertissement", !(await evaluate("!!document.querySelector('#scopebar .scope-warn[role=note]')")));
  const rows = await evaluate("[...document.querySelectorAll('#view tbody tr')].map((r) => r.innerText).join('\\n')");
  check("Prévisions : aucune ligne d'un autre magasin", !/\bM1\b/.test(rows), `${rows.split("\n").length} lignes`);
  await shot("05-previsions-magasin");
  await click("#sidebar a.nav-link[data-nav=synthese]"); await settled(); await sleep(300);
  check("magasin conservé en changeant de rubrique", /store=M2/.test(await loc()));
  const warn = await text("#scopebar");
  check("Synthèse globale : avertissement explicite (filtre non appliqué)", /ne s'applique pas ici/.test(warn), warn.slice(0, 160).replace(/\s+/g, " "));
  await shot("06-synthese-filtre-non-applique");
  await send("Page.reload"); await sleep(500); await settled(); await sleep(400);
  check("rechargement : magasin conservé", /store=M2/.test(await loc()) && await evaluate("document.querySelector('#sidebar .scope-opt[data-store=M2]')?.getAttribute('aria-pressed') === 'true'"));
  await click("#sidebar .scope-opt[data-store='']"); await sleep(300); await settled();
  check("« Tout le réseau » retire le filtre", !/store=/.test(await loc()));

  // Réseau de 40 magasins : recherche, liste bornée
  await view(NET, "dashboard");
  const nOpt = await evaluate("document.querySelectorAll('#sidebar .scope-opt').length");
  check("liste bornée (aucune liste illimitée)", nOpt <= 7, `${nOpt} options pour 40 magasins`);
  check("recherche proposée au-delà de 6 magasins", await evaluate("!!document.querySelector('#sidebar [data-scope-q]')"));
  await evaluate("(() => { const i = document.querySelector('#sidebar [data-scope-q]'); i.focus(); i.value = 'R3'; i.dispatchEvent(new Event('input', {bubbles: true})); return true; })()");
  await sleep(300);
  const found = await evaluate("[...document.querySelectorAll('#sidebar .scope-opt')].map((e) => e.dataset.store)");
  check("recherche : résultats filtrés, focus conservé", found.length > 0 && found.every((c) => c.includes("R3")) && await evaluate("document.activeElement?.matches('[data-scope-q]')"), found.join(","));
  await shot("07-reseau-recherche");
  await click("#sidebar .scope-opt[data-store='R34']"); await sleep(300); await settled(); await sleep(300);
  await click("#sidebar .scope-opt[data-store='']"); await sleep(300); await settled(); await sleep(300);
  const top = await evaluate("[...document.querySelectorAll('#sidebar .scope-opt')].map((e) => e.dataset.store).slice(0, 2)");
  check("magasin récent proposé en tête", top[0] === "" && top[1] === "R34", top.join(","));

  // Menu des espaces long (UX-17)
  await click("#space-btn"); await sleep(300);
  check("menu des espaces : recherche au-delà de 8", await evaluate("!!document.querySelector('#space-q')"));
  const nSp = await evaluate("document.querySelectorAll('#space-items [data-space]').length");
  check("menu des espaces borné", nSp <= 11, `${nSp} entrées`);
  await shot("08-menu-espaces");
  await key("Escape", "Escape", { vk: 27 });

  // ================= Réponse tardive de l'espace précédent (même après réouverture rapide)
  // Page neuve (cache d'API vide) : la première lecture des prévisions de A est retenue par le navigateur.
  await send("Fetch.enable", { patterns: [{ urlPattern: `*/api/spaces/${S}/forecasts*`, requestStage: "Request" }] });
  paused.length = 0;
  await send("Page.navigate", { url: `${BASE}/?r=${++navN}#/${S}/forecasts?q=tardif` });
  for (let i = 0; i < 100 && !paused.length; i++) await sleep(100);
  const late1 = paused.shift();
  await evaluate(`(location.hash = '#/${B}/dashboard', true)`); await sleep(300);
  await evaluate(`(location.hash = '#/${S}/forecasts?q=autre', true)`);
  for (let i = 0; i < 30 && !paused.length; i++) await sleep(100);
  const late2 = paused.shift();
  if (late1) await send("Fetch.continueRequest", { requestId: late1.requestId }).catch(() => {});
  await sleep(1200);
  const stillLoading = await evaluate("!!document.querySelector('#view .skel') || /Chargement/.test(document.querySelector('#view')?.innerText || '')");
  check("réponse tardive ignorée après réouverture rapide", !!late1 && !!late2 && stillLoading && /q=autre/.test(await loc()), `pause1 ${!!late1}, pause2 ${!!late2}, attente ${stillLoading}`);
  if (late2) await send("Fetch.continueRequest", { requestId: late2.requestId }).catch(() => {});
  for (const p of paused.splice(0)) await send("Fetch.continueRequest", { requestId: p.requestId }).catch(() => {});
  await send("Fetch.disable");
  await settled(); await sleep(400);
  check("vue finale cohérente avec la dernière demande", /q=autre/.test(await loc()) && !(await evaluate("!!document.querySelector('#view .skel')")));

  // ================= V-ISO-02 : changement d'organisation dans le même onglet
  await view(S, "forecasts", "?store=M2");
  await evaluate("document.querySelector('#sidebar .scope-opt[data-store=M2]') && true");
  await click("#space-btn"); await sleep(250);
  await evaluate("(() => { const i = document.querySelector('#space-q'); i.value = 'Org B'; i.dispatchEvent(new Event('input', {bubbles: true})); return true; })()");
  await sleep(250);
  check("menu des espaces : recherche par organisation", await evaluate(`!!document.querySelector("#space-items [data-space='${B}']")`));
  await click(`#space-items [data-space='${B}']`); await sleep(400); await settled(); await sleep(500);
  const h = await loc();
  const crumb = await text(".crumb");
  const scope = await text("#scopebar");
  const viewTxt = await text();
  check("V-ISO-02 contexte remis à zéro (aucun magasin hérité)", h.startsWith(`#/${B}/`) && !/store=/.test(h), h);
  check("V-ISO-02 organisation B affichée", /Synthetic L03 Org B/.test(crumb), crumb.replace(/\s+/g, " "));
  check("V-ISO-02 aucune donnée résiduelle de l'espace A", !/Supermarché|supermarche-2|M2/.test(viewTxt + scope) && !(await evaluate("!!document.querySelector('.drawer.open, .modal')")), scope.slice(0, 80));
  check("V-ISO-02 rôle de l'organisation B (lecteur) appliqué", /Lecteur · Synthetic L03 Org B/.test(await text(".ident")));
  await shot("09-organisation-b");
  const iso = await evaluate(`fetch('/api/spaces/${S}/forecasts?horizon=7', {credentials: 'same-origin'}).then((r) => r.status)`);
  check("serveur souverain : droits vérifiés par espace", iso === 200, `lecture A : HTTP ${iso}`);
  const forb = await evaluate(`fetch('/api/spaces/${B}/forecasts.csv?horizon=7').then((r) => r.status)`);
  check("serveur souverain : export refusé au lecteur de B", forb === 403, `HTTP ${forb}`);

  // ================= UX-28 : écouteurs et tas sur allers-retours
  await view(S, "dashboard");
  const l0 = await docListeners(), h0 = await heap();
  for (let i = 0; i < 15; i++) { await hash(`#/${S}/models`); await hash(`#/${S}/dashboard`); }
  const l1 = await docListeners(), h1 = await heap();
  measures.listeners = { avant: l0, apres: l1, allers_retours: 15 };
  measures.heap_mo = { avant: +(h0 / 1048576).toFixed(1), apres: +(h1 / 1048576).toFixed(1) };
  check("UX-28 écouteurs `job` stables après 15 allers-retours", l1.job <= l0.job + 1 && l1.all <= l0.all + 2, JSON.stringify(measures.listeners));
  check("UX-28 tas stable (< +15 Mo après GC)", h1 - h0 < 15 * 1048576, JSON.stringify(measures.heap_mo));

  // ================= Largeurs, thèmes, zoom
  for (const [w, hgt] of [[320, 640], [390, 844], [768, 1024], [1366, 900], [1920, 1080]]) {
    for (const t of ["light", "dark"]) {
      await size(w, hgt); await theme(t);
      await view(S, "forecasts", "?store=M2");
      const ov = await overflow();
      const compactUi = w <= 1080;
      const ok = compactUi
        ? await visible("#unibar") && await visible(".menu-toggle") && !(await visible("#sidebar")) && await visible(".scope-btn")
        : await visible("#sidebar") && !(await visible("#unibar")) && !(await visible(".scope-btn")) && await visible(".scope-val");
      check(`${w}px ${t} : disposition ${compactUi ? "compacte" : "barre latérale"}, aucun débordement`, ok && ov <= 0, `débordement ${ov}px`);
      const c1 = await contrast(compactUi ? "#unibar a.on" : "#sidebar a.nav-link.active");
      const c2 = await contrast(compactUi ? "#unibar a:not(.on)" : "#sidebar .nav-label");
      check(`${w}px ${t} : contraste navigation ≥ 4,5`, c1 >= 4.5 && c2 >= 4.5, `${c1} / ${c2}`);
      await shot(`10-previsions-${w}-${t}`);
      if (compactUi) {
        await click(".menu-toggle"); await sleep(400);
        const all = await evaluate("document.querySelectorAll('#sidebar a.nav-link').length");
        const inDrawer = await visible("#sidebar") && await evaluate("document.activeElement?.closest('#sidebar') !== null");
        check(`${w}px ${t} : tiroir avec toutes les rubriques, focus dedans`, inDrawer && all === names.length, `${all} rubriques`);
        check(`${w}px ${t} : périmètre non dupliqué dans le tiroir`, !(await visible("#sidebar .scope-side")));
        await shot(`11-tiroir-${w}-${t}`);
        await key("Escape", "Escape", { vk: 27 }); await sleep(300);
        check(`${w}px ${t} : Échap ferme le tiroir et rend le focus`, !(await visible("#sidebar")) && await evaluate("document.activeElement?.classList.contains('menu-toggle')"));
        await click(".scope-btn"); await sleep(300);
        check(`${w}px ${t} : sélecteur de magasin compact (une seule sélection)`, await visible("#scope-pop") && await evaluate("document.querySelectorAll('#scope-pop .scope-opt[aria-pressed=true]').length === 1"));
        await shot(`12-perimetre-${w}-${t}`);
        await key("Escape", "Escape", { vk: 27 });
      }
    }
  }
  // Zoom 200 % sur 1366 px (largeur CSS 683 px) et 400 % (largeur 341 px)
  await theme("light");
  for (const z of [2, 4]) {
    await size(Math.round(1366 / z), Math.round(900 / z), z);
    await view(S, "dashboard");
    check(`zoom ${z * 100} % : navigation compacte utilisable, aucun débordement`, await visible("#unibar") && await overflow() <= 0, `débordement ${await overflow()}px`);
    await shot(`13-zoom-${z * 100}`);
  }
  await size(1366, 900);

  // ================= Changement de rôle (session fermée, puis droits appliqués)
  await login("n");
  await view(S, "events");
  check("analyste : édition des événements proposée", !/Consultation seulement/.test(await text()));
  const admin = await adminSession();
  let restore = null;
  if (admin.ok) {
    const mem = await (await admin.call("GET", `/security/organizations/${creds.a.org}/members`)).json();
    const m = (Array.isArray(mem) ? mem : mem.members || []).find((x) => x.email === creds.n.email);
    if (m) {
      const uid = m.user_id || m.id;
      await admin.call("PATCH", `/security/organizations/${creds.a.org}/members/${uid}`, { role: "viewer" });
      restore = () => admin.call("PATCH", `/security/organizations/${creds.a.org}/members/${uid}`, { role: m.role || "analyst" });
      // Lecture non mise en cache : le serveur refuse la session close (M02), l'écran de connexion l'explique.
      await click("#sidebar a.nav-link[data-nav=suivi]");
      await waitFor("!!document.querySelector('#auth-form')", 10000);
      const msg = await evaluate("document.querySelector('.auth-panel')?.innerText || ''");
      check("changement de rôle : session close, retour à la connexion expliqué", /session/i.test(msg), msg.slice(0, 160).replace(/\s+/g, " "));
      await shot("14a-session-close");
      await login("n");
      await view(S, "events");
      check("après reconnexion en lecteur : événements en consultation seulement", /Consultation seulement/.test(await text()));
      check("après reconnexion en lecteur : aucun lien de modification des données", !/Promotions et prix annoncés/.test(await (async () => { await view(S, "data"); return text(); })()));
      await shot("14b-lecteur-evenements");
    } else check("changement de rôle (préalable)", false, "analyste introuvable");
  } else check("changement de rôle (préalable)", false, "connexion administrateur");
  if (restore) await restore();

  // ================= Déconnexion : purge et retour arrière
  await login("a");
  await view(NET, "dashboard");
  await click("#sidebar .scope-opt[data-store='R05']"); await sleep(300); await settled();
  check("récents en session avant déconnexion", await evaluate("Object.keys(sessionStorage).some((k) => k.startsWith('horizon.recent.'))"));
  await click("[data-action=logout]"); await sleep(1200);
  await waitFor("!!document.querySelector('#auth-form')", 10000);
  check("déconnexion : récents purgés", await evaluate("!Object.keys(sessionStorage).some((k) => k.startsWith('horizon.recent.'))"));
  await evaluate("history.back(), true"); await sleep(1200);
  check("déconnexion : le retour arrière n'affiche aucune donnée", await evaluate("!!document.querySelector('#auth-form') && !document.querySelector('#view')"));
  await shot("15-apres-deconnexion");

  check("aucune erreur JavaScript", jsErrors.length === 0, jsErrors.join(" | ").slice(0, 300));
  writeFileSync(REPORT, JSON.stringify({ checks, measures, jsErrors }, null, 1));
  const ko = checks.filter((c) => !c.ok).length;
  console.log(`\n${checks.length - ko}/${checks.length} contrôles réussis`);
  return ko;
}

let code = 1;
try { code = await main() ? 1 : 0; } catch (e) { console.error(e); } finally {
  try { ws?.close(); } catch { /* */ }
  edge.kill();
  await sleep(800);
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* profil verrouillé : laissé au système */ }
}
process.exit(code);
