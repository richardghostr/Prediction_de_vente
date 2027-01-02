// Recette navigateur M06-L01 : reproduction puis vérification des défauts graves UX-01, 02, 03, 04, 07 sur
// l'application RÉELLE, servie par un uvicorn isolé peuplé de données synthétiques (recette M05-L10, rejeu
// technique, aucune mesure scientifique). Edge headless par CDP, sans dépendance npm.
// Seule écriture : le rôle de l'analyste de test est passé à « lecteur » puis rétabli (révocation pendant la
// consultation). Usage :
//   node tests/e2e/recette_m06_l01.mjs <port> <creds.json> <recette_http.json> <dossier captures> <rapport.json> [étiquette]
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [PORT, CREDS, HTTP_RESULT, OUT, REPORT, TAG = "apres"] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9381;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const spaces = JSON.parse(readFileSync(HTTP_RESULT, "utf8")).spaces;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-m06-l01-${process.pid}-${Date.now()}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });

let ws, seq = 0;
const pending = new Map();
const jsErrors = [];
const checks = [];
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
let navN = 0;
async function goto(url) {
  const u = new URL(url); u.search = `r=${++navN}`;
  await send("Page.navigate", { url: u.toString() });
  await sleep(300);
  await waitFor("document.readyState === 'complete' && !document.querySelector('#boot')");
}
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
  await waitFor("!!document.querySelector('#view') && !document.querySelector('#view .skel')", 30000);
  await sleep(600);
}
async function shot(name) {
  await sleep(400);
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT, `${TAG}-${name}.png`), Buffer.from(r.data, "base64"));
}
const text = (sel = "#view") => evaluate(`(document.querySelector(${JSON.stringify(sel)})?.innerText || "")`);
const api = (path) => evaluate(`fetch('/api${path}').then(async (r) => ({ status: r.status, body: r.headers.get('content-type')?.includes('json') ? await r.json() : null }))`);

// Session HTTP séparée (Node) pour l'administrateur : changement de rôle pendant la consultation.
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
  };
  await new Promise((r) => { ws.onopen = r; });
  await send("Page.enable"); await send("Runtime.enable"); await send("Network.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });
  const S = spaces.principal;

  // ---------------- UX-01 : fiche série sans fourchette
  await login("a");
  await view(S, "forecasts");
  const fc = await api(`/spaces/${S}/forecasts?horizon=7`);
  const row = (fc.body?.rows || [])[0];
  if (!row) { check("UX-01 préalable", false, "aucune série"); } else {
    const det = await api(`/spaces/${S}/series?store=${encodeURIComponent(row.store)}&product=${encodeURIComponent(row.product)}&horizon=7`);
    const nBand = (det.body?.forecast || []).filter((r) => r.lo != null && r.hi != null).length;
    await view(S, "forecasts", `?serie=${encodeURIComponent(row.store + "|" + row.product)}`);
    await waitFor("!!document.querySelector('#sd-body .kpis') && !document.querySelector('#sd-body .skel')");
    await sleep(800);
    const t = await text("#sd-body");
    await shot("ux01-fiche-serie");
    if (nBand === 0) {
      check("UX-01 aucune promesse « 8 fois sur 10 » sans fourchette", !/8 fois sur 10/.test(t), `bornes : ${nBand}`);
      check("UX-01 aucune légende « Fourchette 80 % » sans fourchette", !/Fourchette 80 %/.test(t));
      check("UX-01 motif métier affiché", /Fourchette non disponible/.test(t));
    } else {
      check("UX-01 niveau nominal distingué de la couverture observée", /nominal/.test(t) && /(couverture observée|non vérifiée)/.test(t), `bornes : ${nBand}`);
    }
    // ---------------- UX-03 : unités lisibles (fiche et tableau)
    check("UX-03 aucune unité « u. » dans la fiche", !/\d\s*u\.(\s|$)/.test(t));
  }
  await view(S, "forecasts");
  const tf = await text();
  check("UX-03 aucun « piece » brut ni « prévu(e)s » (prévisions)", !/\bpiece\b/.test(tf) && !/prévu\(e\)s/.test(tf));
  await view(S, "dashboard");
  const td = await text();
  check("UX-03 aucun « piece » brut (tableau de bord)", !/\bpiece\b/.test(td));
  // ---------------- UX-04 : une échelle par unité
  const db = await api(`/spaces/${S}/dashboard?horizon=7`);
  const mixed = !!db.body?.kpi?.units_by_unit;
  const charts = await evaluate("document.querySelectorAll('[data-bd-unit]').length");
  const units = new Set((db.body?.by_product?.rows || []).map((r) => r.unit).filter(Boolean));
  check("UX-04 répartition par produit : un graphique par unité", !mixed || (units.size > 1 && charts >= units.size), `mixte : ${mixed}, unités : ${units.size}, graphiques par unité : ${charts}`);
  const moversUnits = (db.body?.movers_up || []).every((r) => !mixed || r.unit != null);
  check("UX-04 variations : unité publiée pour chaque ligne", moversUnits);
  await shot("ux04-tableau-de-bord");

  // ---------------- UX-07 : espace en échec, mode simple
  const failed = "recette-l10-supermarche";
  await view(failed, "dashboard");
  const tx = await text();
  check("UX-07 aucune exception brute en mode simple", !/TrainingAuthorizationRevoked|Traceback|Error:/.test(tx));
  check("UX-07 titre principal h1 dans la vue d'erreur", await evaluate("!!document.querySelector('#view h1')"));
  await shot("ux07-espace-en-echec");

  // ---------------- UX-02 : lecteur
  await login("v");
  for (const v of ["dashboard", "forecasts", "stocks"]) {
    await view(S, v);
    const n = await evaluate("[...document.querySelectorAll('#view a, #view button')].filter((e) => /Exporter/.test(e.textContent) && e.offsetParent).length");
    check(`UX-02 lecteur : aucun bouton d'export visible (${v})`, n === 0, `${n} visible(s)`);
    if (v === "dashboard") await shot("ux02-lecteur-tableau-de-bord");
  }
  const forced = await api(`/spaces/${S}/forecasts.csv?horizon=7`);
  check("UX-02 serveur : export toujours refusé au lecteur (403)", forced.status === 403, `HTTP ${forced.status}`);

  // ---------------- UX-02 : analyste, puis révocation pendant la consultation
  await login("n");
  await view(S, "forecasts");
  const nb = await evaluate("[...document.querySelectorAll('#view a, #view button')].filter((e) => /Exporter/.test(e.textContent) && e.offsetParent).length");
  check("UX-02 analyste : export proposé", nb >= 1, `${nb}`);
  const admin = await adminSession();
  let restored = null;
  if (admin.ok) {
    const orgs = await (await admin.call("GET", "/security/organizations")).json();
    const list = Array.isArray(orgs) ? orgs : orgs.organizations || [];
    let target = null, orgId = null;
    for (const o of list) {
      const id = o.id || o.organization_id;
      const mem = await (await admin.call("GET", `/security/organizations/${id}/members`)).json();
      const m = (Array.isArray(mem) ? mem : mem.members || []).find((x) => x.email === creds.n.email);
      if (m) { target = m; orgId = id; break; }
    }
    if (target) {
      const uid = target.user_id || target.id;
      await admin.call("PATCH", `/security/organizations/${orgId}/members/${uid}`, { role: "viewer" });
      restored = () => admin.call("PATCH", `/security/organizations/${orgId}/members/${uid}`, { role: target.role || "analyst" });
      const before = await evaluate("location.href");
      await evaluate("[...document.querySelectorAll('#view a, #view button')].find((e) => /Exporter/.test(e.textContent) && e.offsetParent)?.click(), true");
      await sleep(2500);
      const after = await evaluate("location.href");
      const body = await evaluate("document.body.innerText");
      check("UX-02 révocation : aucune page JSON brute au clic", after === before && !/\{"detail"/.test(body));
      // Le serveur ferme toutes les sessions d'une personne dont le rôle change (M02) : l'écran de connexion
      // doit l'expliquer ; si la session survivait, le refus 403 doit l'être aussi.
      check("UX-02 révocation : explication compréhensible", /session a pris fin|Action non autorisée|réservé/.test(body),
        body.slice(0, 160).replace(/\s+/g, " "));
      await shot("ux02-revocation");
      await login("n");
      await view(S, "forecasts");
      await sleep(1500);
      const left = await evaluate("[...document.querySelectorAll('#view a, #view button')].filter((e) => /Exporter/.test(e.textContent) && e.offsetParent).length");
      const why = await evaluate("document.querySelector('#view')?.innerText || ''");
      check("UX-02 révocation : après reconnexion, export retiré et motif affiché", left === 0 && /réservé aux rôles analyste ou administrateur/.test(why), `${left} bouton(s)`);
      await shot("ux02-apres-reconnexion");
    } else check("UX-02 révocation (préalable)", false, "analyste introuvable");
  } else check("UX-02 révocation (préalable)", false, "connexion administrateur");
  if (restored) await restored();

  check("aucune erreur JavaScript", jsErrors.length === 0, jsErrors.join(" | ").slice(0, 300));
  writeFileSync(REPORT, JSON.stringify({ tag: TAG, checks, jsErrors }, null, 1));
  const ko = checks.filter((c) => !c.ok).length;
  console.log(`${checks.length - ko}/${checks.length} OK`);
  return ko;
}

main().then((ko) => { edge.kill(); try { rmSync(profile, { recursive: true, force: true }); } catch { /* verrou */ } process.exit(ko ? 1 : 0); },
  (e) => { console.error(e); edge.kill(); process.exit(2); });
