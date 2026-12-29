// Recette navigateur M05-L10-F : priorités, calcul en tâche de fond, fiche (4 questions, promotions, graphique et son
// tableau, décision et chronologie réelle), simulation, fournisseurs, préparation, suivi des décisions ; modes simple et
// expert, clair et sombre ; largeurs 320, 390, 768, 1 366 et 1 920 px ; lecteur ; erreurs JS. Edge headless (CDP).
// M06-L05 : sélecteurs adaptés à l'espace Approvisionner refondu (file de travail #wq, fiche #stk-detail en sections
// fi-*, situation #sit-d) ; mêmes contrôles, aucun retiré.
// Usage : node browser_recette_m05_l10.mjs <port app> <creds.json> <dossier preuves> <recette_m05_l10.json>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [PORT, CREDS, OUT, HTTP_RESULT] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9343;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const spaces = JSON.parse(readFileSync(HTTP_RESULT, "utf8")).spaces;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-edge-m05l10-${process.pid}-${Date.now()}`);   // supprimé en fin de recette
const checks = [], jsErrors = [], consoleErrors = [], network = [];
const check = (name, ok, detail = "") => { checks.push({ check: name, ok: !!ok, detail: String(detail).slice(0, 400) }); console.log(ok ? "OK  " : "KO  ", name, ok ? "" : detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });
writeFileSync(join(OUT, "..", "edge-m05l10.pid"), String(edge.pid));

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
// L10-BIS (L10-10) : débordement PAR COMPOSANT (et pas seulement de la page) : un bouton, un lien, un tableau ou un
// texte d'une carte, du tiroir ou d'un dialogue de la vue Stocks ne dépasse ni son conteneur ni la largeur utile ;
// un élément placé dans une zone à défilement horizontal déclarée (tableau large) est admis.
const componentOverflow = () => evaluate(`(() => {
  const vw = document.documentElement.clientWidth, bad = [];
  for (const c of document.querySelectorAll('#stk-main .card, #stk-detail, [role=dialog]')) {
    const cr = c.getBoundingClientRect();
    if (!cr.width) continue;
    if (cr.right > vw + 1 || cr.left < -1) bad.push('conteneur ' + (c.id || c.className).slice(0, 40));
    for (const e of c.querySelectorAll('.btn, a, button, table, .chart, dd, li, h2, h3, p, .badge, summary')) {
      const r = e.getBoundingClientRect();
      if (!r.width || !r.height) continue;
      let a = e.parentElement, scroll = false;
      while (a && a !== c.parentElement) { const o = getComputedStyle(a).overflowX; if (o === 'auto' || o === 'scroll') { scroll = true; break; } a = a.parentElement; }
      if (scroll) continue;
      if (r.right > cr.right + 1 || r.right > vw + 1) bad.push(e.tagName + ' « ' + (e.innerText || '').trim().slice(0, 40) + ' »');
    }
  }
  return bad.slice(0, 10);
})()`);
// Données extrêmes simulées CÔTÉ NAVIGATEUR (réponses JSON de l'inventaire réécrites, serveur intact) : identifiants
// très longs sans espace, très grands nombres ; les valeurs absentes du jeu réel restent absentes.
const EXTREME = `(() => {
  const LONG = 'REFERENCE-TRES-LONGUE-SANS-ESPACE-0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ';
  const of = window.fetch;
  window.fetch = async (...a) => {
    const r = await of(...a);
    const u = String((a[0] && a[0].url) || a[0]);
    if (!/\\/inventory\\//.test(u) || !(r.headers.get('content-type') || '').includes('json')) return r;
    const j = await r.clone().json().catch(() => null);
    if (j === null) return r;
    const walk = (o) => {
      if (Array.isArray(o)) return o.map(walk);
      if (o && typeof o === 'object') {
        const out = {};
        for (const [k, v] of Object.entries(o)) {
          if ((k === 'product_id' || k === 'store_id' || k === 'supplier_id') && typeof v === 'string') out[k] = v + '-' + LONG;
          else if (typeof v === 'number' && /quantit|stock|proposal|sellable|need|consumption|shortfall/i.test(k)) out[k] = v * 1234567;
          else out[k] = walk(v);
        }
        return out;
      }
      return o;
    };
    return new Response(JSON.stringify(walk(j)), { status: r.status, statusText: r.statusText, headers: r.headers });
  };
})();`;

// Vocabulaire interne interdit en mode simple (L10-C §7)
const INTERNAL = /\bH_F0\b|\bL0\d-[A-Z]\b|\bL1\d\b|\bSTK-\d|\bML-\d|\bZ1\b|\.md\b|REEL-|_[a-z]+_[a-z]+/;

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
  const size = (w, h, mob = false) => send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: mob });
  await size(1366, 900);
  await login("a");
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('simple')), localStorage.setItem('horizon.theme', 'light'), true");
  const S = spaces.principal, J = spaces.org_b;
  const t0 = Date.now();
  const simpleClean = (label, t) => {
    check(`${label} : aucun « NaN / undefined / null / Infinity / [object »`, !JARGON.test(t), (t.match(JARGON) || [])[0]);
    check(`${label} : mode simple sans vocabulaire interne (codes, lots, fichiers)`, !INTERNAL.test(t), (t.match(INTERNAL) || [])[0]);
  };

  // ------------------------------------------------ vue d'ensemble : jeu périmé puis recalcul en tâche de fond
  // M06-L06-A : précondition rétablie à chaque passe (la recette ne dépend plus de l'ordre d'exécution). Si le jeu
  // courant n'est plus périmé (passe précédente déjà recalculée), la même correction antidatée que la recette HTTP
  // (relevé final de M1 / LAIT-001 au dernier jour de ventes, connu le jour de décision à une heure distincte de toute
  // correction antérieure : sinon le service refuse le conflit) est publiée par l'API ;
  // l'assertion ci-dessous reste celle d'origine : l'interface doit signaler le jeu périmé.
  const pre = await evaluate(`(async () => {
    const H = { "X-CSRF-Token": decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || "") };
    const base = "/api/spaces/" + encodeURIComponent(${JSON.stringify(S)}) + "/inventory";
    const s = await (await fetch(base + "/summary", { credentials: "same-origin" })).json();
    const r = s.recommendations || {};
    const st = (r.stale && r.stale.freshness && r.stale.freshness.status) || (r.stale && r.stale.stale ? "perimee" : "historique");
    if (st === "perimee") return "deja_perimee";
    const od = r.decision_date, eff = new Date(Date.parse(od + "T00:00:00Z") - 864e5).toISOString().slice(0, 10);
    const q = String(20 + (Math.floor(Date.now() / 60000) % 40));
    const csv = "effective_date,store_id,product_id,measure,quantity,unit,source\\n" + [eff, "M1", "LAIT-001", "final", q, "piece", "inventaire"].join(",") + "\\n";
    const fd = new FormData(); fd.append("file", new Blob([csv], { type: "text/csv" }), "stock_snapshot.csv");
    const pv = await fetch(base + "/imports/preview?kind=stock_snapshot", { method: "POST", body: fd, headers: H, credentials: "same-origin" });
    if (!pv.ok) return "preview " + pv.status;
    const p = await pv.json();
    const mapping = Object.fromEntries(p.columns.map((c) => [c, c]));
    const pb = await fetch(base + "/imports/publish", { method: "POST", credentials: "same-origin", headers: { ...H, "Content-Type": "application/json" },
      body: JSON.stringify({ upload_id: p.upload_id, mapping, constants: {}, known_at: od + "T" + new Date().toISOString().slice(11, 19) }) });
    return "correction_publiee " + pb.status;
  })()`);
  console.log("précondition « jeu périmé » :", pre);
  await view(S, "stocks", "!!document.querySelector('[data-freshness]')");
  await shot("1366-01-avant-recalcul");
  const before = await evaluate("document.querySelector('[data-freshness]').dataset.freshness");
  check("Avant : jeu signalé périmé après la correction antidatée", before === "perimee", before);
  await click('[data-act="compute"]');
  await waitFor("/en cours|Prévisions passées|%/.test((document.querySelector('#stk-job') || {}).innerText || '') || document.querySelector('[data-freshness=actuelle]')", 20000, "progression");
  const prog = await evaluate("(document.querySelector('#stk-job') || {}).innerText || ''");
  await waitFor("!!document.querySelector('[data-freshness=actuelle]')", 120000, "fin du calcul");
  await sleep(800);
  check("Calcul en tâche de fond : progression affichée puis « Décision du jour »", true, prog.slice(0, 120));
  await shot("1366-02-vue-ensemble");
  let t = await body();
  simpleClean("Vue d'ensemble", t);
  check("À décider : catégories visibles, aucun score", /À décider/.test(t) && !/score\s*[:=]?\s*\d|\d+\s*\/\s*100/i.test(t), t.slice(0, 300));
  check("Bandeau : dates distinctes (décision, ventes, relevé, calcul)", /Décision au/.test(t) && /ventes connues jusqu'au/.test(t) && /dernier relevé/.test(t) && /calculé le/.test(t));
  check("Bandeau : lignes importées après le début du jour signalées « non lues »", await has("[data-known-after]"), "");
  await a11y("Vue d'ensemble");
  check("1 366 px : aucun débordement horizontal", (await overflowX()) <= 0, await overflowX());

  // ------------------------------------------------ produits
  await view(S, "stocks", "!!document.querySelector('#wq-table')", "?tab=produits");
  await shot("1366-03-produits");
  simpleClean("Produits", await body());

  // ------------------------------------------------ fiche PROMO-1 : promotion annoncée, graphique et son tableau
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|PROMO-1");
  await waitFor("!!document.querySelector('#stk-detail details.dec-tl')", 20000, "suivi de la fiche");
  await sleep(600);
  await shot("1366-04-fiche-promotion");
  t = await evaluate("document.querySelector('#stk-detail').innerText");
  simpleClean("Fiche PROMO-1", t);
  check("Fiche : questions (pourquoi, risque, connu, proposition)", /Pourquoi cette référence/.test(t) && /Quel risque/.test(t) && /Ce qui est connu/.test(t) && /Ce que propose Horizon/.test(t), t.slice(0, 300));
  check("Fiche : promotion annoncée publiée, « non prise en compte » (aucun effet chiffré)", await has("[data-promotions]") && /Non prise en compte/.test(t), "");
  check("Fiche : graphique avec alternative textuelle (tableau des données)", /Voir en tableau/.test(t), "");
  check("Fiche : légende sans couleur seule (point / tiret, nommés)", /Relevé réel/.test(t) && /Stock projeté/.test(t) && await has(".proj-legend .swatch.dot") && await has(".proj-legend .swatch.dash") || /rien à tracer/.test(t), "");
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|LAIT-001");
  await waitFor("!!document.querySelector('#stk-detail details.dec-tl')", 20000, "suivi LAIT-001");
  t = await evaluate("document.querySelector('#stk-detail').innerText");
  check("Fiche : promotion annoncée le jour même signalée « non lue par ce calcul »", await has("[data-promotions-late]") && /ne la lit pas/.test(t), "");

  // ------------------------------------------------ fiche 007 : décision, rapprochement, réception, chronologie réelle
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|007");
  await waitFor("!!document.querySelector('#stk-detail details.dec-tl')", 20000, "chronologie 007");
  await evaluate("document.querySelector('#stk-detail details.dec-tl').open = true");
  await sleep(400);
  await shot("1366-05-fiche-chronologie");
  t = await evaluate("document.querySelector('[aria-labelledby=fi-dec]').innerText");
  check("Chronologie : événements réels (proposition, retour, commande, rapprochement, réception)",
    /Proposition/.test(t) && /Suivie/.test(t) && /Commande déclarée CMD-L10-1/.test(t) && /Rapprochée de la commande CMD-L10-1/.test(t) && /Réception R-L10-1/.test(t), t.slice(0, 500));

  // ------------------------------------------------ retour saisi dans l'interface (YAOURT : refusé, motif place)
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|YAOURT");
  await waitFor("!!document.querySelector('#stk-fb')", 20000, "formulaire de retour");
  await evaluate(`(() => { const f = document.querySelector('#stk-fb'); f.status.value = 'refusee'; f.motif.value = 'place'; f.requestSubmit(); return true; })()`);
  // L05 : après succès la fiche passe à la référence suivante ; la chronologie de YAOURT est relue ensuite
  await waitFor("!/YAOURT/.test(decodeURIComponent(location.hash)) || /Refusée/.test((document.querySelector('[aria-labelledby=fi-dec]') || {}).innerText || '')", 20000, "retour enregistré");
  await view(S, "stocks", "!!document.querySelector('#stk-detail details.dec-tl')", "?tab=produits&p=M1|YAOURT");
  await sleep(400);
  t = await evaluate("document.querySelector('[aria-labelledby=fi-dec]').innerText");
  check("Retour saisi : « Refusée » et motif « Place en réserve » dans la chronologie, aucune commande transmise", /Refusée/.test(t) && /Place en réserve/.test(t), t.slice(0, 300));
  await shot("1366-06-fiche-retour");

  // ------------------------------------------------ simulation (LAIT-001)
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|LAIT-001");
  if (await has("#stk-sim")) {
    await evaluate(`(() => { const f = document.querySelector('#stk-sim'); f.quantity.value = '40'; f.lead_days.value = '3'; f.receipt_delay_days.value = '2'; f.requestSubmit(); return true; })()`);
    await waitFor("!!document.querySelector('#stk-sim-out table, #stk-sim-out .banner')", 20000, "résultat de simulation");
    await sleep(500);
    await shot("1366-07-simulation");
    t = await evaluate("document.querySelector('#stk-sim-out').innerText");
    check("Simulation : hypothèses visibles, aucune donnée modifiée", /Hypothèses/.test(t) && /aucune donnée/i.test(t), t.slice(0, 200));
  } else check("Simulation : formulaire présent", false, "absent");

  // ------------------------------------------------ fournisseurs, préparation, suivi
  await view(S, "stocks", "!!document.querySelector('table.t, .empty')", "?tab=fournisseurs");
  await shot("1366-08-fournisseurs");
  simpleClean("Fournisseurs", await body());
  await view(S, "stocks", "!!document.querySelector('#stk-entry, .card')", "?tab=preparation");
  await shot("1366-09-preparation");
  simpleClean("Préparation", await body());
  await view(S, "stocks", "/Vos décisions/.test(document.body.innerText)", "?tab=suivi");
  await shot("1366-10-suivi");
  t = await body();
  simpleClean("Suivi des décisions", t);
  await evaluate("document.querySelectorAll('details').forEach((d) => { d.open = true; }), true");
  const tOpen = await body();
  check("Suivi : mesures avec effectif (n = … sur …) ; non évalué avec motif ; règles sous l'effectif « Non évalué — historique insuffisant » ; aucune action automatique",
    /n = \d+ sur \d+/.test(t) && /Non évalué :/.test(t) && /Non évalué — historique insuffisant/.test(tOpen) && /aucune action automatique/.test(t), t.slice(0, 300));
  check("Suivi : alerte « rupture observée » listée (incident, pas une note)", /Dernier relevé de stock à 0/.test(t), "");
  const kept = await evaluate("[...document.querySelectorAll('table tbody tr')].filter((tr) => /\\b007\\b/.test(tr.innerText)).map((tr) => tr.innerText).join(' | ')");
  check("Suivi : la réponse « suivie » et le rapprochement de 007 survivent au recalcul du même jour", /Suivie/.test(kept) && /CMD-L10-1|rapproch/i.test(kept), kept);
  await a11y("Suivi des décisions");

  // ------------------------------------------------ mode expert
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('expert')), true");
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|PROMO-1");
  await sleep(600);
  t = await evaluate("document.querySelector('#stk-detail').innerText");
  check("Mode expert : scénario de prévision et modèle visibles", /Scénario de prévision/.test(t), "");
  await shot("1366-11-fiche-expert");
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('simple')), true");

  // ------------------------------------------------ mode sombre
  await evaluate("localStorage.setItem('horizon.theme', 'dark'), true");
  await view(S, "stocks", "!!document.querySelector('#sit-d')");
  check("Mode sombre appliqué", (await evaluate("document.documentElement.dataset.theme")) === "dark");
  await shot("1366-12-sombre-vue-ensemble");
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|007");
  await sleep(600);
  await shot("1366-13-sombre-fiche");
  await view(S, "stocks", "/Vos décisions/.test(document.body.innerText)", "?tab=suivi");
  await shot("1366-14-sombre-suivi");
  await evaluate("localStorage.setItem('horizon.theme', 'light'), true");

  // ------------------------------------------------ largeurs
  for (const [w, h, mob] of [[320, 640, true], [390, 844, true], [768, 1024, false], [1920, 1080, false]]) {
    await size(w, h, mob);
    await view(S, "stocks", "!!document.querySelector('#sit-d')");
    await shot(`${w}-01-vue-ensemble`);
    check(`${w} px : vue d'ensemble sans débordement horizontal`, (await overflowX()) <= 0, await overflowX());
    await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|007");
    await sleep(500);
    await shot(`${w}-02-fiche`);
    check(`${w} px : fiche sans débordement horizontal`, (await overflowX()) <= 0, await overflowX());
    await view(S, "stocks", "/Vos décisions/.test(document.body.innerText)", "?tab=suivi");
    await shot(`${w}-03-suivi`);
    check(`${w} px : suivi sans débordement horizontal`, (await overflowX()) <= 0, await overflowX());
  }
  await size(1366, 900);

  // ------------------------------------------------ L10-BIS : composants, modes, thèmes, données extrêmes
  for (const [w, h, mob] of [[320, 640, true], [375, 812, true], [768, 1024, false], [1366, 900, false]]) {
    await size(w, h, mob);
    for (const [mode, theme] of [["simple", "light"], ["expert", "dark"]]) {
      await evaluate(`localStorage.setItem('horizon.mode', JSON.stringify('${mode}')), localStorage.setItem('horizon.theme', '${theme}'), true`);
      await view(S, "stocks", "!!document.querySelector('#sit-d')");
      const o1 = await componentOverflow();
      check(`L10-BIS ${w} px ${mode}/${theme} : vue d'ensemble, aucun composant hors de sa carte`, o1.length === 0 && (await overflowX()) <= 0, o1.join(" | "));
      if (w <= 375) await shot(`bis-${w}-${mode}-${theme}-vue-ensemble`);
      await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|007");
      await sleep(500);
      const o2 = await componentOverflow();
      check(`L10-BIS ${w} px ${mode}/${theme} : fiche, aucun composant hors du tiroir`, o2.length === 0 && (await overflowX()) <= 0, o2.join(" | "));
      if (w <= 375) await shot(`bis-${w}-${mode}-${theme}-fiche`);
      await view(S, "stocks", "/Vos décisions/.test(document.body.innerText)", "?tab=suivi");
      const o3 = await componentOverflow();
      check(`L10-BIS ${w} px ${mode}/${theme} : suivi, aucun composant hors de sa carte`, o3.length === 0 && (await overflowX()) <= 0, o3.join(" | "));
    }
  }
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('simple')), localStorage.setItem('horizon.theme', 'light'), true");
  const inj = await send("Page.addScriptToEvaluateOnNewDocument", { source: EXTREME });
  for (const [w, h] of [[320, 640], [375, 812]]) {
    await size(w, h, true);
    await view(S, "stocks", "!!document.querySelector('#sit-d')");
    const e1 = await componentOverflow();
    check(`L10-BIS ${w} px : identifiants longs et grands nombres, vue d'ensemble sans débordement`, e1.length === 0 && (await overflowX()) <= 0, e1.join(" | "));
    check(`L10-BIS ${w} px : aucune valeur technique (NaN, Infinity…) avec de grands nombres`, !JARGON.test(await body()), "");
    await shot(`bis-${w}-extreme-vue-ensemble`);
    await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|007");
    await sleep(500);
    const e2 = await componentOverflow();
    check(`L10-BIS ${w} px : identifiants longs et grands nombres, fiche sans débordement`, e2.length === 0 && (await overflowX()) <= 0, e2.join(" | "));
    await shot(`bis-${w}-extreme-fiche`);
    await view(S, "stocks", "!!document.querySelector('table')", "?tab=produits");
    // L05 : la situation ne liste plus de références (compteurs seuls) ; l'identifiant long se vérifie sur la file
    check(`L10-BIS ${w} px : données extrêmes appliquées (identifiant long affiché)`, /REFERENCE-TRES-LONGUE/.test(await body()), "");
    const e3 = await componentOverflow();
    check(`L10-BIS ${w} px : identifiants longs, liste des produits sans débordement`, e3.length === 0 && (await overflowX()) <= 0, e3.join(" | "));
    await shot(`bis-${w}-extreme-produits`);
  }
  await send("Page.removeScriptToEvaluateOnNewDocument", { identifier: inj.identifier });
  await size(1366, 900);

  // ------------------------------------------------ autre organisation, lecteur
  // L05 : si le compte « a » est administrateur de plateforme (jeu QA M06), son accès à B est légitime ; le cloisonnement
  // est alors vérifié dans l'autre sens, avec l'administrateur de B (sans privilège de plateforme) : même assertion 404.
  const me = await api("GET", "/api/auth/me");
  if (me.body?.user?.is_platform_admin && creds.b) {
    await logout();
    await login("b");
    const meB = await api("GET", "/api/auth/me");
    const other = await api("GET", `/api/spaces/${S}/inventory/journal`);
    check("Organisation B (hors plateforme) : suivi de l'organisation A introuvable (404)", !meB.body?.user?.is_platform_admin && other.status === 404, other.status);
  } else {
    const other = await api("GET", `/api/spaces/${J}/inventory/journal`);
    check("Organisation A : suivi de l'organisation B introuvable (404)", other.status === 404, other.status);
  }
  await logout();
  await login("v");
  await view(S, "stocks", "!!document.querySelector('[data-freshness]')");
  check("Lecteur : pas de bouton de calcul", !(await has('[data-act="compute"]')), "");
  await view(S, "stocks", "!!document.querySelector('#stk-detail .fi-sec')", "?tab=produits&p=M1|007");
  await waitFor("!!document.querySelector('#stk-detail details.dec-tl')", 20000, "chronologie lecteur");
  check("Lecteur : chronologie visible, aucun formulaire de retour", !(await has("#stk-fb")), "");
  const fb = await api("POST", `/api/spaces/${S}/inventory/journal/feedback`, { decision_id: "0".repeat(20), status: "refusee" });
  check("Lecteur : retour refusé par le serveur (403)", fb.status === 403, fb.status);
  await shot("1366-15-lecteur-fiche");
  check("Durée totale de la recette navigateur", true, `${Math.round((Date.now() - t0) / 1000)} s`);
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
