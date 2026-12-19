// Recette navigateur M03-L10-G : accessibilité et affichage mobile du parcours d'import guidé, Edge headless (CDP).
// Usage : node browser_a11y_l10.mjs <port app> <creds.json> <dossier preuves> <dossier fichiers>
// Vérifie, à 375, 768 et 1366 px : débordement horizontal, noms accessibles (arbre d'accessibilité CDP), libellés
// de formulaires, messages d'erreur annoncés, contrastes calculés, navigation au clavier (Tab / Entrée), focus,
// fenêtre d'autorisation, retour à l'étape précédente, erreurs JavaScript et violations CSP.
// Ce n'est PAS un test avec un lecteur d'écran réel : seul l'arbre d'accessibilité exposé est vérifié.
// Aucune préparation de prévisions n'est lancée (la fenêtre d'autorisation est ouverte puis annulée).
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [PORT, CREDS, OUT, FILES] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9335;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-edge-l10a11y-${process.pid}-${Date.now()}`);   // supprimé en fin de recette
const checks = [], jsErrors = [], consoleErrors = [], network = [], cspViolations = [];
const check = (name, ok, detail = "") => { checks.push({ check: name, ok: !!ok, detail: String(detail).slice(0, 400) }); console.log(ok ? "OK  " : "KO  ", name, ok ? "" : detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });
writeFileSync(join(OUT, "..", "edge-l10a11y.pid"), String(edge.pid));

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
async function setFiles(sel, paths) {
  const { root } = await send("DOM.getDocument", { depth: -1, pierce: true });
  const { nodeId } = await send("DOM.querySelector", { nodeId: root.nodeId, selector: sel });
  if (!nodeId) throw new Error(`pas de ${sel}`);
  await send("DOM.setFileInputFiles", { nodeId, files: paths });
}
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

const file = (name) => resolve(FILES, "l09", name);

// ------------------------------------------------------------------------------------------------ audits
const AUDIT = `(() => {
  const vis = (e) => { const s = getComputedStyle(e); const r = e.getBoundingClientRect();
    return s.visibility !== 'hidden' && s.display !== 'none' && r.width > 0 && r.height > 0; };
  const desc = (e) => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + (e.className && typeof e.className === 'string' ? '.' + e.className.trim().split(/\\s+/).slice(0, 2).join('.') : '');
  const W = window.innerWidth;
  const overflowPage = document.documentElement.scrollWidth - W;
  const wide = [...document.querySelectorAll('body *')].filter((e) => vis(e) && e.getBoundingClientRect().right > W + 1)
    .filter((e) => { for (let p = e.parentElement; p; p = p.parentElement) { const o = getComputedStyle(p).overflowX; if (o === 'auto' || o === 'scroll' || o === 'hidden') return false; } return true; })
    .slice(0, 5).map(desc);
  const name = (e) => (e.getAttribute('aria-label') || e.getAttribute('title') || e.innerText || e.value || '').trim()
    || (e.getAttribute('aria-labelledby') || '').split(' ').map((id) => document.getElementById(id)?.innerText || '').join('').trim();
  const unnamed = [...document.querySelectorAll('button, a[href], [role=button]')].filter((e) => vis(e) && !name(e)).slice(0, 5).map(desc);
  const fields = [...document.querySelectorAll('input:not([type=hidden]), select, textarea')].filter((e) => vis(e) || e.type === 'file');
  const unlabeled = fields.filter((e) => !(e.labels && e.labels.length) && !e.getAttribute('aria-label') && !e.getAttribute('aria-labelledby') && !e.getAttribute('title')).slice(0, 5).map(desc);
  const errs = [...document.querySelectorAll('.err-card, .alert.critical, .error-card, [id$=-err]')].filter((e) => vis(e) && e.innerText.trim());
  const silentErrors = errs.filter((e) => !e.closest('[role=alert], [aria-live]')).slice(0, 5).map(desc);
  // contraste (WCAG 2.1) : couleur du texte contre le premier fond opaque des ancêtres
  const rgb = (c) => (c.match(/[\\d.]+/g) || []).map(Number);
  const lum = ([r, g, b]) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const bg = (e) => { for (let p = e; p; p = p.parentElement) { const c = rgb(getComputedStyle(p).backgroundColor); if (c.length >= 3 && (c.length < 4 || c[3] > 0.95)) return c; } return [255, 255, 255]; };
  const low = [];
  let measured = 0;
  for (const e of document.querySelectorAll('body *')) {
    if (!vis(e) || ![...e.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
    if (e.closest('[aria-hidden=true]') || e.disabled || e.closest('button:disabled')) continue;
    const s = getComputedStyle(e); const fg = rgb(s.color); if (fg.length >= 4 && fg[3] < 0.5) continue;
    measured++;
    const a = lum(fg.slice(0, 3)), b = lum(bg(e).slice(0, 3));
    const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const size = parseFloat(s.fontSize), bold = parseInt(s.fontWeight, 10) >= 700;
    const need = size >= 24 || (bold && size >= 18.66) ? 3 : 4.5;
    if (ratio < need) low.push(desc(e) + ' ' + ratio.toFixed(2) + '<' + need + ' « ' + e.innerText.trim().slice(0, 30) + ' »');
  }
  return { overflowPage, wide, unnamed, unlabeled, silentErrors, low: low.slice(0, 8), lowCount: low.length, measured };
})()`;

async function axUnnamed() {
  const { nodes } = await send("Accessibility.getFullAXTree");
  const interactive = new Set(["button", "link", "checkbox", "radio", "textbox", "combobox", "menuitem", "tab"]);
  const bad = nodes.filter((n) => !n.ignored && interactive.has(n.role?.value) && !(n.name?.value || "").trim());
  return { total: nodes.filter((n) => !n.ignored).length, bad: bad.slice(0, 5).map((n) => n.role.value) , n: bad.length,
           main: nodes.some((n) => n.role?.value === "main") };
}

async function audit(width, page) {
  const a = await evaluate(AUDIT);
  const ax = await axUnnamed();
  check(`${width}px ${page} : aucun débordement horizontal de la page`, a.overflowPage <= 1 && a.wide.length === 0,
    `${a.overflowPage}px ${a.wide.join(", ")}`);
  check(`${width}px ${page} : boutons et liens nommés (DOM et arbre d'accessibilité)`, a.unnamed.length === 0 && ax.n === 0,
    `${a.unnamed.join(", ")} | AX ${ax.bad.join(", ")}`);
  check(`${width}px ${page} : champs de formulaire libellés`, a.unlabeled.length === 0, a.unlabeled.join(", "));
  check(`${width}px ${page} : erreurs annoncées (role=alert / aria-live)`, a.silentErrors.length === 0, a.silentErrors.join(", "));
  check(`${width}px ${page} : contrastes du texte (WCAG AA, calculés sur ${a.measured} éléments)`, a.lowCount === 0,
    `${a.lowCount} : ${a.low.join(" ; ")}`);
  return a;
}

async function key(k, code, keyCode, mods = 0, text = undefined) {
  // `text` : produit l'événement de caractère (Entrée soumet un formulaire, Espace coche une case)
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, code, windowsVirtualKeyCode: keyCode, modifiers: mods, ...(text ? { text } : {}) });
  await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, code, windowsVirtualKeyCode: keyCode, modifiers: mods });
}
const tab = () => key("Tab", "Tab", 9);
const enter = () => key("Enter", "Enter", 13, 0, "\r");
const space = () => key(" ", "Space", 32, 0, " ");
const active = () => evaluate(`(() => { const e = document.activeElement; if (!e || e === document.body) return null;
  const s = getComputedStyle(e); return { id: e.id, tag: e.tagName.toLowerCase(), type: e.type || '', text: (e.innerText || e.value || e.getAttribute('aria-label') || '').trim().slice(0, 40),
  ring: (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0) || (s.boxShadow && s.boxShadow !== 'none') }; })()`);
async function tabTo(pred, max = 60) {
  const seen = [];
  for (let i = 0; i < max; i++) {
    await tab(); await sleep(60);
    const a = await active();
    if (a) seen.push(a);
    if (a && pred(a)) return { found: a, seen };
  }
  return { found: null, seen };
}
async function ensureLoggedOut() {
  await evaluate(`fetch('/api/auth/logout', {method: 'POST', credentials: 'same-origin', headers: {'X-CSRF-Token': (document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || ''}}).then(r => r.status)`).catch(() => {});
  await send("Network.clearBrowserCookies");
}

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
  for (const m of ["Page.enable", "Runtime.enable", "Log.enable", "DOM.enable", "Network.enable", "Accessibility.enable"]) await send(m);
  await send("Page.addScriptToEvaluateOnNewDocument", { source: "window.__csp = []; document.addEventListener('securitypolicyviolation', (e) => window.__csp.push(e.violatedDirective + ' ' + e.blockedURI));" });

  for (const [width, height, mobile] of [[375, 812, true], [768, 1024, true], [1366, 900, false]]) {
    await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile });
    await ensureLoggedOut();
    // connexion au clavier uniquement
    await goto(`${BASE}/`);
    await waitFor("!!document.querySelector('#auth-form')", 20000, "formulaire de connexion");
    await audit(width, "connexion");
    await shot(`${width}-01-connexion`);
    let r = await tabTo((a) => a.tag === "input" && a.type === "email");
    check(`${width}px connexion : champ e-mail atteint au clavier, focus visible`, r.found && r.found.ring, JSON.stringify(r.found));
    await send("Input.insertText", { text: creds.a.email });
    await tab(); await send("Input.insertText", { text: creds.a.password });
    await enter();
    await waitFor("!document.querySelector('#auth-form') && !document.querySelector('#boot')", 20000, "connexion au clavier");
    check(`${width}px connexion réalisée au clavier (Tab, saisie, Entrée)`, true);
    const sp = await api("POST", "/api/spaces", { name: `Recette L10 a11y ${width}`, organization_id: creds.a.org });
    const s = sp.body.id;
    // dépôt (sélection de fichier simulée : la boîte de dialogue native n'est pas pilotable) puis tout au clavier
    await goto(`${BASE}/#/${s}/data?import=1`);
    await waitFor("!!document.querySelector('#file')", 20000, "zone de dépôt");
    await audit(width, "dépôt");
    await shot(`${width}-02-depot`);
    r = await tabTo((a) => a.tag === "input" && a.type === "file" || /parcourir|choisir|fichier/i.test(a.text));
    check(`${width}px dépôt : zone de dépôt atteignable au clavier`, !!r.found, r.seen.map((x) => x.id || x.text).join(" > ").slice(0, 200));
    await setFiles("#file", [file("ventes_a.csv")]);
    await waitFor("!!document.querySelector('#ok')", 90000, "lecture");
    await sleep(400);
    let f = await evaluate("(() => { const e = document.activeElement; return e && (e.tagName.toLowerCase() + '#' + e.id + ' ' + (e.innerText || '').slice(0, 30)); })()");
    check(`${width}px lecture : le focus est placé sur le titre de l'étape`, /^h[12]/.test(f || ""), f);
    await audit(width, "vérification des colonnes");
    await shot(`${width}-03-colonnes`);
    // retour à l'étape précédente, puis reprise
    r = await tabTo((a) => a.id === "back");
    check(`${width}px vérification : bouton « Retour » atteignable au clavier`, !!r.found, r.seen.map((x) => x.id || x.text).slice(-6).join(" > "));
    if (r.found) {
      await enter();
      await waitFor("!!document.querySelector('#file')", 20000, "retour au dépôt");
      check(`${width}px retour à l'étape précédente (Entrée sur « Retour »)`, true);
      await setFiles("#file", [file("ventes_a.csv")]);
      await waitFor("!!document.querySelector('#ok')", 90000, "relecture");
    }
    r = await tabTo((a) => a.id === "ok");
    check(`${width}px vérification : « Continuer » atteint au clavier, focus visible`, r.found && r.found.ring, JSON.stringify(r.found));
    if (r.found) await enter();
    await waitFor("!!document.querySelector('input[name=hol]')", 30000, "étape « Vos réponses »");
    await audit(width, "vos réponses");
    await shot(`${width}-04-reponses`);
    r = await tabTo((a) => a.tag === "input" && a.type === "radio");
    check(`${width}px réponses : choix atteignables au clavier`, !!r.found, JSON.stringify(r.found));
    await evaluate("(() => { const e = document.querySelector('input[name=hol][value=none]'); e.focus(); return true; })()");
    await space();
    r = await tabTo((a) => a.id === "next");
    check(`${width}px réponses : « Vérifier » atteint au clavier`, !!r.found, r.seen.map((x) => x.id || x.text).slice(-6).join(" > "));
    if (r.found) await enter();
    await waitFor("!!(document.querySelector('#rgo') || document.querySelector('.err-card'))", 120000, "récapitulatif");
    await audit(width, "récapitulatif");
    await shot(`${width}-05-recapitulatif`);
    const disabled = await evaluate("!!document.querySelector('#rgo')?.disabled");
    r = await tabTo((a) => a.id === "rconfirm");
    check(`${width}px récapitulatif : confirmation atteinte au clavier ; « Publier » inactif avant`, r.found && disabled, JSON.stringify(r.found));
    if (r.found) await space();
    r = await tabTo((a) => a.id === "rgo");
    check(`${width}px récapitulatif : « Publier » atteint au clavier après confirmation`, !!r.found, JSON.stringify(r.found));
    if (r.found) await enter();
    await waitFor("/Votre historique est importé/.test(document.body.innerText)", 120000, "publication");
    await audit(width, "rapport de publication");
    await shot(`${width}-06-publie`);
    // fenêtre d'autorisation : focus dedans, piégé, Échap ferme sans rien lancer
    await goto(`${BASE}/#/${s}`);
    await waitFor("!!document.querySelector('#ob-train')", 30000, "bouton de préparation");
    await audit(width, "tableau de bord");
    await click("#ob-train");
    await waitFor("!!document.querySelector('#consent-form')", 20000, "fenêtre d'autorisation");
    await sleep(200);
    f = await active();
    check(`${width}px autorisation : focus placé dans la fenêtre`, await evaluate("!!document.activeElement?.closest('#consent-form')"), JSON.stringify(f));
    let inside = true;
    for (let i = 0; i < 8; i++) { await tab(); await sleep(40); inside = inside && await evaluate("!!document.activeElement?.closest('.modal, [role=dialog], #consent-form')"); }
    check(`${width}px autorisation : le focus reste dans la fenêtre (Tab ×8)`, inside);
    check(`${width}px autorisation : fenêtre exposée comme dialogue`, await evaluate("!!document.querySelector('#consent-form')?.closest('[role=dialog], dialog')"),
      await evaluate("document.querySelector('#consent-form')?.parentElement?.outerHTML.slice(0, 160)"));
    await audit(width, "fenêtre d'autorisation");
    await shot(`${width}-07-autorisation`);
    await key("Escape", "Escape", 27); await sleep(300);
    const closed = !(await has("#consent-form"));
    if (!closed) await click("[data-close]");
    check(`${width}px autorisation : Échap ferme la fenêtre`, closed);
    const job = await api("GET", `/api/spaces/${s}/job`);
    check(`${width}px autorisation annulée : aucune préparation lancée`, !job.body || !job.body.state, JSON.stringify(job.body).slice(0, 120));
    const csp = await evaluate("window.__csp || []");
    cspViolations.push(...csp);
  }
  check("Aucune violation CSP", cspViolations.length === 0, cspViolations.join(" | "));
  check("Aucune exception JavaScript", jsErrors.length === 0, jsErrors.join(" | "));
  check("Aucune erreur console hors réseau", consoleErrors.length === 0, consoleErrors.join(" | "));
}

main().catch((e) => { check("Déroulé complet", false, e.stack || e.message); return shot("echec").catch(() => {}); })
  .finally(async () => {
    writeFileSync(join(OUT, "resultat.json"), JSON.stringify({ base: BASE, browser: "Microsoft Edge headless (CDP)",
      note: "arbre d'accessibilité et calculs ; aucun lecteur d'écran réel", checks, js_errors: jsErrors,
      console_errors: consoleErrors, network_errors: network, csp: cspViolations }, null, 1));
    try { await send("Browser.close"); } catch { /* déjà fermé */ }
    setTimeout(() => {
      try { edge.kill(); } catch { /* fermé */ }
      setTimeout(() => {
        try { rmSync(profile, { recursive: true, force: true }); } catch { /* fichier encore ouvert */ }
        process.exit(checks.every((c) => c.ok) ? 0 : 1);
      }, 1500);
    }, 800);
  });
