// Recette navigateur M03-L09 : parcours d'import guidé (entreprises synthétiques A, C, F, H), Edge headless piloté
// par le protocole DevTools (CDP), Node natif, aucune dépendance.
// Usage : node browser_recette_l09.mjs <port app> <creds.json> <dossier preuves> <dossier fichiers>
// Les fichiers viennent de `python -X utf8 tests/e2e/make_files.py <dossier>` (sous-dossier `l09/`).
// Aucune préparation de prévisions n'est lancée (traitement lourd) : l'autorisation est vérifiée sans entraîner.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [PORT, CREDS, OUT, FILES] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9334;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const expected = JSON.parse(readFileSync(join(FILES, "l09", "attendu.json"), "utf8"));
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-edge-l09-${process.pid}-${Date.now()}`);   // supprimé en fin de recette
const checks = [], jsErrors = [], consoleErrors = [], network = [];
const check = (name, ok, detail = "") => { checks.push({ check: name, ok: !!ok, detail: String(detail).slice(0, 400) }); console.log(ok ? "OK  " : "KO  ", name, ok ? "" : detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });
writeFileSync(join(OUT, "..", "edge-l09.pid"), String(edge.pid));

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
const DONE = /Votre historique est (importé|remplacé)|Vos nouvelles ventes sont ajoutées|Vos ventes sont corrigées|déjà dans Horizon|déjà été importé/;
const nVersions = async (s) => (await api("GET", `/api/spaces/${s}/versions`)).body?.versions?.length || 0;
const openImport = async (s) => (await api("GET", `/api/spaces/${s}/imports`)).body?.open || null;
const newSpace = async (name) => {
  const r = await api("POST", "/api/spaces", { name, organization_id: creds.a.org });
  check(`${name} : espace créé`, r.status === 201, r.status);
  return r.body.id;
};
async function deposit(s, names) {
  await goto(`${BASE}/#/${s}/data?import=1`);
  await waitFor("!!document.querySelector('#file')", 20000, "zone de dépôt");
  await setFiles("#file", names.map(file));
  await waitFor("!!(document.querySelector('#ok') || document.querySelector('#next') || document.querySelector('#asm-apply') || document.querySelector('.alert.critical, .error-card'))", 90000, `lecture de ${names.join(", ")}`);
}
async function toAnswers() {
  await click("#ok");
  await waitFor("!!document.querySelector('input[name=hol]')", 30000, "étape « Vos réponses »");
}
async function toCheck() {
  await click("input[name=hol][value=none]");
  await click("#next");
  await waitFor("!!(document.querySelector('#rgo') || document.querySelector('#modes') || document.querySelector('#qdiag') || document.querySelector('.error-card, .alert.critical'))", 120000, "contrôles");
}
async function confirmAndPublish(what) {
  const before = await evaluate("document.querySelector('#rgo').disabled");
  await click("#rconfirm"); await sleep(150);
  await click("#rgo");
  await waitFor(`${DONE}.test(document.body.innerText) && !document.querySelector('#rgo')`, 120000, `publication ${what}`);
  return before;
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
  for (const m of ["Page.enable", "Runtime.enable", "Log.enable", "DOM.enable", "Network.enable"]) await send(m);
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });
  await login("a");

  // ---------------------------------------------------------------- A : CSV cp1252, reprise après rechargement
  const sa = await newSpace("Recette L09 A");
  await deposit(sa, ["ventes_a.csv"]);
  await shot("a-01-lecture");
  let t = await body();
  check("A : lecture proposée (colonnes, phrases d'exemple)", /Voici comment nous lisons/.test(t) && /Lyon|Nîmes|Sète/.test(t), t.slice(0, 300));
  check("A : aucun pourcentage ni probabilité affichés pour les colonnes", !/probabilit/i.test(t.replace(/n'est pas une probabilit[ée]/gi, "")), "");
  let open = await openImport(sa);
  check("A : import ouvert côté serveur, état « colonnes à vérifier »", open?.state === "profiled", JSON.stringify(open)?.slice(0, 200));
  const forged = await api("POST", `/api/spaces/${sa}/imports/${open.id}/publish`, { plan: "f".repeat(40), confirm: true });
  check("A : publication directe refusée par le serveur (étape sautée, 409)", forged.status === 409 && forged.body?.detail?.code === "invalid_state", JSON.stringify(forged).slice(0, 200));
  await toAnswers();
  open = await openImport(sa);
  check("A : correspondance enregistrée (état « colonnes validées »)", open?.state === "mapped", open?.state);
  // rechargement : la reprise propose de continuer là où l'on en était
  await goto(`${BASE}/#/${sa}/data?import=1`);
  await waitFor("!!document.querySelector('#resume')", 20000, "bandeau de reprise");
  await shot("a-02-reprise");
  t = await body();
  check("A : après rechargement, reprise proposée (nom du dépôt, état, rien de publié)", /n'est pas terminé/.test(t) && /ventes_a\.csv/.test(t) && /Rien n'est publié/.test(t), t.slice(0, 300));
  await click("#res-go");
  await waitFor("!!document.querySelector('input[name=hol]')", 20000, "reprise à l'étape « Vos réponses »");
  check("A : reprise à l'étape « Vos réponses »", true);
  await toCheck();
  await shot("a-03-recapitulatif");
  t = await body();
  check("A : récapitulatif avant publication, rien publié", /Récapitulatif avant publication/.test(t) && /Rien n'est encore publié/.test(t) && (await nVersions(sa)) === 0, t.slice(0, 300));
  check("A : lignes lues / acceptées / quarantaine affichées", new RegExp(`Lignes lues : ${expected.A.rows.toLocaleString("fr-FR").replace(/\s/g, "\\s")}`).test(t), t.match(/Lignes lues[^\n]*/)?.[0]);
  check("A : aucun identifiant technique ni empreinte affichés", !/dsv-|imp-|[0-9a-f]{32}|sha256|empreinte/i.test(t), "");
  const wasDisabled = await confirmAndPublish("A");
  check("A : bouton « Publier » inactif avant confirmation", wasDisabled === true, wasDisabled);
  await shot("a-04-publie");
  t = await body();
  const sumA = (await api("GET", `/api/spaces/${sa}`)).body || {};
  check("A : historique publié (1 version, 12 séries, accents conservés)", /Votre historique est importé/.test(t) && (await nVersions(sa)) === 1 && sumA.n_series === expected.A.n_series, `${sumA.n_series} séries`);
  check("A : autorisation d'entraînement demandée pour CETTE version (case non cochée, bouton inactif)",
    await evaluate("!!document.querySelector('#tconsent') && !document.querySelector('#tconsent').checked && document.querySelector('#go').disabled"), "");
  const train = await api("POST", `/api/spaces/${sa}/train`);
  check("A : entraînement refusé par le serveur sans autorisation (409 training_consent_required)", train.status === 409 && train.body?.detail?.code === "training_consent_required", JSON.stringify(train).slice(0, 200));
  const consent = await api("GET", `/api/spaces/${sa}/training-consent`);
  check("A : statut d'autorisation « requise, non accordée » pour la version active", consent.body?.policy === "required" && consent.body?.granted === false, JSON.stringify(consent.body));

  // ---------------------------------------------------------------- C : multi-fichiers
  const sc = await newSpace("Recette L09 C");
  await deposit(sc, ["ventes.csv", "produits.csv", "magasins.csv", "promotions.csv", "stocks.csv"]);
  await shot("c-01-assemblage");
  t = await body();
  check("C : assemblage présenté (fichiers reconnus, rôle de chacun)", /Ce que nous avons trouvé dans vos fichiers/.test(t) && /5 fichiers lus/.test(t), t.slice(0, 300));
  check("C : clé en double du catalogue signalée", /P3/.test(t) && /double|plusieurs/i.test(t), t.match(/[^\n]*P3[^\n]*/)?.[0]);
  await toAnswers();
  await toCheck();
  await shot("c-02-recapitulatif");
  t = await body();
  check("C : récapitulatif (aucune publication avant confirmation)", /Récapitulatif avant publication/.test(t) && (await nVersions(sc)) === 0, t.slice(0, 200));
  await confirmAndPublish("C");
  await shot("c-03-publie");
  const sumC = (await api("GET", `/api/spaces/${sc}`)).body || {};
  check("C : publié, 6 séries (2 magasins × 3 produits)", (await nVersions(sc)) === 1 && sumC.n_series === 6, sumC.n_series);
  // tableau de bord : l'autorisation est demandée avant toute préparation, et l'annulation ne lance rien
  await goto(`${BASE}/#/${sc}/dashboard`);
  await waitFor("!!document.querySelector('#ob-train')", 20000, "bouton de préparation");
  await click("#ob-train");
  await waitFor("!!document.querySelector('#consent-form')", 20000, "fenêtre d'autorisation");
  await shot("c-04-autorisation");
  t = await body();
  check("C : fenêtre d'autorisation liée à la version (période affichée, case non cochée)", /Autoriser la préparation des prévisions/.test(t) && /cette version/.test(t)
    && (await evaluate("document.querySelector('#consent-form button[type=submit]').disabled")), t.slice(0, 200));
  await click("#consent-form [data-close]");
  await sleep(600);
  const jobC = (await api("GET", `/api/spaces/${sc}/job`)).body;
  check("C : annulation de l'autorisation : aucune préparation lancée", !jobC || !["running", "queued", "claimed"].includes(jobC.state), JSON.stringify(jobC)?.slice(0, 120));

  // ---------------------------------------------------------------- F : anomalies de qualité
  const sf = await newSpace("Recette L09 F");
  await deposit(sf, ["qualite_f.csv"]);
  await toAnswers();
  await toCheck();
  await shot("f-01-diagnostic");
  t = await body();
  check("F : décisions de qualité demandées avant publication (aucun score global)", (await has("#qdiag")) && /quarantaine/i.test(t) && !/score/i.test(t) && (await nVersions(sf)) === 0, t.slice(0, 300));
  const st = await openImport(sf);
  check("F : import en attente de décision côté serveur", st?.state === "decisions_pending", st?.state);
  // décisions : première option proposée par le serveur pour chaque question
  const picked = await evaluate(`(() => { const seen = new Set(); let n = 0;
    document.querySelectorAll('input[data-qa]').forEach(r => { if (!seen.has(r.name)) { seen.add(r.name); r.click(); n++; } }); return n; })()`);
  check("F : décisions prises dans l'interface (options proposées par le serveur)", picked > 0, picked);
  await click("#next");
  await waitFor("!!(document.querySelector('#rgo') || document.querySelector('.error-card, .alert.critical'))", 120000, "récapitulatif F");
  await shot("f-02-recapitulatif");
  t = await body();
  check("F : récapitulatif avec lignes mises de côté (quarantaine)", /Récapitulatif avant publication/.test(t) && /mises de côté \(quarantaine\) : [1-9]/.test(t), t.match(/Lignes lues[^\n]*/)?.[0]);
  await confirmAndPublish("F");
  await shot("f-03-publie");
  check("F : publié après décisions", (await nVersions(sf)) === 1, await nVersions(sf));

  // ---------------------------------------------------------------- H : incrémental, correction, déjà importé, abandon
  const sh = await newSpace("Recette L09 H");
  const runH = async (name) => { await deposit(sh, [name]); await toAnswers(); await toCheck(); return body(); };
  t = await runH("depot1.csv");
  await confirmAndPublish("H1");
  t = await runH("depot2.csv");
  await shot("h-01-ajout-recapitulatif");
  check("H : dépôt 2 → ajout annoncé au récapitulatif, sans question", /s'ajouteront à votre historique/.test(t) && !(await has("#modes")), t.slice(0, 300));
  await confirmAndPublish("H2");
  check("H : 2 versions après l'ajout", (await nVersions(sh)) === 2, await nVersions(sh));
  t = await runH("depot3.csv");
  await shot("h-02-decision");
  check("H : correction → décision explicite demandée (aucun choix d'office)", (await has("#modes")) && (await evaluate("!document.querySelector('input[name=imode]:checked') && document.querySelector('#dgo').disabled")), t.slice(0, 200));
  await click("input[name=imode][value=correction]"); await click("#iconfirm"); await sleep(150); await click("#dgo");
  await waitFor("!!document.querySelector('#rgo')", 120000, "récapitulatif de la correction");
  t = await body();
  await shot("h-03-correction-recapitulatif");
  check("H : récapitulatif de la correction (rien publié avant confirmation)", /La période indiquée sera corrigée/.test(t) && (await nVersions(sh)) === 2, t.slice(0, 300));
  await confirmAndPublish("H3");
  check("H : 3 versions après la correction", (await nVersions(sh)) === 3, await nVersions(sh));
  t = await runH("depot4.csv");
  await shot("h-04-deja-importe");
  check("H : ancien dépôt réordonné → « déjà importé », aucune nouvelle version annoncée", /déjà été importé|déjà dans Horizon/.test(t) && /aucune nouvelle version/.test(t), t.slice(0, 300));
  await confirmAndPublish("H4");
  check("H : toujours 3 versions", (await nVersions(sh)) === 3, await nVersions(sh));
  // abandon depuis le récapitulatif : rien n'est publié, l'import est abandonné
  t = await runH("depot2.csv");
  await click("#rquit");
  await waitFor("!!document.querySelector('#file')", 20000, "retour au dépôt après abandon");
  const hist = (await api("GET", `/api/spaces/${sh}/imports`)).body;
  check("H : abandon → état « abandonné », version active inchangée", hist?.imports?.[0]?.state === "abandoned" && !hist.open && (await nVersions(sh)) === 3, JSON.stringify(hist?.imports?.[0])?.slice(0, 160));
  const leak = JSON.stringify(hist);
  check("H : historique des imports sans chemin interne ni secret", !/\\\\|workspaces|_pending\//.test(leak), "");

  // ---------------------------------------------------------------- Rôles : lecteur et autre organisation
  await logout();
  await login("v");
  await goto(`${BASE}/#/${sa}/data?import=1`);
  await sleep(2000);
  check("Lecteur : aucune zone de dépôt", !(await has("#file")), "");
  const vDeposit = await evaluate(`(() => { const f = new FormData(); f.append('file', new Blob(['date;produit;qte\\n2024-01-01;A;1\\n']), 'x.csv');
    return fetch('/api/spaces/${sa}/imports', {method: 'POST', body: f, credentials: 'same-origin', headers: {'X-CSRF-Token': (document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || ''}}).then(r => r.status); })()`);
  check("Lecteur : dépôt refusé par le serveur (403)", vDeposit === 403, vDeposit);
  const vConsent = await api("POST", `/api/spaces/${sa}/training-consent`, { dataset_version_id: consent.body?.dataset_version_id || "x", confirm: true });
  check("Lecteur : autorisation d'entraînement refusée (403)", vConsent.status === 403, vConsent.status);
  await logout();
  await login("b");
  const other = await api("GET", `/api/spaces/${sh}/imports`);
  check("Autre organisation : imports invisibles (403/404)", [403, 404].includes(other.status), other.status);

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
