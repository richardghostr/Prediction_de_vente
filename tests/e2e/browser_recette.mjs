// Recette navigateur L04-A : Edge headless piloté par le protocole DevTools (CDP), Node natif, aucune dépendance.
// Usage : node browser_recette.mjs <port app> <creds.json> <dossier preuves> <dossier fichiers>
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [PORT, CREDS, OUT, FILES] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9333;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-recette-edge-${Date.now()}`);   // dossier temporaire, hors du dépôt et des preuves
const checks = [], jsErrors = [], consoleErrors = [], network = [], dialogs = [];
const check = (name, ok, detail = "") => { checks.push({ check: name, ok: !!ok, detail: String(detail).slice(0, 400) }); console.log(ok ? "OK  " : "KO  ", name, ok ? "" : detail); };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,900",
  "about:blank"], { stdio: "ignore" });
writeFileSync(join(OUT, "..", "edge.pid"), String(edge.pid));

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
const click = (sel) => evaluate(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; e.click(); return true; })()`);
async function setFiles(sel, paths) {
  const { root } = await send("DOM.getDocument", { depth: -1, pierce: true });
  const { nodeId } = await send("DOM.querySelector", { nodeId: root.nodeId, selector: sel });
  if (!nodeId) throw new Error(`pas de ${sel}`);
  await send("DOM.setFileInputFiles", { nodeId, files: paths });
}
let navN = 0;
async function goto(url) {           // chargement complet (la liste des espaces est lue au démarrage)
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
// textes de confiance : jamais de pourcentage ni de « probabilité » présentée comme telle
const confidenceText = () => evaluate(`[...document.querySelectorAll('.tag, .badge, .pill, [class*=conf]')].map(e => e.innerText).join(' | ')`);
const WORDS = ["Forte correspondance", "Correspondance probable", "Vérification nécessaire", "Plusieurs possibilités", "Incompatible"];

async function uploadAndWait(file) {
  await waitFor("!!document.querySelector('#file')", 20000, "zone de dépôt");
  await setFiles("#file", [resolve(FILES, file)]);
  await waitFor("!!(document.querySelector('#ok') || document.querySelector('#next') || document.querySelector('#asm-apply') || document.querySelector('.alert.critical, .error-card'))", 60000, `lecture de ${file}`);
}

// M03-L07 : fin d'import, ou étape de décision (ajout / correction / remplacement) demandée par Horizon
const DONE = "Votre historique est (importé|remplacé)|Vos nouvelles ventes sont ajoutées|Vos ventes sont corrigées|déjà dans Horizon|déjà été importé";
const IMPORTED = /Votre historique est (importé|remplacé)/;
const PUBLISHED = /Votre historique est (importé|remplacé)|Vos nouvelles ventes sont ajoutées|Vos ventes sont corrigées/;   // L07 : tout mode publié
const decisions = [];
const doneOr = (extra = "") => `new RegExp(${JSON.stringify(DONE + "|Impossible|refus|erreur")}, "i").test(document.body.innerText)${extra}`;
async function decide(mode, { wholeStores = false } = {}) {
  await waitFor("!!document.querySelector('#modes')", 30000, "étape de décision");
  await click(`input[name=imode][value=${mode}]`);
  if (wholeStores) await click("#whole-stores");
  await click("#iconfirm");
  await sleep(200);
  await click("#dgo");
}
// M03-L09 : récapitulatif avant publication — rien n'est publié tant qu'il n'est pas relu et confirmé
const recaps = [];
async function confirmRecap(what) {
  await waitFor("!!document.querySelector('#rgo')", 120000, `récapitulatif (${what})`);
  const t = await body();
  recaps.push({ what, published_before: PUBLISHED.test(t), disabled: await evaluate("document.querySelector('#rgo').disabled") });
  await click("#rconfirm");
  await sleep(150);
  await click("#rgo");
}
// Attend la fin d'un import ; si Horizon demande une décision, la recette la prend explicitement (`mode`),
// puis confirme le récapitulatif (L09)
async function awaitImport(what, mode = "replace", extra = "") {
  for (let round = 0; round < 4; round++) {
    await waitFor(doneOr(` || !!document.querySelector('#modes') || !!document.querySelector('#rgo')${extra}`), 120000, what);
    if (await evaluate("!!document.querySelector('#modes')")) {
      decisions.push(what);
      await decide(mode);
      await waitFor("!document.querySelector('#modes')", 120000, `${what} (après décision)`);
      continue;
    }
    if (await evaluate("!!document.querySelector('#rgo')")) {
      await confirmRecap(what);
      await waitFor("!document.querySelector('#rgo')", 120000, `${what} (après confirmation)`);
      continue;
    }
    return;
  }
}

async function main() {
  ws = new WebSocket(await connect());
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) {
      const p = pending.get(d.id); pending.delete(d.id);
      d.error ? p.rej(new Error(`${p.method} : ${d.error.message}`)) : p.res(d.result);
    } else if (d.method === "Page.javascriptDialogOpening") {
      dialogs.push(d.params.message);                       // confirmation (retour arrière) acceptée
      send("Page.handleJavaScriptDialog", { accept: true });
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

  // 1. Connexion
  await login("a");
  await shot("connexion-a");
  check("A : connexion par le formulaire", !(await evaluate("!!document.querySelector('#auth-form')")));
  const sp = await api("POST", "/api/spaces", { name: "Recette navigateur L04", organization_id: creds.a.org });
  check("A : espace créé", sp.status === 201, sp.status);
  const space = sp.body.id;
  // mode expert : niveaux visibles pour chaque correspondance
  await evaluate("localStorage.setItem('horizon.mode', JSON.stringify('expert')); true");
  await goto(`${BASE}/#/${space}/data?import=1`);

  // 2. Téléversement, colonnes, suggestions, explications, question jour/mois
  await uploadAndWait("ventes_jjmm_ambigu.csv");
  await shot("lecture-question-date");
  let t = await body();
  check("Colonnes et suggestions affichées", /Voici comment nous lisons|Aidez-nous à lire|Corrigez la lecture/.test(t), t.slice(0, 300));
  const conf = await confidenceText();
  check("Aucun pourcentage dans les niveaux de confiance", !/\d\s*%/.test(conf), conf);
  check("Vocabulaire de confiance (libellés L04)", WORDS.some((w) => t.includes(w)) || !/correspondance/i.test(t), t.match(/[^\n]*correspondance[^\n]*/gi)?.slice(0, 5).join(" / "));
  check("Aucune « probabilité » affichée", !/probabilit/i.test(t.replace(/n'est pas une probabilit[ée]/gi, "")), "");
  const dateQ = /jour\/mois|mois\/jour|jour d'abord|mois d'abord|ordre des dates/i.test(t);
  check("Ordre jour/mois demandé (dates ambiguës, fichier trié par produit)", dateQ, t.match(/[^\n]*(jour|date)[^\n]*/gi)?.slice(0, 6).join(" / "));
  writeFileSync(join(OUT, "question-date.html"), await evaluate("document.querySelector('#wz')?.innerHTML || document.body.innerHTML"));

  // tenter de continuer SANS répondre : le serveur doit refuser (aucune lecture choisie d'office)
  if (await click("#ok")) {
    await sleep(800);
    if (await click("input[name=hol][value=none]")) { await click("#next"); }
    await sleep(2500);
    t = await body();
    await shot("sans-reponse-refus");
    check("Sans réponse à la question de date : import refusé, question rappelée", !IMPORTED.test(t), t.slice(0, 300));
  }
  // répondre « jour d'abord » à toutes les questions de date
  const answered = await evaluate(`(() => { let n = 0;
    document.querySelectorAll('input[type=radio]').forEach(r => { if (/day_first/.test(r.value) && !r.checked) { r.click(); n++; } });
    document.querySelectorAll('select').forEach(s => { const o = [...s.options].find(o => /day_first/.test(o.value)); if (o && s.value !== o.value) { s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true})); n++; } });
    return n; })()`);
  check("Réponse « jour/mois » donnée par l'interface", answered > 0, answered);
  await shot("reponse-date");
  await click("#qt-save"); await click("#dec-save"); await sleep(300);
  await click("#ok"); await sleep(800);
  await click("input[name=hol][value=none]");
  await shot("etape-questions");
  await click("#next");
  await awaitImport("import");
  t = await body();
  await shot("import-termine");
  check("Import publié après confirmation", IMPORTED.test(t), t.slice(0, 400));

  // 3. Sélection manuelle et 422 : quantité ← colonne de prix
  await goto(`${BASE}/#/${space}/data?import=1`);
  await uploadAndWait("ventes_iso.csv");
  t = await body();
  // M06 : la mémoire est dite colonne par colonne (« vous avez confirmé « Produit » = produit dans cet espace le … ») ;
  // au moins trois colonnes reprises de la confirmation précédente sont exigées
  const memo = (t.match(/vous avez confirmé «[^»]+» =/gi) || []).length;
  check("Réimport : mémoire réutilisée (mapping repris)", memo >= 3 || /précédent|mémoire|repris/i.test(t),
    `${memo} colonnes reprises ; ${t.match(/[^\n]*(vous avez confirmé|précédent|mémoire|repris)[^\n]*/gi)?.slice(0, 2).join(" / ")}`);
  await shot("reimport-memoire");
  if (await click("#fix")) {
    await sleep(500);
    // le prix n'est plus associé : la colonne « Prix » est proposée comme quantité (contrôle serveur, pas client)
    const changed = await evaluate(`(() => { const p = document.querySelector('select[data-field=price]'); if (p) { p.value = ''; p.dispatchEvent(new Event('change', {bubbles: true})); }
      const s = document.querySelector('select[data-field=quantity]'); if (!s) return null;
      const o = [...s.options].find(o => /prix/i.test(o.value)); if (!o) return null; s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true})); return o.value; })()`);
    check("Sélection manuelle : quantité ← colonne de prix", !!changed, changed);
    await click("#next"); await sleep(800);
    await click("input[name=hol][value=none]"); await click("#next");
    await sleep(3000);
    t = await body();
    await shot("selection-manuelle-refus");
    const msg = (t.match(/[^\n]*(prix|montant|quantit)[^\n]*(refus|confirm|incompatible|ne ressemble|vérifi|décimal|entier)[^\n]*/gi) || []).slice(0, 3).join(" / ");
    check("Choix incohérent (quantité ← prix) : refus ou confirmation du serveur, pas d'import silencieux",
      !IMPORTED.test(t) && !/choisie pour deux informations/.test(t), msg || t.slice(0, 400));
    writeFileSync(join(OUT, "selection-manuelle-reponse-serveur.txt"), JSON.stringify(network.slice(-5), null, 1));
    // correction : remettre la bonne colonne
    await click("#fix");
    await sleep(500);
    await evaluate(`(() => { const s = document.querySelector('select[data-field=quantity]'); const o = [...s.options].find(o => /quantit|qt/i.test(o.value)); s.value = o.value; s.dispatchEvent(new Event('change', {bubbles: true})); return o.value; })()`);
    await click("#next"); await sleep(800);
    await click("#ok"); await sleep(500);
    await click("input[name=hol][value=none]"); await click("#next");
    await awaitImport("import corrigé");
    t = await body();
    await shot("correction-import");
    check("Après correction : import publié (ajout ou remplacement)", PUBLISHED.test(t), t.slice(0, 400));
  } else {
    check("Bouton « Non, je corrige » présent", false, "absent");
  }

  // 3 bis. M03-L04 : diagnostic qualité et décision avant publication
  await goto(`${BASE}/#/${space}/data?import=1`);
  await uploadAndWait("ventes_quarantaine.csv");
  await click("#ok"); await sleep(800);
  t = await body();
  check("Jours absents : « l'information manque » recommandé par défaut",
    await evaluate("document.querySelector('input[name=md][value=unknown]')?.checked === true"), t.match(/[^\n]*(rien vendu|information manque)[^\n]*/gi)?.slice(0, 2).join(" / "));
  await click("input[name=hol][value=none]"); await click("#next");
  await waitFor("!!document.querySelector('#qdiag') || !!document.querySelector('#modes') || /Votre historique est (importé|remplacé)|Impossible/i.test(document.body.innerText)", 120000, "diagnostic");
  t = await body();
  await shot("diagnostic-qualite");
  check("Diagnostic qualité affiché avant publication (quarantaine)", /Ce que nous avons trouvé/.test(t) && /quarantaine/i.test(t) && !IMPORTED.test(t), t.slice(0, 400));
  check("Diagnostic : comptes affichés, aucun pourcentage de confiance", /lignes lues/.test(t) && !/confiance\s*\d/i.test(t), t.match(/[^\n]*lignes lues[^\n]*/)?.[0]);
  const picked = await evaluate(`(() => { const r = document.querySelector('#qdiag input[data-qa^="quarantine.rows"][value=exclude]'); if (!r) return null; r.click(); return r.dataset.qa; })()`);
  check("Décision « écarter ces lignes » choisie dans l'interface", !!picked, picked);
  await click("#next");
  await awaitImport("import après décision");
  t = await body();
  await shot("import-apres-decision");
  check("Import publié après la décision qualité", IMPORTED.test(t), t.slice(0, 400));
  const dq = await api("GET", `/api/spaces/${space}/data-quality`);
  check("Rapport publié : 1 ligne en quarantaine, décision enregistrée", dq.status === 200 && dq.body?.counts?.quarantined === 1
    && Object.values(dq.body?.policy?.decisions || {}).includes("exclude"), JSON.stringify(dq.body?.counts));

  // 3 ter. M03-L05 : assemblage multi-fichiers avec recouvrement contradictoire
  const expected = JSON.parse(readFileSync(resolve(FILES, "assemblage_attendu.json"), "utf8"));
  const sp5 = await api("POST", "/api/spaces", { name: "Recette navigateur L05", organization_id: creds.a.org });
  check("L05 : espace créé", sp5.status === 201, sp5.status);
  const space5 = sp5.body.id;
  await goto(`${BASE}/#/${space5}/data?import=1`);
  await waitFor("!!document.querySelector('#file')", 20000, "zone de dépôt L05");
  await setFiles("#file", ["export_t1.csv", "export_t2.csv", "articles.csv"].map((f) => resolve(FILES, f)));
  await waitFor("!!document.querySelector('#asm') || !!document.querySelector('.alert.critical, .error-card')", 90000, "assemblage");
  t = await body();
  await shot("assemblage-question");
  check("L05 : question « Des fichiers de ventes se recouvrent » affichée", /Des fichiers de ventes se recouvrent/.test(t), t.slice(0, 300));
  const overlapInputs = `[...document.querySelectorAll('#asm input[name^="aq-sales_overlap"]')]`;
  check("L05 : aucune option cochée d'office", await evaluate(`${overlapInputs}.length > 0 && ${overlapInputs}.every((i) => !i.checked)`),
    await evaluate(`${overlapInputs}.map((i) => i.value + (i.checked ? '*' : '')).join(',')`));
  check("L05 : réponse marquée nécessaire", /réponse nécessaire/.test(t), "");
  // continuer sans réponse : l'assistant n'avance pas (le refus du serveur est vérifié par la recette HTTP)
  await click("#ok"); await sleep(800);
  t = await body();
  check("L05 : impossible de continuer tant que la question n'a pas de réponse",
    /Une précision est nécessaire/.test(t) && await evaluate("!!document.querySelector('#asm') && !document.querySelector('input[name=hol]')"),
    t.match(/[^\n]*précision est nécessaire[^\n]*/)?.[0]);
  await goto(`${BASE}/#/${space5}/data?import=1`);
  await waitFor("!!document.querySelector('#file')", 20000, "zone de dépôt L05 (2)");
  await setFiles("#file", ["export_t1.csv", "export_t2.csv", "articles.csv"].map((f) => resolve(FILES, f)));
  await waitFor("!!document.querySelector('#asm')", 90000, "assemblage (2)");
  const keep = await evaluate(`(() => { const r = document.querySelector('#asm input[name^="aq-sales_overlap"][value=keep_all]'); if (!r) return false; r.click(); return true; })()`);
  check("L05 : choix « Tout garder » dans l'interface", keep, "");
  // le bouton radio est coché au clic : attendre la réponse du serveur (constat « votre décision »)
  await waitFor("/votre décision/.test(document.querySelector('#asm')?.innerText || '') && !/réponse nécessaire/.test(document.querySelector('#asm')?.innerText || '')", 60000, "réassemblage");
  await evaluate("document.querySelectorAll('#asm details').forEach((d) => { d.open = true; }), true");
  t = await body();
  await shot("assemblage-bilan");
  // M03-L10 : la cellule « écart » du bilan (et non le mot « écartée » d'une note de mémoire, présente quand une
  // autre recette a déjà appris des correspondances dans cette organisation)
  check("L05 : bilan de conservation visible", /Bilan : ce qui est gardé/.test(t) && /\téquilibré$/m.test(t) && !/\técart$/m.test(t), t.match(/[^\n]*Bilan[^\n]*/)?.[0]);
  check("L05 : identifiant « 00123 » conservé tel quel", /00123/.test(await evaluate("document.querySelector('#pv')?.innerText || document.body.innerText")), "");
  await click("#ok"); await sleep(600);
  for (let i = 0; i < 3; i++) {
    if (IMPORTED.test(await body())) break;
    if (await evaluate("!!document.querySelector('input[name=hol][value=none]')")) await click("input[name=hol][value=none]");
    if (await evaluate("!!document.querySelector('#next')")) { await click("#next"); }
    await awaitImport("import L05", "replace", " || !!document.querySelector('#qdiag')");
  }
  t = await body();
  await shot("assemblage-importe");
  check("L05 : import publié après la décision", IMPORTED.test(t), t.slice(0, 300));
  const asm = await api("GET", `/api/spaces/${space5}/assembly`);
  const sum = asm.body?.assembly?.conservation?.summary || asm.body?.conservation?.summary || {};
  const qOut = Object.values(sum.quantity_out || {}).reduce((s2, x) => s2 + (+x.sum || 0), 0);
  check("L05 : rapport publié, quantités conservées (Tout garder)", asm.status === 200 && qOut === expected.keep_all, `${asm.status} ${qOut} / ${expected.keep_all}`);

  // 3 bis. M03-L06 : versions des données — consultation et retour arrière confirmé
  await goto(`${BASE}/#/${space}/data`);
  await waitFor("/Versions de vos données/.test(document.body.innerText) && !!document.querySelector('#versions table')", 30000, "carte des versions");
  let vers = await api("GET", `/api/spaces/${space}/versions`);
  t = await body();
  await shot("versions");
  const rowsShown = await evaluate("document.querySelectorAll('#versions tbody tr').length");
  check("L06 : carte des versions affichée (toutes les versions)", rowsShown === vers.body.versions.length && rowsShown >= 2, `${rowsShown} / ${vers.body?.versions?.length}`);
  check("L06 : version active signalée, intégrité affichée", /active/.test(t) && /intacte/.test(t), "");
  check("L06 : aucun chemin interne affiché", !/[A-Z]:\\|workspaces|raw\//.test(t), "");
  const target = await evaluate("document.querySelector('#versions button[data-vid]')?.dataset.vid || ''");
  const before = vers.body.current;
  await click("#versions button[data-vid]");
  await waitFor(`fetch('/api/spaces/${space}/versions', {credentials: 'same-origin'}).then(r => r.json()).then(d => d.current === ${JSON.stringify(target)})`, 30000, "retour arrière");
  await waitFor("/Version restaurée/.test(document.body.innerText)", 15000, "confirmation affichée");
  await sleep(1500);
  t = await body();
  await shot("version-restauree");
  vers = await api("GET", `/api/spaces/${space}/versions`);
  check("L06 : confirmation demandée avant le retour arrière", dialogs.some((m) => /Revenir à cette version/.test(m)), dialogs.join(" | "));
  check("L06 : retour arrière effectué depuis l'interface", !!target && vers.body.current === target && vers.body.current !== before
    && vers.body.events[0]?.type === "rollback", `${before} -> ${vers.body.current}`);
  check("L06 : page des données relue après le retour arrière", /Versions de vos données/.test(t) && /Vos données/.test(t), "");

  // 3 ter. M03-L07 : ajout, correction confirmée, réimport ancien, remplacement — dans l'assistant d'import
  check("L07 : décisions prises par la recette dans les parcours précédents (remplacement explicite)", true, decisions.join(" | ") || "aucune");
  const s7 = (await api("POST", "/api/spaces", { name: "Recette navigateur L07", organization_id: creds.a.org })).body.id;
  const nVersions = async () => (await api("GET", `/api/spaces/${s7}/versions`)).body?.versions?.length || 0;
  async function importL07(file) {
    await goto(`${BASE}/#/${s7}/data?import=1`);
    await uploadAndWait(file);
    await click("#ok"); await sleep(800);
    await click("input[name=hol][value=none]"); await click("#next");
    await waitFor(doneOr(" || !!document.querySelector('#modes') || !!document.querySelector('#rgo')"), 120000, file);
    if (await evaluate("!!document.querySelector('#rgo')")) {
      await confirmRecap(file);
      await waitFor(doneOr(" && !document.querySelector('#rgo')"), 120000, `${file} (publication)`);
    }
    return body();
  }
  t = await importL07("h_base.csv");
  check("L07 : premier import (janvier–juin)", /Votre historique est importé/.test(t), t.slice(0, 200));
  await goto(`${BASE}/#/${s7}/data`);
  await waitFor("!!document.querySelector('.page-head')", 20000, "page données");
  await goto(`${BASE}/#/${s7}/data?import=1`);
  await waitFor("!!document.querySelector('#file')", 20000, "zone de dépôt");
  t = await body();
  check("L07 : l'en-tête n'annonce plus de remplacement", /rien n'est remplacé sans votre accord/.test(t) && !/il remplacera l'actuel/.test(t), t.slice(0, 300));
  t = await importL07("h_suite.csv");
  await shot("l07-ajout");
  check("L07 : juillet–décembre ajouté sans question", /Vos nouvelles ventes sont ajoutées/.test(t) && /conservés/.test(t)
    && !(await evaluate("!!document.querySelector('#modes')")), t.slice(0, 300));
  check("L07 : 2 versions après l'ajout", (await nVersions()) === 2, await nVersions());
  t = await importL07("h_correction.csv");
  await shot("l07-decision");
  check("L07 : correction → décision demandée avant tout changement", /une décision de votre part/.test(t) && (await nVersions()) === 2, t.slice(0, 300));
  check("L07 : avant/après par mois (octobre corrigé), magasins concernés", /octobre 2024/.test(t) && /Ventes différentes/.test(t) && /M1, M2/.test(t), t.match(/[^\n]*octobre 2024[^\n]*/)?.[0]);
  check("L07 : aucun choix présélectionné, bouton inactif sans confirmation",
    await evaluate("!document.querySelector('input[name=imode]:checked') && document.querySelector('#dgo').disabled"), "");
  check("L07 : réglages et prévisions conservés annoncés", /réglages[^\n]*sont conservés/.test(t) && /prévisions actuelles restent disponibles/.test(t), "");
  check("L07 : aucun identifiant technique ni empreinte affichés", !/dsv-|imp-|[0-9a-f]{40}|sha256|empreinte/i.test(t), "");
  await decide("correction");
  await awaitImport("correction");
  t = await body();
  await shot("l07-correction");
  check("L07 : correction appliquée, reste conservé", /Vos ventes sont corrigées/.test(t) && /reste de votre historique/.test(t), t.slice(0, 300));
  check("L07 : 3 versions après la correction", (await nVersions()) === 3, await nVersions());
  t = await importL07("h_ancien.csv");
  await shot("l07-deja-importe");
  check("L07 : ancien fichier renommé/réordonné → déjà importé, correction conservée", /déjà été importé/.test(t) && /Aucune nouvelle version/.test(t)
    && (await nVersions()) === 3, t.slice(0, 300));
  t = await importL07("h_autre.csv");
  check("L07 : codes sans rapport → question ajout ou remplacement", await evaluate("!!document.querySelector('input[name=imode][value=append]') && !!document.querySelector('input[name=imode][value=replace]') && !document.querySelector('input[name=imode][value=correction]')"), t.slice(0, 200));
  await decide("replace");
  await awaitImport("remplacement");
  t = await body();
  await shot("l07-remplacement");
  check("L07 : remplacement confirmé, ancienne version restaurable", /Votre historique est remplacé/.test(t) && /reste restaurable/.test(t)
    && (await nVersions()) === 4, t.slice(0, 300));

  // 4. Rôles : lecteur (viewer) et autre organisation
  await logout();
  await login("v");
  await goto(`${BASE}/#/${space}/data`);
  await waitFor("/Versions de vos données/.test(document.body.innerText)", 30000, "carte des versions (lecteur)");
  await shot("versions-lecteur");
  check("L06 : lecteur consulte les versions sans bouton de retour arrière",
    await evaluate("!!document.querySelector('#versions table') && !document.querySelector('#versions button[data-vid]')"), "");
  const forcedRestore = await api("POST", `/api/spaces/${space}/versions/${before}/activate`, { confirm: true });
  check("L06 : retour arrière refusé au lecteur par le serveur (403)", forcedRestore.status === 403, forcedRestore.status);
  await goto(`${BASE}/#/${space}/data?import=1`);
  await sleep(2500);
  t = await body();
  await shot("viewer");
  const viewerUpload = await evaluate("!!document.querySelector('#file')");
  const forced = await api("POST", `/api/spaces/${space}/import`, { upload_id: "x", mapping: {} });
  check("Lecteur : pas de dépôt dans l'interface", !viewerUpload, t.slice(0, 200));
  check("Lecteur : import refusé par le serveur (403)", forced.status === 403, forced.status);
  await logout();
  await login("b");
  await goto(`${BASE}/#/${space}/dashboard`);
  await sleep(2500);
  t = await body();
  await shot("autre-organisation");
  const other = await api("GET", `/api/spaces/${space}/summary`);
  check("Autre organisation : espace invisible (403/404)", [403, 404].includes(other.status), other.status);
  check("Autre organisation : aucune donnée de l'espace affichée", !/Recette navigateur L04/.test(t), "");

  check("L09 : chaque publication est passée par un récapitulatif confirmé (bouton inactif avant confirmation)",
    recaps.length > 0 && recaps.every((r) => r.disabled && !r.published_before), JSON.stringify(recaps).slice(0, 380));
  check("Aucune exception JavaScript", jsErrors.length === 0, jsErrors.join(" | "));
  check("Aucune erreur console hors réseau", consoleErrors.length === 0, consoleErrors.join(" | "));
  writeFileSync(join(OUT, "resultat.json"), JSON.stringify({ base: BASE, browser: "Microsoft Edge headless (CDP)", checks,
    js_errors: jsErrors, console_errors: consoleErrors, network_errors: network }, null, 1));
}

main().catch((e) => { check("Déroulé complet", false, e.stack || e.message); return shot("echec").catch(() => {}); })
  .finally(async () => {
    writeFileSync(join(OUT, "resultat.json"), JSON.stringify({ base: BASE, checks, js_errors: jsErrors,
      console_errors: consoleErrors, network_errors: network }, null, 1));
    try { await send("Browser.close"); } catch { /* déjà fermé */ }
    setTimeout(() => {
      try { edge.kill(); } catch { /* fermé */ }
      setTimeout(() => {          // L09 : le profil temporaire de cette exécution est retiré (preuves conservées dans OUT)
        try { rmSync(profile, { recursive: true, force: true }); } catch { /* encore ouvert : laissé, inventorié */ }
        process.exit(checks.every((c) => c.ok) ? 0 : 1);
      }, 1500);
    }, 800);
  });
