// Recette M06-L03-A (UX-32) : données affichées après une fin de session ou un retrait de droits. Lancée AVANT la
// correction (reproduction) puis APRÈS. Instance QA isolée (jamais le port 8000), comptes synthétiques.
// Écritures : rôle de l'analyste passé à « lecteur » puis rétabli ; un espace vide créé puis supprimé.
//   node tests/e2e/recette_m06_l03_session.mjs <port> <creds.json> <rapport.json>
import { readFileSync } from "node:fs";
import { httpSession, launch, report, save, sleep } from "./cdp.mjs";

const [PORT, CREDS, REPORT] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2";
const rep = report("ux32-session");
const { check } = rep;
const measures = {};

const noData = (t) => t.eval("!document.querySelector('#view') && !document.querySelector('#sidebar')");
const authShown = (t) => t.eval("!!document.querySelector('#auth-form')");
const notice = (t) => t.eval("document.querySelector('#auth-notice')?.textContent || ''");
const meCount = (t) => t.requests.filter((u) => u.includes("/api/auth/me")).length;

async function cachedPages(t) {
  // Synthèse, puis Prévisions préchargées : la navigation suivante est servie par le cache de l'interface
  await t.view(BASE, S, "dashboard");
  await sleep(2500);
  return !(await noData(t));
}
const pre = (id, ok) => { if (!ok) check(`${id} (précondition : données affichées)`, false); return ok; };

const br = await launch(9391);
let code = 1;
try {
  const A = await br.open(), B = await br.open();
  const admin = await httpSession(BASE, creds.a);

  // 1. Expiration (cookie de session perdu, inconnu du navigateur jusqu'à la lecture suivante)
  await A.login(BASE, creds.a);
  pre("expiration", await cachedPages(A));
  await A.send("Network.clearBrowserCookies");
  await A.eval(`(location.hash = '#/${S}/forecasts', true)`);
  await sleep(2500);
  const exp = { data: !(await noData(A)), auth: await authShown(A), msg: await notice(A) };
  check("expiration : aucune donnée affichée à la navigation suivante", !exp.data && exp.auth, JSON.stringify(exp));
  check("expiration : message français explicite", /session a pris fin/i.test(exp.msg), exp.msg);

  // 2. Révocation par changement de rôle (le serveur ferme les sessions)
  await A.login(BASE, creds.n);
  pre("changement de rôle", await cachedPages(A));
  const mem = await (await admin.call("GET", `/security/organizations/${creds.a.org}/members`)).json();
  const m = (Array.isArray(mem) ? mem : mem.members || []).find((x) => x.email === creds.n.email);
  const uid = m?.user_id || m?.id;
  await admin.call("PATCH", `/security/organizations/${creds.a.org}/members/${uid}`, { role: "viewer" });
  await A.eval(`(location.hash = '#/${S}/forecasts', true)`);
  await sleep(2500);
  check("changement de rôle : page en cache non affichée, retour à la connexion", (await noData(A)) && (await authShown(A)));
  await admin.call("PATCH", `/security/organizations/${creds.a.org}/members/${uid}`, { role: m?.role || "analyst" });

  // 3. Retrait d'accès à un espace (supprimé par un autre administrateur), session toujours valide
  const name = `Recette L03 éphémère ${Date.now() % 100000}`;
  const created = await (await admin.call("POST", "/spaces", { name, organization_id: creds.a.org })).json();
  await A.login(BASE, creds.a);
  await A.view(BASE, created.id, "dashboard");
  const del = await admin.call("DELETE", `/spaces/${created.id}`, { confirm: name });
  await A.eval(`(location.hash = '#/${created.id}/data', true)`);
  await sleep(3000);
  const h3 = await A.hash();
  const t3 = await A.eval("document.body.innerText");
  check("retrait d'un espace : plus aucune vue de cet espace, autre espace ouvert", del.ok && !h3.includes(created.id) && !!(await A.eval("!!document.querySelector('#view')")), `${del.status} ${h3}`);
  check("retrait d'un espace : explication affichée", /n'est plus accessible|n’est plus accessible/.test(t3), t3.slice(0, 120).replace(/\s+/g, " "));

  // 4. Déconnexion dans un autre onglet : purge sans interaction
  await A.login(BASE, creds.a);
  await B.view(BASE, S, "forecasts");
  pre("déconnexion", !(await noData(B)));
  await A.click("[data-action=logout]");
  await sleep(2500);
  const b4 = { data: !(await noData(B)), auth: await authShown(B) };
  check("déconnexion dans un autre onglet : données retirées de l'onglet resté ouvert", !b4.data && b4.auth, JSON.stringify(b4));

  // 5. Précédent / suivant après la purge
  await B.history(-1);
  check("précédent après purge : aucune donnée", await noData(B));
  await B.history(1);
  check("suivant après purge : aucune donnée", await noData(B));

  // 6. Restauration depuis le cache du navigateur (bfcache)
  await A.login(BASE, creds.a);
  await A.view(BASE, S, "dashboard");
  pre("bfcache", !(await noData(A)));
  await A.eval("(window.__horizonMarker = 1, true)");
  await A.send("Page.navigate", { url: `${BASE}/favicon.svg` }); await sleep(800);
  await A.send("Network.clearBrowserCookies");
  await A.history(-1); await sleep(1300);
  const restored = await A.eval("window.__horizonMarker === 1");
  check("retour depuis le cache du navigateur : aucune donnée", await noData(A), restored ? "page restaurée depuis le bfcache" : "page rechargée (pas de bfcache)");
  measures.bfcache_restored = restored;

  // 7. Retour sur un onglet inactif
  await A.login(BASE, creds.a);
  await A.view(BASE, S, "dashboard");
  pre("onglet inactif", !(await noData(A)));
  await A.eval("(Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true}), document.dispatchEvent(new Event('visibilitychange')), true)");
  await A.send("Network.clearBrowserCookies");
  await A.eval("(Object.defineProperty(document, 'visibilityState', {value: 'visible', configurable: true}), document.dispatchEvent(new Event('visibilitychange')), true)");
  await sleep(2500);
  check("retour sur l'onglet : session vérifiée, données retirées", (await noData(A)) && (await authShown(A)));

  // 8. Réponse tardive d'une requête émise avant la fin de session
  await A.login(BASE, creds.a);
  await A.view(BASE, S, "dashboard");
  // le préchargement (400 ms après l'affichage, plus tard dans un onglet en arrière-plan) peut avoir mis la page
  // Fiabilité en cache : on le laisse finir puis on vide le cache, pour que la navigation émette une vraie requête
  await sleep(2500);
  await A.eval("import('/assets/js/api.js').then((m) => (m.clearCache(), true))");
  await A.send("Fetch.enable", { patterns: [{ urlPattern: `*/api/spaces/${S}/performance*`, requestStage: "Response" }] });
  A.paused.length = 0;
  await A.eval(`(location.hash = '#/${S}/models', true)`);
  for (let i = 0; i < 80 && !A.paused.length; i++) await sleep(100);
  const late = A.paused.shift();
  await A.send("Network.clearBrowserCookies");
  await A.eval("(Object.defineProperty(document, 'visibilityState', {value: 'visible', configurable: true}), document.dispatchEvent(new Event('visibilitychange')), true)");
  await sleep(1500);
  if (late) await A.send("Fetch.continueRequest", { requestId: late.requestId }).catch(() => {});
  await sleep(1500);
  await A.send("Fetch.disable");
  check("réponse tardive après la fin de session : jamais affichée", !!late && (await noData(A)), late ? "réponse retenue puis libérée" : "aucune requête retenue");

  // 9. Deux onglets, autre personne connectée dans le premier
  await A.login(BASE, creds.a);
  await B.view(BASE, S, "dashboard");
  const whoB = await B.text(".ident");
  await A.login(BASE, creds.v);
  await sleep(2500);
  const whoB2 = await B.eval("document.querySelector('.ident')?.innerText || ''");
  check("changement de personne dans un autre onglet : l'onglet resté ouvert ne garde pas l'ancienne identité",
    (await noData(B)) || (whoB2 && whoB2 !== whoB && /Lecteur/.test(whoB2)), `${whoB.replace(/\s+/g, " ")} → ${whoB2.replace(/\s+/g, " ") || "connexion"}`);

  // 10. 403 ponctuel ≠ 401 : la session reste ouverte
  await A.view(BASE, S, "dashboard");
  const st = await A.eval(`import('/assets/js/api.js').then((m) => m.api.setExclusions(${JSON.stringify(S)}, []).then(() => 200, (e) => e.status))`);
  await sleep(800);
  check("403 (action interdite au lecteur) : session et page conservées", st === 403 && !(await noData(A)), `HTTP ${st}`);

  // 11. Coût : vérifications de session pendant 10 navigations
  await A.login(BASE, creds.a);
  await cachedPages(A);
  const before = meCount(A);
  const t0 = Date.now();
  for (let i = 0; i < 5; i++) {
    await A.eval(`(location.hash = '#/${S}/forecasts', true)`); await A.settled(); await sleep(200);
    await A.eval(`(location.hash = '#/${S}/dashboard', true)`); await A.settled(); await sleep(200);
  }
  measures.auth_me_for_10_navigations = meCount(A) - before;
  measures.ms_for_10_navigations = Date.now() - t0;
  check("coût mesuré : au plus une vérification par navigation", measures.auth_me_for_10_navigations <= 10, JSON.stringify(measures));
  // 9. Fenêtres d'administration des espaces, chargées à la demande (space_admin.js) : ouvertes puis annulées
  await A.login(BASE, creds.a);
  await A.view(BASE, S, "dashboard");
  await A.click("#space-btn"); await sleep(300);
  await A.click("[data-action=new-space]"); await sleep(1200);
  const nw = await A.eval("!!document.querySelector('#new-space input[name=name]')");
  await A.click("#new-space [data-close]"); await sleep(400);
  await A.click("#space-btn"); await sleep(300);
  await A.click("[data-action=delete-space]"); await sleep(1200);
  const dl = await A.eval("(() => { const b = document.querySelector('#del-space button[type=submit]'); return !!b && b.disabled; })()");
  await A.click("#del-space [data-close]");
  // onglet en arrière-plan : minuteries ralenties par le navigateur, on attend la fermeture effective
  await A.waitFor("!document.querySelector('#del-space')", 5000).catch(() => {});
  const still = await A.eval("JSON.stringify({ view: !!document.querySelector('#view'), del: !!document.querySelector('#del-space'), hash: location.hash })");
  check("création et suppression d'espace chargées à la demande : fenêtres ouvertes, suppression verrouillée sans confirmation", nw && dl && JSON.parse(still).view && !JSON.parse(still).del, JSON.stringify({ nw, dl, still }));

  check("aucune erreur JavaScript", ![...A.errors, ...B.errors].length, [...A.errors, ...B.errors].join(" | "));
  code = save(REPORT, rep, { measures }) ? 1 : 0;
  await A.close(); await B.close();
} catch (e) { console.error(e); } finally { await br.close(); }
process.exit(code);
