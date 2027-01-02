// M06-L11 §4 (UX-101) : compléments à `recette_m06_l03_session.mjs` (rejouée telle quelle). Instance QA isolée,
// comptes synthétiques. Aucune donnée n'est modifiée : l'écriture tentée doit être refusée.
// 1. Révocation CÔTÉ SERVEUR (le navigateur garde son cookie) : la session de l'onglet est fermée depuis un autre
//    client avec le même jeton ; l'onglet ne montre plus rien, et un ancien formulaire (jeton CSRF d'avant) est refusé.
// 2. Cache arrière / avant : restauration réelle ou non, avec les motifs publiés par le navigateur ; aucune donnée
//    protégée affichée après une déconnexion puis « précédent ».
//   node tests/e2e/recette_m06_l11_session.mjs <port> <creds.json> <rapport.json>
import { readFileSync } from "node:fs";
import { launch, report, save, sleep } from "./cdp.mjs";

const [PORT, CREDS, REPORT] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2";
const rep = report("m06-l11-session");
const { check } = rep;
const extra = {};
const noData = (t) => t.eval("!document.querySelector('#view') && !document.querySelector('#sidebar')");
const authShown = (t) => t.eval("!!document.querySelector('#auth-form')");

const br = await launch(9392);
let code = 1;
try {
  // 1. révocation serveur
  const A = await br.open();
  await A.login(BASE, creds.a);
  await A.view(BASE, S, "stocks");
  await sleep(2000);
  check("précondition : page de stocks affichée", !(await noData(A)));
  const { cookies } = await A.send("Network.getCookies", { urls: [BASE] });
  const jar = cookies.filter((c) => c.name.startsWith("horizon_")).map((c) => `${c.name}=${c.value}`).join("; ");
  const csrf = decodeURIComponent(cookies.find((c) => c.name === "horizon_csrf")?.value || "");
  const out = await fetch(`${BASE}/api/auth/logout`, { method: "POST", headers: { Cookie: jar, "X-CSRF-Token": csrf } });
  check("révocation : session fermée côté serveur par un autre client", out.ok, `HTTP ${out.status}`);
  const still = (await A.send("Network.getCookies", { urls: [BASE] })).cookies.some((c) => c.name === "horizon_session");
  check("révocation : le navigateur garde son cookie (cas réel d'une session révoquée)", still);
  const stale = await A.eval(`fetch('/api/spaces/${S}/inventory/settings', { method: 'PUT', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': ${JSON.stringify(csrf)} }, body: '{}' }).then((r) => r.status)`);
  check("ancien formulaire (jeton d'avant la révocation) : écriture refusée (401)", stale === 401, `HTTP ${stale}`);
  await A.eval(`(location.hash = '#/${S}/forecasts', true)`);
  await sleep(2500);
  check("révocation : aucune donnée à la navigation suivante, écran de connexion", (await noData(A)) && (await authShown(A)));
  const read = await A.eval(`fetch('/api/spaces/${S}/inventory/items').then((r) => r.status)`);
  check("révocation : lecture protégée refusée (401)", read === 401, `HTTP ${read}`);

  // 2. cache arrière / avant
  const B = await br.open();
  const reasons = [];
  let restored = null;
  const prev = B.ws.onmessage;
  B.ws.onmessage = (ev) => {
    prev(ev);
    const m = JSON.parse(ev.data);
    if (m.method === "Page.backForwardCacheNotUsed") reasons.push(...(m.params.notRestoredExplanations || []).map((x) => `${x.type}:${x.reason}`));
    if (m.method === "Page.frameNavigated" && m.params.type === "BackForwardCacheRestore") restored = true;
  };
  await B.login(BASE, creds.a);
  await B.view(BASE, S, "stocks");
  await sleep(2000);
  await B.goto(`${BASE}/api/health`);
  await B.history(-1);
  await sleep(1500);
  extra.bfcache = { restored: !!restored, reasons };
  check("cache arrière / avant : comportement publié (restauration ou motifs)", restored || reasons.length > 0, JSON.stringify(extra.bfcache));
  check("retour arrière en session valide : page utilisable", !(await noData(B)));
  await B.eval("fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin', headers: { 'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '') } }).then((r) => r.status)");
  await B.goto(`${BASE}/api/health`);
  restored = null;
  await B.history(-1);
  await sleep(2500);
  extra.bfcache_apres_deconnexion = !!restored;
  check("déconnexion puis « précédent » : aucune donnée protégée", (await noData(B)) && (await authShown(B)));
  await B.history(1);
  await B.history(-1);
  await sleep(1500);
  check("déconnexion, « suivant » puis « précédent » : aucune donnée protégée", await noData(B));
  check("aucune erreur JavaScript", ![...A.errors, ...B.errors].length, [...A.errors, ...B.errors].join(" | "));
  code = 0;
} finally {
  code = save(REPORT, rep, extra) ? 1 : code;
  await br.close();
}
process.exit(code);
