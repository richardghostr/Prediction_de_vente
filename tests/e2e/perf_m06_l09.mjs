// Mesures navigateur M06-L09 (§18) : JavaScript à l'ouverture (gzip, hors bibliothèque de graphiques) et ajouté par
// Mon compte / Administration ; listes de 10, 100 et 1 000 membres ou espaces (fixture `fixture_admin_l09.py`,
// comptes synthétiques « Perf L09 ») : premier affichage, requêtes émises (aucune requête par ligne), filtre, fenêtre
// de rôle ; 50 navigations (mesures aux navigations 10, 28 et 46 : même page, Préférences) dans le compte et l'administration (tas JS, nœuds, écouteurs après ramasse-miettes).
// Serveur QA isolé ; aucune écriture (les fenêtres sont ouvertes puis annulées).
//   node tests/e2e/perf_m06_l09.mjs <port> <creds.json> <perf_creds.json> <espace_donnees> <sortie.json>
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, PCREDS, S, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const perf = JSON.parse(readFileSync(PCREDS, "utf8"));
const res = { date: new Date().toISOString(), fixture: "tests/performance/fixture_admin_l09.py (Perf L09, synthétique)" };
const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))]; };
const br = await launch(9477);
const t = await br.open();
const scripts = new Map();
const apiCalls = () => t.requests.filter((u) => u.includes("/api/"));
try {
  await t.send("Network.setCacheDisabled", { cacheDisabled: true });
  await t.size(1366, 900);
  // 1. JS à l'ouverture (compte de recette, espace avec données) puis ajouté par les pages L09
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  const loaded = async () => t.eval(`performance.getEntriesByType('resource').filter((e) => /\\.m?js(\\?|$)/.test(e.name)).map((e) => e.name)`);
  const weigh = async (urls) => {
    let raw = 0, gz = 0;
    for (const u of urls) {
      if (!scripts.has(u)) { const b = Buffer.from(await (await fetch(u)).arrayBuffer()); scripts.set(u, [b.length, gzipSync(b, { level: 6 }).length]); }
      raw += scripts.get(u)[0]; gz += scripts.get(u)[1];
    }
    return { modules: urls.length, brut_kio: +(raw / 1024).toFixed(1), gzip_kio: +(gz / 1024).toFixed(1) };
  };
  await t.goto(`${base}/#/${encodeURIComponent(S)}/dashboard`); await t.settled(20000); await sleep(1500);
  const first = await loaded();
  res.js_ouverture = await weigh(first.filter((u) => !/echarts/.test(u)));
  res.js_ouverture.limite_gzip_kio = 150;
  for (const v of ["account?tab=profil", "admin?tab=membres"]) { await t.view(base, S, v.split("?")[0], `?${v.split("?")[1]}`); await sleep(800); }
  const after = await loaded();
  const added = after.filter((u) => !first.includes(u) && !/echarts/.test(u));
  res.js_ajoute_compte_administration = { ...(await weigh(added)), modules_ajoutes: added.map((u) => u.replace(base, "").replace(/\?.*$/, "")) };

  // 2. listes : compte dédié (administrateur des organisations Perf L09, pas de la plateforme)
  await t.login(base, perf.p, { theme: "light", mode: "simple" });
  await t.eval("(performance.setResourceTimingBufferSize(10000), true)");
  const spaces = await t.eval("fetch('/api/spaces').then((r) => r.json()).then((d) => d.spaces || d)");
  const home = spaces.find((x) => x.organization_id === perf.orgs.espaces_10)?.id;
  res.espaces_visibles_compte_perf = spaces.length;
  const open = async (tab, org, ready) => {
    const n0 = apiCalls().length;
    const c0 = Date.now();
    await t.eval(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(home)}/admin?tab=${tab}&org=${org}`)}, true)`);
    await t.waitFor(ready, 60000);
    const ms = Date.now() - c0;
    await sleep(500);
    return { ms, requetes_api: apiCalls().slice(n0).map((u) => u.replace(base, "").replace(/[0-9a-f-]{36}/g, "{id}").replace(/\?.*$/, "")) };
  };
  res.membres = {};
  for (const n of [10, 100, 1000]) {
    const org = perf.orgs[`membres_${n}`];
    const runs = [];
    let last;
    for (let i = 0; i < 3; i++) {
      await t.view(base, home, "account", "?tab=profil");
      last = await open("membres", org, `document.querySelectorAll('#mb-rows tr[data-id]').length === ${n}`);
      runs.push(last.ms);
    }
    // filtre : recherche d'un membre précis (calcul local sur la liste déjà lue, aucune requête)
    const n0 = apiCalls().length;
    const f0 = Date.now();
    await t.eval("(() => { const i = document.querySelector('#mb-q'); i.value = '0007'; i.dispatchEvent(new Event('input', { bubbles: true })); return true; })()");
    await t.waitFor("document.querySelectorAll('#mb-rows tr[data-id]').length === 1", 10000);
    const filtre = Date.now() - f0;
    const filtreReq = apiCalls().length - n0;
    // fenêtre de rôle (ouverte, récapitulatif, annulée)
    const d0 = Date.now();
    await t.eval("(document.querySelector('#mb-rows [data-role-of]').click(), true)");
    await t.waitFor("!!document.querySelector('#rl-f')", 10000);
    const dlg = Date.now() - d0;
    await t.eval("(document.querySelector('[data-close]').click(), true)"); await sleep(300);
    res.membres[n] = { premier_affichage_ms: { mediane: q(runs, 0.5), max: Math.max(...runs), toutes: runs }, requetes_api: last.requetes_api,
      filtre_ms: filtre, filtre_requetes_api: filtreReq, fenetre_role_ms: dlg };
  }
  res.espaces = {};
  for (const n of [10, 100, 1000]) {
    const org = perf.orgs[`espaces_${n}`];
    const runs = [];
    let last;
    const rows = Math.min(n, 25);
    for (let i = 0; i < 3; i++) {
      await t.view(base, home, "account", "?tab=profil");
      last = await open("espaces", org, `document.querySelectorAll('#adm-body table tbody tr').length >= ${rows}`);
      runs.push(last.ms);
    }
    const shown = await t.eval("document.querySelectorAll('#adm-body table tbody tr').length");
    const pager = await t.eval("(document.querySelector('#adm-body')?.innerText.match(/Page \\d+ sur \\d+/) || ['une page'])[0]");
    res.espaces[n] = { premier_affichage_ms: { mediane: q(runs, 0.5), max: Math.max(...runs), toutes: runs }, lignes_affichees: shown, pagination: pager,
      requetes_api: last.requetes_api };
  }
  res.serveur_vu_du_navigateur_ms = await t.eval(`(() => { const by = {}; for (const e of performance.getEntriesByType('resource')) {
    const m = e.name.match(/\\/api\\/(admin\\/organizations\\/[^/]+\\/(overview|spaces|invitations|activity)|security\\/organizations\\/[^/]+\\/members|account)/);
    if (m) (by[m[2] || (m[1].includes('members') ? 'members' : m[1])] ||= []).push(Math.round(e.duration)); }
    const out = {}; for (const [k, v] of Object.entries(by)) { const s = v.sort((x, y) => x - y); out[k] = { n: s.length, mediane: s[s.length >> 1], max: s.at(-1) }; } return out; })()`);
  res.serveur_api_spaces_ms = await t.eval(`(async () => { const v = []; for (let i = 0; i < 3; i++) { const t0 = performance.now(); await fetch('/api/spaces'); v.push(Math.round(performance.now() - t0)); } return v; })()`);

  // 3. 50 navigations dans le compte et l'administration
  const counters = async () => {
    await t.send("HeapProfiler.collectGarbage"); await sleep(300);
    const dom = await t.send("Memory.getDOMCounters").catch(() => ({}));
    const heap = await t.eval("performance.memory ? performance.memory.usedJSHeapSize : 0");
    return { tas_mio: +(heap / 1048576).toFixed(1), noeuds: dom.nodes ?? null, ecouteurs: dom.jsEventListeners ?? null };
  };
  const org100 = perf.orgs.membres_100;
  const views = ["account?tab=profil", "account?tab=preferences", "account?tab=securite", "account?tab=droits",
    `admin?tab=organisation&org=${org100}`, `admin?tab=membres&org=${org100}`, `admin?tab=espaces&org=${perf.orgs.espaces_100}`,
    `admin?tab=parametres&org=${perf.orgs.espaces_10}`, `admin?tab=activite&org=${org100}`];
  const series = [];
  for (let i = 1; i <= 50; i++) {
    await t.eval(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(home)}/${views[i % views.length]}`)}, true)`);
    await t.settled(20000); await sleep(300);
    if ([1, 10, 28, 46].includes(i)) series.push({ navigation: i, ...(await counters()) });
  }
  res.navigations = series;
  const a = series[1], z = series.at(-1);
  res.derive_10_46_meme_page = { tas_mio: +(z.tas_mio - a.tas_mio).toFixed(1), noeuds: (z.noeuds ?? 0) - (a.noeuds ?? 0), ecouteurs: (z.ecouteurs ?? 0) - (a.ecouteurs ?? 0) };
  res.erreurs_js = t.errors;
} finally {
  await t.close(); await br.close();
  writeFileSync(OUT, JSON.stringify(res, null, 1));
  console.log(JSON.stringify(res, null, 1));
}
