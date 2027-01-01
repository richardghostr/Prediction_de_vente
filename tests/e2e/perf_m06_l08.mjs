// Mesures navigateur M06-L08 (§16) : JavaScript chargé à l'ouverture (gzip, hors bibliothèque de graphiques), premier
// affichage des pages du centre de données, temps serveur vus du navigateur, 40 navigations dans « Données » (tas JS,
// nœuds, écouteurs après ramasse-miettes). Serveur QA isolé, données synthétiques ; aucune écriture.
//   node tests/e2e/perf_m06_l08.mjs <port> <creds.json> <espace> <sortie.json>
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, S, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const res = { date: new Date().toISOString(), espace: S };
const enc = encodeURIComponent;
const br = await launch(9479);
const t = await br.open();
const scripts = new Map();
try {
  await t.send("Network.setCacheDisabled", { cacheDisabled: true });
  await t.size(1366, 900);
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
  await t.goto(`${base}/#/${enc(S)}/dashboard`); await t.settled(20000); await sleep(1500);
  const first = await loaded();
  res.js_ouverture = await weigh(first.filter((u) => !/echarts/.test(u)));
  res.js_ouverture.sous_150_kio = res.js_ouverture.gzip_kio < 150;
  const PAGES = [["apercu", "#dc-dom"], ["importer", "#imp-sales"], ["qualite", "#dq-res h1"], ["historique", "#hist-versions .card"]];
  res.premier_affichage_ms = {};
  for (const [tab, sel] of PAGES) {
    const runs = [];
    for (let k = 0; k < 3; k++) {
      await t.eval(`(location.hash = ${JSON.stringify(`#/${enc(S)}/dashboard`)}, true)`); await t.settled(20000); await sleep(300);
      const t0 = Date.now();
      await t.eval(`(location.hash = ${JSON.stringify(`#/${enc(S)}/data?tab=${tab}`)}, true)`);
      await t.waitFor(`!!document.querySelector(${JSON.stringify(sel)})`, 30000);
      runs.push(Date.now() - t0);
    }
    res.premier_affichage_ms[tab] = { mediane: [...runs].sort((x, y) => x - y)[1], toutes: runs };
  }
  const after = await loaded();
  res.js_apres_donnees = { ...(await weigh(after.filter((u) => !/echarts/.test(u)))),
    ajoutes: after.filter((u) => !first.includes(u) && !/echarts/.test(u)).map((u) => u.replace(base, "").replace(/\?.*$/, "")) };
  res.serveur_vu_du_navigateur_ms = await t.eval(`Object.fromEntries(["data/overview", "data/imports", "data-quality", "versions"].map((k) =>
    [k, performance.getEntriesByType('resource').filter((e) => e.name.includes('/' + k)).map((e) => Math.round(e.duration))]))`);
  const counters = async () => {
    await t.send("HeapProfiler.collectGarbage"); await sleep(300);
    const dom = await t.send("Memory.getDOMCounters").catch(() => ({}));
    const heap = await t.eval("performance.memory ? performance.memory.usedJSHeapSize : 0");
    return { tas_mio: +(heap / 1048576).toFixed(1), noeuds: dom.nodes ?? null, ecouteurs: dom.jsEventListeners ?? null };
  };
  const views = ["data?tab=apercu", "data?tab=importer", "data?tab=qualite", "data?tab=historique", "fill", "stocks?tab=imports"];
  const series = [];
  for (let i = 1; i <= 40; i++) {
    await t.eval(`(location.hash = ${JSON.stringify(`#/${enc(S)}/${views[i % views.length]}`)}, true)`);
    await t.settled(20000); await sleep(300);
    if ([1, 10, 25, 40].includes(i)) series.push({ navigation: i, ...(await counters()) });
  }
  res.navigations = series;
  const a = series[1], z = series.at(-1);
  res.derive_10_40 = { tas_mio: +(z.tas_mio - a.tas_mio).toFixed(1), noeuds: (z.noeuds ?? 0) - (a.noeuds ?? 0), ecouteurs: (z.ecouteurs ?? 0) - (a.ecouteurs ?? 0) };
  res.erreurs_js = t.errors;
} finally {
  await t.close(); await br.close();
  writeFileSync(OUT, JSON.stringify(res, null, 1));
  console.log(JSON.stringify(res, null, 1));
}
