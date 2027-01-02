// Mesures navigateur M06-L06 (§M) : UX-21 (JavaScript chargé à l'ouverture, poids gzip), UX-22 (tas JS et nœuds DOM sur
// 50 navigations, après ramasse-miettes), temps d'affichage de la rubrique « Analyses des ventes ».
//   node tests/e2e/perf_m06_l06.mjs <port> <creds.json> <espace analyses> <sortie.json>
// Serveur QA isolé, données synthétiques ; aucune écriture.
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, S, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const res = { date: new Date().toISOString() };
const br = await launch(9475);
const t = await br.open();
const scripts = new Map();
try {
  await t.send("Network.setCacheDisabled", { cacheDisabled: true });
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  // 1. UX-21 : modules JS réellement chargés à l'ouverture (page d'accueil : Synthèse), puis de la rubrique Analyses
  const loaded = async () => t.eval(`performance.getEntriesByType('resource').filter((e) => /\\.m?js(\\?|$)/.test(e.name)).map((e) => e.name)`);
  const weigh = async (urls) => {
    let raw = 0, gz = 0;
    for (const u of urls) {
      if (scripts.has(u)) { raw += scripts.get(u)[0]; gz += scripts.get(u)[1]; continue; }
      const b = Buffer.from(await (await fetch(u)).arrayBuffer());
      const w = [b.length, gzipSync(b, { level: 6 }).length];
      scripts.set(u, w); raw += w[0]; gz += w[1];
    }
    return { modules: urls.length, brut_kio: Math.round(raw / 1024), gzip_kio: Math.round(gz / 1024) };
  };
  await t.goto(`${base}/#/${encodeURIComponent(S)}/dashboard`); await t.settled(20000); await sleep(1500);
  const first = await loaded();
  res.ux21_ouverture = { ...(await weigh(first)), echarts: first.some((u) => /echarts/.test(u)) };
  const t0 = Date.now();
  await t.eval(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/sales`)}, true)`);
  await t.waitFor("!!document.querySelector('.sa-kpi') && !!document.querySelector('#sa-ts canvas, #sa-ts svg')", 30000);
  res.analyses_premier_affichage_ms = Date.now() - t0;
  const after = await loaded();
  res.ux21_apres_analyses = { ...(await weigh(after)), echarts: after.some((u) => /echarts/.test(u)),
    ajoutes: after.filter((u) => !first.includes(u)).map((u) => u.replace(base, "")) };
  // temps de filtre (aller-retour complet : URL → requête → rendu)
  const times = [];
  for (const q of ["?store=M1", "?unit=kg", "?compare=yoy", "?tab=product&sort=baisse", "?tab=product&tq=007", ""]) {
    const s0 = Date.now();
    await t.eval(`(document.querySelector('.sa-kpi')?.setAttribute('data-old', '1'), location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/sales${q}`)}, true)`);
    await t.waitFor("!!document.querySelector('.sa-kpi') && !document.querySelector('.sa-kpi[data-old]')", 20000);
    times.push([q || "(défaut)", Date.now() - s0]);
  }
  res.filtres_ms = Object.fromEntries(times);
  // 2. UX-22 : 50 navigations entre les vues, tas et nœuds DOM après ramasse-miettes
  const counters = async () => {
    await t.send("HeapProfiler.collectGarbage"); await sleep(300);
    const dom = await t.send("Memory.getDOMCounters").catch(() => ({}));
    const heap = await t.eval("performance.memory ? performance.memory.usedJSHeapSize : 0");
    return { tas_mio: +(heap / 1048576).toFixed(1), noeuds: dom.nodes ?? null, ecouteurs: dom.jsEventListeners ?? null };
  };
  const views = ["dashboard", "forecasts", "sales", "stocks", "data", "sales?tab=product", "models", "sales?compare=yoy"];
  const series = [];
  for (let i = 1; i <= 50; i++) {
    const v = views[i % views.length];
    await t.eval(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/${v}`)}, true)`);
    await t.settled(20000); await sleep(250);
    if (i === 1 || i === 10 || i === 25 || i === 50) series.push({ navigation: i, ...(await counters()) });
  }
  res.ux22 = series;
  const a = series[1], z = series.at(-1);
  res.ux22_derive = { tas_mio: +(z.tas_mio - a.tas_mio).toFixed(1), noeuds: (z.noeuds ?? 0) - (a.noeuds ?? 0), ecouteurs: (z.ecouteurs ?? 0) - (a.ecouteurs ?? 0) };
  res.erreurs_js = t.errors;
} finally {
  await t.close(); await br.close();
  writeFileSync(OUT, JSON.stringify(res, null, 1));
  console.log(JSON.stringify(res, null, 1));
}
