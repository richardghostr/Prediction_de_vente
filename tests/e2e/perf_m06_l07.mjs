// Mesures navigateur M06-L07 (§19) : JavaScript chargé à l'ouverture (gzip, hors bibliothèque de graphiques), page
// Prévisions (premier affichage), fiche produit (ouverture : médiane et p95 sur des fiches successives), temps
// serveur vus du navigateur (overview, card), 50 navigations dans l'univers Prévoir (tas JS, nœuds, écouteurs après
// ramasse-miettes). Serveur QA isolé, données synthétiques ; aucune écriture.
//   node tests/e2e/perf_m06_l07.mjs <port> <creds.json> <espace> <sortie.json>
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, S, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const res = { date: new Date().toISOString(), espace: S };
const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * (s.length - 1) + 0.5))]; };
const br = await launch(9476);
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
  const api = async (re) => t.eval(`performance.getEntriesByType('resource').filter((e) => ${re}.test(e.name)).map((e) => Math.round(e.duration))`);
  // 1. ouverture (Synthèse) : modules chargés, hors bibliothèque de graphiques
  await t.goto(`${base}/#/${encodeURIComponent(S)}/dashboard`); await t.settled(20000); await sleep(1500);
  const first = await loaded();
  res.js_ouverture = await weigh(first.filter((u) => !/echarts/.test(u)));
  res.js_ouverture.echarts_charge = first.some((u) => /echarts/.test(u));
  // 2. page Prévisions : premier affichage (tableau et graphique dessinés)
  const t0 = Date.now();
  await t.eval(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/forecasts`)}, true)`);
  await t.waitFor("!!document.querySelector('#f-table tbody tr') && !!document.querySelector('#fc-chart svg')", 30000);
  res.previsions_premier_affichage_ms = Date.now() - t0;
  const after = await loaded();
  res.js_apres_previsions = { ...(await weigh(after.filter((u) => !/echarts/.test(u)))),
    ajoutes: after.filter((u) => !first.includes(u) && !/echarts/.test(u)).map((u) => u.replace(base, "").replace(/\?.*$/, "")) };
  // 3. fiches successives : clic sur une ligne → réponses affichées ; fermeture entre deux
  const rows = await t.eval("[...document.querySelectorAll('#f-table tbody tr[data-s]')].slice(0, 10).map((r) => [r.dataset.s, r.dataset.p])");
  const card = [];
  for (const [s, p] of rows) {
    const c0 = Date.now();
    await t.eval(`(document.querySelector('#f-table tbody tr[data-s="${s}"][data-p="${p}"]').click(), true)`);
    await t.waitFor("!!document.querySelector('.drawer .fq-list') && !!document.querySelector('#sd-chart svg')", 20000);
    card.push(Date.now() - c0);
    await t.eval("(document.querySelector('.drawer [data-close]').click(), true)");
    await t.waitFor("!document.querySelector('.drawer')", 10000); await sleep(150);
  }
  res.fiche_ms = { n: card.length, mediane: q(card, 0.5), p95: q(card, 0.95), max: Math.max(...card), toutes: card };
  res.serveur_vu_du_navigateur_ms = { overview: await api("/forecasts\\/overview/"), card: await api("/forecasts\\/card/") };
  // 4. 50 navigations dans l'univers Prévoir
  const counters = async () => {
    await t.send("HeapProfiler.collectGarbage"); await sleep(300);
    const dom = await t.send("Memory.getDOMCounters").catch(() => ({}));
    const heap = await t.eval("performance.memory ? performance.memory.usedJSHeapSize : 0");
    return { tas_mio: +(heap / 1048576).toFixed(1), noeuds: dom.nodes ?? null, ecouteurs: dom.jsEventListeners ?? null };
  };
  const enc = encodeURIComponent;
  const views = ["forecasts", "forecasts?h=14", `forecasts?serie=${enc(rows[0].join("|"))}`, "events", "models",
    "models?tab=preparer", "forecasts?h=28", "dashboard"];
  const series = [];
  for (let i = 1; i <= 50; i++) {
    await t.eval(`(location.hash = ${JSON.stringify(`#/${enc(S)}/${views[i % views.length]}`)}, true)`);
    await t.settled(20000); await sleep(300);
    if ([1, 10, 25, 50].includes(i)) series.push({ navigation: i, ...(await counters()) });
  }
  res.navigations = series;
  const a = series[1], z = series.at(-1);
  res.derive_10_50 = { tas_mio: +(z.tas_mio - a.tas_mio).toFixed(1), noeuds: (z.noeuds ?? 0) - (a.noeuds ?? 0), ecouteurs: (z.ecouteurs ?? 0) - (a.ecouteurs ?? 0) };
  res.erreurs_js = t.errors;
} finally {
  await t.close(); await br.close();
  writeFileSync(OUT, JSON.stringify(res, null, 1));
  console.log(JSON.stringify(res, null, 1));
}
