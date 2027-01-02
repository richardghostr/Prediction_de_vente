// Mesures navigateur M06-L09-BIS (`docs/module_06/PROTOCOLE_PERF_L09_BIS.md`) sur le serveur QA isolé : référentiel
// volumineux (espace préparé par `setup_m06_l09_bis.py`). Temps ressentis (action → tableau à jour), JavaScript initial
// (fichiers chargés au démarrage, taille gzip calculée sur les fichiers servis), tas JS sur 50 navigations (après
// ramasse-miettes forcé). Aucune donnée réelle.
//   node tests/e2e/perf_m06_l09_bis.mjs <port> <creds.json> <espace> <rapport.json>
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, SPACE, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const pct = (xs, q) => { const s = [...xs].sort((a, b) => a - b); return Math.round(s[Math.min(s.length - 1, Math.round(q * (s.length - 1)))]); };
const stat = (xs) => ({ p50_ms: pct(xs, 0.5), p95_ms: pct(xs, 0.95), n: xs.length });
const gz = async (url) => { const r = await fetch(url); const b = Buffer.from(await r.arrayBuffer()); return { raw: b.length, gzip: gzipSync(b, { level: 6 }).length }; };

const B = await launch(9491);
const t = await B.open();
// toute attente expirée invalide la mesure (jamais de temps compté sur un état non atteint)
const waitLoose = t.waitFor.bind(t);
t.waitFor = async (e, ms) => { if (!(await waitLoose(e, ms))) throw new Error("attente expirée : " + String(e).slice(0, 100)); return true; };
const res = { space: SPACE };
try {
  await t.size(1366, 768);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  // JavaScript initial : coquille + synthèse (premier affichage), mesuré sur les fichiers servis
  await t.send("Performance.enable");
  await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`);
  await t.settled(); await sleep(1500);
  const startJs = await t.eval("performance.getEntriesByType('resource').filter((e) => e.name.endsWith('.js') || e.initiatorType === 'script').map((e) => e.name.split('?')[0])");
  const uniq = [...new Set(startJs)].filter((u) => u.startsWith(base));
  // convention L06-L09 (V-PERF-01) : JS initial HORS bibliothèque de graphiques (`vendor/`), publiée à part
  let raw = 0, gzip = 0, vraw = 0, vgzip = 0;
  const files = [];
  for (const u of uniq) {
    const s = await gz(u);
    const vendor = u.includes("/vendor/");
    if (vendor) { vraw += s.raw; vgzip += s.gzip; } else { raw += s.raw; gzip += s.gzip; }
    files.push({ file: u.replace(base, ""), gzip_kib: +(s.gzip / 1024).toFixed(1), vendor });
  }
  res.js_initial = { files: files.filter((f) => !f.vendor).length, raw_kib: +(raw / 1024).toFixed(1), gzip_kib: +(gzip / 1024).toFixed(1),
    objective_kib: 150, ok: gzip / 1024 < 150, scope: "hors bibliothèque de graphiques (convention V-PERF-01)",
    charts_library_gzip_kib: +(vgzip / 1024).toFixed(1), detail: files };
  const lazy = {};
  for (const f of ["views/catalog.js", "catalog_logic.js", "catalog_label.js"]) lazy[f] = await gz(`${base}/assets/js/${f}`);
  res.js_catalog_lazy = Object.fromEntries(Object.entries(lazy).map(([k, v]) => [k, +(v.gzip / 1024).toFixed(1)]));
  res.catalog_loaded_at_start = uniq.some((u) => u.includes("catalog"));
  // première page (navigation → première ligne affichée) : première visite de la vue, puis 5 fois à chaud
  const ROW = "document.querySelectorAll('.cat-table tbody tr button.cat-code').length > 0";
  const firstPage = [];
  for (let i = 0; i < 6; i++) {
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled();
    const t0 = Date.now();
    await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/catalog`)}, true)`);
    await t.waitFor(ROW, 20000);
    firstPage.push(Date.now() - t0);
  }
  res.first_page = { first_visit_ms: firstPage[0], warm: stat(firstPage.slice(1)), objective_ms: 2000, ok: firstPage[0] < 2000 };
  res.rows_total = await t.eval("document.querySelector('[data-cat-count]')?.innerText || ''");
  // recherche : saisie + Entrée → compteur mis à jour
  const words = ["Article R0001", "gamme 7", "R00999", "Marque", "gamme 11", "R0050", "Article", "R01234", "gamme 2", "R0000"];
  const search = [];
  for (let i = 0; i < 20; i++) {
    const before = await t.eval("document.querySelector('[data-cat-count]')?.innerText");
    const w = words[i % words.length] + (i >= 10 ? "" : "");
    const t0 = Date.now();
    await t.eval(`(() => { const f = document.querySelector('[data-cat-form]'); f.q.value = ${JSON.stringify(w)}; f.requestSubmit(); return true; })()`);
    await t.waitFor(`(document.querySelector('[data-cat-form] input[name=q]')?.value === ${JSON.stringify(w)}) && !document.querySelector('#view .skel') && document.querySelector('[data-cat-count]')?.innerText !== ${JSON.stringify(before)} || (${i} > 0 && !document.querySelector('#view .skel') && location.hash.includes(encodeURIComponent(${JSON.stringify(w)}).replace(/%20/g, '+')))`, 10000);
    search.push(Date.now() - t0);
  }
  res.search = { ...stat(search), objective_p95_ms: 300, ok: pct(search, 0.95) < 300 };
  // filtre : famille choisie → tableau à jour
  await t.view(base, SPACE, "catalog");
  const fams = await t.eval("[...document.querySelectorAll('[data-facet=family] option')].map((o) => o.value).filter(Boolean).slice(0, 25)");
  const filt = [];
  for (let i = 0; i < 20; i++) {
    const v = fams[i % fams.length];
    const t0 = Date.now();
    await t.eval(`(() => { const s = document.querySelector('[data-facet=family]'); s.value = ${JSON.stringify(v)}; s.dispatchEvent(new Event('change', {bubbles: true})); return true; })()`);
    await t.waitFor(`!document.querySelector('#view .skel') && document.querySelector('[data-facet=family]')?.value === ${JSON.stringify(v)} && ${ROW}`, 10000);
    filt.push(Date.now() - t0);
  }
  res.filter = { ...stat(filt), objective_p95_ms: 300, ok: pct(filt, 0.95) < 300 };
  // fiche produit : clic → contenu affiché
  await t.view(base, SPACE, "catalog");
  const sheet = [];
  for (let i = 0; i < 20; i++) {
    const t0 = Date.now();
    await t.eval(`(document.querySelectorAll('button.cat-code')[${i % 20}].click(), true)`);
    if (!(await t.waitFor("!!document.querySelector('.drawer.open #cs-body .cat-sec')", 10000))) throw new Error("fiche non affichée");
    sheet.push(Date.now() - t0);
    await t.key("Escape", "Escape", { vk: 27 });
    await t.waitFor("!document.querySelector('.drawer.open')", 5000);
  }
  res.sheet = { ...stat(sheet), objective_p95_ms: 500, ok: pct(sheet, 0.95) < 500 };
  // mémoire : 50 navigations (pages de la liste, fiche ouverte puis fermée), tas mesuré après ramasse-miettes
  const heap = async () => { await t.send("HeapProfiler.collectGarbage"); await sleep(200); return (await t.send("Runtime.getHeapUsage")).usedSize; };
  const samples = [];
  for (let i = 1; i <= 50; i++) {
    await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/catalog?page=`)} + ${(i % 8) + 1}, true)`);
    await t.waitFor(`!document.querySelector('#view .skel') && ${ROW}`, 10000);
    if (i % 5 === 0) {
      await t.eval("(document.querySelector('button.cat-code').click(), true)");
      if (!(await t.waitFor("!!document.querySelector('.drawer.open #cs-body .cat-sec')", 10000))) throw new Error("fiche non affichée");
      await t.key("Escape", "Escape", { vk: 27 });
      await sleep(150);
    }
    if (i === 10 || i === 30 || i === 50) samples.push({ nav: i, heap_mib: +((await heap()) / 2 ** 20).toFixed(2) });
  }
  const growth = samples[2].heap_mib - samples[0].heap_mib;
  res.memory = { samples, growth_10_to_50_mib: +growth.toFixed(2), ok: growth < 2, rule: "croissance < 2 Mio entre la 10e et la 50e navigation (tas après ramasse-miettes)" };
  res.errors = t.errors.slice(0, 5);
} finally {
  await t.close(); await B.close();
}
writeFileSync(OUT, JSON.stringify(res, null, 1));
console.log(JSON.stringify(res, null, 1));
