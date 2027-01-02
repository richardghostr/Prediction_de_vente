// Mesures M06-L05 (§14) de l'espace Approvisionner dans le navigateur, sur un serveur isolé (voir perf_m06_l05.py).
//   node tests/performance/perf_m06_l05.mjs <port> <creds.json> <espace> <rapport.json> [--synthetique N]
// Chaque étape est chronométrée DANS la page (performance.now, de l'action à l'état affiché, image par image) ; les
// appels /api de l'étape sont comptés avec leur temps jusqu'aux en-têtes (TTFB local ≈ serveur, réseau négligeable
// sur 127.0.0.1) et leurs octets. Mémoire : tas JavaScript après ramasse-miettes, avant et après 100 changements de
// fiche. `--synthetique N` : la LISTE est servie par une fixture du navigateur (N références construites à partir des
// lignes réelles ; serveur exclu, déclaré) pour mesurer la consultation à 10 000 références sans calcul lourd.
import { writeFileSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const { launch, sleep } = await import(new URL("../e2e/cdp.mjs", import.meta.url).href);
const argv = process.argv.slice(2);
const [PORT, CREDS, SPACE, OUT] = argv;
const SYN = argv.includes("--synthetique") ? Number(argv[argv.indexOf("--synthetique") + 1]) : 0;
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
void HERE;

const br = await launch(9471);
const t = await br.open();
const ev = (x) => t.eval(x);
// appels /api : temps jusqu'aux en-têtes et octets, par identifiant de requête
const api = new Map();
const orig = t.ws.onmessage;
t.ws.onmessage = (m) => {
  orig(m);
  const d = JSON.parse(m.data);
  if (d.method === "Network.responseReceived" && d.params.response.url.includes("/api/")) {
    const tm = d.params.response.timing;
    api.set(d.params.requestId, { url: d.params.response.url, ttfb: tm ? Math.round(tm.receiveHeadersEnd - tm.sendStart) : null, at: Date.now(), bytes: 0 });
  }
  if (d.method === "Network.loadingFinished" && api.has(d.params.requestId)) api.get(d.params.requestId).bytes = d.params.encodedDataLength || 0;
};
const steps = [];
async function step(name, action, cond, { timeout = 60000 } = {}) {
  const t0 = Date.now();
  const ms = await ev(`new Promise((res) => { const t0 = performance.now(); (${action})();
    const tick = () => { let ok = false; try { ok = (${cond})(); } catch { ok = false; }
      if (ok) return res(Math.round(performance.now() - t0)); if (performance.now() - t0 > ${timeout}) return res(-1); requestAnimationFrame(tick); };
    requestAnimationFrame(tick); })`);
  await sleep(250);
  const calls = [...api.values()].filter((x) => x.at >= t0);
  const ttfb = calls.map((x) => x.ttfb).filter((x) => x != null);
  const r = { etape: name, ms, requetes: calls.length, ttfb_max_ms: ttfb.length ? Math.max(...ttfb) : null,
    ttfb_total_ms: ttfb.reduce((a, b) => a + b, 0), octets: calls.reduce((a, b) => a + b.bytes, 0),
    appels: [...new Set(calls.map((x) => new URL(x.url).pathname.replace(/^\/api\/spaces\/[^/]+/, "").replace(/\/items\/[^/]+\/[^/]+/, "/items/{ref}")))] };
  steps.push(r);
  console.log(JSON.stringify(r));
  return r;
}
const heap = async () => { await t.send("HeapProfiler.collectGarbage"); await sleep(200); const h = await t.send("Runtime.getHeapUsage"); return Math.round(h.usedSize / 2 ** 20 * 10) / 10; };
const notBusy = "!document.querySelector('#stk-detail[aria-busy=true]') && !document.querySelector('#wq-list .skel')";

// fixture de liste (consultation à N références, serveur exclu)
let baseRows = null;
async function synthetic() {
  const real = await ev(`fetch('/api/spaces/${SPACE}/inventory/items?size=200', {credentials: 'same-origin'}).then((r) => r.json())`);
  baseRows = real.rows;
  const facets = real.facets;
  await t.send("Fetch.enable", { patterns: [{ urlPattern: `*/api/spaces/${SPACE}/inventory/items?*`, requestStage: "Request" }] });
  setInterval(async () => {
    while (t.paused.length) {
      const p = t.paused.shift();
      const u = new URL(p.request.url);
      const q = (u.searchParams.get("q") || "").toLowerCase(), flag = u.searchParams.get("flag"), size = Number(u.searchParams.get("size") || 50), page = Number(u.searchParams.get("page") || 1);
      const all = [];
      for (let i = 0; i < SYN; i++) { const r = baseRows[i % baseRows.length]; all.push({ ...r, store_id: `S${String(Math.floor(i / baseRows.length)).padStart(3, "0")}-${r.store_id}` }); }
      const hit = all.filter((r) => (!q || `${r.store_id} ${r.product_id}`.toLowerCase().includes(q)) && (!flag || (r.flags || []).includes(flag)));
      const body = { ...real, facets, total: hit.length, population: SYN, page, size, pages: Math.max(1, Math.ceil(hit.length / size)), rows: hit.slice((page - 1) * size, page * size) };
      await t.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "application/json" }],
        body: Buffer.from(JSON.stringify(body)).toString("base64") }).catch(() => {});
    }
  }, 5);
}

const out = { espace: SPACE, synthetique: SYN || null, navigateur: "Edge headless (CDP)", fenetre: "1366 × 768" };
try {
  await t.size(1366, 768);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, SPACE, "dashboard");
  if (SYN) await synthetic();
  const H = (q) => JSON.stringify(`#/${encodeURIComponent(SPACE)}/stocks${q}`);
  await step("ouverture de l'espace Stocks", `() => { location.hash = ${H("?tab=apercu")}; }`, `() => !!document.querySelector('#sit-d, #sit-i, .empty')`);
  await step("affichage de la file", `() => { location.hash = ${H("?tab=produits")}; }`, `() => document.querySelectorAll('#wq-table tbody tr').length > 0 && ${notBusy}`);
  const total = await ev("Number(document.querySelector('[data-total]')?.dataset.total || 0)");
  const term = await ev("(document.querySelector('#wq-table tbody tr[data-ref]')?.dataset.ref.split('|')[1] || '').slice(0, 5)");
  await step(`recherche « ${term} »`, `() => { window.__t = document.querySelector('#wq-table'); const f = document.querySelector('#wq-f'); f.q.value = ${JSON.stringify(term)}; f.requestSubmit(); }`,
    `() => { const tb = document.querySelector('#wq-table'); return tb && tb !== window.__t && ${notBusy}; }`);
  await step("filtre « rupture projetée »", `() => { window.__t = document.querySelector('#wq-table'); location.hash = ${H("?tab=produits&flag=rupture_avant_livraison")}; }`,
    `() => { const tb = document.querySelector('#wq-table') || document.querySelector('#wq-list .empty'); return tb && tb !== window.__t && ${notBusy}; }`);
  if (SYN) {
    await step("dernière page de la file", `() => { window.__t = document.querySelector('#wq-table'); location.hash = ${H(`?tab=produits&page=${Math.ceil(SYN / 50)}`)}; }`,
      `() => { const tb = document.querySelector('#wq-table'); return tb && tb !== window.__t && ${notBusy}; }`);
  } else {
    await ev(`(location.hash = ${H("?tab=produits")}, true)`); await t.settled(); await sleep(500);
    await step("ouverture d'une fiche", `() => document.querySelector('#wq-table tbody tr[data-ref] a').click()`, `() => !!document.querySelector('#stk-detail .fi-sec') && ${notBusy}`);
    await step("fiche suivante", `() => { window.__r = document.querySelector('#stk-detail').dataset.ref; document.querySelector('[data-fi-next]').click(); }`,
      `() => document.querySelector('#stk-detail').dataset.ref !== window.__r && !!document.querySelector('#stk-detail .fi-sec') && ${notBusy}`);
    for (let i = 0; i < 15 && !(await ev("!!document.querySelector('#stk-sim')")); i++) { await t.click("[data-fi-next]"); await t.waitFor(`!!document.querySelector('#stk-detail .fi-sec') && ${notBusy}`, 15000); }
    if (await ev("!!document.querySelector('#stk-sim')")) {
      await step("simulation", `() => { const f = document.querySelector('#stk-sim'); f.receipt_delay_days.value = '2'; f.requestSubmit(); }`,
        `() => ['disponible', 'ancien', 'incompatible', 'erreur'].includes(document.querySelector('#stk-sim-out')?.dataset.simState)`);
    }
    await step("retour à la file", `() => document.querySelector('[data-fi-back]').click()`, `() => !/[?&]p=/.test(location.hash) && document.querySelectorAll('#wq-table tbody tr').length > 0 && getComputedStyle(document.querySelector('#wq-list')).display !== 'none'`);
    await ev("(document.querySelector('#wq-table tbody tr[data-ref] a').click(), true)");
    await t.waitFor(`!!document.querySelector('#stk-fb') && ${notBusy}`, 20000);
    await step("enregistrement d'une décision (« reportée »)", `() => { window.__r = document.querySelector('#stk-detail').dataset.ref; const f = document.querySelector('#stk-fb'); f.querySelector('input[value=reportee]').click(); f.requestSubmit(); }`,
      `() => (document.querySelector('#stk-detail').dataset.ref !== window.__r && !!document.querySelector('#stk-detail .fi-sec') && ${notBusy}) || !!document.querySelector('#stk-fb-out .banner, #stk-fb-out .badge')`);
    out.decision_message = await ev("document.querySelector('#stk-fb-out')?.innerText || ''");
    // mémoire : 100 changements de fiche
    const h0 = await heap(), n0 = await ev("document.getElementsByTagName('*').length");
    const t100 = [], paliers = {};
    for (let i = 0; i < 100; i++) {
      if (i && i % 25 === 0) paliers[i] = await heap();
      const s = await ev(`new Promise((res) => { const r0 = document.querySelector('#stk-detail').dataset.ref; const t0 = performance.now(); const b = document.querySelector('[data-fi-next]:not([disabled])') || document.querySelector('[data-fi-prev]');
        b.click(); const tick = () => { const d = document.querySelector('#stk-detail'); if (d.dataset.ref !== r0 && d.querySelector('.fi-sec') && d.getAttribute('aria-busy') !== 'true') return res(Math.round(performance.now() - t0)); if (performance.now() - t0 > 20000) return res(-1); requestAnimationFrame(tick); }; requestAnimationFrame(tick); })`);
      t100.push(s);
    }
    const h1 = await heap(), n1 = await ev("document.getElementsByTagName('*').length");
    const sorted = t100.filter((x) => x >= 0).sort((a, b) => a - b);
    out.memoire = { tas_avant_mio: h0, tas_apres_100_fiches_mio: h1, ecart_mio: Math.round((h1 - h0) * 10) / 10, tas_par_palier_mio: { 0: h0, ...paliers, 100: h1 }, noeuds_avant: n0, noeuds_apres: n1,
      fiche_suivante_mediane_ms: sorted[Math.floor(sorted.length / 2)], fiche_suivante_p95_ms: sorted[Math.floor(sorted.length * 0.95)], echecs: t100.filter((x) => x < 0).length };
    console.log(JSON.stringify(out.memoire));
  }
  out.references = total;
  out.erreurs_js = t.errors;
} catch (e) {
  out.erreur = e.stack || e.message;
} finally {
  out.etapes = steps;
  writeFileSync(OUT, JSON.stringify(out, null, 1));
  await t.close(); await br.close();
  process.exit(out.erreur ? 1 : 0);
}
