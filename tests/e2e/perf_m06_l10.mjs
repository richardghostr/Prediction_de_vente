// Mesures navigateur M06-L10 (`docs/module_06/PROTOCOLE_PERFORMANCE_L10.md`), serveur QA isolé, données synthétiques.
// UX-92 : recherche dans le référentiel, chronométrée DANS la page (performance.now au geste → première image
// peinte après l'affichage du nouveau compteur) et décomposée (requête : attente serveur, transfert ; client).
// La mesure par sondage de L09-BIS (pas de 100 ms) est rejouée à l'identique pour la continuité.
// Équivalence : compteur et codes de la page affichée, par requête, écrits dans le rapport (comparaison avant/après).
// Tas JS après 50 et 100 navigations (ramasse-miettes forcé).
//   node tests/e2e/perf_m06_l10.mjs <port> <creds.json> <espace> <rapport.json> [--only search|heap]
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, SPACE, OUT, , ONLY] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const rank = (xs, q) => { const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.ceil(q * s.length) - 1)]; };
const stat = (xs) => ({ p50_ms: Math.round(rank(xs, 0.5)), p95_ms: Math.round(rank(xs, 0.95)), max_ms: Math.round(Math.max(...xs)), n: xs.length });
const WORDS = ["Article R0001", "gamme 7", "R00999", "Marque", "gamme 11", "R0050", "Article", "R01234", "gamme 2", "R0000"];

const B = await launch(9493);
const t = await B.open();
const waitLoose = t.waitFor.bind(t);
t.waitFor = async (e, ms) => { if (!(await waitLoose(e, ms))) throw new Error("attente expirée : " + String(e).slice(0, 100)); return true; };
const res = { space: SPACE, method: "chronomètre dans la page (performance.now) ; sondage 100 ms rejoué à part" };
try {
  await t.size(1366, 768);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  if (!ONLY || ONLY === "search") {
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/catalog`);
    await t.waitFor("document.querySelectorAll('.cat-table tbody tr button.cat-code').length > 0", 20000);
    // chronomètre dans la page : soumission → nouveau compteur + squelette absent → image suivante peinte
    await t.eval(`(() => { window.__m = (w) => new Promise((done, fail) => {
      const before = document.querySelector('[data-cat-count]')?.innerText;
      const f = document.querySelector('[data-cat-form]');
      performance.clearResourceTimings();
      const t0 = performance.now();
      f.q.value = w; f.requestSubmit();
      const ok = () => { const c = document.querySelector('[data-cat-count]');
        return c && !document.querySelector('#view .skel') && document.querySelector('[data-cat-form] input[name=q]')?.value === w
          && (c.innerText !== before || location.hash.includes(encodeURIComponent(w).replace(/%20/g, '+'))); };
      const finish = () => requestAnimationFrame(() => setTimeout(() => {
        const t1 = performance.now();
        const r = performance.getEntriesByType('resource').filter((e) => e.name.includes('/catalog?')).pop();
        done({ total: t1 - t0, req_start: r ? r.startTime - t0 : null, ttfb: r ? r.responseStart - r.requestStart : null,
          transfer: r ? r.responseEnd - r.responseStart : null, after_response: r ? t1 - r.responseEnd : null,
          count: document.querySelector('[data-cat-count]').innerText,
          codes: [...document.querySelectorAll('.cat-table tbody tr button.cat-code')].map((b) => b.dataset.code) });
      }, 0));
      const mo = new MutationObserver(() => { if (ok()) { mo.disconnect(); clearTimeout(to); finish(); } });
      mo.observe(document.getElementById('view'), { childList: true, subtree: true, characterData: true });
      const to = setTimeout(() => { mo.disconnect(); fail(new Error('attente expirée')); }, 10000);
    }); return true; })()`);
    const inpage = [], parts = { req_start: [], ttfb: [], transfer: [], after_response: [] }, equiv = [];
    for (let i = 0; i < 20; i++) {
      const w = WORDS[i % WORDS.length];
      // même requête deux fois de suite : le hash ne change pas, l'attente expirerait ; on intercale une remise à zéro
      if (i > 0 && WORDS[(i - 1) % WORDS.length] === w) throw new Error("jeu de requêtes invalide");
      const r = await t.eval(`window.__m(${JSON.stringify(w)})`);
      inpage.push(r.total);
      for (const k of Object.keys(parts)) if (r[k] != null) parts[k].push(r[k]);
      if (i < WORDS.length) equiv.push({ q: w, count: r.count, codes: r.codes });
    }
    res.search_inpage = { ...stat(inpage), objective_p95_ms: 300, ok: rank(inpage, 0.95) < 300,
      parts: Object.fromEntries(Object.entries(parts).map(([k, v]) => [k, v.length ? stat(v) : null])) };
    res.equivalence = equiv;
    // continuité L09-BIS : sondage 100 ms depuis Node (biais de quantification jusqu'à ~100 ms + aller-retour CDP)
    // même point de départ que L09-BIS : liste initiale non filtrée
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/data`); await t.settled();
    await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/catalog`)}, true)`);
    await t.waitFor("document.querySelectorAll('.cat-table tbody tr button.cat-code').length > 0", 20000);
    const polled = [];
    for (let i = 0; i < 20; i++) {
      const before = await t.eval("document.querySelector('[data-cat-count]')?.innerText");
      const w = WORDS[i % WORDS.length];
      const t0 = Date.now();
      await t.eval(`(() => { const f = document.querySelector('[data-cat-form]'); f.q.value = ${JSON.stringify(w)}; f.requestSubmit(); return true; })()`);
      await t.waitFor(`(document.querySelector('[data-cat-form] input[name=q]')?.value === ${JSON.stringify(w)}) && !document.querySelector('#view .skel') && document.querySelector('[data-cat-count]')?.innerText !== ${JSON.stringify(before)} || (${i} > 0 && !document.querySelector('#view .skel') && location.hash.includes(encodeURIComponent(${JSON.stringify(w)}).replace(/%20/g, '+')))`, 10000);
      polled.push(Date.now() - t0);
    }
    res.search_polled_l09bis_method = { ...stat(polled), objective_p95_ms: 300, ok: rank(polled, 0.95) < 300 };
  }
  if (!ONLY || ONLY === "ready") {
    // V-PERF-01b : JS initial (coquille + synthèse), hors bibliothèque de graphiques (`vendor/`), gzip niveau 6 des
    // fichiers servis (convention L06-L09-BIS)
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled(); await sleep(1500);
    const js = await t.eval("[...new Set(performance.getEntriesByType('resource').map((e) => e.name.split('?')[0]).filter((n) => n.endsWith('.js')))]");
    let gz = 0, vgz = 0;
    for (const u of js.filter((x) => x.startsWith(base))) {
      const b = Buffer.from(await (await fetch(u)).arrayBuffer());
      const z = gzipSync(b, { level: 6 }).length;
      if (u.includes("/vendor/")) vgz += z; else gz += z;
    }
    res.js_initial = { gzip_kib: +(gz / 1024).toFixed(1), objective_kib: 150, ok: gz / 1024 < 150, charts_library_gzip_kib: +(vgz / 1024).toFixed(1) };
    // V-PERF-01a : page prête, à chaud (navigation dans l'application), chronomètre dans la page : changement
    // d'adresse → ancien contenu remplacé, titre présent, aucun squelette ni zone occupée, image suivante peinte ;
    // 20 mesures par page après une première visite
    const PAGES = ["dashboard", "forecasts", "stocks?tab=apercu", "stocks?tab=produits", "catalog", "sales", "data?tab=apercu",
      "models", "events", "account?tab=profil", "admin?tab=membres"];
    await t.eval(`(() => { window.__ready = (h) => new Promise((done, fail) => {
      // l'ancien contenu est marqué : il ne peut pas satisfaire la condition (data-ready est posé au DÉBUT du rendu)
      for (const x of document.querySelectorAll('#view *')) x.dataset.perfOld = '1';
      const t0 = performance.now(); location.hash = h;
      const ok = () => location.hash === h && document.querySelector('#view h1:not([data-perf-old])') && !document.querySelector('#view [data-perf-old]')
        && !document.querySelector('#view .skel') && !document.querySelector('#view [aria-busy=true]');
      const fin = () => requestAnimationFrame(() => setTimeout(() => done(performance.now() - t0), 0));
      const mo = new MutationObserver(() => { if (ok()) { mo.disconnect(); clearTimeout(to); fin(); } });
      mo.observe(document.getElementById('view'), { childList: true, subtree: true });
      const to = setTimeout(() => { mo.disconnect(); fail(new Error('attente expirée ' + h)); }, 20000);
    }); return true; })()`);
    const ready = {};
    for (const pg of PAGES) {
      const xs = [];
      for (let k = 0; k < 21; k++) {     // 1 première visite + 20 mesures (protocole §2.5)
        await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/data?tab=historique`)}, true)`); await t.settled(); await sleep(300);
        const ms = await t.eval(`window.__ready(${JSON.stringify(`#/${SPACE}/${pg}`)})`);
        if (k > 0) xs.push(ms);                       // première visite écartée (module chargé), publiée à part
        else ready[`${pg}__premiere`] = Math.round(ms);
        await sleep(200);
      }
      ready[pg] = stat(xs);
    }
    const worst = Math.max(...PAGES.map((p) => ready[p].p95_ms));
    res.page_ready = { pages: ready, worst_p95_ms: worst, objective_ms: 400, ok: worst <= 400 };
  }
  if (!ONLY || ONLY === "sales") {
    // UX-59 : première ouverture des analyses dans le navigateur (serveur redémarré = cache du moteur vide) :
    // attente serveur (lecture + préparation + agrégation + JSON côté serveur), transfert, rendu jusqu'à la page prête
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled();
    await t.eval("performance.clearResourceTimings(), true");
    const t0 = await t.eval("performance.now()");
    await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/sales`)}, true)`);
    await t.waitFor("performance.getEntriesByType('resource').some((x) => x.name.includes('/analytics/sales?') && x.responseEnd > 0)", 120000);
    await t.waitFor("!!document.querySelector('#view h1') && !document.querySelector('#view .skel') && !document.querySelector('#view [aria-busy=true]')", 60000);
    const t1 = await t.eval("performance.now()");
    const r = await t.eval("(() => { const e = performance.getEntriesByType('resource').filter((x) => x.name.includes('/analytics/sales?')).pop(); return e ? { start: e.startTime, ttfb: e.responseStart - e.requestStart, transfer: e.responseEnd - e.responseStart, end: e.responseEnd, bytes: e.encodedBodySize } : null; })()");
    res.sales_first_open = r ? { total_ms: Math.round(t1 - t0), request_start_ms: Math.round(r.start - t0), server_ms: Math.round(r.ttfb),
      transfer_ms: Math.round(r.transfer), render_after_response_ms: Math.round(t1 - r.end), body_kio: +(r.bytes / 1024).toFixed(1),
      note: "temps de page prête mesuré par sondage (100 ms) : borne haute du rendu" } : { invalid: "requête d'analyse non observée" };
  }
  if (!ONLY || ONLY === "heap") {
    // tas après ramasse-miettes (Runtime.getHeapUsage, comme L05 et L09-BIS), TOUJOURS mesuré sur la synthèse ;
    // référence prise après un premier tour des six vues (modules chargés à la demande), puis 50 et 100 navigations
    const views = ["dashboard", "forecasts", "stocks", "catalog", "sales", "data"];
    const heap = async () => { await t.send("HeapProfiler.collectGarbage"); await sleep(300); return (await t.send("Runtime.getHeapUsage")).usedSize; };
    const go = async (i, v) => {
      await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/`)} + ${JSON.stringify(v)}, true)`);
      try { await t.settled(20000); } catch (e) {
        const skel = await t.eval("[...document.querySelectorAll('#view .skel')].map((x) => x.closest('[id],section')?.id || x.parentElement?.className).join(',')");
        throw new Error(`navigation ${i} (${v}) non prête : squelette ${skel}`);
      }
    };
    // page complète : nombre de nœuds stable sur 3 lectures espacées de 500 ms (rendus asynchrones terminés)
    const stable = async () => { let prev = -1, same = 0; for (let k = 0; k < 40 && same < 2; k++) { await sleep(500); const n = await t.eval("document.getElementsByTagName('*').length"); same = n === prev ? same + 1 : 0; prev = n; } if (same < 2) throw new Error("synthèse jamais stable"); };
    const at = async () => { await go(-1, "dashboard"); await stable(); const h = await heap(); return { mib: +(h / 1048576).toFixed(2), nodes: await t.eval("document.getElementsByTagName('*').length"),
      view_nodes: await t.eval("document.querySelectorAll('#view *').length"),
      outside: await t.eval("[...document.body.children].filter((e) => !e.contains(document.getElementById('view'))).map((e) => `${e.tagName.toLowerCase()}${e.id ? '#' + e.id : ''}${e.className && typeof e.className === 'string' ? '.' + e.className.split(' ')[0] : ''}:${e.getElementsByTagName('*').length}`).join(' ')") }; };
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled();
    for (const v of views) await go(0, v);
    const h0 = await at();
    const out = { reference: h0 };
    for (let i = 1; i <= 100; i++) {
      await go(i, views[i % views.length]);
      if (i % 10 === 0 && i !== 50 && i !== 100) { (out.trace ||= []).push({ nav: i, ...(await at()) }); continue; }
      if (i === 50 || i === 100) {
        const h = await at();
        out[`after_${i}`] = { ...h, delta_pct: +((h.mib - h0.mib) / h0.mib * 100).toFixed(1) };
      }
    }
    out.ok = Math.abs(out.after_50.delta_pct) <= 10 && Math.abs(out.after_100.delta_pct) <= 10;
    // diagnostic UX-101 (ne remplace pas le verdict ci-dessus) : après expiration du cache API (60 s), une
    // navigation le purge ; si le tas revient vers la référence, la croissance venait des réponses en cache
    await sleep(65000);
    await go(101, "forecasts");
    const hd = await at();
    out.diagnostic_after_cache_ttl = { ...hd, delta_pct: +((hd.mib - h0.mib) / h0.mib * 100).toFixed(1),
      note: "65 s d'attente (TTL du cache API 60 s) puis une navigation : diagnostic seulement, pas une mesure de verdict" };
    out.rule = "± 10 % (V-PERF-01c) par rapport à la référence après un tour des six vues, mesuré sur la synthèse";
    res.heap = out;
  }
} catch (e) {
  res.invalid = String(e?.message || e);
} finally {
  writeFileSync(OUT, JSON.stringify(res, null, 2));
  await t.close(); await B.close();
}
console.log(JSON.stringify({ search_inpage: res.search_inpage && { p50: res.search_inpage.p50_ms, p95: res.search_inpage.p95_ms, parts: res.search_inpage.parts },
  polled: res.search_polled_l09bis_method, heap: res.heap, invalid: res.invalid }, null, 1));
