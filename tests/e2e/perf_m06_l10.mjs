// Mesures navigateur M06-L10 (`docs/module_06/PROTOCOLE_PERFORMANCE_L10.md`), serveur QA isolé, données synthétiques.
// UX-92 : recherche dans le référentiel, chronométrée DANS la page (performance.now au geste → première image
// peinte après l'affichage du nouveau compteur) et décomposée (requête : attente serveur, transfert ; client).
// La mesure par sondage de L09-BIS (pas de 100 ms) est rejouée à l'identique pour la continuité.
// Équivalence : compteur et codes de la page affichée, par requête, écrits dans le rapport (comparaison avant/après).
// Tas JS après 50 et 100 navigations (ramasse-miettes forcé).
//   node tests/e2e/perf_m06_l10.mjs <port> <creds.json> <espace> <rapport.json> [--only search|heap]
import { readFileSync, writeFileSync } from "node:fs";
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
  if (!ONLY || ONLY === "heap") {
    const views = ["dashboard", "forecasts", "stocks", "catalog", "sales", "data"];
    await t.send("HeapProfiler.enable");
    const heap = async () => { await t.send("HeapProfiler.collectGarbage"); await sleep(300); return t.eval("performance.memory ? performance.memory.usedJSHeapSize : 0"); };
    await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled();
    const h0 = await heap();
    const out = { start_mib: +(h0 / 1048576).toFixed(1) };
    for (let i = 1; i <= 100; i++) {
      await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/${views[i % views.length]}`)}, true)`);
      await t.settled(20000);
      if (i === 50 || i === 100) {
        const h = await heap();
        out[`after_${i}_mib`] = +(h / 1048576).toFixed(1);
        out[`after_${i}_delta_pct`] = +((h - h0) / h0 * 100).toFixed(1);
        out[`after_${i}_nodes`] = await t.eval("document.getElementsByTagName('*').length");
      }
    }
    out.ok = Math.abs(out.after_50_delta_pct) <= 10 && Math.abs(out.after_100_delta_pct) <= 10;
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
