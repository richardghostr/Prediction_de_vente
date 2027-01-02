// Mesures de performance de l'interface (M06-L03) : poids et requêtes de l'écran de connexion et du tableau de bord,
// délais de disponibilité, navigations répétées, changement de thème. Même serveur QA, mêmes données synthétiques ;
// cache du navigateur vidé avant chaque mesure « à froid ». Usage : node perf_m06_l03.mjs <port> <creds.json> <espace> <sortie.json>
import { readFileSync, writeFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [port, credsPath, space, out] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const creds = JSON.parse(readFileSync(credsPath, "utf8"));
const res = {};
const b = await launch(9395);
const t = await b.open();
const reset = async () => { await t.send("Network.clearBrowserCache"); t.requests = []; t.bytes = 0; };
const kb = (n) => Math.round(n / 1024);
const ready = "!!document.querySelector('#view')?.dataset.ready && !document.querySelector('#view .skel')";
const chartDone = "[...document.querySelectorAll('#view .chart')].every((c) => c.querySelector('svg') || c.querySelector('.chart-fail') || !c.offsetHeight || !!c.closest('details:not([open])'))";
try {
  // 1. écran de connexion, à froid, sans session
  await t.send("Network.clearBrowserCookies");
  await reset();
  let t0 = Date.now();
  await t.goto(`${base}/`);
  await t.waitFor("!!document.querySelector('#auth-form')");
  await sleep(600);
  res.login = { ms_ready: Date.now() - t0, requests: t.requests.length, kib: kb(t.bytes),
    echarts: t.requests.some((u) => u.includes("echarts")) };
  // 2. connexion puis tableau de bord, à froid
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await reset();
  t0 = Date.now();
  await t.send("Page.navigate", { url: `${base}/?r=perf#/${encodeURIComponent(space)}/dashboard` });
  await t.waitFor(ready, 60000);
  const tView = Date.now() - t0;
  await t.waitFor(chartDone, 60000);
  res.dashboard_cold = { ms_view: tView, ms_chart: Date.now() - t0, requests: t.requests.length, kib: kb(t.bytes),
    api: t.requests.filter((u) => u.includes("/api/")).length };
  // 3. même page, cache HTTP chaud (rechargement)
  t.requests = []; t.bytes = 0; t0 = Date.now();
  await t.send("Page.reload");
  await sleep(200);
  await t.waitFor(ready, 60000); await t.waitFor(chartDone, 60000);
  res.dashboard_warm = { ms_chart: Date.now() - t0, requests: t.requests.length, kib: kb(t.bytes) };
  // 4. navigations répétées (vues de l'espace), 3 tours
  const views = ["forecasts", "data", "stocks", "dashboard"];
  const laps = [];
  for (let k = 0; k < 3; k++) {
    for (const v of views) {
      t0 = Date.now();
      await t.eval(`location.hash = ${JSON.stringify(`#/${encodeURIComponent(space)}/${v}`)}, true`);
      await sleep(50);
      await t.waitFor(ready, 60000);
      laps.push({ v, ms: Date.now() - t0 });
    }
  }
  const per = {};
  for (const l of laps) (per[l.v] ||= []).push(l.ms);
  res.navigation = Object.fromEntries(Object.entries(per).map(([v, a]) => [v, { median_ms: a.sort((x, y) => x - y)[1], all: a }]));
  res.navigation_heap_mib = Math.round((await t.eval("performance.memory ? performance.memory.usedJSHeapSize : 0")) / 1048576);
  // 5. changement de thème (aller-retour), mesuré dans la page jusqu'à la peinture suivante
  await t.waitFor(chartDone, 60000);
  res.theme_ms = [];
  for (let k = 0; k < 4; k++) {
    res.theme_ms.push(await t.eval(`new Promise((r) => { const b = document.querySelector('[data-action=theme]'); const s = performance.now();
      b.click(); requestAnimationFrame(() => requestAnimationFrame(() => r(Math.round(performance.now() - s)))); })`));
    await sleep(300);
  }
  res.errors = t.errors;
} finally {
  await t.close(); await b.close();
}
writeFileSync(out, JSON.stringify(res, null, 1));
console.log(JSON.stringify(res, null, 1));
