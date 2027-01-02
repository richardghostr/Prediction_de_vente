// M06-L10 — diagnostic de UX-101 (croissance du tas), SANS valeur de verdict : le verdict V-PERF-01c reste celui de
// `perf_m06_l10.mjs --only heap`. Deux instantanés du tas (après ramasse-miettes), sur la synthèse, après un tour des
// six vues puis après 100 navigations ; écart par catégorie V8 (code, chaînes, objets…) et par constructeur.
//   node tests/e2e/heap_diag_m06_l10.mjs <port> <creds.json> <espace> <rapport.json>
import { readFileSync, writeFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, SPACE, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const B = await launch(9494);
const t = await B.open();
let chunks = [];
const prev = t.ws.onmessage;
t.ws.onmessage = (ev) => {
  prev(ev);
  const m = JSON.parse(ev.data);
  if (m.method === "HeapProfiler.addHeapSnapshotChunk") chunks.push(m.params.chunk);
};

async function snapshot() {
  await t.send("HeapProfiler.enable");
  await t.send("HeapProfiler.collectGarbage"); await sleep(300);
  chunks = [];
  await t.send("HeapProfiler.takeHeapSnapshot", { reportProgress: false });
  const s = JSON.parse(chunks.join(""));
  const f = s.snapshot.meta.node_fields, types = s.snapshot.meta.node_types[0], n = f.length;
  const iT = f.indexOf("type"), iN = f.indexOf("name"), iS = f.indexOf("self_size");
  const byType = {}, byName = {};
  for (let i = 0; i < s.nodes.length; i += n) {
    const ty = types[s.nodes[i + iT]], sz = s.nodes[i + iS];
    byType[ty] = (byType[ty] || 0) + sz;
    const k = `${ty}:${String(s.strings[s.nodes[i + iN]]).slice(0, 60)}`;
    const e = (byName[k] ||= { size: 0, count: 0 }); e.size += sz; e.count += 1;
  }
  return { total: Object.values(byType).reduce((a, b) => a + b, 0), byType, byName };
}

const res = { space: SPACE, note: "diagnostic seulement (UX-101) ; le verdict V-PERF-01c est publié par perf_m06_l10.mjs" };
try {
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  const views = ["dashboard", "forecasts", "stocks", "catalog", "sales", "data"];
  const go = async (v) => { await t.eval(`(location.hash = ${JSON.stringify(`#/${SPACE}/${v}`)}, true)`); if (!(await t.settled(20000))) throw new Error(`vue ${v} non prête`); await sleep(150); };
  await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled();
  for (const v of views) await go(v);
  await go("dashboard"); await sleep(1500);
  const a = await snapshot();
  for (let i = 1; i <= 100; i++) await go(views[i % views.length]);
  await go("dashboard"); await sleep(1500);
  const b = await snapshot();
  const mib = (x) => +(x / 1048576).toFixed(3);
  res.total_mib = { avant: mib(a.total), apres: mib(b.total) };
  res.par_type_mib = Object.fromEntries(Object.keys({ ...a.byType, ...b.byType })
    .map((k) => [k, { avant: mib(a.byType[k] || 0), apres: mib(b.byType[k] || 0), ecart: mib((b.byType[k] || 0) - (a.byType[k] || 0)) }])
    .sort((x, y) => y[1].ecart - x[1].ecart));
  res.plus_fortes_hausses = Object.keys({ ...a.byName, ...b.byName })
    .map((k) => ({ cle: k, ecart_kio: +(((b.byName[k]?.size || 0) - (a.byName[k]?.size || 0)) / 1024).toFixed(1),
      nombre_avant: a.byName[k]?.count || 0, nombre_apres: b.byName[k]?.count || 0 }))
    .sort((x, y) => y.ecart_kio - x.ecart_kio).slice(0, 25);
} catch (e) {
  res.invalid = String(e?.message || e);
} finally {
  writeFileSync(OUT, JSON.stringify(res, null, 1));
  await t.close(); await B.close();
}
console.log(JSON.stringify({ total: res.total_mib, types: res.par_type_mib, invalid: res.invalid }, null, 1));
