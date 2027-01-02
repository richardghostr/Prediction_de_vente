// M06-L10-BIS (lot G) — stabilité mémoire en usage prolongé (UX-101), protocole `docs/module_06/PROTOCOLE_MEMOIRE_L10_BIS.md`
// (gelé avant mesure). Passage de MESURE (par défaut) : points froid, 0, 10, 25, 50, fenêtre 100–150, 200, 300,
// fenêtre 450–500, [1 000], inactivité, changement d'espace, déconnexion. Passage de DIAGNOSTIC (`--diag`), séparé :
// instrumentation de l'outil (minuteries, observateurs, écouteurs de window/document) et instantanés du tas à 100 et 500.
// Aucune collecte n'est ajoutée à l'application : la collecte forcée est demandée par l'outil, au moment des mesures.
//   node tests/e2e/mem_m06_l10_bis.mjs <port> <creds.json> <espace> <espace2> <sortie.json> [--navs 500] [--diag] [--run n] [--snap-dir d]
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const args = process.argv.slice(2);
const [PORT, CREDS, SPACE, SPACE2, OUT] = args;
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const NAVS = Number(opt("--navs", "500"));
const DIAG = args.includes("--diag");
const RUN = opt("--run", "1");
const SNAPDIR = opt("--snap-dir", "");                    // diagnostic : instantanés bruts pour `heap_retainers.mjs`
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const VIEWS = ["dashboard", "forecasts", "stocks", "catalog", "sales", "data"];
const DEBUG_PORT = 9500 + Number(RUN);
const MARKERS = ["PIECE-RARE", "FROM-KG", SPACE];          // chaînes propres à l'espace quitté (C5)

// instrumentation de DIAGNOSTIC (outil, jamais l'application) : compte ce qui est actif, rien n'est modifié
const INSTR = `(() => { const d = { timeouts: new Set(), intervals: new Set(), obs: 0, obsOff: 0, lst: 0 };
  const sT = setTimeout, cT = clearTimeout, sI = setInterval, cI = clearInterval;
  window.setTimeout = function (f, ms, ...a) { const id = sT(function () { d.timeouts.delete(id); return typeof f === "function" ? f.apply(this, arguments) : undefined; }, ms, ...a); d.timeouts.add(id); return id; };
  window.clearTimeout = (id) => { d.timeouts.delete(id); return cT(id); };
  window.setInterval = function (...a) { const id = sI(...a); d.intervals.add(id); return id; };
  window.clearInterval = (id) => { d.intervals.delete(id); return cI(id); };
  for (const k of ["ResizeObserver", "MutationObserver", "IntersectionObserver"]) { const O = window[k]; if (!O) continue;
    window[k] = class extends O { constructor(...a) { super(...a); d.obs++; } disconnect() { d.obsOff++; return super.disconnect(); } }; }
  for (const tgt of [window, document]) { const add = tgt.addEventListener.bind(tgt), rem = tgt.removeEventListener.bind(tgt);
    tgt.addEventListener = (...a) => { d.lst++; const sig = a[2] && a[2].signal; if (sig) sig.addEventListener("abort", () => d.lst--, { once: true }); return add(...a); };
    tgt.removeEventListener = (...a) => { d.lst--; return rem(...a); }; }
  window.__memDiag = () => ({ timeouts: d.timeouts.size, intervals: d.intervals.size, observers_alive: d.obs - d.obsOff, window_document_listeners: d.lst });
})();`;

const B = await launch(DEBUG_PORT);
const t = await B.open();
const res = { protocol: "PROTOCOLE_MEMOIRE_L10_BIS.md", run: RUN, mode: DIAG ? "diagnostic" : "mesure", navs: NAVS, space: SPACE, space2: SPACE2,
  started: new Date().toISOString(), points: [], nav_ms: [], js_errors: [] };
let chunks = [];
const prev = t.ws.onmessage;
t.ws.onmessage = (ev) => { prev(ev); const m = JSON.parse(ev.data); if (m.method === "HeapProfiler.addHeapSnapshotChunk") chunks.push(m.params.chunk); };

function rendererMiB() {
  // mémoire privée des processus de rendu de CE navigateur (même --user-data-dir que le processus piloté)
  try {
    const ps = `$b = Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -match '--remote-debugging-port=${DEBUG_PORT}' } | Select-Object -First 1;
      if (-not $b) { 'NA'; exit }; $u = [regex]::Match($b.CommandLine, '--user-data-dir=(\\S+)').Groups[1].Value;
      $r = Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" | Where-Object { $_.CommandLine -like ('*' + $u + '*') -and $_.CommandLine -match '--type=renderer' };
      $s = 0; foreach ($p in $r) { $g = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue; if ($g) { $s += $g.PrivateMemorySize64 } }; [math]::Round($s / 1MB, 1)`;
    const out = execFileSync("powershell.exe", ["-NoProfile", "-Command", ps], { encoding: "utf8", timeout: 30000 }).trim();
    return out === "NA" ? null : Number(out.replace(",", "."));
  } catch { return null; }
}

async function go(i, v, space = SPACE) {
  const t0 = Date.now();
  await t.eval(`(location.hash = ${JSON.stringify(`#/${space}/`)} + ${JSON.stringify(v)}, true)`);
  await sleep(50);
  if (!(await t.settled(20000))) throw new Error(`navigation ${i} (${v}) non prête en 20 s`);
  const ms = Date.now() - t0;
  if (i > 0) res.nav_ms.push([i, v, ms]);
  if (t.errors.length) { res.js_errors.push(...t.errors.splice(0)); throw new Error(`erreur JS à la navigation ${i}`); }
  return ms;
}
async function stable() {
  let p = -1, same = 0;
  for (let k = 0; k < 40 && same < 2; k++) { await sleep(500); const n = await t.eval("document.getElementsByTagName('*').length"); same = n === p ? same + 1 : 0; p = n; }
  if (same < 2) throw new Error("synthèse jamais stable");
}
async function measure(label, space = SPACE) {
  if (label !== "deconnexion") { await go(-1, "dashboard", space); await stable(); }
  const before = (await t.send("Runtime.getHeapUsage")).usedSize;
  await t.send("HeapProfiler.collectGarbage"); await sleep(300);
  const after = (await t.send("Runtime.getHeapUsage")).usedSize;
  const dc = await t.send("Memory.getDOMCounters");
  const pt = { point: label, t: new Date().toISOString(), heap_no_gc_mib: +(before / 1048576).toFixed(3), heap_gc_mib: +(after / 1048576).toFixed(3),
    documents: dc.documents, nodes: dc.nodes, js_listeners: dc.jsEventListeners,
    elements: await t.eval("document.getElementsByTagName('*').length"),
    charts_attached: await t.eval("document.querySelectorAll('[_echarts_instance_]').length"),
    renderer_private_mib: rendererMiB() };
  if (DIAG) pt.diag = await t.eval("window.__memDiag ? window.__memDiag() : null");
  res.points.push(pt);
  console.log(`${label}\ttas ${pt.heap_gc_mib} Mio (sans collecte ${pt.heap_no_gc_mib})\tnœuds ${pt.nodes}\técouteurs ${pt.js_listeners}\trendu ${pt.renderer_private_mib} Mio`);
  return pt;
}
async function snapshot(label) {
  await t.send("HeapProfiler.enable");
  await t.send("HeapProfiler.collectGarbage"); await sleep(300);
  chunks = [];
  await t.send("HeapProfiler.takeHeapSnapshot", { reportProgress: false });
  const raw = chunks.join(""); chunks = [];
  if (SNAPDIR) writeFileSync(`${SNAPDIR}/run${RUN}_${label}.heapsnapshot`, raw);
  const s = JSON.parse(raw);
  const f = s.snapshot.meta.node_fields, types = s.snapshot.meta.node_types[0], n = f.length;
  const iT = f.indexOf("type"), iN = f.indexOf("name"), iS = f.indexOf("self_size");
  const byType = {}, byName = {}; let detached = 0, detachedSize = 0; const markers = Object.fromEntries(MARKERS.map((m) => [m, 0]));
  for (let i = 0; i < s.nodes.length; i += n) {
    const ty = types[s.nodes[i + iT]], sz = s.nodes[i + iS], nm = String(s.strings[s.nodes[i + iN]]);
    byType[ty] = (byType[ty] || 0) + sz;
    if (nm.startsWith("Detached ")) { detached++; detachedSize += sz; }
    if (ty === "string" || ty === "concatenated string" || ty === "sliced string") for (const m of MARKERS) if (nm.includes(m)) markers[m]++;
    const k = `${ty}:${nm.slice(0, 50)}`; const e = (byName[k] ||= { size: 0, count: 0 }); e.size += sz; e.count++;
  }
  const top = Object.entries(byName).filter(([k]) => k.startsWith("object:") || k.startsWith("closure:")).sort((a, b) => b[1].count - a[1].count).slice(0, 25);
  return { label, total_mib: +(Object.values(byType).reduce((a, b) => a + b, 0) / 1048576).toFixed(3),
    by_type_mib: Object.fromEntries(Object.entries(byType).map(([k, v]) => [k, +(v / 1048576).toFixed(3)])), detached_nodes: detached,
    detached_kib: +(detachedSize / 1024).toFixed(1), marker_strings: markers, top_objects_by_count: top };
}

try {
  res.free_ram_mib_start = (() => { try { return Number(execFileSync("powershell.exe", ["-NoProfile", "-Command", "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)"], { encoding: "utf8" }).trim()); } catch { return null; } })();
  if (DIAG) await t.send("Page.addScriptToEvaluateOnNewDocument", { source: INSTR });
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.goto(`${base}/#/${encodeURIComponent(SPACE)}/dashboard`); await t.settled();
  if (!(await t.eval(`location.hash.startsWith(${JSON.stringify(`#/${SPACE}/`)})`))) throw new Error("espace de mesure non ouvert");
  t.errors.splice(0);
  await measure("froid");
  for (const v of VIEWS) await go(0, v);
  await measure("0");
  const WIN = (i) => (i >= 100 && i <= 150) || (i >= 450 && i <= 500);
  const POINTS = new Set([10, 25, 50, 200, 300, 500, 1000].filter((x) => x <= NAVS));
  const snapsAt = new Set([100, 500].filter((x) => x <= NAVS));
  res.snapshots = [];
  for (let i = 1; i <= NAVS; i++) {
    await go(i, VIEWS[i % VIEWS.length]);
    if (POINTS.has(i) || (WIN(i) && i % 10 === 0)) await measure(String(i));
    if (DIAG && snapsAt.has(i)) res.snapshots.push(await snapshot(`nav_${i}`));
  }
  await sleep(120000);                                      // inactivité
  await measure("inactif");
  for (const v of VIEWS) await go(-2, v, SPACE2);           // second espace
  await sleep(65000);                                       // TTL du cache API (60 s) dépassé
  await go(-2, "forecasts", SPACE2);
  if (DIAG) res.snapshots.push(await snapshot("apres_changement_espace"));
  await measure("retour");
  await t.eval("fetch('/api/auth/logout', {method: 'POST', headers: {'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '')}}).then(() => true)");
  await t.goto(`${base}/`); await t.waitFor("!!document.querySelector('#auth-form')", 15000); await sleep(1500);
  await measure("deconnexion");
  res.valid = true;
} catch (e) {
  res.valid = false;
  res.invalid = String(e?.message || e);
  console.log(`INVALIDE : ${res.invalid}`);
} finally {
  res.ended = new Date().toISOString();
  writeFileSync(OUT, JSON.stringify(res, null, 1));
  await B.close();
}
