// M06-L10-BIS (lot G, critère C3) : origine du second document compté par `Memory.getDOMCounters`.
// Même suite de pages (connexion → page JSON sans code applicatif → connexion), Edge neuf, avec puis sans le cache
// arrière/avant (`--disable-features=BackForwardCache`). Diagnostic seulement : la mesure du protocole n'est pas modifiée.
//   node tests/e2e/mem_docs_probe_m06_l10_bis.mjs <port> [sortie.json]
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Tab, sleep } from "./cdp.mjs";

const [PORT, OUT] = process.argv.slice(2);
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const base = `http://127.0.0.1:${PORT}`;
const res = {};
for (const [mode, extra, dbg] of [["cache_arriere_actif", [], 9533], ["cache_arriere_desactive", ["--disable-features=BackForwardCache"], 9534]]) {
  const prof = mkdtempSync(join(tmpdir(), "horizon-docprobe-"));
  const e = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${dbg}`, `--user-data-dir=${prof}`, "--no-first-run",
    "--disable-extensions", ...extra, "about:blank"], { stdio: "ignore" });
  let t;
  for (let i = 0; i < 80 && !t; i++) {
    try { const r = await fetch(`http://127.0.0.1:${dbg}/json/new?about:blank`, { method: "PUT" }); const j = await r.json(); t = await Tab.connect(j.webSocketDebuggerUrl, j.id, dbg); } catch { await sleep(250); }
  }
  const rows = [];
  const c = async (page) => { await t.send("HeapProfiler.collectGarbage"); await sleep(300); rows.push({ page, ...(await t.send("Memory.getDOMCounters")) }); };
  await t.goto(`${base}/`); await sleep(1500); await c("connexion");
  await t.goto(`${base}/health/live`); await sleep(1500); await c("page JSON (aucun code applicatif)");
  await t.goto(`${base}/`); await sleep(1500); await c("connexion (retour)");
  res[mode] = rows;
  e.kill(); await sleep(800);
  try { rmSync(prof, { recursive: true, force: true }); } catch { /* profil verrouillé */ }
}
console.log(JSON.stringify(res, null, 1));
if (OUT) writeFileSync(OUT, JSON.stringify(res, null, 1));
