// Captures comparables des prototypes M06-L00 (fichiers locaux, aucun serveur) : ordinateur 1 366 px et mobile 390 px,
// clair (et sombre pour l'accueil), avec relevé des erreurs JavaScript et du débordement horizontal.
// Usage : node tests/e2e/capture_prototypes_m06.mjs <dossier prototypes> <dossier captures> [a,b,c]
import { spawn } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [ROOT, OUT, ONLY] = process.argv.slice(2);
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9371;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-proto-m06-${process.pid}-${Date.now()}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`, "--no-first-run",
  "--disable-extensions", "--allow-file-access-from-files", "about:blank"], { stdio: "ignore" });
let ws, seq = 0; const pending = new Map(); const errors = [];
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise((res, rej) => pending.set(id, { res, rej })); };
const evaluate = async (e) => { const r = await send("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.text); return r.result.value; };
const DIRS = { a: "a-executive", b: "b-operational", c: "c-signature" };
const VIEWS = { a: ["accueil", "ventes", "previsions", "stocks", "PRODUIT"], b: ["file", "ventes", "previsions", "stocks", "PRODUIT"], c: ["accueil", "ventes", "previsions", "stocks", "PRODUIT"] };
const report = [];
async function main() {
  for (let i = 0; i < 60 && !ws; i++) { try { const r = await fetch(`http://127.0.0.1:${DBG}/json/new?about:blank`, { method: "PUT" }); if (r.ok) ws = new WebSocket((await r.json()).webSocketDebuggerUrl); } catch { await sleep(250); } }
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); } if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description?.slice(0, 300)); };
  await new Promise((r) => { ws.onopen = r; });
  await send("Page.enable"); await send("Runtime.enable");
  for (const d of (ONLY || "a,b,c").split(",")) {
    const base = pathToFileURL(resolve(ROOT, DIRS[d], "index.html")).href;
    for (const [w, h, mob] of [[1366, 900, false], [390, 844, true]]) {
      await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: mob });
      for (const theme of ["light", "dark"]) {
        for (const v of VIEWS[d]) {
          if (theme === "dark" && v !== VIEWS[d][0] && v !== "stocks") continue;
          await send("Page.navigate", { url: base });
          await sleep(500);
          await evaluate(`localStorage.setItem('hz-proto-theme', '${theme}'), true`);
          let hash = v;
          if (v === "PRODUIT") hash = "produit/" + encodeURIComponent(await evaluate("(window.HZ.series.find(x => x.level === 'A' && x.situation === 'Rupture avant réception') || window.HZ.series.find(x => x.level === 'A')).key"));
          await send("Page.navigate", { url: `${base}?t=${Date.now()}#${hash}` });
          await sleep(900);
          const ov = await evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth");
          const r = await send("Page.captureScreenshot", { format: "png" });
          const f = `${d}-${v.toLowerCase()}-${w}-${theme === "dark" ? "sombre" : "clair"}.png`;
          writeFileSync(join(OUT, f), Buffer.from(r.data, "base64"));
          report.push({ file: f, overflowX: ov, errors: errors.length });
          console.log(f, "débordement", ov, "erreurs", errors.length);
        }
      }
    }
  }
  writeFileSync(join(OUT, "rapport_captures_prototypes.json"), JSON.stringify({ report, errors }, null, 1));
}
try { await main(); } catch (e) { console.error("ÉCHEC", e); process.exitCode = 1; }
finally { try { ws?.close(); } catch { /* */ } edge.kill(); await sleep(800); try { rmSync(profile, { recursive: true, force: true }); } catch { /* verrou */ } }
