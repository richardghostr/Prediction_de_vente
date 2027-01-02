// M06-L11 (UX-117) : origine des objets `blink::MediaQuery` retenus pendant la navigation. Sonde hors application,
// sur `about:blank` (aucun CSS ni JS d'Horizon) : insère puis retire 10 fois un fragment, peint, et compte les objets
// dans un instantané du tas après collecte. Aucune donnée, aucun serveur.
//   node tests/e2e/probe_ux117_mediaquery.mjs [port de débogage]
import { launch, sleep } from "./cdp.mjs";

const B = await launch(Number(process.argv[2] || 9546));
const t = await B.open();
let chunks = [];
const prev = t.ws.onmessage;
t.ws.onmessage = (ev) => { prev(ev); const m = JSON.parse(ev.data); if (m.method === "HeapProfiler.addHeapSnapshotChunk") chunks.push(m.params.chunk); };
const count = async () => {
  await t.send("HeapProfiler.enable"); await t.send("HeapProfiler.collectGarbage"); chunks = [];
  await t.send("HeapProfiler.takeHeapSnapshot", {});
  const s = JSON.parse(chunks.join("")); chunks = [];
  const f = s.snapshot.meta.node_fields, n = f.length, iN = f.indexOf("name");
  let c = 0;
  for (let i = 0; i < s.nodes.length; i += n) if (s.strings[s.nodes[i + iN]] === "blink::MediaQuery") c++;
  return c;
};
const version = (await t.send("Browser.getVersion").catch(() => ({})))?.product || "inconnu";
await t.goto("about:blank"); await sleep(300);
let last = await count();
const out = { navigateur: version, depart: last, cas: {} };
for (const [lab, h] of [["table sans thead", "<table><tbody><tr><td>x</td></tr></tbody></table>"],
  ["table avec thead", "<table><thead><tr><th>a</th></tr></thead><tbody><tr><td>x</td></tr></tbody></table>"],
  ["display:table sans élément table", "<div style='display:table'><div style='display:table-row'><div style='display:table-cell'>x</div></div></div>"],
  ["champ texte", "<input placeholder='x'>"]]) {
  await t.eval(`(async () => { const paint = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    for (let i = 0; i < 10; i++) { const x = document.createElement("div"); x.innerHTML = ${JSON.stringify(h)}; document.body.append(x); await paint(); x.remove(); await paint(); } return 1; })()`);
  const c = await count(); out.cas[lab] = c - last; last = c;
}
await t.goto("about:blank"); await sleep(300);
out.apres_nouveau_document = await count();
console.log(JSON.stringify(out));
await B.close();
process.exit(0);
