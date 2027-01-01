// M06-L10-BIS (lot G, critère C5) : chemins de rétention des chaînes propres à un espace quitté, dans un instantané
// du tas V8 (.heapsnapshot) pris par `mem_m06_l10_bis.mjs --diag --snap-dir`. Lecture seule, hors ligne.
//   node tests/e2e/heap_retainers.mjs <instantané> <sortie.json> <chaîne> [<chaîne>…]
// Pour chaque chaîne contenant un marqueur : jusqu'à 4 chemins vers une racine (profondeur ≤ 14), arêtes faibles
// ignorées ; « node:Nom » cherche des objets de ce nom exact ; chaque maillon = « type:nom —[arête]→ ».
import { readFileSync, writeFileSync } from "node:fs";

const [SNAP, OUT, ...MARKERS] = process.argv.slice(2);
const s = JSON.parse(readFileSync(SNAP, "utf8"));
const m = s.snapshot.meta;
const NF = m.node_fields.length, EF = m.edge_fields.length;
const nT = m.node_fields.indexOf("type"), nN = m.node_fields.indexOf("name"), nE = m.node_fields.indexOf("edge_count");
const eT = m.edge_fields.indexOf("type"), eN = m.edge_fields.indexOf("name_or_index"), eTo = m.edge_fields.indexOf("to_node");
const ntypes = m.node_types[0], etypes = m.edge_types[0];
const nodes = s.nodes, edges = s.edges, strings = s.strings;
const count = nodes.length / NF;
// arêtes sortantes → index inverse (qui retient qui)
const first = new Int32Array(count + 1);
for (let i = 0, e = 0; i < count; i++) { first[i] = e; e += nodes[i * NF + nE] * EF; }
first[count] = edges.length;
const indeg = new Int32Array(count + 1);
for (let e = 0; e < edges.length; e += EF) if (etypes[edges[e + eT]] !== "weak") indeg[edges[e + eTo] / NF + 1]++;
for (let i = 1; i <= count; i++) indeg[i] += indeg[i - 1];
const rev = new Int32Array(indeg[count]), revEdge = new Int32Array(indeg[count]), fill = indeg.slice();
for (let i = 0; i < count; i++) {
  for (let e = first[i]; e < first[i + 1]; e += EF) {
    if (etypes[edges[e + eT]] === "weak") continue;
    const to = edges[e + eTo] / NF;
    rev[fill[to]] = i; revEdge[fill[to]++] = e;
  }
}
const label = (i) => `${ntypes[nodes[i * NF + nT]]}:${String(strings[nodes[i * NF + nN]]).slice(0, 60)}`;
const edgeName = (e) => { const t = etypes[edges[e + eT]]; const n = edges[e + eN]; return t === "element" || t === "hidden" ? `${t}[${n}]` : `${t}:${String(strings[n]).slice(0, 40)}`; };
const isString = (i) => /string/.test(ntypes[nodes[i * NF + nT]]);

function paths(start, max = 4, depth = 14) {
  const out = [];
  const stack = [[start, []]];
  const seen = new Set([start]);
  while (stack.length && out.length < max) {
    const [n, path] = stack.pop();
    if (indeg[n + 1] - indeg[n] === 0 || path.length >= depth) { out.push(path.concat(label(n))); continue; }
    for (let k = indeg[n]; k < indeg[n + 1] && k < indeg[n] + 3; k++) {
      const r = rev[k];
      if (seen.has(r)) continue;
      seen.add(r);
      stack.push([r, path.concat(`${label(n)} ←[${edgeName(revEdge[k])}]`)]);
    }
  }
  return out;
}

const res = { snapshot: SNAP, markers: {} };
for (const mk of MARKERS) {
  const hits = [];
  // « node:Nom » : nœuds de ce nom exact (objets natifs, p. ex. node:blink::MediaQuery) ; sinon chaînes contenant le marqueur
  const exact = mk.startsWith("node:") ? mk.slice(5) : null;
  for (let i = 0; i < count; i++) {
    const nm = String(strings[nodes[i * NF + nN]]);
    if (exact ? nm === exact : isString(i) && nm.includes(mk)) hits.push(i);
  }
  res.markers[mk] = { strings: hits.length, samples: hits.slice(0, 6).map((i) => ({ value: String(strings[nodes[i * NF + nN]]).slice(0, 120), paths: paths(i) })) };
}
writeFileSync(OUT, JSON.stringify(res, null, 1));
for (const [mk, v] of Object.entries(res.markers)) console.log(`${mk} : ${v.strings} chaîne(s)`);
