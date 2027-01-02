// M06-L10-BIS (lot G) : agrège les exécutions de `mem_m06_l10_bis.mjs` et applique les critères C1-C6 du protocole
// gelé (`PROTOCOLE_MEMOIRE_L10_BIS.md` §5-§7). Aucune valeur écartée ; exécutions invalides publiées telles quelles.
//   node tests/e2e/mem_m06_l10_bis_report.mjs <sortie.json> --runs r1.json,r2.json,r3.json [--diag d.json] [--retainers x.json] [--long l.json]
import { readFileSync, writeFileSync } from "node:fs";

const args = process.argv.slice(2);
const OUT = args[0];
const opt = (k) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : null; };
const load = (p) => JSON.parse(readFileSync(p, "utf8"));
const runs = (opt("--runs") || "").split(",").filter(Boolean).map((p) => ({ file: p, ...load(p) }));
const diag = opt("--diag") ? load(opt("--diag")) : null;
const retainers = opt("--retainers") ? load(opt("--retainers")) : null;
const long = opt("--long") ? load(opt("--long")) : null;
const med = (a) => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null; };
const win = (r, a, b) => r.points.filter((p) => /^\d+$/.test(p.point) && +p.point >= a && +p.point <= b);
const navWin = (r, a, b) => r.nav_ms.filter(([i]) => i >= a && i <= b).map(([, , ms]) => ms);

const per = runs.map((r) => {
  if (!r.valid) return { file: r.file, valid: false, invalid: r.invalid };
  const w1 = win(r, 100, 150), w2 = win(r, 450, 500);
  const h1 = med(w1.map((p) => p.heap_gc_mib)), h2 = med(w2.map((p) => p.heap_gc_mib));
  const n1 = med(w1.map((p) => p.nodes)), n2 = med(w2.map((p) => p.nodes));
  const l1 = med(w1.map((p) => p.js_listeners)), l2 = med(w2.map((p) => p.js_listeners));
  const t1 = med(navWin(r, 100, 150)), t2 = med(navWin(r, 450, 500));
  const stab = r.points.filter((p) => /^\d+$/.test(p.point));
  return {
    file: r.file, valid: true, free_ram_mib_start: r.free_ram_mib_start,
    heap: { froid: r.points.find((p) => p.point === "froid")?.heap_gc_mib, point0: r.points.find((p) => p.point === "0")?.heap_gc_mib,
      med_100_150: h1, med_450_500: h2, G: +((h2 - h1) / h1).toFixed(4) },
    C2: { nodes_100_150: n1, nodes_450_500: n2, ok: n2 <= n1 * 1.05 + 200 },
    C3: { max_documents: Math.max(...stab.map((p) => p.documents)), max_charts: Math.max(...stab.map((p) => p.charts_attached)),
      ok: stab.every((p) => p.documents <= 1 && p.charts_attached <= 6) },
    C4: { listeners_100_150: l1, listeners_450_500: l2, ok: l2 <= l1 * 1.05 + 20 },
    C6: { nav_ms_100_150: t1, nav_ms_450_500: t2, ok: t2 <= t1 * 1.2 },
    renderer_mib: { point0: r.points.find((p) => p.point === "0")?.renderer_private_mib, n500: r.points.find((p) => p.point === "500")?.renderer_private_mib },
  };
});
const valid = per.filter((p) => p.valid);
const res = { protocole: "docs/module_06/PROTOCOLE_MEMOIRE_L10_BIS.md", genere: new Date().toISOString(), executions: per };
res.C1 = valid.length >= 3 ? { G_mediane: med(valid.map((p) => p.heap.G)), ok: med(valid.map((p) => p.heap.G)) <= 0.10 }
  : { statut: "insuffisant", executions_valides: valid.length };
for (const k of ["C2", "C3", "C4", "C6"]) res[k] = valid.length >= 3 ? { ok: valid.every((p) => p[k].ok) } : { statut: "insuffisant" };
if (diag) {
  const d100 = diag.snapshots?.find((s) => s.label === "nav_100"), d500 = diag.snapshots?.find((s) => s.label === "nav_500");
  const dp = (pt) => diag.points.find((p) => p.point === pt)?.diag;
  res.diagnostic = {
    valide: diag.valid, invalid: diag.invalid,
    tas_100_mib: d100?.by_type_mib, tas_500_mib: d500?.by_type_mib,
    croissance_par_categorie_mib: d100 && d500 ? Object.fromEntries(Object.keys(d500.by_type_mib).map((k) => [k, +((d500.by_type_mib[k] || 0) - (d100.by_type_mib[k] || 0)).toFixed(3)])) : null,
    detaches: { n100: d100?.detached_nodes, n500: d500?.detached_nodes },
    minuteries_observateurs: { n100: dp("100"), n500: dp("500") },
    C3_detaches_ok: d100 && d500 ? d500.detached_nodes <= d100.detached_nodes * 1.05 : null,
    C4_minuteries_ok: dp("100") && dp("500") ? dp("500").timeouts <= dp("100").timeouts && dp("500").intervals <= dp("100").intervals && dp("500").observers_alive <= dp("100").observers_alive : null,
    espace_quitte: diag.snapshots?.find((s) => s.label === "apres_changement_espace")?.marker_strings,
  };
}
if (retainers) res.C5_chemins = retainers;
if (long) res.campagne_longue = long;
writeFileSync(OUT, JSON.stringify(res, null, 1));
console.log(JSON.stringify({ C1: res.C1, C2: res.C2, C3: res.C3, C4: res.C4, C6: res.C6, G: valid.map((p) => p.heap.G) }));
