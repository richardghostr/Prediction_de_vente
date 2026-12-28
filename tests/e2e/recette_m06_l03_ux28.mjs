// M06-L03 (UX-28) : écouteurs « job » et mémoire pendant un entraînement synthétique RÉELLEMENT en cours
// (worker de file actif), avec changements répétés de page et d'espace. Données synthétiques uniquement.
// Usage : node recette_m06_l03_ux28.mjs <port> <creds.json> <espace à entraîner> <autre espace> <rapport.json>
import { readFileSync } from "node:fs";
import { httpSession, launch, report, save, sleep } from "./cdp.mjs";

const [port, credsPath, SP, OTHER, out] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const creds = JSON.parse(readFileSync(credsPath, "utf8"));
const rep = report("recette_m06_l03_ux28");
const { check } = rep;
const admin = await httpSession(base, creds.a);
const enc = encodeURIComponent(SP);
let r = await admin.call("POST", `/spaces/${enc}/train`);
if (r.status === 409 || r.status === 422 || r.status === 428) {
  const body = await r.json().catch(() => ({}));
  const d = body.detail?.detail || body.detail || {};
  const vid = d.dataset_version_id || null;
  await admin.call("POST", `/spaces/${enc}/training-consent`, vid ? { dataset_version_id: vid, confirm: true }
    : { dataset_version_id: null, confirm: true, initialize_historical: true });
  r = await admin.call("POST", `/spaces/${enc}/train`);
}
check("entraînement soumis", r.ok, `HTTP ${r.status}`);
let st = {};
for (let i = 0; i < 240; i++) {
  st = await (await admin.call("GET", `/spaces/${enc}/job`)).json().catch(() => ({}));
  if (st.state === "running" || ["done", "failed"].includes(st.state)) break;
  await sleep(500);
}
check("tâche réellement en cours (worker actif)", st.state === "running", `état ${st.state}, étape ${st.step}`);

const b = await launch(9399);
const t = await b.open();
const jobListeners = async () => {
  const { result } = await t.send("Runtime.evaluate", { expression: "document" });
  const { listeners } = await t.send("DOMDebugger.getEventListeners", { objectId: result.objectId });
  return { job: listeners.filter((l) => l.type === "job").length, all: listeners.length };
};
const heap = async () => { await t.send("HeapProfiler.collectGarbage"); return Math.round((await t.eval("performance.memory.usedJSHeapSize")) / 1024); };
const metrics = { rounds: [] };
try {
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, SP, "dashboard");
  // premier entraînement : écran d'attente ; espace déjà entraîné : Synthèse avec « Mise à jour des prévisions en cours »
  check("tâche signalée sur la Synthèse", /Préparation des prévisions en cours|Demande de préparation|Mise à jour des prévisions (en cours|en attente)/.test(await t.text()), (await t.text()).slice(0, 160));
  const l0 = await jobListeners(); const h0 = await heap();
  metrics.start = { ...l0, heap_kib: h0 };
  const pages = ["forecasts", "models", "data", "dashboard"];
  for (let k = 0; k < 6; k++) {
    let onModels = null;
    for (const v of pages) { await t.view(base, SP, v); if (v === "models") onModels = (await jobListeners()).job; }
    await t.view(base, OTHER, "dashboard");
    await t.view(base, SP, "dashboard");
    const l = await jobListeners();
    metrics.rounds.push({ round: k + 1, ...l, job_on_models: onModels, state: (await (await admin.call("GET", `/spaces/${enc}/job`)).json()).state });
    // référence mémoire : après le premier tour complet (modules des vues et ECharts chargés à la demande)
    if (k === 0) metrics.after_round1_heap_kib = await heap();
  }
  const lN = await jobListeners(); const hN = await heap();
  metrics.end = { ...lN, heap_kib: hN };
  check("écouteurs « job » bornés (≤ 1, celui de la vue affichée)", metrics.rounds.every((x) => x.job <= 1 && (x.job_on_models ?? 0) <= 1),
    `Synthèse ${JSON.stringify(metrics.rounds.map((x) => x.job))}, Fiabilité ${JSON.stringify(metrics.rounds.map((x) => x.job_on_models))}`);
  check("écouteurs du document stables", lN.all <= l0.all, `${l0.all} → ${lN.all}`);
  const h1 = metrics.after_round1_heap_kib;
  check("tas stable du tour 1 au tour 6 (≤ +25 % après ramasse-miettes)", hN <= h1 * 1.25, `${h0} (attente seule) → ${h1} (tour 1) → ${hN} Kio (tour 6)`);
  check("tâche encore en cours pendant les mesures", metrics.rounds.some((x) => x.state === "running"), metrics.rounds.map((x) => x.state).join(","));
  check("aucune erreur JavaScript", !t.errors.length, t.errors.join(" | "));
} finally {
  await t.close(); await b.close();
}
process.exitCode = save(out, rep, { metrics }) ? 1 : 0;
