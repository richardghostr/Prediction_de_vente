// Planche M06-L06 : 15 vues (Synthèse, analyses des ventes, fiche Stocks corrigée). Instance QA isolée, données
// synthétiques ; une vue enregistrée temporaire est créée puis supprimée.
//   node tests/e2e/planche_m06_l06.mjs <port> <creds.json> <dossier> <espace analyses> <espace stocks>
import { readFileSync } from "node:fs";
import { launch, sleep, httpSession } from "./cdp.mjs";

const [PORT, CREDS, DIR, SA, ST] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const br = await launch(9476);
const t = await br.open();
const done = [];
const ready = "!!document.querySelector('.sa-kpi') || !!document.querySelector('.sv-list, #sa-body .empty')";
async function sales(q) {
  await t.view(base, SA, "sales", q);
  await t.waitFor(ready, 30000); await sleep(1200);
}
async function at(sel) {                      // section visible en haut de la fenêtre (capture de la fenêtre)
  await t.eval(`(document.querySelector(${JSON.stringify(sel)})?.scrollIntoView({block: 'start'}), window.scrollBy(0, -12), true)`);
  await sleep(500);
}
async function shot(name, full = false) { await t.shot(DIR, name, full); done.push(name); }
const h = await httpSession(base, creds.a);
let vid = null;
try {
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, ST, "dashboard"); await sleep(1500);
  await shot("01-synthese", true);
  await sales(""); await shot("02-analyse-generale", true);
  await sales("?compare=yoy"); await at(".sa-context"); await shot("03-comparaison-n-1");
  await sales("?period=ytd&compare=yoy&grain=month"); await at(".sa-context"); await shot("04-annee-en-cours-par-mois");
  await sales("?tab=store"); await shot("05-par-magasin", true);
  await sales("?tab=product&dim=series"); await at("#sa-table"); await shot("06-par-produit-detail");
  await sales(""); await at(".sa-contrib"); await shot("07-contributions");
  await sales("?measure=revenue"); await at(".sa-pv"); await shot("08-prix-volume");
  await sales("?compare=yoy"); await at(".sa-perim"); await shot("09-perimetre-commun-n-1");
  await sales("?period=custom&start=2023-12-11&end=2024-01-21&compare=none"); await at(".sa-context"); await shot("10-periode-incomplete");
  const r = await h.call("POST", `/spaces/${encodeURIComponent(SA)}/analytics/views`, { name: "Semaine contre N-1 (planche)", params: { period: "last7", compare: "yoy" } });
  vid = r.status === 201 ? (await r.json()).id : null;
  await sales("?tab=views"); await shot("11-vues-enregistrees");
  await sales("?tab=product"); await at("#sa-table"); await shot("12-tableau-et-export");
  await t.size(390, 844, 2); await sales(""); await shot("13-mobile", true);
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "dark", mode: "expert" });
  await sales("?measure=revenue"); await shot("14-sombre-expert", true);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, ST, "stocks", "?tab=produits&p=M1|007");
  await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 30000); await sleep(1200);
  await t.eval("document.querySelectorAll('#stk-detail details').forEach((x) => { x.open = true; }), true");
  await t.eval(`(() => { const h = [...document.querySelectorAll('#stk-detail th')].find((x) => /Reçu/.test(x.innerText)); h?.closest('table')?.scrollIntoView({block: 'center'}); return true; })()`);
  await sleep(600); await shot("15-fiche-stocks-commande-recue");
  console.log(JSON.stringify({ captures: done, erreurs_js: t.errors }));
} finally {
  if (vid) await h.call("DELETE", `/spaces/${encodeURIComponent(SA)}/analytics/views/${vid}`).catch(() => {});
  await t.close(); await br.close();
}
