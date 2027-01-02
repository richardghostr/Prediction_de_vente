// Planche de captures M06-L08 (centre de données) et corrections L07, sur le serveur QA isolé, données synthétiques.
// Lecture seule, sauf la comparaison de versions (lecture) ; aucune publication.
//   node tests/e2e/captures_m06_l08.mjs <port> <creds.json> <dossier> [nom…]
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, OUT, ...ONLY] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const C = "recette-l08-centre-de-donnees", E = "recette-l08-premiere-utilisation", Q = "recette-l06-analyses",
  R = "recette-l02-reseau-de-40-magasins", I = "recette-l03-intermittents", D = "recette-l03-deux-devises",
  P = "recette-l07-promotions-et-replis";
const OV = "!!document.querySelector('#dc-dom')";
const FC = "!!document.querySelector('#f-table tbody tr') && !!document.querySelector('#fc-chart svg')";
const CARD = "!!document.querySelector('.drawer .fq-list') || !!document.querySelector('.drawer .alert.critical')";
const CMP = "(() => { const f = document.querySelector('#cmp-f'); f.requestSubmit(); return true; })()";
const SHOTS = [
  ["01-vue-ensemble", C, "data", "?tab=apercu", 1366, "light", "simple", OV],
  ["02-premiere-utilisation", E, "data", "?tab=apercu", 1366, "light", "simple", "!!document.querySelector('.fu-steps')"],
  ["03-importer-point-entree", C, "data", "?tab=importer", 1366, "light", "simple", "!!document.querySelector('#imp-sales')"],
  ["04-importer-mobile", C, "data", "?tab=importer", 390, "light", "simple", "!!document.querySelector('#imp-sales')"],
  ["05-assistant-ventes-depot", E, "data", "?tab=importer&kind=ventes", 1366, "light", "simple", "!!document.querySelector('input[type=file]')"],
  ["06-qualite-resolution", Q, "data", "?tab=qualite", 1366, "light", "simple", "!!document.querySelector('#dq-res h1') && !!document.querySelector('#dq-health #dec')"],
  ["07-qualite-expert", I, "data", "?tab=qualite", 1366, "light", "expert", "!!document.querySelector('#dq-res h1')"],
  ["08-historique-versions-lots", C, "data", "?tab=historique", 1366, "light", "simple", "!!document.querySelector('#hist-versions .card') && !!document.querySelector('#lot-h')"],
  ["09-historique-comparaison", C, "data", "?tab=historique", 1366, "light", "simple", "!!document.querySelector('#cmp-f')", CMP, "!!document.querySelector('#cmp-out dl')"],
  ["10-import-stock-preselection", C, "stocks", "?tab=imports&kind=lead_time", 1366, "light", "simple", "!!document.querySelector('select[name=kind]')"],
  ["11-saisie-inventaire-groupee", C, "stocks", "?tab=preparation&form=stock_snapshot", 1366, "light", "simple", "!!document.querySelector('.inv-group')"],
  ["12-saisie-commande-mobile", C, "stocks", "?tab=preparation&form=purchase_order_line", 390, "light", "simple", "!!document.querySelector('.inv-group')"],
  ["13-completer-un-fichier", R, "fill", "", 1366, "light", "simple", "!!document.querySelector('h1')"],
  ["14-vue-ensemble-sombre", C, "data", "?tab=apercu", 1366, "dark", "simple", OV],
  ["15-vue-ensemble-320", C, "data", "?tab=apercu", 320, "light", "simple", OV],
  ["16-vue-ensemble-1920", R, "data", "?tab=apercu", 1920, "light", "simple", OV],
  ["17-l07-unite-devise-non-precisees", P, "forecasts", "", 1366, "light", "simple", FC],
  ["18-l07-deux-devises", D, "forecasts", "", 1366, "light", "simple", FC],
  ["19-l07-horizons-entrainement", I, "models", "", 1366, "light", "simple", "!!document.querySelector('h2')"],
  ["20-l07-fiche-historique-faible", P, "forecasts", "?h=14&serie=M1|P5", 1366, "light", "simple", CARD],
  ["21-l07-comparaison-partielle", P, "forecasts", "?h=14", 1366, "light", "simple", FC,
    "(document.querySelector('#f-table').scrollIntoView(), true)"],
];
const br = await launch(9478);
const t = await br.open();
const errors = [];
try {
  let cur = "";
  for (const [name, S, v, q, w, theme, mode, wait, act, after] of SHOTS) {
    if (ONLY.length && !ONLY.includes(name)) continue;
    await t.size(w, w < 800 ? 844 : 900);
    if (cur !== `${theme}|${mode}`) { await t.login(base, creds.a, { theme, mode }); cur = `${theme}|${mode}`; }
    await t.view(base, S, v, q);
    const ok = await t.waitFor(wait, 30000);
    await sleep(1500);
    if (act) { await t.eval(act); if (after) await t.waitFor(after, 30000); await sleep(800); }
    await t.shot(OUT, name, w < 800);
    console.log(name, ok ? "ok" : "ATTENTE NON SATISFAITE");
  }
  errors.push(...t.errors);
} finally {
  await t.close(); await br.close();
  console.log(JSON.stringify({ erreurs_js: errors }));
}
