// Planche de captures M06-L07 (univers Prévoir) sur le serveur QA isolé, données synthétiques ; lecture seule.
//   node tests/e2e/captures_m06_l07.mjs <port> <creds.json> <dossier> [nom…]
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, OUT, ...ONLY] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const R = "recette-l02-reseau-de-40-magasins", I = "recette-l03-intermittents", D = "recette-l03-deux-devises",
  P = "recette-l07-promotions-et-replis";
const FC = "!!document.querySelector('#f-table tbody tr') && !!document.querySelector('#fc-chart svg')";
const CARD = "!!document.querySelector('.drawer .fq-list') || !!document.querySelector('.drawer .alert.critical')";
const SHOTS = [
  ["01-previsions-reseau", R, "forecasts", "", 1366, "light", "simple", FC],
  ["02-horizon-non-evalue-des-j7", I, "forecasts", "?h=28", 1366, "light", "simple", FC],
  ["03-signature-promotions-non-evalue", P, "forecasts", "?h=14", 1366, "light", "simple", FC],
  ["04-signature-sombre", P, "forecasts", "?h=14", 1366, "dark", "simple", FC],
  ["05-produits-a-examiner", P, "forecasts", "?h=14", 1366, "light", "simple", FC,
    "(document.querySelectorAll('.fc-group').forEach((d) => d.open = true), document.querySelector('.fc-review').scrollIntoView(), true)"],
  ["06-tableau-filtre-repli", P, "forecasts", "?h=14&meth=repli", 1366, "light", "simple", FC,
    "(document.querySelector('#fc-t-h').scrollIntoView(), true)"],
  ["07-fiche-modele", R, "forecasts", "?serie=R38|A1", 1366, "light", "simple", CARD],
  ["08-fiche-repli", P, "forecasts", "?h=14&serie=M1|P5", 1366, "light", "simple", CARD],
  ["09-fiche-z1", I, "forecasts", "?serie=M1|R3", 1366, "light", "simple", CARD],
  ["10-fiche-mobile", P, "forecasts", "?serie=M2|P6", 390, "light", "simple", CARD],
  ["11-deux-devises-version-anterieure", D, "forecasts", "", 1366, "light", "simple", FC],
  ["12-un-magasin-sans-fourchette-entreprise", R, "forecasts", "?store=R07", 1366, "light", "simple", FC],
  ["13-evenements-promotions-ignorees", P, "events", "", 1366, "light", "simple", "!!document.querySelector('.ev-list, #ev-reading .card')"],
  ["14-evenements-sans-promotion-apprise", R, "events", "", 1366, "light", "simple", "!!document.querySelector('#ev-reading .card')"],
  ["15-fiabilite-horizons-mesures", I, "models", "", 1366, "light", "simple", "!!document.querySelector('h2')"],
  ["16-fiabilite-expert-sombre", R, "models", "", 1366, "dark", "expert", "!!document.querySelector('h2')"],
  ["17-preparer-les-previsions", D, "models", "?tab=preparer", 1366, "light", "simple", "!!document.querySelector('.prep-steps')"],
  ["18-previsions-320", P, "forecasts", "", 320, "light", "simple", FC],
  ["19-previsions-768", P, "forecasts", "", 768, "light", "simple", FC],
  ["20-previsions-1920", R, "forecasts", "", 1920, "light", "simple", FC],
];
const br = await launch(9477);
const t = await br.open();
const errors = [];
try {
  let cur = "";
  for (const [name, S, v, q, w, theme, mode, wait, act] of SHOTS) {
    if (ONLY.length && !ONLY.includes(name)) continue;
    await t.size(w, w < 800 ? 844 : 900);
    if (cur !== `${theme}|${mode}`) { await t.login(base, creds.a, { theme, mode }); cur = `${theme}|${mode}`; }
    await t.view(base, S, v, q);
    await t.waitFor(wait, 30000);
    await sleep(1800);
    if (act) { await t.eval(act); await sleep(600); }
    await t.shot(OUT, name, w < 800);
    console.log(name, "ok");
  }
  errors.push(...t.errors);
} finally {
  await t.close(); await br.close();
  console.log(JSON.stringify({ erreurs_js: errors }));
}
