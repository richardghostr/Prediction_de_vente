// Démonstration M06-L05 (§17) : séquence de captures commentées du parcours file → fiche → simulation → retour à la
// situation de référence → décision → produit suivant, sur une instance QA isolée (données synthétiques M05).
//   node tests/e2e/demo_m06_l05.mjs <port> <creds.json> <dossier> <espace> [<référence>]
// Écriture réelle (espace QA seulement) : une décision « reportée » sur la référence montrée. Aucune autre écriture.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, OUT, S, REF = "M1|LAIT-001"] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
mkdirSync(OUT, { recursive: true });
const br = await launch(9481);
const t = await br.open();
const ev = (x) => t.eval(x);
const steps = [];
const busy = "!document.querySelector('#stk-detail[aria-busy=true]')";
const shot = async (name, comment) => {
  await sleep(400);
  await t.shot(OUT, name);
  steps.push({ capture: `${name}.png`, commentaire: comment, adresse: decodeURIComponent(await t.hash()) });
  console.log(name);
};
const scrollTo = (id) => ev(`(document.querySelector('[aria-labelledby=${id}]')?.scrollIntoView({block: 'start'}), true)`);
let ok = true;
try {
  await t.size(1366, 768);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, S, "stocks", "?tab=produits");
  await t.waitFor("document.querySelectorAll('#wq-table tbody tr').length > 0", 20000);
  await shot("d1-file", "File « Produits à suivre » : une ligne par référence, situation, disponible, réception, proposition et suivi.");
  await ev(`(document.querySelector('#wq-table tbody tr[data-ref="${REF}"] a')?.click(), true)`);
  await t.waitFor(`!!document.querySelector('#stk-detail .fi-sec') && ${busy}`, 20000);
  await shot("d2-fiche", "Fiche ouverte depuis la file : pourquoi, quel risque, ce qui est connu, proposition, avec retour à la file et produit suivant.");
  await ev(`(() => { const f = document.querySelector('#stk-sim'); f.quantity.value = '60'; f.receipt_delay_days.value = '2'; f.requestSubmit(); return true; })()`);
  await t.waitFor("['disponible','ancien','incompatible','erreur'].includes(document.querySelector('#stk-sim-out')?.dataset.simState)", 20000);
  await scrollTo("fi-sim");
  await shot("d3-simulation", "Simulation « et si la réception avait 2 jours de retard ? » : Référence / Scénario / Différence, aucune donnée modifiée.");
  await t.click("[data-sim-reset]");
  await t.waitFor("!document.querySelector('#stk-sim-out')?.innerText.trim()", 5000);
  await scrollTo("fi-risk");
  await shot("d4-retour-reference", "« Rétablir l'initial » : retour à la situation de référence, courbe simulée retirée.");
  await ev(`(() => { const f = document.querySelector('#stk-fb'); f.querySelector('input[value=reportee]').click(); f.dispatchEvent(new Event('change')); return true; })()`);
  await scrollTo("fi-dec");
  await shot("d5-decision", "Décision humaine « reportée », déclarée seulement : aucune commande n'est passée ni transmise.");
  await ev("(document.querySelector('#stk-fb').requestSubmit(), true)");
  const moved = await t.waitFor(`(decodeURIComponent(location.hash).match(/[?&]p=([^&]+)/) || [])[1] !== ${JSON.stringify(REF)} && !!document.querySelector('#stk-detail .fi-sec') && ${busy}`, 20000);
  if (!moved) throw new Error("la référence suivante ne s'est pas ouverte après la décision");
  await shot("d6-produit-suivant", "Après l'enregistrement : confirmation, puis ouverture de la référence suivante de la file.");
} catch (e) {
  ok = false;
  steps.push({ erreur: e.message });
  console.error(e);
} finally {
  writeFileSync(join(OUT, "demo.json"), JSON.stringify({ espace: S, reference: REF, erreurs_js: t.errors, etapes: steps }, null, 1));
  await t.close(); await br.close();
  process.exit(ok && !t.errors.length ? 0 : 1);
}
