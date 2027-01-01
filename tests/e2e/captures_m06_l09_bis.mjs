// Planche de captures M06-L09-BIS (20) : référentiel produits et analyses par classification. Serveur QA isolé, comptes
// et données synthétiques (espaces de recette) ; aucune donnée réelle. Les imports sont faits par l'interface (dépôt
// simulé par glisser-déposer d'un fichier synthétique construit dans la page).
//   node tests/e2e/captures_m06_l09_bis.mjs <port> <creds.json> <dossier>
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, DIR] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2";        // 7 produits vendus, référentiel à plusieurs versions
const VIDE = "recette-l06-analyses";          // ventes sans référentiel
const VOL = "recette-l08-mille-references";   // ≈ 50 000 références
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel')";
const br = await launch(9481);
const t = await br.open();
const go = async (space, v, q = "") => { await t.view(base, space, v, q); await t.waitFor(READY, 20000); await sleep(900); };
const drop = (name, text) => t.eval(`(() => { const dt = new DataTransfer();
  dt.items.add(new File([${JSON.stringify(text)}], ${JSON.stringify(name)}, { type: "text/csv" }));
  document.querySelector('#cdrop').dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true })); return true; })()`);
const click = (sel) => t.eval(`(document.querySelector(${JSON.stringify(sel)}).click(), true)`);
const scrollTo = (re) => t.eval(`([...document.querySelectorAll('#view h2, #view h3')].find((h) => ${re}.test(h.textContent))?.scrollIntoView({ block: 'start' }), true)`);
const CONFLITS = "Code produit;Libellé;Rayon;Famille;Marque\n007;Café moulu 250 g;Épicerie sucrée;Cafés;Arabica\n"
  + "007;Café moulu 250 g;Épicerie sucrée;Thés;Arabica\n0007;Café grains 1 kg;Épicerie sucrée;Cafés;Arabica\n"
  + ";Sans code;Crèmerie;Laits;Val\nYAOURT;=SOMME(A1);Crèmerie;Yaourts;Val\n";
const MAJ = "Code produit;Libellé;Rayon;Famille;Marque\nLAIT-001;Lait demi-écrémé 1 L;Crèmerie;Laits;Val\n"
  + "YAOURT;Yaourt nature x4;Crèmerie;Yaourts;Val\n";
try {
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await go(VIDE, "catalog"); await t.shot(DIR, "01-vide");
  await go(S, "catalog", "?tab=importer"); await t.shot(DIR, "02-fichier");
  // 03-04 : fichier comportant des conflits (doublon contradictoire, code vide, zéros perdus, formule)
  await drop("referentiel_conflits.csv", CONFLITS);
  await t.waitFor("!!document.querySelector('#cmap')", 15000); await sleep(500); await t.shot(DIR, "03-association");
  await t.eval("(document.querySelector('#cmap').requestSubmit(), true)");
  await t.waitFor("/Vérification|vérification/.test(document.querySelector('#view .stepper [aria-current=step]')?.textContent || '')", 15000);
  await sleep(600); await t.shot(DIR, "04-conflits", true);
  // 05-06 : fichier propre (mise à jour), aperçu puis publication explicite
  await t.eval("(document.querySelector('[data-restart], [data-again]')?.click(), true)"); await sleep(500);
  await go(S, "catalog", "?tab=importer");
  await drop("referentiel_maj.csv", MAJ);
  await t.waitFor("!!document.querySelector('#cmap')", 15000);
  await t.eval("(document.querySelector('#cmap').requestSubmit(), true)");
  await t.waitFor("!!document.querySelector('#view [data-next]')", 15000); await click("#view [data-next]");
  await t.waitFor("/Aperçu/.test(document.querySelector('#view h2')?.textContent || '')", 15000); await sleep(500);
  await t.shot(DIR, "05-apercu", true);
  await click("#view [data-next]"); await t.waitFor("!!document.querySelector('#view [data-publish]')", 8000);
  await t.eval("(document.querySelectorAll('#view .cat-confirm input[type=checkbox]').forEach((i) => { i.checked = true; }), true)");
  await click("#view [data-publish]");
  await t.waitFor("!document.querySelector('#view [data-publish]') && /publi/i.test(document.querySelector('#view').innerText)", 20000);
  await sleep(700); await t.shot(DIR, "06-publie");
  await go(S, "catalog"); await t.shot(DIR, "07-tableau");
  await go(S, "catalog", "?q=yaourt"); await t.shot(DIR, "08-recherche");
  await go(S, "catalog", "?st=not_sold"); await t.shot(DIR, "09-non-classes-et-non-vendus");
  await go(S, "catalog", "?code=YAOURT"); await t.waitFor("!!document.querySelector('[data-cat-sheet]')", 10000); await sleep(600);
  await t.shot(DIR, "10-fiche");
  await go(S, "catalog", "?tab=historique"); await t.shot(DIR, "11-historique");
  await click("#view [data-compare]"); await t.waitFor("!!document.querySelector('#ch-compare table, #ch-compare .empty')", 10000);
  await sleep(500); await t.eval("(document.querySelector('#ch-compare').scrollIntoView({ block: 'start' }), true)");
  await t.shot(DIR, "12-comparaison");
  await go(S, "sales", "?tab=classif&dim=aisle"); await t.shot(DIR, "13-analyse-par-rayon");
  await go(S, "sales", "?tab=classif&dim=family"); await scrollTo("/ontribution/"); await sleep(400);
  await t.shot(DIR, "14-contribution-par-famille");
  // 15-16 : navigation depuis la fiche (liens seulement, aucun calcul déclenché)
  await go(S, "catalog", "?code=YAOURT"); await t.waitFor("!!document.querySelector('.cat-links a')", 10000);
  await t.eval("(document.querySelector('.cat-links a[href*=\"forecasts\"]').click(), true)");
  await t.waitFor(READY + " && location.hash.includes('forecasts')", 20000); await sleep(1200); await t.shot(DIR, "15-vers-prevoir");
  await go(S, "catalog", "?code=YAOURT"); await t.waitFor("!!document.querySelector('.cat-links a')", 10000);
  await t.eval("(document.querySelector('.cat-links a[href*=\"stocks\"]').click(), true)");
  await t.waitFor(READY + " && location.hash.includes('stocks')", 20000); await sleep(1500); await t.shot(DIR, "16-vers-approvisionner");
  await t.size(390, 844); await go(S, "catalog"); await t.shot(DIR, "17-mobile", true);
  await t.size(1366, 900);
  await t.eval("(localStorage.setItem('horizon.theme', 'dark'), true)");
  await t.goto(`${base}/#/${S}/catalog?code=BEURRE`); await t.waitFor("!!document.querySelector('[data-cat-sheet]')", 20000); await sleep(1200);
  await t.shot(DIR, "18-sombre-fiche");
  await t.eval("(localStorage.setItem('horizon.theme', 'light'), true)");
  const errorsA = [...t.errors];
  await t.login(base, creds.v, { theme: "light", mode: "simple" });
  await go(S, "catalog", "?tab=historique"); await t.shot(DIR, "19-lecteur-historique");
  await t.login(base, creds.a, { theme: "light", mode: "expert" });
  await go(VOL, "catalog", "?f_department=Boissons"); await t.shot(DIR, "20-volumineux-filtre");
  console.log("20 captures ; erreurs JS :", JSON.stringify([...new Set([...errorsA, ...t.errors])]));
} finally { await t.close(); await br.close(); }
