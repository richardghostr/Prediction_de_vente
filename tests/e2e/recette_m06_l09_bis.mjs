// Recette navigateur M06-L09-BIS : référentiel produits et analyses par classification, sur le serveur QA isolé
// (comptes et espaces synthétiques). Largeurs 320 → 1920, zoom 200 / 400 % (viewport CSS réduit, échelle 2 / 4),
// clair / sombre, simple / expert, clavier, lecteur, absence de calcul déclenché par la fiche.
//   node tests/e2e/recette_m06_l09_bis.mjs <port> <creds.json> <rapport.json>
import { readFileSync } from "node:fs";
import { launch, sleep, report, save } from "./cdp.mjs";

const [PORT, CREDS, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2", VIDE = "recette-l06-analyses", VOL = "recette-l08-mille-references";
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel')";
const rep = report("recette navigateur M06-L09-BIS");
const { check } = rep;
const br = await launch(9483);
const t = await br.open();
const go = async (space, v, q = "") => { await t.view(base, space, v, q); await t.waitFor(READY, 20000); await sleep(500); };
const overflow = () => t.eval("document.documentElement.scrollWidth - window.innerWidth");
const rows = () => t.eval("[...document.querySelectorAll('#view table tbody tr')].map((r) => r.innerText.replace(/\\s+/g, ' ').trim())");
const WIDTHS = [320, 375, 390, 768, 1024, 1366, 1440, 1920];
const PAGES = [[S, "catalog", ""], [S, "catalog", "?code=YAOURT"], [S, "catalog", "?tab=importer"], [S, "catalog", "?tab=historique"],
  [S, "sales", "?tab=classif"], [VOL, "catalog", ""]];
try {
  // 1. Largeurs × thème × mode : aucun défilement horizontal de la page
  for (const [theme, mode] of [["light", "simple"], ["dark", "expert"]]) {
    await t.size(1366, 900);
    await t.login(base, creds.a, { theme, mode });
    const bad = [];
    for (const w of WIDTHS) {
      await t.size(w, w < 800 ? 844 : w === 1366 ? 768 : w === 1440 ? 900 : 1080);
      for (const [sp, v, q] of PAGES) {
        await go(sp, v, q);
        if (q.includes("code=")) await t.waitFor("!!document.querySelector('[data-cat-sheet] #cs-id')", 10000);
        const o = await overflow();
        if (o > 1) bad.push(`${w} ${v}${q} +${o}px`);
      }
    }
    check(`R01-${theme}-${mode}`, bad.length === 0, bad.length ? bad.join(" ; ") : `${WIDTHS.length * PAGES.length} pages sans débordement horizontal`);
  }
  // 2. Zoom 200 % et 400 % (1280 px CSS / 2 et / 4 ; hauteur 256 px CSS au plus fort)
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  for (const [w, h, s] of [[640, 400, 2], [320, 256, 4]]) {
    await t.size(w, h, s);
    const bad = [];
    for (const [sp, v, q] of PAGES) { await go(sp, v, q); const o = await overflow(); if (o > 1) bad.push(`${v}${q} +${o}px`); }
    check(`R02-zoom-${s * 100}`, bad.length === 0, bad.join(" ; ") || `${PAGES.length} pages lisibles sans défilement horizontal`);
  }
  await t.size(1366, 900);
  // 3. Liste : en-têtes de lignes, recherche, filtre (la facette garde les autres valeurs : défaut UX-87 corrigé)
  await go(S, "catalog");
  const th = await t.eval("({ col: document.querySelectorAll('#view table thead th[scope=col]').length, row: document.querySelectorAll('#view table tbody th[scope=row]').length, n: document.querySelectorAll('#view table tbody tr').length })");
  check("R03-tableau", th.col >= 3 && th.row === th.n && th.n >= 7, JSON.stringify(th));
  await go(S, "catalog", "?q=yaourt");
  const rq = await rows();
  check("R04-recherche", rq.length >= 1 && rq.every((r) => /yaourt/i.test(r)), JSON.stringify(rq).slice(0, 200));
  await go(S, "catalog", "?f_family=Yaourts");
  const rf = await rows();
  const opts = await t.eval("[...document.querySelectorAll('[data-facet=family] option')].map((o) => o.value).filter(Boolean)");
  check("R05-filtre-facette", rf.length >= 1 && rf.every((r) => /Yaourts/.test(r)) && opts.length >= 2,
    `${rf.length} lignes ; familles proposées : ${opts.join(", ")}`);
  // 4. Clavier : Entrée sur un code ouvre la fiche (focus dedans), Échap la ferme et rend le focus au code
  await go(S, "catalog");
  await t.eval("(document.querySelector('#view [data-code=\"YAOURT\"]').focus(), true)");
  await t.key("Enter", "Enter", { vk: 13, text: "\r" });
  const opened = await t.waitFor("!!document.querySelector('[data-cat-sheet] #cs-id') && document.querySelector('[data-cat-sheet]').contains(document.activeElement)", 8000);
  await t.key("Escape", "Escape", { vk: 27 }); await sleep(500);
  const back = await t.eval("({ closed: !document.querySelector('.drawer.open[data-cat-sheet]'), focus: document.activeElement?.dataset?.code || document.activeElement?.tagName, hash: location.hash })");
  check("R06-clavier-fiche", opened && back.closed && back.focus === "YAOURT" && !back.hash.includes("code="), JSON.stringify({ opened, ...back }));
  // 5. La fiche ne déclenche aucun calcul : seules des lectures GET sont émises
  await t.eval(`(() => { window.__req = []; const f = window.fetch; window.fetch = (u, o = {}) => { window.__req.push((o.method || 'GET') + ' ' + String(u).split('?')[0]); return f(u, o); }; return true; })()`);
  await t.eval("(document.querySelector('#view [data-code=\"BEURRE\"]').click(), true)");
  await t.waitFor("!!document.querySelector('[data-cat-sheet] #cs-ma')", 10000); await sleep(800);
  const req = await t.eval("window.__req");
  const links = await t.eval("[...document.querySelectorAll('.cat-links a')].map((a) => a.getAttribute('href'))");
  check("R07-fiche-sans-calcul", req.length >= 1 && req.every((r) => r.startsWith("GET ")) && links.some((h) => h.includes("forecasts")) && links.some((h) => h.includes("stocks")),
    `${req.join(" | ")} ; liens : ${links.length}`);
  await t.key("Escape", "Escape", { vk: 27 }); await sleep(300);
  // 6. Historique : comparaison entre deux versions
  await go(S, "catalog", "?tab=historique");
  await t.eval("(document.querySelector('#view [data-compare]').click(), true)");
  const cmp = await t.waitFor("!!document.querySelector('#ch-compare table, #ch-compare .empty')", 10000);
  check("R08-comparaison", cmp, await t.text("#ch-compare").then((x) => x.slice(0, 160)));
  // 7. Analyses par classification : version affichée, descente vers le niveau suivant, chemin
  await go(S, "sales", "?tab=classif");
  const ver = await t.text("[data-classif-version]");
  check("R09-version-classification", /référentiel produits publié le/.test(ver) && /deux périodes/.test(ver), ver.slice(0, 160));
  const dim0 = await t.eval("document.querySelector('[data-dim].on')?.dataset.dim");
  const href = await t.eval("[...document.querySelectorAll('#view table tbody a')].find((a) => a.getAttribute('aria-label')?.includes('détail par'))?.getAttribute('href')");
  if (href) { await t.goto(`${base}/${href.replace(/^\//, "")}`); await t.waitFor(READY, 20000); await sleep(600); }
  const drill = await t.eval("({ dim: document.querySelector('[data-dim].on')?.dataset.dim, crumbs: document.querySelector('nav.sa-crumbs')?.innerText.replace(/\\s+/g, ' ') })");
  check("R10-descente", !!href && drill.dim && drill.dim !== dim0 && !!drill.crumbs, JSON.stringify({ dim0, ...drill }));
  await go(VIDE, "sales", "?tab=classif");
  const vide = await t.text();
  const imp = await t.eval("!!document.querySelector('#view a[href*=\"catalog\"]')");
  check("R11-sans-referentiel", /référentiel/i.test(vide) && imp, vide.replace(/\s+/g, " ").slice(0, 160));
  // 8. Libellés du référentiel dans Approvisionner (description seulement)
  const lab = await t.eval(`fetch('/api/spaces/${S}/catalog/product?code=YAOURT').then((r) => r.json()).then((j) => j.reference.label)`);
  await go(S, "stocks", "?tab=produits");
  const inStocks = await t.waitFor(`document.querySelector('#view').innerText.includes(${JSON.stringify(lab)})`, 10000);
  check("R12-libelle-stocks", !!lab && inStocks, lab);
  // 8 bis. Liens de la fiche : la page cible s'affiche, la fiche produit ne reste pas ouverte par-dessus (UX-96)
  for (const [kind, view] of [["stocks", "stocks"], ["forecasts", "forecasts"]]) {
    await go(S, "catalog", "?code=YAOURT");
    await t.waitFor("!!document.querySelector('.cat-links a')", 10000);
    await t.eval(`(document.querySelector('.cat-links a[href*="${kind}"]').click(), true)`);
    await t.waitFor(`location.hash.includes('/${view}') && !document.querySelector('#view .skel')`, 20000); await sleep(1500);
    const st = await t.eval("({ hash: location.hash, catSheet: !!document.querySelector('.drawer.open[data-cat-sheet]'), serie: document.querySelector('.drawer.open:not([data-cat-sheet]) h2')?.innerText || null, h1: document.querySelector('#view h1')?.innerText })");
    // Prévision : la fiche de série (tiroir de M01, qui retire `serie` de l'adresse) est ouverte ; Stock : fiche de la page
    check(`R15-lien-${view}`, st.hash.includes(`/${view}`) && !st.catSheet && (view === "stocks" ? st.hash.includes("p=M1%7CYAOURT") : /YAOURT/.test(st.serie || "")), JSON.stringify(st));
  }
  // 9. Lecteur : ni import ni réactivation
  await t.login(base, creds.v, { theme: "light", mode: "simple" });
  await go(S, "catalog");
  const v1 = await t.eval("!!document.querySelector('#view a[href*=\"tab=importer\"]')");
  await go(S, "catalog", "?tab=historique");
  const v2 = await t.eval("document.querySelectorAll('#view [data-reactivate]').length");
  await go(S, "catalog", "?tab=importer");
  const v3 = await t.text();
  check("R13-lecteur", !v1 && v2 === 0 && !document_has_drop(v3), JSON.stringify({ lienImport: v1, reactiver: v2, importer: v3.replace(/\s+/g, " ").slice(0, 120) }));
  check("R14-erreurs-js", t.errors.length === 0, JSON.stringify(t.errors));
} finally {
  await t.close(); await br.close();
  process.exitCode = save(OUT, rep) ? 1 : 0;
}

function document_has_drop(text) { return /Déposez|Choisir un fichier/.test(text); }
