// Recette navigateur M06-L10 : continuité entre univers (L10-E), états dégradés (L10-J) et filtres par
// classification (L10-F), sur le serveur QA isolé (comptes et espaces synthétiques, aucune donnée réelle).
//   node tests/e2e/recette_m06_l10.mjs <port> <creds.json> <rapport.json>
import { readFileSync } from "node:fs";
import { launch, sleep, report, save } from "./cdp.mjs";

const [PORT, CREDS, OUT] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2", VIDE = "recette-l06-analyses";
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel')";
const VIEWS = ["dashboard", "forecasts", "stocks", "catalog", "sales", "data", "events", "models"];
const rep = report("recette navigateur M06-L10");
const { check } = rep;
const br = await launch(9485);
const t = await br.open();
const ready = (ms = 20000) => t.waitFor(READY, ms);
const hashView = () => t.eval("location.hash.split('?')[0].split('/')[2] || ''");
const viewH1 = () => t.eval("document.querySelector('#view h1')?.innerText || ''");
const opts = (sel) => t.eval(`[...document.querySelectorAll(${JSON.stringify(sel)} + ' option')].map((o) => o.value).filter(Boolean)`);
try {
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, S, "dashboard");

  // ---------------------------------------------------------------- L10-E : continuité
  // E1 : navigations rapides (aucune attente entre deux pages) : la page affichée est TOUJOURS celle de l'adresse
  // (UX-99 : un module arrivé en retard écrasait la page affichée par un squelette)
  const bad = [];
  for (const order of [VIEWS, [...VIEWS].reverse(), ["data", "dashboard", "catalog", "dashboard", "stocks", "dashboard"]]) {
    for (const v of order) await t.eval(`(location.hash = ${JSON.stringify(`#/${S}/${v}`)}, true)`);
    const ok = await ready(20000);
    await sleep(2500);                                   // réponses et modules tardifs arrivés
    const still = await t.eval(READY);
    if (!ok || !still || (await hashView()) !== order[order.length - 1]) bad.push(`${order.join(">")} : prête=${ok}/${still}`);
  }
  check("E1-navigation-rapide", bad.length === 0 && t.errors.length === 0, bad.join(" ; ") || `3 séquences, page finale prête, ${t.errors.length} erreur JS`);

  // E2 : filtre de classification dans l'URL → retour arrière et avance conservent le filtre et le périmètre
  await t.view(base, S, "forecasts");
  await ready();
  const fams = await opts("[data-cls=family]");
  check("F1-barre-presente", fams.length >= 1, `valeurs de famille proposées : ${fams.length}`);
  if (fams.length) {
    const f = fams[0];
    await t.eval(`(() => { const s = document.querySelector('[data-cls=family]'); s.value = ${JSON.stringify(f)}; s.dispatchEvent(new Event('change')); return true; })()`);
    await t.waitFor(`location.hash.includes('family=') && ${READY}`, 20000);
    await sleep(600);
    const scope = await t.text(".cls-scope");
    check("F2-perimetre-dit", /série.* sur \d/.test(scope) && scope.includes("Famille"), scope.slice(0, 160));
    const bandNote = await t.text("#fc-band-note");
    check("F3-aucune-fourchette-sur-selection", !/Fourchette à 80 %/.test(bandNote) || /Aucune fourchette/.test(bandNote), bandNote.slice(0, 160));
    const exp = await t.eval("document.querySelector('[data-action=export]')?.dataset.url || ''");
    check("F4-export-filtre", exp.includes("family="), exp);
    const filtered = await t.eval("location.hash");
    await t.view(base, S, "stocks", "?tab=produits");
    await ready();
    await t.history(-1);
    await ready();
    check("E2-retour-conserve-filtre", (await t.eval("location.hash")) === filtered
      && (await t.eval("document.querySelector('[data-cls=family]')?.value")) === f, await t.eval("location.hash"));
    await t.history(1);
    await ready();
    check("E3-avance", (await hashView()) === "stocks", await t.eval("location.hash"));
    // E4 : rechargement et lien direct (nouvel onglet) sur l'adresse filtrée
    await t.goto(`${base}/${filtered}`);
    await ready();
    check("E4-rechargement", (await t.eval("document.querySelector('[data-cls=family]')?.value")) === f, filtered);
    const t2 = await br.open();
    await t2.size(1366, 900);
    await t2.goto(`${base}/${filtered}`);
    await t2.waitFor(READY, 20000);
    check("E5-deux-onglets-lien-direct", (await t2.eval("document.querySelector('[data-cls=family]')?.value")) === f, "même session, second onglet");
    await t2.close();
    // F5 : Produits à suivre, même filtre, avant pagination
    await t.view(base, S, "stocks", `?tab=produits&family=${encodeURIComponent(f)}`);
    await ready();
    const cnt = await t.text(".wq-count");
    const chip = await t.text(".wq-chips");
    check("F5-file-filtree", /sur \d/.test(cnt) && chip.includes("Famille"), `${cnt.slice(0, 90)} | ${chip.slice(0, 80)}`);
  }
  // E6 : changement d'espace : aucune ligne de l'espace précédent ne réapparaît
  await t.view(base, S, "forecasts");
  await ready();
  const prodA = await t.eval("[...document.querySelectorAll('#view table tbody tr')].map((r) => r.innerText.split('\\n')[0]).slice(0, 5)");
  await t.view(base, VIDE, "forecasts");
  await t.waitFor("!!document.querySelector('#view h1')", 20000);
  await sleep(1500);
  const txt = await t.text();
  check("E6-changement-espace", prodA.every((p) => !p || !txt.includes(p)) && !(await t.eval(`location.hash.includes(${JSON.stringify(S)})`)),
    `${prodA.length} lignes de ${S} absentes de ${VIDE}`);

  // ---------------------------------------------------------------- L10-H : anti-double soumission (import)
  // H1 : deux dépôts rapprochés du référentiel (réseau ralenti) → UN seul envoi ; état sans pourcentage inventé ;
  // aucune publication (le parcours s'arrête à l'association des colonnes)
  await t.view(base, S, "catalog?tab=importer");
  await t.waitFor("!!document.querySelector('#cfile')", 20000);
  await t.send("Network.emulateNetworkConditions", { offline: false, latency: 600, downloadThroughput: 500000, uploadThroughput: 50000 });
  const before = t.requests.filter((u) => /\/catalog\/imports(\?|$)/.test(u)).length;
  await t.eval(`(() => { const inp = document.querySelector('#cfile');
    const f = new File(["Code;Libellé;Famille\\n" + Array.from({ length: 400 }, (_, i) => "H1-" + i + ";Produit " + i + ";Famille H1").join("\\n")], "h1.csv", { type: "text/csv" });
    const dt = new DataTransfer(); dt.items.add(f); inp.files = dt.files;
    inp.dispatchEvent(new Event("change")); inp.dispatchEvent(new Event("change"));
    document.querySelector('#cdrop').dispatchEvent(Object.assign(new Event("drop", { cancelable: true }), { dataTransfer: dt }));
    return true; })()`);
  await sleep(200);
  const waitTxt = await t.eval("document.querySelector('#cprog')?.innerText || ''");
  const mapped = await t.waitFor("/Associez les colonnes/.test(document.querySelector('#view')?.innerText || '')", 30000);
  await t.send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
  const sent = t.requests.filter((u) => /\/catalog\/imports(\?|$)/.test(u)).length - before;
  check("H1-import-un-seul-envoi", sent === 1 && mapped, `${sent} envoi(s) pour 3 déclenchements ; colonnes proposées : ${mapped}`);
  check("H2-import-etat-honnete", waitTxt.length > 0 && !/Envoi : 100 %/.test(waitTxt), waitTxt.slice(0, 160));

  // ---------------------------------------------------------------- L10-J : états dégradés
  // J1 : réseau lent (800 ms par requête) : squelette puis page, jamais de page blanche
  await t.send("Network.enable");
  await t.send("Network.emulateNetworkConditions", { offline: false, latency: 800, downloadThroughput: 200000, uploadThroughput: 100000 });
  await t.view(base, S, "dashboard");
  await t.eval(`(location.hash = ${JSON.stringify(`#/${S}/forecasts`)}, true)`);
  await sleep(300);
  const during = await t.eval("(document.querySelector('#view')?.innerText || '').trim().length > 0 || !!document.querySelector('#view .skel')");
  const slowOk = await ready(40000);
  check("J1-reseau-lent", during && slowOk, `pendant : ${during ? "squelette ou contenu" : "VIDE"} ; prête : ${slowOk}`);
  // J2 : hors ligne : message compréhensible, aucune erreur technique brute en mode simple. L'application précharge
  // les autres vues et garde 60 s les réponses lues : on attend leur expiration pour que la coupure soit réellement
  // rencontrée (sinon la page s'afficherait, à juste titre, avec des données lues il y a moins d'une minute)
  await sleep(61000);
  await t.send("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
  await t.eval(`(location.hash = ${JSON.stringify(`#/${S}/data?tab=historique`)}, true)`);
  await sleep(4000);
  const off = await t.text();
  // la liste ne peut pas être lue hors ligne : un message d'erreur explicite doit la remplacer (jamais un tableau vide
  // présenté comme « aucun produit »)
  const alertTxt = await t.eval("[...document.querySelectorAll('#view [role=alert], .toast')].map((x) => x.innerText).join(' | ')");
  // UX-112 : aucune liste présentée comme vide parce que sa lecture a échoué
  const falseEmpty = /Aucune session d'import enregistrée|Aucun lot de stock publié/.test(off);
  check("J2-hors-ligne", off.trim().length > 0 && alertTxt.trim().length > 0 && !falseEmpty && !/TypeError|Failed to fetch|NetworkError|Traceback|undefined/.test(off + alertTxt),
    `message : ${alertTxt.replace(/\s+/g, " ").slice(0, 200) || "AUCUN"} | faux vide : ${falseEmpty} | page : ${off.replace(/\s+/g, " ").slice(0, 300)}`);
  // J2b (UX-112) : un modèle existe ; hors ligne, la fiabilité n'est jamais présentée comme « Pas encore de prévisions »
  await t.eval(`(location.hash = ${JSON.stringify(`#/${S}/models`)}, true)`);
  await sleep(4000);
  const offM = await t.text();
  const alertM = await t.eval("[...document.querySelectorAll('#view [role=alert], .toast')].map((x) => x.innerText).join(' | ')");
  check("J2b-hors-ligne-modeles", alertM.trim().length > 0 && !/Pas encore de prévisions/.test(offM) && !/TypeError|Failed to fetch|NetworkError|Traceback|undefined/.test(offM + alertM),
    `message : ${alertM.replace(/\s+/g, " ").slice(0, 200) || "AUCUN"} | page : ${offM.replace(/\s+/g, " ").slice(0, 300)}`);
  await t.send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
  // J3 : session perdue (cookie retiré) : retour à la connexion, aucune donnée affichée
  await t.view(base, S, "forecasts");
  await ready();
  await t.send("Network.clearBrowserCookies");
  await t.eval(`(location.hash = ${JSON.stringify(`#/${S}/stocks`)}, true)`);
  const lost = await t.waitFor("!!document.querySelector('#auth-form') || /session/i.test(document.body.innerText)", 15000);
  check("J3-session-perdue", lost, "connexion demandée");
  // J4 : lecteur : aucune action d'écriture ni d'export ; accès direct à l'import refusé proprement
  await t.login(base, creds.v, { theme: "light", mode: "simple" });
  await t.view(base, S, "forecasts");
  await ready();
  const exportsV = await t.eval("document.querySelectorAll('#view [data-action=export]').length");
  check("J4-lecteur-sans-export", exportsV === 0, `${exportsV} bouton d'export`);
  await t.view(base, S, "catalog", "?tab=importer");
  await t.waitFor("!!document.querySelector('#view h1')", 20000);
  const imp = await t.text();
  check("J5-lecteur-import-explique", !/Déposez|Choisir un fichier/.test(imp) && imp.trim().length > 0, imp.replace(/\s+/g, " ").slice(0, 160));
  // J6 : autre organisation : lien direct vers l'espace A → aucune donnée de A, jamais un succès simulé
  await t.login(base, creds.b, { theme: "light", mode: "simple" });
  await t.goto(`${base}/#/${S}/forecasts`);
  await sleep(3000);
  const other = await t.text();
  check("J6-autre-organisation", !prodA.some((p) => p && other.includes(p)) && !(await t.eval(`location.hash.includes(${JSON.stringify(S)})`)),
    (await t.eval("location.hash")) + " | " + other.replace(/\s+/g, " ").slice(0, 100));
  check("J7-aucune-erreur-js", t.errors.length === 0, t.errors.slice(0, 3).join(" | ") || "0 erreur");
} catch (e) {
  check("exception", false, String(e?.stack || e).slice(0, 300));
} finally {
  await t.close(); await br.close();
  process.exitCode = save(OUT, rep) ? 1 : 0;
}
