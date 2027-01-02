// Recette navigateur M06-L03 : 16 scénarios synthétiques, largeurs 320 à 1920, zoom 200 et 400 %, deux thèmes,
// deux modes, écran de connexion. Edge headless sur l'instance QA isolée (jamais le port 8000), données synthétiques
// préparées par setup_m06_l02.mjs et setup_m06_l03.py. Captures dans <dossier> (versionnées dans docs/module_06).
// Usage : node recette_m06_l03.mjs <port> <creds.json> <dossier captures> <rapport.json>
import { readFileSync } from "node:fs";
import { httpSession, launch, report, save, sleep } from "./cdp.mjs";

const [port, credsPath, dir, out] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const C = JSON.parse(readFileSync(credsPath, "utf8"));
const rep = report("recette_m06_l03");
const { check } = rep;
const S = "recette-l10-supermarche-2", B = "recette-l10-org-b", E = "recette-l02-espace-vide-1";
const SN = "recette-l03-importe-sans-entrainement", SC = "recette-l03-historique-court", SD = "recette-l03-deux-devises";
const SI = "recette-l03-intermittents", SU = "boulangerie-les-delices-de-letang-zoe-sn";
const metrics = {};

const b = await launch(9401);
const t = await b.open();
const txt = () => t.text();
const shot = (n, full = false) => t.shot(dir, n, full);
const settle = async () => { await t.settled(); await sleep(700); };
const noOverflow = () => t.eval("document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1");
const bad = (s) => /NaN|undefined|\[object Object\]|Infinity/.test(s);
try {
  // ---------------------------------------------------------------- connexion
  await t.size(1366, 768);
  await t.send("Network.clearBrowserCookies");
  t.requests = [];
  await t.goto(`${base}/`);
  await t.waitFor("!!document.querySelector('#auth-form')");
  check("connexion : ECharts non téléchargé (UX-29)", !t.requests.some((u) => u.includes("echarts")), t.requests.filter((u) => u.includes("vendor")).join(","));
  check("connexion : champs pour gestionnaires de mots de passe", await t.eval(
    "!!document.querySelector('input[name=email][autocomplete=username]') && !!document.querySelector('input[name=password][autocomplete=current-password]') && !!document.querySelector('label[for=f-email]')"));
  check("connexion : focus initial sur l'adresse", await t.eval("document.activeElement?.name === 'email'"));
  await t.eval("document.querySelector('#auth-form').requestSubmit(), true"); await sleep(300);
  check("connexion : champ vide signalé sans appel serveur", /Renseignez le champ/.test(await t.text(".auth-panel")) && await t.eval("document.querySelector('#f-email').getAttribute('aria-invalid') === 'true'"));
  await t.eval(`(() => { const f = document.querySelector('#auth-form'); f.email.value = ${JSON.stringify(C.a.email)}; f.password.value = 'mauvais-mot-de-passe'; f.requestSubmit(); return true; })()`);
  await t.waitFor("!!document.querySelector('.auth-error')?.textContent");
  await sleep(500);
  const err = await t.text(".auth-error");
  check("connexion : erreur claire, sans détail technique", err.length > 10 && !/Traceback|sqlite|Exception/.test(err), err);
  await shot("connexion-erreur-1366");
  await t.eval("document.querySelector('[data-reveal]').click(), true");
  check("connexion : afficher le mot de passe", await t.eval("document.querySelector('#f-password').type === 'text' && document.querySelector('[data-reveal]').getAttribute('aria-pressed') === 'true'"));
  await t.eval("localStorage.setItem('horizon.theme', 'dark'), true");
  await t.goto(`${base}/`);
  check("connexion : thème choisi posé avant le premier rendu (aucun flash)", await t.eval("document.documentElement.dataset.theme === 'dark' && performance.getEntriesByType('navigation').length === 1"));
  await t.waitFor("!!document.querySelector('#auth-form')");
  await shot("connexion-sombre-1366");
  await t.size(390, 844); await sleep(300); await shot("connexion-390");
  check("connexion 390 : aucun débordement", await noOverflow());
  await t.eval("localStorage.removeItem('horizon.theme'), true");
  await t.size(1366, 768);

  // ---------------------------------------------------------------- 5, 6, 7, 11 : supermarché avec prévisions
  await t.login(base, C.a, { theme: "light", mode: "simple" });
  await t.view(base, S, "dashboard"); await settle();
  let v = await txt();
  check("5 : Synthèse complète (contexte, situation, indicateurs, graphique, priorités)", /Période prévue/.test(v) && /Dernières ventes/.test(v)
    && /Date de référence/.test(v) && await t.eval("!!document.querySelector('.sy-status') && !!document.querySelector('.sy-kpis') && !!document.querySelector('#tot-chart svg')"), v.slice(0, 200));
  check("5 : aucune valeur technique affichée (NaN, undefined)", !bad(v));
  check("5 : jamais « saine », « Tout est en ordre » ni « précision »", !/saine|Tout est en ordre|précision/i.test(v));
  check("5 : écart moyen avec sa granularité (UX-06)", /par semaine/.test(v) && /par jour/.test(v) && !/±/.test(await t.text(".sy-kpis")));
  const vis = await t.eval(`(() => { const r = (s) => document.querySelector(s)?.getBoundingClientRect(); const H = innerHeight;
    return { facts: r('.sy-facts')?.bottom <= H, status: r('.sy-status')?.bottom <= H, kpis: r('.sy-kpis')?.bottom <= H, scope: r('.scope-row')?.bottom <= H }; })()`);
  check("1366×768 : périmètre, fraîcheur, situation et indicateurs visibles sans défiler", Object.values(vis).every(Boolean), JSON.stringify(vis));
  await shot("01-synthese-simple-1366");
  check("6 : plusieurs unités, un total par unité, jamais additionnés", /un total par unité, jamais additionnés/.test(v)
    && await t.eval("document.querySelectorAll('[data-unit]').length >= 2"));
  await t.eval("document.querySelector('[data-unit]:not(.on)').click(), true"); await sleep(900);
  await t.eval("document.querySelector('[data-tot=table]').click(), true"); await sleep(300);
  const tab = await t.text("#tot-table");
  check("6 : tableau équivalent dans l'unité consultée", /Observé \(pièces\)|Observé \(kilogrammes\)|Observé \(kg\)/.test(tab), tab.slice(0, 120));
  await t.eval("document.querySelector('[data-tot=chart]').click(), true"); await sleep(600);
  check("7 : sans prix, action utile au lieu d'un « — »", /Compléter les prix/.test(v) && !/—\s*$/m.test(await t.text("[data-kpi=ca]")));
  check("11 : fourchette absente dite absente", /Fourchette non disponible/.test(await t.text("#tot-legend")));
  await t.eval("document.querySelectorAll('details').forEach((d) => { d.open = true; d.dispatchEvent(new Event('toggle')); }), true");
  await sleep(1500);
  await shot("02-synthese-simple-1366-complete", true);
  check("6 : répartitions dessinées à l'ouverture, une par unité", await t.eval("document.querySelectorAll('[id^=bd-] svg').length >= 2"));
  metrics.priorities_rows = await t.eval("document.querySelectorAll('.prio-list > li').length"); // M06-L04 : liste, plus un tableau
  check("priorités : liste compacte (≤ 8 lignes), stocks lus sans recalcul", metrics.priorities_rows <= 8 && /Stocks(?: au [^:<]+| \(date inconnue\))? :/.test(await t.text("#prio-body")), metrics.priorities_rows);

  // modes et thèmes
  await t.eval("localStorage.setItem('horizon.mode', JSON.stringify('expert')), true");
  await t.view(base, S, "dashboard"); await settle(); await shot("03-synthese-expert-1366");
  check("expert : modèle et WAPE nommés", /WAPE test/.test(await txt()));
  await t.eval("localStorage.setItem('horizon.theme', 'dark'), true");
  await t.view(base, S, "dashboard"); await settle(); await shot("04-synthese-expert-sombre-1366");
  await t.eval("localStorage.setItem('horizon.mode', JSON.stringify('simple')), true");
  await t.view(base, S, "dashboard"); await settle(); await shot("05-synthese-simple-sombre-1366");
  const tTheme = await t.eval(`new Promise((r) => { const s = performance.now(); document.querySelector('[data-action=theme]').click();
    requestAnimationFrame(() => requestAnimationFrame(() => r(Math.round(performance.now() - s)))); })`);
  metrics.theme_switch_ms = tTheme;
  check("thème : bascule sans rechargement", await t.eval("document.documentElement.dataset.theme === 'light'"), `${tTheme} ms`);

  // largeurs
  const widths = [[320, 720], [390, 844], [768, 1024], [1024, 768], [1366, 768], [1440, 900], [1920, 1080]];
  metrics.overflow = {};
  for (const [w, h] of widths) {
    await t.size(w, h); await t.view(base, S, "dashboard"); await settle();
    metrics.overflow[w] = await noOverflow();
    await shot(`10-synthese-${w}x${h}`);
  }
  check("largeurs 320 à 1920 : aucun débordement horizontal", Object.values(metrics.overflow).every(Boolean), JSON.stringify(metrics.overflow));
  await t.size(320, 720); await t.view(base, S, "dashboard"); await settle();
  const uni = await t.eval(`(() => { const as = [...document.querySelectorAll('#unibar a')]; return { n: as.length,
    inside: as.every((a) => { const r = a.getBoundingClientRect(); return r.left >= 0 && r.right <= innerWidth && a.scrollWidth <= a.clientWidth + 1; }),
    labels: as.map((a) => a.textContent) }; })()`);
  check("mobile 320 : quatre univers visibles en entier (point B)", uni.n === 4 && uni.inside, JSON.stringify(uni));
  await t.eval("localStorage.setItem('horizon.theme', 'dark'), true");
  await t.size(390, 844); await t.view(base, S, "dashboard"); await settle(); await shot("11-synthese-390-sombre");
  await t.eval("localStorage.setItem('horizon.theme', 'light'), true");
  // zoom 200 % et 400 % d'un écran 1366 (viewport CSS divisé par le facteur)
  for (const [z, w, h] of [[200, 683, 384], [400, 341, 192]]) {
    await t.size(w, h, z / 100); await t.view(base, S, "dashboard"); await settle();
    metrics.overflow[`zoom${z}`] = await noOverflow();
    await shot(`12-zoom-${z}`);
  }
  check("zoom 200 % et 400 % : aucun débordement horizontal", metrics.overflow.zoom200 && metrics.overflow.zoom400);
  await t.size(1366, 768);

  // ---------------------------------------------------------------- 2, 3, 4 : espace vide, importé, historique court
  await t.view(base, E, "dashboard"); await settle(); v = await txt();
  check("2 : espace vide, action d'import (administrateur), sans message de bienvenue", /Aucune vente importée/.test(v) && /Importer des ventes/.test(v) && !/Bienvenue/.test(v), v.slice(0, 120));
  await shot("20-espace-vide-1366");
  await t.view(base, SN, "dashboard"); await settle(); v = await txt();
  check("3 : importé sans entraînement, préparation proposée", /prévisions non préparées/.test(v) && /Préparer les prévisions/.test(v), v.slice(0, 160));
  await shot("21-importe-sans-entrainement-1366");
  await t.view(base, SC, "dashboard"); await settle(); v = await txt();
  check("4 : historique trop court (refusé au contrôle d'import) : aucun chiffre inventé", /Aucune vente importée/.test(v) && !/Ventes prévues/.test(v));
  const hc = await (await (await httpSession(base, C.a)).call("GET", `/spaces/${SC}`)).json();
  check("4 : espace court sans données publiées", hc.has_data === false);

  // ---------------------------------------------------------------- 8, 10 : devises, modèle obsolète
  await t.view(base, SD, "dashboard"); await settle(); v = await txt();
  check("8 : un montant par devise, jamais additionnés", /un montant par devise, jamais additionnés/.test(v) && /EUR|€/.test(v) && /XOF|F\s?CFA/.test(v), (await t.text("[data-kpi=ca]")).slice(0, 160));
  check("10 : modèle obsolète signalé, action de mise à jour", /De nouvelles ventes n'ont pas encore été prises en compte/.test(v) && /Mettre à jour/.test(v));
  // M06-L04 (D-M06-41) : le décompte passe de la barre latérale à la situation (une seule mention)
  check("10 : jours non vus par le modèle (situation)", /10 jours de ventes publiées ne sont pas encore vus/.test(v)
    && !/non vus/.test(await t.text(".sidebar")));
  await shot("22-devises-modele-obsolete-1366");

  // ---------------------------------------------------------------- 12 : intermittents
  await t.view(base, SI, "dashboard"); await settle(); v = await txt();
  check("12 : ventes intermittentes, Synthèse sans valeur technique", /Synthèse/.test(v) && !bad(v));
  await t.eval("document.querySelectorAll('details').forEach((d) => { d.open = true; }), true"); await sleep(500);
  check("12 : lecture par type de ventes (intermittent / rare)", /Intermittent|Rare|Trop peu de ventes|Variable/.test(await txt()));
  await shot("23-intermittents-1366", true);

  // ---------------------------------------------------------------- 14 : noms longs et Unicode
  let dialogs = 0;
  await t.send("Page.enable");
  const onDlg = t.ws.onmessage;
  t.ws.onmessage = (ev) => { if (JSON.parse(ev.data).method === "Page.javascriptDialogOpening") dialogs++; onDlg(ev); };
  await t.view(base, SU, "dashboard"); await settle(); v = await txt();
  const crumb = await t.eval("({ text: document.querySelector('.space-name')?.textContent, b: !!document.querySelector('.space-name b, #view script, #view b.test') })");
  check("14 : nom d'espace Unicode affiché tel quel, sans HTML interprété", /東京店/.test(crumb.text || "") && /<b>test<\/b>/.test(crumb.text || "") && !crumb.b, crumb.text);
  await t.eval("document.querySelectorAll('details').forEach((d) => { d.open = true; }), true"); await sleep(500);
  check("14 : aucun script injecté exécuté (aucune boîte de dialogue, aucun élément script)", dialogs === 0 && await t.eval("!document.querySelector('#view script')")
    && /<script>alert\(1\)<\/script>/.test(await txt()), `dialogues ${dialogs}`);
  check("14 : aucun débordement à 1366 ni à 390", await noOverflow());
  await shot("24-unicode-1366", true);
  await t.size(390, 844); await t.view(base, SU, "dashboard"); await settle();
  check("14 : aucun débordement à 390", await noOverflow());
  await shot("25-unicode-390");
  await t.size(1366, 768);

  // ---------------------------------------------------------------- 15 : lenteur puis erreur serveur
  await t.send("Fetch.enable", { patterns: [{ urlPattern: "*/dashboard?*", requestStage: "Request" }] });
  t.paused = [];
  await t.send("Page.navigate", { url: `${base}/?r=slow#/${S}/dashboard` });
  await t.waitFor("!!document.querySelector('#view .skel')", 15000);
  await sleep(1000);                                  // réponse du tableau de bord retenue : la page attend
  const p1 = t.paused.shift();
  check("15 : chargement lent, squelette visible (aucun graphique vide)", !!p1 && await t.eval("!!document.querySelector('#view .skel') && !document.querySelector('#tot-chart')"));
  await shot("26-chargement-lent-1366");
  if (p1) await t.send("Fetch.continueRequest", { requestId: p1.requestId });
  await t.settled(); await sleep(500);
  t.paused = [];
  await t.send("Page.navigate", { url: `${base}/?r=err#/${S}/dashboard` });
  await t.waitFor("false", 1500);
  const p2 = t.paused.shift();
  if (p2) await t.send("Fetch.fulfillRequest", { requestId: p2.requestId, responseCode: 500,
    responseHeaders: [{ name: "Content-Type", value: "application/json" }], body: Buffer.from(JSON.stringify({ detail: "Erreur interne simulée" })).toString("base64") });
  await sleep(1500);
  v = await txt();
  check("15 : erreur serveur expliquée, nouvel essai proposé", !!p2 && /Réessayer|réessayer/.test(v) && !/Traceback/.test(v), v.slice(0, 160));
  await shot("27-erreur-serveur-1366");
  await t.send("Fetch.disable");

  // ---------------------------------------------------------------- 13 : lecteur
  await t.login(base, C.v, { theme: "light", mode: "simple" });
  await t.view(base, S, "dashboard"); await settle(); v = await txt();
  check("13 : lecteur, aucune action d'écriture proposée", !/Compléter les prix/.test(v) && !/Exporter CSV/.test(v) && /réservé/.test(v), v.slice(0, 160));
  await shot("28-lecteur-1366");
  await t.view(base, SN, "dashboard"); await settle(); v = await txt();
  check("13 : lecteur, préparation non proposée et motif dit", !/Préparer les prévisions/.test(v) && /ne permet pas/.test(v));

  // ---------------------------------------------------------------- 9 : données anciennes (organisation B)
  await t.login(base, C.b, { theme: "light", mode: "simple" });
  await t.view(base, B, "dashboard"); await settle(); v = await txt();
  check("9 : données anciennes, période passée, âge calculé par le serveur", /période passée/.test(v) && /anciennes/.test(v) && /il y a 391 jours/.test(v)
    && /23 août 2025/.test(v), v.slice(0, 200));
  await shot("29-donnees-anciennes-1366");

  // ---------------------------------------------------------------- 1 : organisation sans espace
  await t.login(base, C.e, { theme: "light", mode: "simple" }).catch(() => {});
  await sleep(1500);
  const all = await t.eval("document.body.innerText");
  check("1 : organisation sans espace, état expliqué, aucune donnée d'une autre organisation", !/recette-l10|Synthetic L03 Org A/.test(all) && all.length > 20, all.slice(0, 200));
  await shot("30-organisation-sans-espace-1366");

  // ---------------------------------------------------------------- 16 : entraînement en cours
  const adm = await httpSession(base, C.a);
  const NET = "recette-l02-reseau-de-40-magasins";   // entraînement assez long pour être observé en cours
  await t.login(base, C.a, { theme: "light", mode: "simple" });
  const tr = await adm.call("POST", `/spaces/${NET}/train`);
  let st = {};
  for (let i = 0; i < 120; i++) { st = await (await adm.call("GET", `/spaces/${NET}/job`)).json(); if (st.state === "running" || st.state === "done") break; await sleep(500); }
  await t.view(base, NET, "dashboard"); await settle(); v = await txt();
  check("16 : entraînement en cours signalé, chiffres du modèle en service conservés", tr.status === 202 && /Mise à jour des prévisions (en cours|en attente)/.test(v) && /Ventes prévues/.test(v), `${tr.status} ${st.state}`);
  await shot("31-entrainement-en-cours-1366");
  check("aucune erreur JavaScript pendant la recette", !t.errors.length, t.errors.join(" | "));
} finally {
  await t.close(); await b.close();
}
process.exitCode = save(out, rep, { metrics }) ? 1 : 0;
