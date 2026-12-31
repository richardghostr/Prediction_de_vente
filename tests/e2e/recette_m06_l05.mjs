// Recette M06-L05 : espace Approvisionner — parcours P-11 à P-15 et 28 scénarios du §15, captures de la planche (§17).
//   node tests/e2e/recette_m06_l05.mjs <port> <creds.json> <dossier preuves> <espace> [--org-b <espace>]
// Comptes (creds.json) : a = administrateur de l'organisation de <espace>, v = lecteur, n = analyste de la même
// organisation, b = administrateur d'une autre organisation. Données : jeu M05 réutilisé (recette M05-L10, vraie chaîne
// M03 → M04 → M05) ; aucun seuil, moteur ni résultat scientifique n'est touché.
// Deux natures de preuve, publiées pour chaque contrôle (`nature`) :
//   « réel »    : données et services M05 réels (lecture, simulation, journal de décisions) ;
//   « fixture » : réponse d'une fiche existante réécrite DANS le navigateur avec un motif copié du catalogue réel
//                 (`fixtures/m06_l05_motifs.json`, généré par `make_m06_l05_fixtures.py`) — affichage seulement.
// Écritures réelles (dans l'espace QA seulement) : déclarations de décision (P-13, double soumission) et changement de
// rôle temporaire de « n » (rétabli en fin de recette).
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { launch, sleep, httpSession } from "./cdp.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const [PORT, CREDS, OUT, S] = argv;
const ORG_B = argv.includes("--org-b") ? argv[argv.indexOf("--org-b") + 1] : null;
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const FIX = JSON.parse(readFileSync(join(HERE, "fixtures", "m06_l05_motifs.json"), "utf8"));
const SHOTS = join(OUT, "captures");
mkdirSync(SHOTS, { recursive: true });

const checks = [];
const check = (id, ok, detail = "", nature = "réel") => {
  checks.push({ id, ok: !!ok, nature, detail: String(detail).slice(0, 400) });
  console.log(`${ok ? "OK " : "KO "} [${nature}] ${id}${ok ? "" : " — " + String(detail).slice(0, 220)}`);
};
const JARGON = /NaN|undefined|null\b|\[object|Infinity/;
const INTERNAL = /\bH_F0\b|\bL0\d-[A-Z]\b|\bSTK-\d|\bML-?\d|\bZ1\b|\.md\b|REEL-|\b[a-z]+_[a-z]+_[a-z_]+\b/;
const clean = (label, txt, nature = "réel") => {
  const j = txt.match(JARGON), i = txt.match(INTERNAL);
  check(`${label} : aucune valeur technique ni code interne affiché (mode simple)`, !j && !i, (j || i || [""])[0], nature);
};

const br = await launch(9461);
const t = await br.open();
const ev = (x) => t.eval(x);
const api = (method, path, body) => ev(`fetch(${JSON.stringify(path)}, {method: ${JSON.stringify(method)}, credentials: 'same-origin',
  headers: {'Content-Type': 'application/json', 'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '')},
  ${body ? `body: JSON.stringify(${JSON.stringify(body)})` : ""}}).then(async (r) => ({ status: r.status, body: await r.json().catch(() => null) }))`);
const route = async (q, v = "stocks") => {
  await ev(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(S)}/${v}${q}`)}, true)`);
  await sleep(200); await t.settled(20000); await sleep(400);
};
const fiche = async (ref, extra = "") => {
  await t.view(base, S, "stocks", `?tab=produits&p=${ref}${extra}`);
  return t.waitFor("!!document.querySelector('#stk-detail .fi-sec') && !document.querySelector('#stk-detail[aria-busy=true]')", 20000);
};
const ficheText = () => ev("document.querySelector('#stk-detail')?.innerText || ''");
const sec = (id) => ev(`document.querySelector('[aria-labelledby=${id}]')?.innerText || ''`);
const shot = (name, full = false) => t.shot(SHOTS, name, full);
const refOf = () => ev("decodeURIComponent((location.hash.match(/[?&]p=([^&]+)/) || [])[1] || '')");

// ------------------------------------------------------------------ fixtures (réponse de fiche réécrite)
let fixture = null;                                 // (d) => void, appliquée à la prochaine réponse de fiche
async function withFixture(path, fn, body) {
  fixture = fn;
  await t.send("Fetch.enable", { patterns: [{ urlPattern: `*${path}*`, requestStage: "Response" }] });
  const pump = setInterval(async () => {
    while (t.paused.length) {
      const p = t.paused.shift();
      try {
        const raw = await t.send("Fetch.getResponseBody", { requestId: p.requestId });
        const d = JSON.parse(raw.base64Encoded ? Buffer.from(raw.body, "base64").toString("utf8") : raw.body);
        fixture?.(d);
        await t.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "application/json" }],
          body: Buffer.from(JSON.stringify(d)).toString("base64") });
      } catch { await t.send("Fetch.continueRequest", { requestId: p.requestId }).catch(() => {}); }
    }
  }, 15);
  try { return await body(); } finally { clearInterval(pump); fixture = null; await t.send("Fetch.disable").catch(() => {}); }
}
const motif = (code) => FIX.motifs[code];
let refC = null, refB = null;                       // champs de niveau copiés de vraies fiches C et B
const asLevel = (d, lv, codes) => {
  const r = d.recommendation, it = d.item, src = lv === "C" ? refC : refB;
  for (const k of ["level", "level_text", "situation", "situation_text"]) { r[k] = src[k]; it[k] = src[k]; }
  r.reasons = codes.map(motif);
  r.primary_reason = r.reasons[0];
  it.primary_reason = r.reasons[0];
  // un C ne porte ni quantité ni avertissement d'arrondi (ceux de la fiche A réécrite ne le concernent plus)
  if (lv === "C") { r.executable = false; r.executable_quantity = null; if (r.quantities) r.quantities.proposal = null; it.proposal = null; r.warnings = []; r.explanation = []; }
};

try {
  await t.size(1366, 768);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  const me = await api("GET", "/api/auth/me");
  const spaces = (await api("GET", "/api/spaces")).body;
  const sp = (Array.isArray(spaces) ? spaces : spaces?.spaces || []).find((x) => x.id === S);
  const org = sp?.organization_id;
  const members = (await api("GET", `/api/security/organizations/${org}/members`)).body?.members || [];
  const nId = members.find((m) => m.email === creds.n.email)?.id;
  const nRole0 = members.find((m) => m.email === creds.n.email)?.role;
  check("préalable : espace, organisation et analyste « n » identifiés", !!org && !!nId && nRole0 === "analyst", JSON.stringify({ org: !!org, nRole0 }));
  refC = (await api("GET", `/api/spaces/${S}/inventory/items/M1/PIECE-RARE`)).body?.recommendation;
  refB = (await api("GET", `/api/spaces/${S}/inventory/items/M1/FROM-KG`)).body?.recommendation;
  check("préalable : fiches réelles de niveau C (PIECE-RARE) et B (FROM-KG) présentes", refC?.level === "C" && refB?.level === "B", `${refC?.level} ${refB?.level}`);

  // ================================================================== P-11 : priorités successives sans perte de contexte
  await t.view(base, S, "stocks", "?tab=apercu");
  await shot("01-situation-des-stocks", true);
  const sit = await t.text();
  clean("Situation", sit);
  check("P-11 : la situation sépare catégories exclusives et indicateurs qui se recouvrent", /À décider/.test(sit) && /ne s'additionnent pas/.test(sit), "");
  await t.click("#sit-d ~ * a.btn.primary, .sit-decide a.btn.primary");
  await t.settled(); await sleep(500);
  check("P-11 : « Ouvrir la file de travail » mène à la file", /tab=produits/.test(await t.hash()), await t.hash());
  await route("?tab=produits&flag=rupture_avant_livraison");
  await shot("02-file-1366");
  const keys = await ev("[...document.querySelectorAll('#wq-table tbody tr[data-ref]')].map((r) => r.dataset.ref)");
  await ev("(document.querySelector('#wq-table tbody tr[data-ref] a')?.click(), true)");
  await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 15000);
  const seen = [await refOf()];
  for (let i = 0; i < 2; i++) {
    await t.click("[data-fi-next]");
    await t.waitFor(`(decodeURIComponent(location.hash).match(/[?&]p=([^&]+)/) || [])[1] !== ${JSON.stringify(seen[seen.length - 1])}`, 10000);
    await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 15000);
    seen.push(await refOf());
  }
  const rank = await ev("document.querySelector('.fi-step [aria-live]')?.textContent || ''");
  check("P-11 : trois références successives par « suivante », dans l'ordre de la file, rang affiché",
    seen.length === 3 && new Set(seen).size === 3 && seen.every((k, i) => k === keys[i]) && /3 sur \d+/.test(rank), JSON.stringify({ seen, keys: keys.slice(0, 3), rank }));
  check("P-11 : le filtre reste dans l'adresse pendant la navigation", decodeURIComponent(await t.hash()).includes("flag=rupture_avant_livraison"), await t.hash());
  await t.click("[data-fi-back]"); await sleep(800);
  const back = await ev("({ h: decodeURIComponent(location.hash), row: document.activeElement?.closest('tr')?.dataset.ref || '' })");
  check("P-11 : retour à la file filtrée, focus sur la dernière référence consultée", back.h.includes("flag=rupture_avant_livraison") && !/[?&]p=/.test(back.h) && back.row === seen[2], JSON.stringify(back));
  const seenApi = (await api("GET", `/api/spaces/${S}/inventory/items?seen=oui&size=200`)).body;
  const follow = await ev(`document.querySelector('tr[data-ref="${seen[0]}"] td[data-follow]')?.dataset.follow || ''`);
  check("P-11 : consulter ≠ traiter (la référence consultée est « déjà consultée » mais reste « à traiter » si aucune décision)",
    (seenApi?.rows || []).some((r) => `${r.store_id}|${r.product_id}` === seen[0]) && follow !== "", JSON.stringify({ follow, n: seenApi?.total }));

  // ================================================================== P-12 : simuler puis revenir au scénario initial
  await t.size(1920, 1080);
  await route("?tab=produits");
  await ev("(document.querySelector('#wq-table tbody tr[data-ref=\"M1|LAIT-001\"] a')?.click(), true)");
  await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 15000);
  await sleep(800);
  check("P-12 : file et fiche côte à côte à 1 920 px", await ev("getComputedStyle(document.querySelector('#wq-list')).display !== 'none' && !!document.querySelector('#stk-detail .fi-sec')"), "");
  await shot("03-file-et-fiche-1920");
  await t.size(1366, 768);
  await fiche("M1|LAIT-001");
  await shot("05-niveau-A");
  const fA = await ficheText();
  clean("Fiche A", fA);
  check("S-A : niveau A expliqué sans promesse (éligibilité technique, pas une garantie)", /Proposition calculée/.test(fA) && /pas une garantie/.test(fA), "");
  const simRun = async (delay) => {
    await ev(`(() => { const f = document.querySelector('#stk-sim'); f.quantity.value = '60'; f.receipt_delay_days.value = '${delay}'; f.requestSubmit(); return true; })()`);
    await t.waitFor("['disponible','ancien','incompatible','erreur'].includes(document.querySelector('#stk-sim-out')?.dataset.simState)", 20000);
    return ev("document.querySelector('#stk-sim-out')?.innerText || ''");
  };
  const lead = await ev("(document.querySelector('#sim-lead_days')?.placeholder || '')");
  const arr = [];
  for (const dl of [0, 2, 4]) { const o = await simRun(dl); arr.push((o.match(/reçue le (\d{4}-\d{2}-\d{2}|\d{1,2} \S+ \d{4})/) || [])[1] || o.slice(0, 80)); }
  await ev("(document.querySelector('[aria-labelledby=fi-sim]').scrollIntoView(), true)"); await sleep(300);
  await shot("09-simulation-avant-apres");
  check("P-12 : réception initiale puis testée 2 et 4 jours plus tard (trois dates distinctes, hypothèses visibles)", new Set(arr).size === 3 && arr.every((x) => x.length < 20), JSON.stringify({ lead, arr }));
  const simTxt = await ev("document.querySelector('#stk-sim-out')?.innerText || ''");
  clean("Résultat de simulation", simTxt);
  check("P-12 : comparaison Référence / Scénario / Différence et « aucune donnée modifiée »", /Référence/.test(simTxt) && /Scénario/.test(simTxt) && /Différence/.test(simTxt) && /aucune donnée/i.test(simTxt), simTxt.slice(0, 200));
  // M06-L06-A (C, D) : référence nommée, synthèse déterministe tirée des indicateurs du serveur, aucune date ISO
  const simSum = await ev("document.querySelector('[data-sim-summary]')?.innerText || ''");
  check("L06-A : référence de simulation nommée (« sans nouvelle commande ») et synthèse des écarts affichée",
    /Sans nouvelle commande/.test(simTxt) && /sans nouvelle commande/.test(simTxt.split("\n").find((l) => /Stock minimal projeté|Référence :/.test(l)) || simTxt) && simSum.length > 20 && /manque|rupture|stock/i.test(simSum),
    simSum.slice(0, 200));
  check("L06-A : aucune date ISO dans le résultat de simulation (mode simple)", !/\b\d{4}-\d{2}-\d{2}\b/.test(simTxt), (simTxt.match(/.{0,40}\d{4}-\d{2}-\d{2}.{0,20}/) || [""])[0]);
  // réponse ancienne : deux envois immédiats, seule la plus récente s'affiche
  await ev(`(() => { const f = document.querySelector('#stk-sim'); f.receipt_delay_days.value = '1'; f.requestSubmit(); f.receipt_delay_days.value = '4'; f.requestSubmit(); return true; })()`);
  await t.waitFor("document.querySelector('#stk-sim-out')?.dataset.simState === 'disponible'", 20000); await sleep(1200);
  const last = await ev("document.querySelector('#stk-sim-out')?.innerText || ''");
  check("P-12 : une réponse ancienne ne remplace jamais la plus récente (deux envois, résultat du second)", last.includes(arr[2]) && /retard 4/.test(last), last.slice(0, 160));
  const leg = await ev("!document.querySelector('.proj-sim-leg')?.hidden");
  await t.click("[data-sim-reset]"); await sleep(500);
  const reset = await ev(`({ vals: [...document.querySelectorAll('#stk-sim input')].map((i) => i.value).join(''), out: document.querySelector('#stk-sim-out')?.innerText.trim() || '',
    leg: !document.querySelector('.proj-sim-leg')?.hidden, state: document.querySelector('#stk-sim-out')?.dataset.simState })`);
  check("P-12 : « Rétablir l'initial » vide le scénario (champs, résultat, courbe simulée retirée)", leg && !reset.vals && !reset.leg, JSON.stringify(reset));

  // ================================================================== P-13 : décision depuis la fiche, puis son suivi
  await fiche("M1|LAIT-001");
  await ev(`(() => { const f = document.querySelector('#stk-fb'); f.querySelector('input[value=modifiee]').click(); f.quantity.value = '54'; f.motif.value = f.motif.options[1]?.value || ''; return true; })()`);
  await ev("(document.querySelector('[aria-labelledby=fi-dec]').scrollIntoView(), true)"); await sleep(300);
  await shot("10-enregistrement-decision");
  await ev("(document.querySelector('#stk-fb').requestSubmit(), true)");
  const moved = await t.waitFor("(decodeURIComponent(location.hash).match(/[?&]p=([^&]+)/) || [])[1] !== 'M1|LAIT-001'", 15000);
  check("P-13 : décision « modifiée » enregistrée depuis la fiche, puis référence suivante", moved, await t.hash());
  await route("?tab=suivi");
  const suivi = await t.text();
  clean("Suivi des décisions", suivi);
  await ev(`(() => { const tr = [...document.querySelectorAll('table tbody tr')].find((r) => /LAIT-001/.test(r.innerText) && /M1/.test(r.innerText) && /Modifiée/.test(r.innerText)); tr?.querySelector('a, button')?.click() || tr?.click(); return !!tr; })()`);
  await t.waitFor("!!document.querySelector('#stk-detail details.dec-tl')", 15000); await sleep(600);
  const tl = await sec("fi-dec");
  check("P-13 : la décision est retrouvée depuis le suivi, dans l'historique réel de la fiche", /Modifiée/.test(tl) && /54/.test(tl), tl.slice(0, 260));
  await ev("(document.querySelector('#stk-detail details.dec-tl').open = true, document.querySelector('[aria-labelledby=fi-dec]').scrollIntoView(), true)");
  await shot("11-historique-decision");

  // ================================================================== P-14 : saisie d'un relevé et retour au contexte
  await fiche("M2|BEURRE");
  await shot("16-donnees-manquantes");
  const fBeurre = await ficheText();
  check("S-06 stock inconnu : disponible « inconnue », jamais 0 ; motif et action affichés", /Disponible\s*inconnue/.test(fBeurre) && /Stock actuel inconnu/.test(fBeurre) && /Action suivante/.test(fBeurre), "");
  await ev("(document.querySelector('#stk-detail [data-entry-link]')?.click(), true)");
  await t.settled(); await sleep(800);
  const pre = await ev(`({ h: decodeURIComponent(location.hash), store: document.querySelector('#stk-entry [name=store_id]')?.value, product: document.querySelector('#stk-entry [name=product_id]')?.value,
    back: [...document.querySelectorAll('a, button')].find((x) => /Revenir à (sa|la) fiche/.test(x.textContent))?.textContent || '' })`);
  check("P-14 : « Saisir un relevé » ouvre la saisie pré-remplie (magasin, produit) avec un lien de retour", /tab=preparation/.test(pre.h) && pre.store === "M2" && pre.product === "BEURRE" && !!pre.back, JSON.stringify(pre));
  await ev("([...document.querySelectorAll('a, button')].find((x) => /Revenir à (sa|la) fiche/.test(x.textContent))?.click(), true)");
  await t.settled(); await sleep(800);
  check("P-14 : retour à la fiche de départ", (await refOf()) === "M2|BEURRE" && !!(await ev("document.querySelector('#stk-detail .fi-sec')")), await t.hash());

  // ================================================================== P-15 : comprendre un niveau C et l'action possible
  await fiche("M1|PIECE-RARE");
  await shot("07-niveau-C");
  const fC = await ficheText();
  clean("Fiche C", fC);
  check("P-15 : niveau C en mots (décision humaine), motif principal, action suivante, aucune quantité proposée",
    /Décision humaine/.test(fC) && /Motif principal/.test(fC) && /Action suivante/.test(fC) && !/Quantité proposée/.test(fC), "");
  check("S-09 Z1 : longue absence de vente expliquée, revue humaine", /Aucune vente sur les 56 derniers jours/.test(fC), "");
  check("S-11 intermittent : profil de ventes rares signalé", /Ventes rares ou par grosses commandes/.test(fC), "");

  // ================================================================== scénarios réels
  await fiche("M1|YAOURT");
  await shot("04-rupture");
  const fY = await ficheText();
  check("S-01 rupture actuelle : signalée (« En rupture »), disponible nul affiché", /En rupture/.test(fY) && /Disponible\s*0/.test(fY), "");
  check("S-13 périssable : péremption proche signalée", /Péremption proche/.test(fY), "");
  await fiche("M1|LAIT-001");
  const fL = await ficheText();
  check("S-02 rupture projetée avant livraison : date de première rupture projetée", /Rupture projetée/.test(fL) && /Première rupture projetée/.test(fL), "");
  check("S-19 promotion tardive : annoncée après le début du jour, signalée « non lue »", /Promotions annoncées après la date de décision/.test(fL), "");
  await fiche("M1|PROMO-1");
  check("S-19 promotion connue : publiée, « non prise en compte » (aucun effet chiffré)", /Non prise en compte/.test(await ficheText()), "");
  await fiche("M2|LAIT-001");
  await shot("08-reception-tardive");
  const fR = await ficheText();
  check("S-03 réception en retard : signalée, motif « sans nouvelle date » et action", /Réception en retard/.test(fR) && /Commande en retard sans nouvelle date/.test(fR), "");
  await fiche("M1|FROM-KG");
  await shot("06-niveau-B");
  const fK = await ficheText();
  check("S-B : niveau B « hypothèses à confirmer », unité kg conservée", /Simulation sous hypothèses/.test(fK) && /kg/.test(fK), "");
  await route("?tab=produits&store=M2");
  const m2 = await ev("[...document.querySelectorAll('#wq-table tbody tr[data-ref]')].map((r) => r.dataset.ref)");
  check("S-17 plusieurs magasins : filtre magasin appliqué côté serveur (M2 seulement)", m2.length > 0 && m2.every((k) => k.startsWith("M2|")), m2.join(","));
  await route("?tab=produits");
  const units = await ev("document.querySelector('#wq-table')?.innerText || ''");
  check("S-18 plusieurs unités : quantités affichées avec leur unité (pièces, kg), jamais additionnées", /pièce/.test(units) && /kg/.test(units) && /n'est additionnée|Aucune quantité n'est additionnée/.test(await t.text()), "");
  await route("?tab=fournisseurs");
  await shot("12-fournisseur");
  const sup = await t.text();
  clean("Fournisseurs", sup);
  check("S-I fournisseurs : délais déclarés ≠ observés, aucune note ni classement", /délai déclaré n'est pas un délai constaté/.test(sup) && !/★|note \d|\/\s*10\b|classement/i.test(sup), "");

  // mobile : file et fiche
  await t.size(390, 844);
  await route("?tab=produits");
  await shot("13-file-mobile");
  await ev("(document.querySelector('#wq-table tbody tr[data-ref] a')?.click(), true)");
  await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 15000); await sleep(600);
  await shot("14-fiche-mobile");
  check("mobile : la fiche remplace la liste (pile), titre focalisé", await ev("getComputedStyle(document.querySelector('#wq-list')).display === 'none' && document.activeElement?.id === 'fi-title'"), "");
  await t.size(1366, 768);
  // sombre
  await ev("(localStorage.setItem('horizon.theme', 'dark'), true)");
  await fiche("M1|LAIT-001");
  await shot("15-sombre");
  check("mode sombre appliqué à la fiche", (await ev("document.documentElement.dataset.theme")) === "dark", "");
  await ev("(localStorage.setItem('horizon.theme', 'light'), true)");

  // ================================================================== S-22 : double soumission
  const before = (await api("GET", `/api/spaces/${S}/inventory/journal/items/M2/LAIT-001`)).body?.timeline?.length ?? -1;
  await fiche("M2|LAIT-001");
  const dbl = await ev(`(() => { const f = document.querySelector('#stk-fb'); if (!f) return 'sans formulaire';
    f.querySelector('input[value=reportee]').click(); f.requestSubmit(); f.requestSubmit(); f.querySelector('button[type=submit]').click();
    return f.querySelector('button[type=submit]').disabled ? 'bouton désactivé' : 'bouton actif'; })()`);
  await sleep(2500);
  const after = (await api("GET", `/api/spaces/${S}/inventory/journal/items/M2/LAIT-001`)).body?.timeline?.length ?? -1;
  check("S-22 double soumission : trois envois, bouton désactivé, un seul événement ajouté au journal", dbl === "bouton désactivé" && after === before + 1, JSON.stringify({ dbl, before, after }));

  // ================================================================== fixtures identifiées (affichage d'une fiche réelle réécrite)
  const FIXT = [
    ["S-05 réception incertaine", (d) => asLevel(d, "B", ["date_reception_inconnue"]), ["date_reception_inconnue"]],
    ["S-07 stock ancien", (d) => { asLevel(d, "B", ["releve_trop_ancien"]); d.item.stock_freshness = "ancien"; d.item.snapshot_age_days = 40; }, ["releve_trop_ancien"]],
    ["S-08 disponible négatif", (d) => { asLevel(d, "B", ["disponible_negatif_declare"]); d.item.available = -3; for (const x of d.snapshots || []) if (x.measure === d.item.available_measure) x.quantity = -3; }, ["disponible_negatif_declare"]],
    ["S-10 reprise d'activité", (d) => asLevel(d, "C", ["reprise_apres_absence"]), ["reprise_apres_absence"]],
    ["S-12 historique court", (d) => asLevel(d, "C", ["historique_insuffisant", "historique_court_ML45"]), ["historique_insuffisant"]],
    ["S-14 contraintes incompatibles", (d) => asLevel(d, "C", ["contraintes_incompatibles"]), ["contraintes_incompatibles"]],
    ["S-15 fournisseur variable", (d) => { asLevel(d, "B", ["melange_delais_non_controle"]); Object.assign(d.recommendation.protection, { lead_days: null, lead_days_values: [3, 5, 8] }); }, ["melange_delais_non_controle"]],
    ["S-16 plusieurs fournisseurs", (d) => { asLevel(d, "C", ["fournisseur_non_determine"]); d.recommendation.supplier_id = null; d.item.supplier_id = null; d.recommendation.supplier_candidates = ["F1", "F2"]; }, ["fournisseur_non_determine"]],
    ["S-18 devise inconnue", (d) => asLevel(d, "B", ["devise_inconnue"]), ["devise_inconnue"]],
    ["S-20 quantité fractionnaire sans pas", (d) => { asLevel(d, "B", ["pas_de_commande_inconnu"]); Object.assign(d.recommendation.quantities, { proposal: 2.5, step: null, theoretical_need: 2.5 }); d.recommendation.executable = false; }, ["pas_de_commande_inconnu"]],
  ];
  for (const [label, fn, codes] of FIXT) {
    await withFixture("/inventory/items/M1/LAIT-001", fn, async () => {
      await fiche("M1|LAIT-001");
      const txt = await ficheText();
      const lv = await ev("document.querySelector('#fi-prop + p .badge, [aria-labelledby=fi-prop] .badge')?.textContent?.trim() || ''");
      const want = motif(codes[0]);
      let extra = true, why = "";
      if (label.startsWith("S-08")) { extra = /-3|−3/.test(txt); why = "valeur négative telle quelle"; }
      if (label.startsWith("S-15")) { await ev("document.querySelectorAll('#stk-detail details').forEach((x) => { x.open = true; }), true"); extra = /3 jours, 5 jours, 8 jours/.test(await ficheText()); why = "plusieurs délais affichés"; }
      if (label.startsWith("S-20")) { extra = /2,5/.test(txt) && !/Quantité proposée\s*3\b/.test(txt); why = "2,5 non arrondi"; }
      if (label.startsWith("S-16")) { extra = /fournisseur non déterminé/.test(txt); why = "fournisseur non déterminé"; }
      check(`${label} : motif du catalogue affiché${want.action ? ", action suivante" : ""}, niveau ${want.level}${why ? ", " + why : ""}`,
        txt.includes(want.text) && (!want.action || txt.includes(want.action)) && lv === want.level && extra, JSON.stringify({ lv, has: txt.includes(want.text), extra }), "fixture");
      if (want.level === "C") check(`${label} : aucune quantité proposée en C`, !/Quantité proposée/.test(txt), (txt.match(/.{0,80}Quantité proposée.{0,40}/) || [""])[0], "fixture");
      clean(label, txt, "fixture");
    });
  }
  // S-04 réception partielle — M06-L06-A (F) : cas RÉEL. Une ligne de commande (24) et une réception partielle (10)
  // sont publiées par l'API d'import (identifiants uniques à chaque passe, connues la veille de la décision), puis la
  // fiche est lue sur le vrai service ; un recalcul synchrone rétablit ensuite des recommandations du jour.
  const s04 = await ev(`(async () => {
    const H = { "X-CSRF-Token": decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || "") };
    const base = "/api/spaces/" + encodeURIComponent(${JSON.stringify(S)}) + "/inventory";
    const used = new Set(["LAIT-001", "YAOURT", "BEURRE", "FROM-KG", "PIECE-RARE", "PROMO-1"]);
    const items = await (await fetch(base + "/items?size=200&sort=produit", { credentials: "same-origin" })).json();
    const row = (items.rows || []).find((x) => !used.has(x.product_id) && x.unit) || (items.rows || [])[0];
    if (!row) return { error: "aucune référence" };
    const od = items.reference_date, prev = new Date(Date.parse(od + "T00:00:00Z") - 864e5).toISOString().slice(0, 10);
    const known = prev + "T" + new Date().toISOString().slice(11, 19);
    const id = "S04-" + Date.now();
    const pub = async (kind, header, cells) => {
      const fd = new FormData(); fd.append("file", new Blob([header + "\\n" + cells.join(",") + "\\n"], { type: "text/csv" }), kind + ".csv");
      const pv = await fetch(base + "/imports/preview?kind=" + kind, { method: "POST", body: fd, headers: H, credentials: "same-origin" });
      if (!pv.ok) return "preview " + pv.status;
      const p = await pv.json();
      const pb = await fetch(base + "/imports/publish", { method: "POST", credentials: "same-origin", headers: { ...H, "Content-Type": "application/json" },
        body: JSON.stringify({ upload_id: p.upload_id, mapping: Object.fromEntries(p.columns.map((c) => [c, c])), constants: {}, known_at: known }) });
      return pb.ok ? 200 : pb.status + " " + (await pb.text()).slice(0, 400);
    };
    const a = await pub("purchase_order_line", "effective_date,order_id,line_id,supplier_id,store_id,product_id,ordered_quantity,cancelled_quantity,unit,order_date,expected_receipt_date,status",
      [prev, id, "1", "F1", row.store_id, row.product_id, "24", "0", row.unit, prev, od, "partiellement_recue"]);
    const b = await pub("receipt", "effective_date,receipt_id,order_id,line_id,store_id,product_id,received_quantity,unit", [prev, "R-" + id, id, "1", row.store_id, row.product_id, "10", row.unit]);
    return { id, ref: row.store_id + "|" + row.product_id, a, b };
  })()`);
  console.log("S-04 réel :", JSON.stringify(s04));
  if (s04.a === 200 && s04.b === 200) {
    await fiche(s04.ref);
    await ev("document.querySelectorAll('#stk-detail details').forEach((x) => { x.open = true; }), true");
    const txt = await ficheText();
    check("S-04 réception partielle (réel) : ligne de la commande = commandé 24, reçu 10, reste 14, « partiellement reçue »",
      /\b24\s*pi\S+\s+10\s*pi\S+\s+14\s*pi\S+.*partiellement reçue/.test((txt.match(new RegExp(s04.id + "[^\\n]*")) || [""])[0].replace(/[\u00a0\u202f]/g, " ")) && /Reste/.test(txt) && !/partiellement_recue/.test(txt),
      (txt.match(new RegExp(".{0,120}" + s04.id + ".{0,160}")) || [txt.slice(0, 200)])[0], "réel");
    const rc = await api("POST", `/api/spaces/${encodeURIComponent(S)}/inventory/recommendations/compute`, { decision_date: null });
    console.log("S-04 réel : recalcul", rc.status);
  } else check("S-04 réception partielle (réel) : publication de la commande et de la réception", false, JSON.stringify(s04), "réel");
  // S-21 recommandation devenue obsolète
  await withFixture("/inventory/items/M1/LAIT-001", (d) => { d.stale.stale = true; Object.assign(d.stale.freshness, { status: "perimee", status_text: "Recommandation périmée", actionable: false, message: "Les données ont changé depuis ce calcul : recalculez avant de décider." }); }, async () => {
    await fiche("M1|LAIT-001");
    const txt = await ficheText();
    check("S-21 recommandation obsolète : bandeau « périmée », la déclaration reste possible mais ne vaut pas décision du jour",
      /Recommandation périmée/.test(txt) && /ne vaut pas décision du jour/.test(txt), "", "fixture");
  });
  // S-25 calcul en erreur (réponse du serveur remplacée par une erreur 500)
  await t.view(base, S, "stocks", "?tab=apercu");
  await t.send("Fetch.enable", { patterns: [{ urlPattern: "*/inventory/recommendations/compute*", requestStage: "Request" }] });
  const pumpErr = setInterval(async () => {
    while (t.paused.length) {
      const p = t.paused.shift();
      await t.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 500, responseHeaders: [{ name: "Content-Type", value: "application/json" }],
        body: Buffer.from(JSON.stringify({ detail: "Erreur simulée par la recette (fixture)." })).toString("base64") }).catch(() => {});
    }
  }, 15);
  await t.click('[data-act="compute"]'); await sleep(1500);
  clearInterval(pumpErr); await t.send("Fetch.disable").catch(() => {});
  const cErr = await ev("({ btn: document.querySelector('[data-act=compute]')?.textContent.trim() || '', disabled: !!document.querySelector('[data-act=compute]')?.disabled, toast: [...document.querySelectorAll('.toast, [role=alert]')].map((x) => x.innerText).join(' | ') })");
  check("S-25 calcul en erreur : message visible, bouton « Réessayer » réactivé, rien d'affiché comme calculé", /Réessayer/.test(cErr.btn) && !cErr.disabled && /calculer|erreur/i.test(cErr.toast), JSON.stringify(cErr), "fixture");
  // S-28 aucun produit nécessitant une intervention (résumé et file vides)
  await withFixture("/inventory/summary", (d) => { if (d.priorities) { d.priorities.total = 0; for (const c of d.priorities.categories || []) { c.count = 0; c.items = []; } } }, async () => {
    await t.view(base, S, "stocks", "?tab=apercu");
    const txt = await t.text();
    check("S-28 aucun produit à traiter : message explicite, sans promettre l'absence de risque", /Aucune référence à examiner/.test(txt) && /ne garantit pas l'absence de risque/.test(txt) && !/Ouvrir la file de travail/.test(txt), "", "fixture");
  });

  // ================================================================== droits, rôles, organisation, session
  // S-24 : n (analyste) consulte une fiche ; son rôle passe à lecteur pendant la consultation
  const admin = await httpSession(base, creds.a);
  await t.login(base, creds.n, { theme: "light", mode: "simple" });
  await fiche("M1|YAOURT");
  const hadForm = await ev("!!document.querySelector('#stk-fb')");
  const chg = await admin.call("PATCH", `/security/organizations/${org}/members/${nId}`, { role: "viewer" });
  const tlBefore = (await admin.call("GET", `/spaces/${S}/inventory/journal/items/M1/YAOURT`).then((r) => r.json()))?.timeline?.length;
  await ev(`(() => { const f = document.querySelector('#stk-fb'); f?.querySelector('input[value=reportee]')?.click(); f?.requestSubmit(); return true; })()`);
  await sleep(2000);
  const roleOut = await ev("({ out: document.querySelector('#stk-fb-out')?.innerText || '', login: !!document.querySelector('#auth-form'), body: document.body.innerText.slice(0, 300) })");
  const tlAfter = (await admin.call("GET", `/spaces/${S}/inventory/journal/items/M1/YAOURT`).then((r) => r.json()))?.timeline?.length;
  check("S-24 changement de rôle en cours de consultation : envoi refusé par le serveur, message clair, rien d'enregistré",
    hadForm && chg.status === 200 && (/Non enregistré/.test(roleOut.out) || roleOut.login) && tlAfter === tlBefore, JSON.stringify({ hadForm, chg: chg.status, ...roleOut, tlBefore, tlAfter }).slice(0, 380));
  const restore = await admin.call("PATCH", `/security/organizations/${org}/members/${nId}`, { role: "analyst" });
  check("S-24 : rôle d'analyste de « n » rétabli", restore.status === 200, restore.status);

  // S-23 lecteur
  await t.login(base, creds.v, { theme: "light", mode: "simple" });
  await fiche("M1|LAIT-001");
  const ro = await ev("({ form: !!document.querySelector('#stk-fb'), ro: !!document.querySelector('[data-dec-readonly]'), sim: document.querySelector('[data-sim-state]')?.dataset.simState || '' })");
  const fb403 = await api("POST", `/api/spaces/${S}/inventory/journal/feedback`, { decision_id: "0".repeat(20), status: "refusee" });
  const sim403 = await api("POST", `/api/spaces/${S}/inventory/simulate`, { store: "M1", product: "LAIT-001" });
  check("S-23 lecteur : consultation seule (aucun formulaire, simulation non autorisée), serveur 403 sur décision et simulation",
    !ro.form && ro.ro && ro.sim === "non_autorise" && fb403.status === 403 && sim403.status === 403, JSON.stringify({ ...ro, fb: fb403.status, sim: sim403.status }));

  // S-26 organisation différente
  if (creds.b) {
    await t.login(base, creds.b, { theme: "light", mode: "simple" });
    const meB = await api("GET", "/api/auth/me");
    const other = await api("GET", `/api/spaces/${S}/inventory/items`);
    const otherItem = await api("GET", `/api/spaces/${S}/inventory/items/M1/LAIT-001`);
    await t.view(base, S, "stocks", "?tab=produits&p=M1|LAIT-001"); await sleep(800);
    // produits propres à l'organisation A (l'espace de B contient aussi un LAIT-001, légitimement visible pour B)
    const leak = /YAOURT|PIECE-RARE|PROMO-1|BEURRE/.test(await ev("document.querySelector('#view')?.innerText || ''"));
    check("S-26 autre organisation : espace introuvable (404) par l'API et par l'interface, aucune donnée affichée",
      !meB.body?.user?.is_platform_admin && other.status === 404 && otherItem.status === 404 && !leak, JSON.stringify({ items: other.status, item: otherItem.status, leak }));
  } else check("S-26 autre organisation : compte « b » absent", false, "creds.b manquant");

  // S-27 session expirée pendant la saisie d'une décision
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await fiche("M1|YAOURT");
  const tl0 = (await api("GET", `/api/spaces/${S}/inventory/journal/items/M1/YAOURT`)).body?.timeline?.length;
  await t.send("Network.deleteCookies", { name: "horizon_session", url: base });
  await ev(`(() => { const f = document.querySelector('#stk-fb'); f?.querySelector('input[value=reportee]')?.click(); f?.requestSubmit(); return true; })()`);
  const relog = await t.waitFor("!!document.querySelector('#auth-form')", 10000);
  const msg = await ev("document.body.innerText.slice(0, 400)");
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  const tl1 = (await api("GET", `/api/spaces/${S}/inventory/journal/items/M1/YAOURT`)).body?.timeline?.length;
  check("S-27 session expirée : retour à la connexion avec un message, aucune décision enregistrée", relog && /session/i.test(msg) && tl1 === tl0, JSON.stringify({ relog, tl0, tl1, msg: msg.slice(0, 120) }));

  check("aucune erreur JavaScript", !t.errors.length, t.errors.join(" | "));
  // restauration défensive du rôle de n (en cas d'échec intermédiaire)
  await admin.call("PATCH", `/security/organizations/${org}/members/${nId}`, { role: "analyst" }).catch(() => {});
} catch (e) {
  check("déroulé complet", false, e.stack || e.message);
} finally {
  await t.close(); await br.close();
  const ko = checks.filter((c) => !c.ok).length;
  const by = (n) => checks.filter((c) => c.nature === n);
  writeFileSync(join(OUT, "recette_m06_l05.json"), JSON.stringify({ name: "recette_m06_l05", space: S, ok: checks.length - ko, total: checks.length,
    reel: `${by("réel").filter((c) => c.ok).length}/${by("réel").length}`, fixture: `${by("fixture").filter((c) => c.ok).length}/${by("fixture").length}`, checks }, null, 1));
  console.log(`\n${checks.length - ko}/${checks.length} contrôles (réel ${by("réel").filter((c) => c.ok).length}/${by("réel").length}, fixture ${by("fixture").filter((c) => c.ok).length}/${by("fixture").length})`);
  process.exit(ko ? 1 : 0);
}
