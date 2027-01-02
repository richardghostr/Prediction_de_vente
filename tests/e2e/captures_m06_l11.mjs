// Captures de la galerie M06-L11 (`docs/module_06/revue_l11/`), serveur QA isolé, comptes et espaces SYNTHÉTIQUES.
// La liste des vues, des tailles et des thèmes est fixée ci-dessous AVANT la prise ; les lignes montrées sont les
// premières renvoyées par le serveur (aucun choix selon le résultat). Fenêtre visible seulement, WebP.
// Écrit `captures.json` (vue, taille, thème, adresse relative, SHA, erreurs JS). Aucun jeton, lien d'invitation ni chemin.
//   node tests/e2e/captures_m06_l11.mjs <port> <creds.json> <creds_commercial.json> <dossier> <sha>
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, CREDS_COM, DIR, SHA] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const acc = { S: JSON.parse(readFileSync(CREDS, "utf8")).a, P: JSON.parse(readFileSync(CREDS_COM, "utf8")).a };
const SP = { S: "recette-l10-supermarche-2", S3: "recette-l10-supermarche-3", P: "reseau-alimentaire-prix-demonstration" };
const READY = "!!document.querySelector('#view h1, #auth-form') && !document.querySelector('#view .skel')";
const PER = "period=custom&start=2025-07-01&end=2025-07-31&compare=custom&cstart=2025-06-01&cend=2025-06-30";
const SIZES = { "320": [320, 720], "390": [390, 844], "768": [768, 1024], "1366x768": [1366, 768], "1366x900": [1366, 900], "1920": [1920, 1080] };
const ALL = Object.keys(SIZES), CORE = ["1366x900", "390"];
const scrollTo = (re) => `(() => { const e = [...document.querySelectorAll('#view h2, #view h3, #view tr')].find((x) => ${re}.test(x.innerText)); e?.scrollIntoView({ block: 'center' }); return true; })()`;
mkdirSync(DIR, { recursive: true });
const br = await launch(9489);
const t = await br.open();
const out = [];
const api = (path) => t.eval(`fetch(${JSON.stringify(path)}).then((r) => r.ok ? r.json() : null)`);
const H = (k, v, q = "") => `#/${encodeURIComponent(SP[k])}/${v}${q}`;

async function shot(name) {
  await sleep(350);
  const r = await t.send("Page.captureScreenshot", { format: "webp", quality: 72 });
  const buf = Buffer.from(r.data, "base64");
  writeFileSync(join(DIR, `${name}.webp`), buf);
  return buf.length;
}
async function session(who, theme) {
  await t.login(base, who === "P" ? acc.P : acc.S, { theme: theme === "sombre" ? "dark" : "light", mode: "simple" });
}
async function open(hash, after) {
  await t.goto(`${base}/${hash}`);
  await t.waitFor(READY, 30000);
  await sleep(900);
  if (after) { await t.eval(after); await sleep(900); }
}

try {
  await t.size(1366, 900);
  await session("S", "clair");
  const stk = (await api(`/api/spaces/${SP.S}/inventory/items?size=1`))?.rows?.[0];
  const stk3 = (await api(`/api/spaces/${SP.S3}/inventory/items?size=1`))?.rows?.[0];
  await session("P", "clair");
  const fc = (await api(`/api/spaces/${SP.P}/forecasts?horizon=7`))?.rows?.[0];
  const ref = (r) => (r ? `?tab=produits&p=${encodeURIComponent(`${r.store_id}|${r.product_id}`)}` : "?tab=produits");
  // [id, titre, compte, adresse, légende, tailles, action après ouverture]
  const V = [
    ["01", "Synthèse avec chiffre d'affaires", "P", H("P", "dashboard"), "Réseau chiffré : CA prévu partiel, montant connu à part.", ALL],
    ["02", "Synthèse sans chiffre d'affaires", "S", H("S", "dashboard"), "Aucun prix importé : le CA n'est pas estimé, la page dit comment le rendre possible.", CORE],
    ["03", "Analyses en chiffre d'affaires", "P", H("P", "sales", `?${PER}&measure=revenue`), "Juillet contre juin 2025, total partiel (ventes sans prix).", ALL],
    ["04", "Analyses en quantités", "P", H("P", "sales", `?${PER}`), "Mêmes périodes, quantités par unité, jamais additionnées.", CORE],
    ["05", "Contribution par famille", "P", H("P", "sales", `?tab=classif&dim=family&${PER}&measure=revenue`), "Écarts à périmètre comparable, sans cause établie.", CORE, scrollTo("/Détail par famille/")],
    ["06", "Comparaison des magasins", "P", H("P", "sales", `?tab=store&${PER}&measure=revenue`), "Magasins nommés par le fichier de magasins importé.", CORE, scrollTo("/Détail par magasin/")],
    ["07", "Prévisions", "P", H("P", "forecasts"), "Prévisions de la semaine, fiabilité mesurée.", ALL],
    ["08", "Fiche prévisionnelle", "P", H("P", "forecasts", fc ? `?serie=${encodeURIComponent(`${fc.store}|${fc.product}`)}` : ""), "Libellé commercial, code exact, magasin nommé.", ALL],
    ["09", "Événements à venir", "P", H("P", "events"), "Promotions et prix déclarés.", CORE],
    ["10", "Situation des stocks", "S", H("S", "stocks", "?tab=apercu"), "Décision du jour ; Horizon ne passe aucune commande.", ALL],
    ["11", "Produits à suivre", "S", H("S", "stocks", "?tab=produits"), "File de travail, filtres groupés.", ALL],
    ["12", "Recommandation actuelle", "S", H("S", "stocks", ref(stk)), "Proposition du jour, niveau et motif.", CORE],
    ["13", "Recommandations périmées", "S", H("S3", "stocks", "?tab=produits"), "Jeu périmé : quantité barrée, « Recalcul nécessaire ».", CORE],
    ["14", "Fiche d'une proposition périmée", "S", H("S3", "stocks", ref(stk3)), "État de décision en tête, quantité non utilisable.", CORE],
    ["15", "Donnée inconnue", "P", H("P", "sales", `?tab=classif&dim=family&${PER}&measure=revenue`), "Tomates : aucun prix, CA « non disponible », jamais 0.", CORE, scrollTo("/Tomates/")],
    ["16", "Simulation", "S", H("S", "stocks", ref(stk)), "Projection et simulateur (aucune écriture).", CORE, scrollTo("/projection|simul/i")],
    ["17", "Suivi des décisions", "S", H("S", "stocks", "?tab=suivi"), "Décisions déclarées et leur suivi.", CORE],
    ["18", "Référentiel produits", "S", H("S", "catalog"), "Références, classifications, non classés.", CORE],
    ["19", "Importer des données", "S", H("S", "data", "?tab=importer"), "Choix du type de fichier.", CORE],
    ["20", "Administration", "S", H("S", "admin", "?tab=membres"), "Membres, invitations (aucun lien affiché).", CORE],
    ["21", "Mon compte", "S", H("S", "account", "?tab=profil"), "Profil, préférences, sécurité, droits.", CORE],
    ["22", "Vos données", "S", H("S", "data", "?tab=apercu"), "État, fraîcheur et versions des données.", CORE],
    ["23", "Qualité des données", "S", H("S", "data", "?tab=qualite"), "Contrôles et décisions de qualité.", CORE],
    ["24", "Historique des versions", "S", H("S", "data", "?tab=historique"), "Versions immuables, retour arrière.", CORE],
    ["25", "Import du référentiel", "S", H("S", "catalog", "?tab=importer"), "Dépôt, correspondance, aperçu, publication.", CORE],
  ];
  for (const theme of ["clair", "sombre"]) {
    for (const who of ["S", "P"]) {
      await t.size(1366, 900);
      await session(who, theme);
      for (const [id, title, w, hash, caption, sizes, after] of V) {
        if (w !== who) continue;
        for (const sz of sizes) {
          const [wd, ht] = SIZES[sz];
          await t.size(wd, ht);
          const n0 = t.errors.length;
          await open(hash, after);
          out.push({ id, title, size: sz, theme, width: wd, height: ht, url: hash.replace(/^#/, "/#"), caption,
            bytes: await shot(`${id}-${sz}-${theme}`), js_errors: t.errors.length - n0 });
        }
      }
    }
  }
} finally {
  writeFileSync(join(DIR, "captures.json"), JSON.stringify({ sha: SHA, taken_on: new Date().toISOString().slice(0, 10),
    server: "uvicorn isolé, 127.0.0.1, données synthétiques", browser: "Microsoft Edge sans tête (Chromium)", captures: out,
    js_errors: t.errors.slice(0, 10) }, null, 1));
  await t.close(); await br.close();
}
console.log(`${out.length} captures, ${t.errors.length} erreur(s) JS`);
