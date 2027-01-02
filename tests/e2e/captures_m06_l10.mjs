// Captures de la galerie de revue finale M06-L10 (`docs/module_06/revue_finale/`), sur le serveur QA isolé, comptes
// et espaces SYNTHÉTIQUES. 32 vues × ordinateur (1366 × 900) et mobile (390 × 844) × clair et sombre, format WebP
// (fenêtre visible, pas la page entière). Écrit `captures.json` (vue, variante, adresse sans hôte, taille, SHA).
// Aucune donnée personnelle, aucun jeton ni lien d'invitation : les adresses publiées sont relatives.
//   node tests/e2e/captures_m06_l10.mjs <port> <creds.json> <dossier> <sha>
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, DIR, SHA] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2", VIDE_NOM = "Galerie L10 espace vide";
const READY = "!!document.querySelector('#view h1, #auth-form') && !document.querySelector('#view .skel')";
mkdirSync(DIR, { recursive: true });
const br = await launch(9487);
const t = await br.open();
const out = [];
const VARIANTS = [["ordinateur", "clair", 1366, 900], ["ordinateur", "sombre", 1366, 900], ["mobile", "clair", 390, 844], ["mobile", "sombre", 390, 844]];

async function shot(name) {
  await sleep(350);
  const r = await t.send("Page.captureScreenshot", { format: "webp", quality: 72 });
  const buf = Buffer.from(r.data, "base64");
  writeFileSync(join(DIR, `${name}.webp`), buf);
  return buf.length;
}
async function setTheme(theme, mode = "simple") {
  await t.eval(`localStorage.setItem('horizon.theme', ${JSON.stringify(theme === "sombre" ? "dark" : "light")}), localStorage.setItem('horizon.mode', ${JSON.stringify(JSON.stringify(mode))}), true`);
}
async function open(hash, after) {
  await t.goto(`${base}/${hash}`);
  await t.waitFor(READY, 30000);
  await sleep(900);
  if (after) { await t.eval(after); await sleep(900); await t.waitFor(READY, 20000); }
}
const api = (path) => t.eval(`fetch(${JSON.stringify(path)}).then((r) => r.ok ? r.json() : null)`);

try {
  // comptes : a = administrateur, v = lecteur (organisation A)
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  const fc = await api(`/api/spaces/${S}/forecasts?horizon=7`);
  const serie = fc?.rows?.[0] ? `${fc.rows[0].store}|${fc.rows[0].product}` : "";
  const inv = await api(`/api/spaces/${S}/inventory/items?size=1`);
  const ref = inv?.rows?.[0] ? `${inv.rows[0].store_id}|${inv.rows[0].product_id}` : "";
  const cat = await api(`/api/spaces/${S}/catalog?size=1`);
  const code = cat?.rows?.[0]?.product_id || "";
  const fam = (await api(`/api/spaces/${S}/forecasts?horizon=7&facets=1`))?.classification_facets?.dimensions?.family?.values?.[0]?.value || "";
  // espace vide (premier usage) : créé une fois dans l'organisation de recette
  const spaces = await api("/api/spaces");
  let vide = (spaces?.spaces || spaces || []).find?.((x) => x.name === VIDE_NOM)?.id;
  if (!vide) {
    const org = (spaces?.spaces || spaces || []).find?.((x) => x.id === S)?.organization_id;
    vide = await t.eval(`fetch('/api/spaces', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '') },
      body: JSON.stringify({ name: ${JSON.stringify(VIDE_NOM)}, organization_id: ${JSON.stringify(org || null)} }) }).then((r) => r.json()).then((j) => j.id || null)`);
  }
  const H = (v, q = "", sp = S) => `#/${encodeURIComponent(sp)}/${v}${q}`;
  const V = [
    ["01", "Connexion", "Accès", null, "Écran de connexion (aucune session)."],
    ["02", "Synthèse", "Piloter", H("dashboard"), "Situation de la semaine : prévisions, priorités, stocks."],
    ["03", "Prévisions", "Prévoir", H("forecasts"), "Synthèse, indicateurs, graphique signature, produits à examiner, tableau."],
    ["04", "Prévisions filtrées par famille", "Prévoir", H("forecasts", fam ? `?family=${encodeURIComponent(fam)}` : ""), "Filtre descriptif L10-F : périmètre dit, aucune fourchette d'agrégat."],
    ["05", "Fiche prévisionnelle", "Prévoir", H("forecasts", serie ? `?serie=${encodeURIComponent(serie)}` : ""), "Prévision d'un produit dans un magasin, fourchette publiée ou motif."],
    ["06", "Événements à venir", "Prévoir", H("events"), "Promotions et prix à venir."],
    ["07", "Fiabilité", "Prévoir", H("models"), "Erreur mesurée sur des mois jamais vus, comparaison des méthodes."],
    ["08", "Préparer les prévisions", "Prévoir", H("models", "?tab=preparer"), "Entraînement sous autorisation."],
    ["09", "Analyses des ventes", "Analyser", H("sales"), "Ventes observées, deux périodes comparées."],
    ["10", "Analyses par classification", "Analyser", H("sales", "?tab=classif&dim=family"), "Contributions par famille (référentiel actif)."],
    ["11", "Situation des stocks", "Approvisionner", H("stocks", "?tab=apercu"), "Niveaux A/B/C, priorités du jour ; Horizon ne passe aucune commande."],
    ["12", "Produits à suivre", "Approvisionner", H("stocks", "?tab=produits"), "File de travail filtrée et paginée par le serveur."],
    ["13", "Produits à suivre filtrés", "Approvisionner", H("stocks", fam ? `?tab=produits&family=${encodeURIComponent(fam)}` : "?tab=produits"), "Filtre par famille appliqué à toute la file."],
    ["14", "Fiche de stock", "Approvisionner", H("stocks", ref ? `?tab=produits&p=${encodeURIComponent(ref)}` : "?tab=produits"), "Proposition, motif, niveau, quantité théorique."],
    ["15", "Projection de stock", "Approvisionner", H("stocks", ref ? `?tab=produits&p=${encodeURIComponent(ref)}` : "?tab=produits"), "Projection journalière et simulateur (aucune écriture).",
      "(() => { const e = [...document.querySelectorAll('#stk-detail h2, #stk-detail h3')].find((h) => /projection/i.test(h.innerText)); e?.scrollIntoView({ block: 'start' }); return true; })()"],
    ["16", "Suivi des décisions", "Approvisionner", H("stocks", "?tab=suivi"), "Décisions déclarées et leur suivi."],
    ["17", "Fournisseurs", "Approvisionner", H("stocks", "?tab=fournisseurs"), "Délais et contraintes déclarés."],
    ["18", "Données de stock", "Approvisionner", H("stocks", "?tab=preparation"), "Ce qui manque pour calculer."],
    ["19", "Vos données", "Préparer", H("data", "?tab=apercu"), "Centre de données : état, fraîcheur, versions."],
    ["20", "Importer des données", "Préparer", H("data", "?tab=importer"), "Choix du type de fichier à importer."],
    ["21", "Qualité des données", "Préparer", H("data", "?tab=qualite"), "Contrôles et décisions de qualité."],
    ["22", "Historique des versions", "Préparer", H("data", "?tab=historique"), "Versions immuables, retour arrière."],
    ["23", "Référentiel produits", "Préparer", H("catalog"), "Références, classifications, non classés."],
    ["24", "Fiche produit", "Préparer", H("catalog", code ? `?code=${encodeURIComponent(code)}` : ""), "Classification, historique, liens vers prévision et stock."],
    ["25", "Import du référentiel", "Préparer", H("catalog", "?tab=importer"), "Dépôt, correspondance, aperçu, publication."],
    ["26", "Historique du référentiel", "Préparer", H("catalog", "?tab=historique"), "Versions publiées, comparaison, réactivation."],
    ["27", "Compléter un fichier", "Préparer", H("fill"), "Remplir votre propre liste avec les prévisions."],
    ["28", "Mon compte", "Compte", H("account", "?tab=profil"), "Profil, préférences, sécurité, droits."],
    ["29", "Membres", "Administrer", H("admin", "?tab=membres"), "Invitations et rôles (aucun lien d'invitation affiché)."],
    ["30", "Espaces et activité", "Administrer", H("admin", "?tab=activite"), "Journal d'activité de l'organisation."],
    ["31", "Espace vide", "Accès", vide ? H("dashboard", "", vide) : H("dashboard"), "Premier usage : l'action suivante est proposée."],
    ["32", "Lecture seule", "Accès", H("forecasts"), "Lecteur : aucune action d'écriture ni d'export."],
  ];
  for (const [dev, theme, w, h] of VARIANTS) {
    await t.size(w, h);
    for (const [id, title, uni, hash, caption, after] of V) {
      const name = `${id}-${dev}-${theme}`;
      if (id === "01") {
        await t.eval("fetch('/api/auth/logout', {method: 'POST', headers: {'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '')}}).then(() => true)");
        await setTheme(theme);
        await t.goto(`${base}/`); await t.waitFor("!!document.querySelector('#auth-form')", 20000);
        out.push({ id, title, universe: uni, device: dev, theme, width: w, height: h, url: "/", caption, bytes: await shot(name) });
        await t.login(base, creds.a, { theme: theme === "sombre" ? "dark" : "light", mode: "simple" });
        continue;
      }
      if (id === "32") await t.login(base, creds.v, { theme: theme === "sombre" ? "dark" : "light", mode: "simple" });
      await setTheme(theme);
      await open(hash, after);
      out.push({ id, title, universe: uni, device: dev, theme, width: w, height: h, url: hash.replace(/^#/, "/#"), caption, bytes: await shot(name),
        js_errors: t.errors.length });
      if (id === "32") await t.login(base, creds.a, { theme: theme === "sombre" ? "dark" : "light", mode: "simple" });
    }
  }
} finally {
  writeFileSync(join(DIR, "captures.json"), JSON.stringify({ sha: SHA, taken_on: new Date().toISOString().slice(0, 10),
    server: "uvicorn isolé, 127.0.0.1, données synthétiques", browser: "Microsoft Edge sans tête (Chromium)", captures: out,
    js_errors: t.errors.slice(0, 10) }, null, 1));
  await t.close(); await br.close();
}
console.log(`${out.length} captures, ${t.errors.length} erreur(s) JS`);
