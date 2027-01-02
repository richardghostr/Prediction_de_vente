// M06-L10-BIS (lot K) : captures de la galerie COMMERCIALE (scénario `scenario_commercial_m06.py`, données synthétiques,
// organisation et personnes fictives). Aucune capture n'est choisie selon son résultat : la liste des vues est fixée
// ci-dessous avant la prise, et les lignes montrées sont les premières renvoyées par le serveur.
//   node tests/e2e/captures_m06_l10_bis_commercial.mjs <port> <creds.json> <dossier> <sha> <espace réseau> <espace en ligne>
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, DIR, SHA, NET, WEB] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const READY = "!!document.querySelector('#view h1, #auth-form') && !document.querySelector('#view .skel')";
mkdirSync(DIR, { recursive: true });
const br = await launch(9488);
const t = await br.open();
const out = [];
const api = (path) => t.eval(`fetch(${JSON.stringify(path)}).then((r) => r.ok ? r.json() : null)`);
async function shot(name) {
  await sleep(350);
  const r = await t.send("Page.captureScreenshot", { format: "webp", quality: 72 });
  const buf = Buffer.from(r.data, "base64");
  writeFileSync(join(DIR, `${name}.webp`), buf);
  return buf.length;
}
try {
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  const H = (sp, v, q = "") => `#/${encodeURIComponent(sp)}/${v}${q}`;
  const fc = await api(`/api/spaces/${NET}/forecasts?horizon=7`);
  const serie = fc?.rows?.[0] ? `${fc.rows[0].store}|${fc.rows[0].product}` : "";
  const q = await api(`/api/spaces/${NET}/inventory/items?size=1`);
  const first = q?.rows?.[0];
  const ref = first ? `${first.store_id}|${first.product_id}` : "";
  const V = [
    ["c01", "Synthèse du réseau", H(NET, "dashboard"), "Semaine du réseau : prévisions, priorités, stocks."],
    ["c02", "Prévisions", H(NET, "forecasts"), "Prévisions des trois magasins."],
    ["c03", "Fiche prévisionnelle", H(NET, "forecasts", serie ? `?serie=${encodeURIComponent(serie)}` : ""), "Première série renvoyée par le serveur."],
    ["c04", "Analyses des ventes", H(NET, "sales"), "Quatre dernières semaines comparées aux précédentes."],
    ["c05", "Analyses par famille", H(NET, "sales", "?tab=classif&dim=family"), "Contributions par famille du référentiel."],
    ["c06", "Situation des stocks", H(NET, "stocks", "?tab=apercu"), "Niveaux A/B/C calculés par le moteur M05."],
    ["c07", "Produits à suivre", H(NET, "stocks", "?tab=produits"), "File de travail, ordre du serveur."],
    ["c08", "Fiche de stock", H(NET, "stocks", ref ? `?tab=produits&p=${encodeURIComponent(ref)}` : "?tab=produits"), "Première référence de la file."],
    ["c09", "Référentiel produits", H(NET, "catalog"), "Libellés, univers, rayons, familles, marques fictives."],
    ["c10", "Commerce en ligne", H(WEB, "dashboard"), "Second espace : ventes seules, sans données de stock."],
  ];
  const variants = [["ordinateur", "clair", 1366, 900, null], ["ordinateur", "sombre", 1366, 900, ["c01", "c07"]], ["mobile", "clair", 390, 844, ["c01", "c07", "c08"]]];
  for (const [dev, theme, w, h, only] of variants) {
    await t.size(w, h);
    await t.eval(`localStorage.setItem('horizon.theme', ${JSON.stringify(theme === "sombre" ? "dark" : "light")}), true`);
    for (const [id, title, hash, caption] of V) {
      if (only && !only.includes(id)) continue;
      await t.goto(`${base}/${hash}`); await t.waitFor(READY, 30000); await sleep(1100);
      out.push({ id, title, device: dev, theme, width: w, height: h, url: hash.replace(/^#/, "/#"), caption,
        bytes: await shot(`${id}-${dev}-${theme}`), js_errors: t.errors.length });
    }
  }
} finally {
  writeFileSync(join(DIR, "captures.json"), JSON.stringify({ sha: SHA, taken_on: new Date().toISOString().slice(0, 10),
    scenario: "Groupe Horizon Distribution (démonstration, données synthétiques)", browser: "Microsoft Edge sans tête (Chromium)",
    captures: out, js_errors: t.errors.slice(0, 10) }, null, 1));
  await t.close(); await br.close();
}
console.log(`${out.length} captures, ${t.errors.length} erreur(s) JS`);
