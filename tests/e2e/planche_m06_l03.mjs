// Planche comparative M06-L03 : mêmes écrans, mêmes données synthétiques, avant (L02) et après (L03).
// Usage : node planche_m06_l03.mjs <port> <creds.json> <dossier> [préfixe]
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [port, credsPath, dir, prefix = ""] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const c = JSON.parse(readFileSync(credsPath, "utf8"));
const S = "recette-l10-supermarche-2", B = "recette-l10-org-b", E = "recette-l02-espace-vide-1";
const b = await launch(9397);
const t = await b.open();
const shot = (n) => t.shot(dir, prefix + n);
const settle = async () => { await t.settled(); await sleep(900); };
try {
  await t.size(1366, 768);
  await t.send("Network.clearBrowserCookies");
  await t.goto(`${base}/`);
  await t.waitFor("!!document.querySelector('#auth-form')");
  await sleep(500);
  await shot("connexion-1366");
  if (prefix !== "avant-") {
    await t.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
    await sleep(300); await shot("connexion-clair-1366");
    await t.send("Emulation.setEmulatedMedia", { features: [] });
  }
  await t.login(base, c.a, { theme: "light", mode: "simple" });
  await t.view(base, S, "dashboard"); await settle(); await shot("synthese-simple-1366");
  await t.eval("localStorage.setItem('horizon.mode', JSON.stringify('expert')), true");
  await t.view(base, S, "dashboard"); await settle(); await shot("synthese-expert-1366");
  await t.eval("localStorage.setItem('horizon.mode', JSON.stringify('simple')), localStorage.setItem('horizon.theme', 'dark'), true");
  await t.view(base, S, "dashboard"); await settle(); await shot("synthese-sombre-1366");
  await t.eval("localStorage.setItem('horizon.theme', 'light'), true");
  await t.size(390, 844); await t.view(base, S, "dashboard"); await settle(); await shot("synthese-mobile-390");
  await t.size(1366, 768);
  await t.view(base, "recette-l10-sans-inventaire", "dashboard"); await settle(); await shot("synthese-un-magasin-1366");
  await t.view(base, E, "dashboard"); await settle(); await shot("espace-vide-1366");
  await t.view(base, "recette-l03-importe-sans-entrainement", "dashboard"); await settle(); await shot("importe-sans-entrainement-1366");
  await t.login(base, c.b, { theme: "light", mode: "simple" });
  await t.view(base, B, "dashboard"); await settle(); await shot("donnees-anciennes-1366");
  console.log("erreurs", t.errors);
} finally { await t.close(); await b.close(); }
