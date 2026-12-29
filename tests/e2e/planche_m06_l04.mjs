// Planche L03/L04 (M06-L04) : captures représentatives sur l'instance QA isolée (données synthétiques).
//   node tests/e2e/planche_m06_l04.mjs <port> <creds.json> <dossier> <espace> <espace-obsolete> <espace-unicode>
// Chaque capture est vérifiée : aucune erreur JavaScript, aucun débordement horizontal de page.
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [port, credsPath, out, SP, OLD, UNI] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const creds = JSON.parse(readFileSync(credsPath, "utf8"));
const br = await launch(9441);
const t = await br.open();
const log = [];
const snap = async (name, full = false) => {
  await sleep(900);
  const m = await t.eval("({ sw: document.documentElement.scrollWidth, iw: innerWidth })");
  await t.shot(out, name, full);
  log.push({ name, ...m, errors: t.errors.length });
  console.log(name, JSON.stringify(m), t.errors.length ? `erreurs JS : ${t.errors.join(" | ")}` : "");
};
try {
  // connexion (déconnecté), clair et sombre, ordinateur et mobile
  for (const [w, h, theme] of [[1366, 768, "light"], [1366, 768, "dark"], [390, 844, "light"]]) {
    await t.size(w, h);
    await t.goto(`${base}/`);
    if (!(await t.waitFor("!!document.querySelector('#auth-form')", 6000))) {
      await t.eval("fetch('/api/auth/logout', {method: 'POST', headers: {'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '')}}).then(() => true)");
    }
    await t.eval(`(localStorage.setItem("horizon.theme", "${theme}"), true)`);
    await t.goto(`${base}/`);
    await t.waitFor("!!document.querySelector('#auth-form')");
    await snap(`01-connexion-${w}-${theme}`);
  }
  // erreur de connexion (mobile) : champs marqués, message associé
  await t.eval(`(() => { const f = document.querySelector('#auth-form'); f.querySelector('[name=email]').value = 'inconnu@example.invalid';
    f.querySelector('[name=password]').value = 'mauvais-mot-de-passe'; f.requestSubmit(); return true; })()`);
  await t.waitFor("!!document.querySelector('#auth-error') && document.querySelector('#auth-error').textContent.trim().length > 0", 8000);
  await snap("02-connexion-390-erreur");

  const shots = [
    // [nom, espace, vue, w, h, thème, mode, pleine page, compte]
    ["03-synthese-1366x768", SP, "dashboard", 1366, 768, "light", "simple"],
    ["04-synthese-1920x1080", SP, "dashboard", 1920, 1080, "light", "simple"],
    ["05-synthese-390-mobile", SP, "dashboard", 390, 844, "light", "simple", true],
    ["06-synthese-320-mobile", SP, "dashboard", 320, 720, "light", "simple", true],
    ["07-synthese-1366-sombre-expert", SP, "dashboard", 1366, 768, "dark", "expert"],
    ["08-synthese-donnees-obsoletes", OLD, "dashboard", 1366, 768, "light", "simple", false, "b"],
    ["09-texte-long-unicode-1366", UNI, "dashboard", 1366, 768, "light", "simple"],
    ["10-texte-long-unicode-320", UNI, "dashboard", 320, 720, "light", "simple", true],
    ["11-previsions-tableau-1366", SP, "forecasts", 1366, 768, "light", "simple"],
  ];
  let cur = "";
  for (const [name, space, v, w, h, theme, mode, full = false, who = "a"] of shots) {
    if (cur !== `${who}${theme}${mode}`) { await t.size(1366, 768); await t.login(base, creds[who], { theme, mode }); cur = `${who}${theme}${mode}`; }
    await t.size(w, h);
    await t.view(base, space, v);
    await snap(name, full);
  }
  // graphique et son alternative tabulaire (même données), contexte conservé
  await t.size(1366, 768);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, SP, "dashboard");
  await t.click("[data-tot=table]");
  await snap("12-synthese-graphique-en-tableau");
  await t.view(base, SP, "models");
  await t.eval("(document.querySelector('details.chart-alt')?.setAttribute('open', ''), document.querySelector('details.chart-alt')?.scrollIntoView({ block: 'center' }), true)");
  await snap("13-fiabilite-graphique-et-alternative");
  // focus clavier visible (Tab depuis le haut de la page)
  await t.view(base, SP, "dashboard");
  await t.eval("(document.activeElement?.blur(), true)");
  for (let i = 0; i < 9; i++) await t.key("Tab", "Tab", { vk: 9 });
  await snap("14-focus-clavier-visible");
} finally { await t.close(); await br.close(); }
const bad = log.filter((x) => x.errors || x.sw > x.iw + 1);
console.log(bad.length ? `KO : ${JSON.stringify(bad)}` : `OK : ${log.length} captures, aucune erreur JS, aucun débordement`);
process.exitCode = bad.length ? 1 : 0;
