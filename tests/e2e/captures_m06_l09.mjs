// Planche de captures M06-L09 (15), serveur QA isolé, comptes et données synthétiques. Le lien d'invitation est
// remplacé dans la page par un texte masqué AVANT la capture ; aucune fenêtre n'est confirmée (sauf l'invitation d'une
// adresse synthétique `example.invalid`, jamais transmise).
//   node tests/e2e/captures_m06_l09.mjs <port> <creds.json> <dossier>
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, DIR] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l08-centre-de-donnees";
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel')";
const br = await launch(9478);
const t = await br.open();
const go = async (v, q) => { await t.view(base, S, v, q); await t.waitFor(READY, 20000); await sleep(900); };
const other = "[...document.querySelectorAll('#mb-rows tr')].find((r) => !r.querySelector('.badge.accent') && /Lecteur/.test(r.innerText))";
try {
  await t.size(1366, 900);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await go("account", "?tab=profil"); await t.shot(DIR, "01-profil");
  await go("account", "?tab=preferences"); await t.shot(DIR, "02-preferences");
  await go("admin", "?tab=organisation"); await t.shot(DIR, "03-organisation");
  await go("admin", "?tab=membres"); await t.shot(DIR, "04-membres");
  // 05 invitation : adresse synthétique, lien masqué avant capture
  await t.eval(`(() => { const f = document.querySelector('#iv-f'); f.email.value = 'invitation-capture-${Date.now().toString(36)}@example.invalid'; f.role.value = 'analyst';
    f.email.dispatchEvent(new Event('input', { bubbles: true })); f.requestSubmit(); return true; })()`);
  await t.waitFor("!!document.querySelector('#iv-url')", 15000);
  await t.eval("(() => { const i = document.querySelector('#iv-url'); i.value = 'http://127.0.0.1/#invite=•••••••• (lien masqué pour la capture)'; i.scrollIntoView({ block: 'center' }); return true; })()");
  await t.shot(DIR, "05-invitation");
  // 06 changement de rôle (récapitulatif), annulé
  await go("admin", "?tab=membres");
  await t.eval(`(${other}.querySelector('[data-role-of]').click(), true)`);
  await t.waitFor("!!document.querySelector('#rl-f')", 8000);
  await t.eval("(() => { const s = document.querySelector('#rl-f select[name=role]'); s.value = 'analyst'; s.dispatchEvent(new Event('change')); return true; })()");
  await t.shot(DIR, "06-changement-role");
  await t.eval("(document.querySelector('[data-close]').click(), true)"); await sleep(400);
  // 07 retrait d'accès (focus sur Annuler), annulé
  await t.eval(`(${other}.querySelector('[data-remove-of]').click(), true)`);
  await t.waitFor("!!document.querySelector('#rm-go')", 8000); await t.shot(DIR, "07-retrait-acces");
  await t.eval("(document.querySelector('[data-close]').click(), true)"); await sleep(400);
  await go("account", "?tab=droits"); await t.shot(DIR, "08-matrice-droits");
  await go("admin", "?tab=espaces"); await t.shot(DIR, "09-espaces");
  await go("admin", `?tab=parametres&ws=${S}`);
  await t.eval("(document.querySelector('#cl-f')?.scrollIntoView({ block: 'center' }), true)"); await t.shot(DIR, "10-calendrier");
  // 11 confirmation sensible : son propre rôle d'administrateur (dernier administrateur : refus annoncé avant envoi)
  await go("admin", "?tab=membres");
  await t.eval("([...document.querySelectorAll('#mb-rows tr')].find((r) => r.querySelector('.badge.accent')).querySelector('[data-role-of]').click(), true)");
  await t.waitFor("!!document.querySelector('#rl-f')", 8000);
  await t.eval("(() => { const s = document.querySelector('#rl-f select[name=role]'); s.value = 'viewer'; s.dispatchEvent(new Event('change')); return true; })()");
  await t.shot(DIR, "11-confirmation-sensible");
  await t.eval("(document.querySelector('[data-close]').click(), true)"); await sleep(400);
  // 12 erreur métier : inviter une personne déjà membre (409 traduit)
  await t.eval(`(() => { const f = document.querySelector('#iv-f'); f.email.value = ${JSON.stringify(creds.v.email)}; f.role.value = 'viewer';
    f.email.dispatchEvent(new Event('input', { bubbles: true })); f.requestSubmit(); return true; })()`);
  await sleep(1500);
  await t.eval("(document.querySelector('#iv-f').scrollIntoView({ block: 'center' }), true)"); await t.shot(DIR, "12-erreur-metier");
  // 13 mobile, 14 sombre
  await t.size(390, 844);
  await go("admin", "?tab=membres"); await t.shot(DIR, "13-mobile-membres", true);
  await t.size(1366, 900);
  await t.eval("(localStorage.setItem('horizon.theme', 'dark'), true)");
  await t.goto(`${base}/#/${S}/admin?tab=activite`); await t.waitFor(READY, 20000); await sleep(1200);
  await t.shot(DIR, "14-theme-sombre-activite");
  await t.eval("(localStorage.setItem('horizon.theme', 'light'), true)");
  // 15 correction L08 : import lisible sur téléphone (tableau empilé, sections dépliables)
  await t.size(390, 844);
  await t.goto(`${base}/#/${S}/data?tab=importer`); await t.waitFor(READY, 20000); await sleep(1200);
  await t.shot(DIR, "15-correction-l08-import-mobile", true);
  console.log("15 captures ; erreurs JS :", JSON.stringify(t.errors));
} finally { await t.close(); await br.close(); }
