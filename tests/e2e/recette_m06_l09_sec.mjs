// Recette navigateur M06-L09-SEC sur le serveur QA isolé (comptes synthétiques), avec captures des interactions nouvelles.
// Deux navigateurs : administrateur (deux onglets) ; personne invitée. Aucun message envoyé ; les liens d'invitation
// sont lus dans la page puis oubliés (jamais dans la console ni dans le rapport) et masqués avant toute capture.
//   node tests/e2e/recette_m06_l09_sec.mjs <port> <creds.json> <rapport.json> <dossier-captures> [tag]
import { readFileSync, writeFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, OUT, DIR, TAG = "c1"] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2";
const ORG_A = "Synthetic L03 Org A";
const stamp = Date.now().toString(36);
const email1 = `sec-ui-${TAG}-${stamp}-1@example.invalid`, email2 = `sec-ui-${TAG}-${stamp}-2@example.invalid`;
const pw = `phrase synthétique ${TAG} ${Math.random().toString(36).slice(2, 10)}`;
const res = [];
const ok = (id, label, pass, detail = "") => { res.push({ id, label, ok: !!pass, detail: String(detail).slice(0, 240) }); console.log(`${pass ? "OK" : "KO"} ${id} ${label}${detail !== "" ? " — " + String(detail).slice(0, 140) : ""}`); };
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel')";
const MASK = "(() => { const i = document.querySelector('#iv-url'); if (i) i.value = 'http://127.0.0.1/#invite=•••••••• (lien masqué pour la capture)'; return true; })()";
const row = (email, list = "#iv-list") => `[...document.querySelectorAll('${list} tr')].find((r) => r.innerText.includes(${JSON.stringify(email)}))`;

const front = (t) => t.send("Page.bringToFront").then(() => sleep(200));   // onglet actif : minuteries non ralenties
async function members(t) { await front(t); await t.view(base, S, "admin", "?tab=membres"); await t.waitFor("!!document.querySelector('#iv-list')", 20000); await sleep(700); }
async function invite(t, email) {
  await t.eval("(() => { const o = document.querySelector('#iv-out'); if (o) o.innerHTML = ''; return true; })()");   // jamais l'ancien lien
  await t.eval(`(() => { const f = document.querySelector('#iv-f'); f.email.value = ${JSON.stringify(email)}; f.role.value = 'analyst';
    f.email.dispatchEvent(new Event('input', {bubbles: true})); f.requestSubmit(); return true; })()`);
  await t.waitFor("!!document.querySelector('#iv-url')", 15000);
  const link = await t.eval("document.querySelector('#iv-url').value");
  await t.eval(MASK);
  await t.waitFor(`!!${row(email)}`, 8000); await sleep(300);
  return link;
}
async function acceptIn(t, link, name) {
  await t.goto("about:blank");                       // page neuve : l'ancre d'invitation est lue au chargement
  await t.goto(link);
  await t.waitFor("!!document.querySelector('#auth-form')", 15000); await sleep(500);
  const hasForm = await t.eval("!!document.querySelector('#auth-form [name=display_name]')");
  if (hasForm) {
    await t.eval(`(() => { const f = document.querySelector('#auth-form'); const set = (n, v) => { const i = f.querySelector('[name=' + n + ']'); i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); };
      set('display_name', ${JSON.stringify(name)}); set('password', ${JSON.stringify(pw)}); f.requestSubmit(); return true; })()`);
  }
  await sleep(2500);
  return { hasForm, inApp: await t.eval("!document.querySelector('#auth-form') && !!document.querySelector('#view')"),
    text: await t.eval("document.body.innerText.slice(0, 1500)") };
}

const A = await launch(9483), M = await launch(9484);
const ta = await A.open(), tm = await M.open();
let ta2 = null;
try {
  await ta.size(1366, 900); await tm.size(1366, 900);
  await ta.login(base, creds.a, { theme: "light", mode: "simple" });
  await members(ta);
  const per = await ta.text("#scopebar");
  ok("C0", "administration : bandeau du périmètre (organisation entière), ni magasin ni date de ventes",
    /organisation « Synthetic L03 Org A » entière/.test(per) && !/Ventes connues/.test(per) && !(await ta.eval("!!document.querySelector('#scopebar .scope-btn')")), per.replace(/\s+/g, " "));
  const link1 = await invite(ta, email1);
  await ta.eval("(document.querySelector('#il-h').scrollIntoView({ block: 'start' }), true)");
  await ta.shot(DIR, "01-invitations-en-attente");
  // second onglet du même navigateur, ouvert AVANT la révocation (liste périmée)
  ta2 = await A.open(); await ta2.size(1366, 900); await members(ta2);
  const stale = await ta2.eval(`!!${row(email1)}?.querySelector('[data-revoke]')`);
  // C1 révocation par l'interface
  await front(ta);
  await ta.eval(`(${row(email1)}.querySelector('[data-revoke]').focus(), ${row(email1)}.querySelector('[data-revoke]').click(), true)`);
  await ta.waitFor("!!document.querySelector('#rv-go')", 8000); await sleep(300);
  const dlg = await ta.text("[role=dialog]");
  const focusCancel = await ta.eval("document.activeElement?.hasAttribute('data-close')");
  await ta.shot(DIR, "02-confirmation-revocation");
  ok("C1", "confirmation : organisation et destinataire nommés, conséquences, focus sur « Annuler »",
    dlg.includes(ORG_A) && dlg.includes(email1) && /Aucun compte ni aucun accès existant/.test(dlg) && focusCancel, dlg.replace(/\s+/g, " ").slice(0, 200));
  await ta.eval("(document.querySelector('#rv-go').click(), true)");
  await ta.waitFor("!document.querySelector('#rv-go')", 8000); await sleep(900);
  const gone = await ta.eval(`!${row(email1)}`);
  await ta.eval("(() => { const d = document.querySelector('#iv-hist'); d.open = true; return true; })()"); await sleep(900);
  await ta.eval("(() => { const s = document.querySelector('#ih-st'); s.value = 'revoked'; s.dispatchEvent(new Event('change')); return true; })()"); await sleep(900);
  const hist = await ta.eval(`${row(email1, "#ih-list")}?.innerText || ""`);
  await ta.eval(`(${row(email1, "#ih-list")}?.scrollIntoView({ block: 'center' }), true)`);
  await ta.shot(DIR, "03-historique-revoquees");
  ok("C2", "révocation appliquée : retirée des invitations en attente, historique « Révoquée » avec auteur et date",
    gone && /Révoquée/.test(hist) && /révoquée le/.test(hist) && /par /.test(hist), hist.replace(/\s+/g, " "));
  // C3 le lien révoqué est refusé par le serveur
  const used = await acceptIn(tm, link1, "Personne révoquée");
  await tm.shot(DIR, "04-lien-revoque-refuse");
  ok("C3", "lien révoqué : refusé par le serveur, aucune session ouverte", !used.inApp && /invalide|expir/i.test(used.text), used.text.replace(/\s+/g, " ").slice(0, 160));
  // C4 second onglet à la liste périmée : le serveur répond 409, le message l'explique, la liste est relue
  let c4 = { stale };
  if (stale) {
    await front(ta2);
    await ta2.eval(`(${row(email1)}.querySelector('[data-revoke]').click(), true)`);
    await ta2.waitFor("!!document.querySelector('#rv-go')", 8000); await sleep(200);
    await ta2.eval("(document.querySelector('#rv-go').click(), true)"); await sleep(1500);
    c4 = { ...c4, msg: await ta2.text("#rv-body"), btn: await ta2.eval("document.querySelector('#rv-go')?.disabled") };
    await ta2.shot(DIR, "05-second-onglet-deja-revoquee");
    await ta2.key("Escape", "Escape", { vk: 27 }); await sleep(500);
    c4.relue = await ta2.eval(`!${row(email1)}`);
  }
  ok("C4", "second onglet (liste périmée) : « déjà révoquée » expliqué, bouton inactif, liste relue",
    c4.stale && /déjà révoquée/.test(c4.msg || "") && c4.btn === true && c4.relue, JSON.stringify({ ...c4, msg: (c4.msg || "").slice(-90) }));
  // C5 nouvelle invitation, acceptation ; « acceptée » puis accès retiré ≠ accès actif
  await front(ta);
  const link2 = await invite(ta, email2);
  const acc = await acceptIn(tm, link2, "Membre SEC UI");
  ok("C5", "nouvelle invitation acceptée dans l'autre navigateur", acc.inApp, JSON.stringify({ form: acc.hasForm, txt: acc.text.replace(/\s+/g, " ").slice(0, 300) }));
  // C6 limitation du changement de mot de passe, message en français, session conservée
  await tm.view(base, S, "account", "?tab=securite"); await tm.waitFor("!!document.querySelector('#pw')", 20000); await sleep(400);
  let last = "";
  for (let i = 0; i < 6; i++) {
    await tm.eval(`(() => { const f = document.querySelector('#pw'); f.current.value = 'mauvais essai ${i}'; f.next.value = 'nouvelle phrase synthétique ${i}'; f.confirm.value = 'nouvelle phrase synthétique ${i}'; f.requestSubmit(); return true; })()`);
    await tm.waitFor("!document.querySelector('#pw button[type=submit]')?.disabled", 10000); await sleep(500);
    last = await tm.text("#pw-err");
  }
  await tm.eval("(document.querySelector('#pw-err').scrollIntoView({ block: 'center' }), true)");
  await tm.shot(DIR, "06-mot-de-passe-limite");
  const still = await tm.eval("fetch('/api/account').then((r) => r.status)");
  ok("C6", "mot de passe : après 5 échecs, message « Réessayez dans … minutes », session conservée",
    /Trop d'essais/.test(last) && /Réessayez dans \d+ minutes?/.test(last) && still === 200, last);
  // C7 retour arrière du navigateur dans l'administration
  await ta.view(base, S, "admin", "?tab=membres"); await ta.waitFor(READY, 20000);
  // M06-L10 (UX-111) : l'onglet Espaces est ouvert DANS l'application (changement d'adresse interne, comme un clic),
  // pas par un nouveau chargement de page : au chargement d'un document, le focus reste au début (lien d'évitement).
  await ta.eval(`(location.hash = ${JSON.stringify(`#/${S}/admin?tab=espaces`)}, true)`); await ta.waitFor(READY, 20000);
  await sleep(400);
  await ta.history(-1); await ta.waitFor("!!document.querySelector('#iv-list')", 15000); await sleep(600);
  const back = { hash: await ta.hash(), focus: await ta.eval("document.activeElement && document.activeElement !== document.body") };
  await ta.history(1); await sleep(800);
  const fwd = await ta.hash();
  ok("C7", "retour arrière / avant : onglet Membres puis Espaces restitués, focus jamais perdu",
    /tab=membres/.test(back.hash) && back.focus && /tab=espaces/.test(fwd), JSON.stringify({ ...back, fwd }));
  // C8 dernier administrateur expliqué dans la liste
  await ta.view(base, S, "admin", "?tab=membres"); await ta.waitFor("!!document.querySelector('#mb-rows tr')", 20000); await sleep(500);
  const last_admin = await ta.text("#mb-rows");
  await ta.shot(DIR, "07-dernier-administrateur");
  ok("C8", "dernier administrateur actif signalé dans la liste (le serveur refuse toujours)", /Dernier administrateur actif/.test(last_admin));
  // C9 mobile, thème sombre : invitations empilées et fenêtre de révocation
  await ta.size(390, 844);
  const link3 = await invite(ta, `sec-ui-${TAG}-${stamp}-3@example.invalid`);
  void link3;
  await ta.eval("(document.querySelector('#il-h').scrollIntoView({ block: 'start' }), true)");
  await ta.shot(DIR, "08-mobile-invitations");
  const overflow = await ta.eval("document.documentElement.scrollWidth <= innerWidth + 1");
  await ta.eval(`(${row(`sec-ui-${TAG}-${stamp}-3@example.invalid`)}.querySelector('[data-revoke]').click(), true)`);
  await ta.waitFor("!!document.querySelector('#rv-go')", 8000); await sleep(300);
  await ta.shot(DIR, "09-mobile-revocation");
  await ta.key("Escape", "Escape", { vk: 27 }); await sleep(400);
  ok("C9", "mobile 390 px : aucune page plus large que l'écran ; révocation accessible", overflow);
  await ta.eval("(localStorage.setItem('horizon.theme', 'dark'), document.documentElement.dataset.theme = 'dark', true)");
  await ta.size(1366, 900);
  await members(ta);
  await ta.eval(`(${row(`sec-ui-${TAG}-${stamp}-3@example.invalid`)}.querySelector('[data-revoke]').click(), true)`);
  await ta.waitFor("!!document.querySelector('#rv-go')", 8000); await sleep(300);
  await ta.shot(DIR, "10-revocation-theme-sombre");
  await ta.eval("(document.querySelector('#rv-go').click(), true)"); await sleep(1000);     // nettoyage : invitation d'essai révoquée
  await ta.eval("(localStorage.setItem('horizon.theme', 'light'), true)");
  await ta.view(base, S, "account", "?tab=profil"); await ta.waitFor(READY, 20000);
  await ta.shot(DIR, "11-compte-perimetre");
  const accPer = await ta.text("#scopebar");
  ok("C10", "Mon compte : périmètre personnel, sans magasin", /compte personnel/.test(accPer), accPer.replace(/\s+/g, " "));
  const cleaned = await ta.eval(`(async () => { const h = { "X-CSRF-Token": decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || "") };
    const org = ${JSON.stringify(creds.a.org)}; let n = 0;
    const d = await (await fetch("/api/admin/organizations/" + org + "/invitations?status=pending&q=sec-ui-&size=100")).json();
    for (const i of d.invitations) { if ((await fetch("/api/security/organizations/" + org + "/invitations/" + i.id + "/revoke", { method: "POST", headers: h })).ok) n++; }
    return n; })()`);
  console.log(`nettoyage : ${cleaned} invitation(s) d'essai révoquée(s)`);
} catch (e) {
  ok("X", "exécution sans exception", false, e?.stack || e);
} finally {
  for (const t of [ta, ta2, tm]) { try { await t?.close(); } catch { /* */ } }
  await A.close(); await M.close();
  writeFileSync(OUT, JSON.stringify({ tag: TAG, ok: res.filter((r) => r.ok).length, total: res.length, resultats: res }, null, 1));
  console.log(`${res.filter((r) => r.ok).length}/${res.length}`);
  process.exitCode = res.every((r) => r.ok) ? 0 : 1;
}
