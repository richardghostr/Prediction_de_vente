// Recette navigateur M06-L09 : administration par l'interface, sur le serveur QA isolé (comptes synthétiques).
// Deux navigateurs distincts (administrateur ; membre invité, deux onglets). Aucun message envoyé ; le lien
// d'invitation est lu dans la page puis oublié : il n'est ni affiché dans la console ni écrit dans le rapport.
//   node tests/e2e/recette_m06_l09.mjs <port> <creds.json> <rapport.json> [tag]
import { readFileSync, writeFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, OUT, TAG = "u1"] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l08-centre-de-donnees";
const ORG_A = "Synthetic L03 Org A";
const email = `l09-ui-${TAG}-${Date.now().toString(36)}@example.invalid`;
const pw = `phrase synthétique ${TAG} ${Math.random().toString(36).slice(2, 10)}`;
const NAME = `Membre UI ${TAG}`;
const res = [];
const ok = (id, label, pass, detail = "") => { res.push({ id, label, ok: !!pass, detail: String(detail).slice(0, 240) }); console.log(`${pass ? "OK" : "KO"} ${id} ${label}${detail !== "" ? " — " + String(detail).slice(0, 140) : ""}`); };
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel')";

async function admin(t, tab) { await t.view(base, S, "admin", `?tab=${tab}`); await t.waitFor(READY, 20000); await sleep(700); }
async function memberRow(t) { return t.eval(`(() => { const r = [...document.querySelectorAll('#mb-rows tr')].find((x) => x.innerText.includes(${JSON.stringify(email)})); return r ? r.innerText : ""; })()`); }
async function openDialog(t, kind) {
  return t.eval(`(() => { const r = [...document.querySelectorAll('#mb-rows tr')].find((x) => x.innerText.includes(${JSON.stringify(email)}));
    const b = r && r.querySelector('[data-${kind}-of]'); if (!b) return false; b.click(); return true; })()`);
}

const A = await launch(9481), M = await launch(9482);
const ta = await A.open(), tm = await M.open();
let tm2 = null;
try {
  await ta.size(1366, 900); await tm.size(1366, 900);
  await ta.login(base, creds.a);
  // B1 invitation par l'interface
  await admin(ta, "membres");
  await ta.eval(`(() => { const f = document.querySelector('#iv-f'); f.email.value = ${JSON.stringify(email)}; f.role.value = 'analyst';
    f.email.dispatchEvent(new Event('input', {bubbles: true})); return true; })()`);
  const recap = await ta.text("#iv-recap");
  await ta.eval("document.querySelector('#iv-f').requestSubmit(), true");
  await ta.waitFor("!!document.querySelector('#iv-url')", 15000);
  const link = await ta.eval("document.querySelector('#iv-url').value");
  const notice = await ta.text("#iv-out");
  ok("B1", "invitation créée par l'interface : récapitulatif, lien unique, aucun envoi annoncé",
    recap.includes(ORG_A) && recap.includes("Analyste") && /aucun message/i.test(notice) && link.includes("#invite="), recap);
  await sleep(600);
  const invRow = await ta.eval(`[...document.querySelectorAll('#iv-list tr')].find((r) => r.innerText.includes(${JSON.stringify(email)}))?.innerText || ""`);
  ok("B2", "invitation listée « En attente », sans lien ni jeton", invRow.includes("En attente") && !invRow.includes("invite="), invRow.replace(/\s+/g, " "));
  // B3 acceptation dans un autre navigateur
  await tm.goto(link);
  await tm.waitFor("!!document.querySelector('#auth-form [name=display_name]')", 15000);
  await tm.eval(`(() => { const f = document.querySelector('#auth-form'); const set = (n, v) => { const i = f.querySelector('[name=' + n + ']'); i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); };
    set('display_name', ${JSON.stringify(NAME)}); set('password', ${JSON.stringify(pw)}); f.requestSubmit(); return true; })()`);
  const inApp = await tm.waitFor("!document.querySelector('#auth-form') && !!document.querySelector('#view')", 20000);
  ok("B3", "acceptation par le lien dans un autre navigateur, session ouverte", inApp, await tm.hash());
  const memberCred = { email, password: pw };
  await tm.view(base, S, "account", "?tab=profil"); await tm.waitFor(READY, 20000); await sleep(500);
  const prof = await tm.text();
  const adminNav = await tm.eval("!!document.querySelector('#nav-u-admin')");
  ok("B4", "profil du membre : rôle Analyste dans l'organisation A ; aucun menu d'administration", prof.includes("Analyste") && prof.includes(ORG_A) && !adminNav);
  await tm.view(base, S, "admin", "?tab=membres"); await tm.waitFor("!!document.querySelector('#view h1')", 20000); await sleep(800);
  const denied = await tm.text();
  ok("B5", "adresse d'administration forcée : refus expliqué, aucune liste de membres", /réservée aux administrateurs/.test(denied) && !(await tm.eval("!!document.querySelector('#mb-rows')")));
  // deux onglets du membre
  tm2 = await M.open(); await tm2.size(1366, 900);
  await tm2.view(base, S, "dashboard"); await tm2.waitFor("!!document.querySelector('#view') && document.querySelector('#view').innerText.length > 50", 20000);
  // B7 changement de rôle avec récapitulatif
  await admin(ta, "membres");
  await openDialog(ta, "role");
  await ta.waitFor("!!document.querySelector('#rl-f')", 8000);
  await ta.eval("(() => { const s = document.querySelector('#rl-f select[name=role]'); s.value = 'viewer'; s.dispatchEvent(new Event('change')); return true; })()");
  const rec = await ta.text("#rl-recap");
  const expected = `${NAME} passera du rôle Analyste au rôle Lecteur dans l'organisation « ${ORG_A} ».`;
  const focusIn = await ta.eval("document.querySelector('.modal').contains(document.activeElement)");
  await ta.eval("document.querySelector('#rl-f').requestSubmit(), true");
  await ta.waitFor("!document.querySelector('#rl-f')", 10000); await sleep(1200);
  const row = await memberRow(ta);
  ok("B7", "changement de rôle : phrase exacte, conséquences, focus dans la fenêtre, rôle appliqué",
    rec.includes(expected) && /Ne pourra plus/.test(rec) && /sessions ouvertes seront fermées/.test(rec) && focusIn && row.includes("Lecteur"), rec.split("\n")[0]);
  // B8 la session du membre est fermée : chaque onglet l'apprend à sa prochaine requête (401 → purge, UX-32)
  const before2 = await tm2.eval("(document.querySelector('#view')?.innerText || '').length");
  for (const t of [tm, tm2]) await t.eval("location.hash = '#/" + S + "/account?tab=profil', true");
  const t1 = await tm.waitFor("!!document.querySelector('#auth-form')", 15000);
  const t2 = await tm2.waitFor("!!document.querySelector('#auth-form') && (document.querySelector('#view')?.innerText || '').trim() === ''", 15000);
  ok("B8", "session du membre fermée : à la requête suivante, écran de connexion et page purgée dans les deux onglets (UX-32)", t1 && t2 && before2 > 50, JSON.stringify({ t1, t2, before2 }));
  // B9 nouvelle connexion : nouveaux droits
  await tm.login(base, memberCred);
  await tm.view(base, S, "account", "?tab=droits"); await tm.waitFor(READY, 20000); await sleep(600);
  ok("B9", "nouvelle connexion : « Votre rôle : Lecteur »", (await tm.text()).includes("Votre rôle : Lecteur"));
  // B10 ancien formulaire : le membre a changé entre-temps
  await admin(ta, "membres");
  await openDialog(ta, "role");
  await ta.waitFor("!!document.querySelector('#rl-f')", 8000);
  await ta.eval(`(async () => { const csrf = decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '');
    const org = ${JSON.stringify(creds.a.org)}; const l = await (await fetch('/api/security/organizations/' + org + '/members')).json();
    const m = l.members.find((x) => x.email === ${JSON.stringify(email)});
    await fetch('/api/security/organizations/' + org + '/members/' + m.id, { method: 'PATCH', headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf }, body: JSON.stringify({ role: 'analyst' }) });
    return true; })()`);
  await sleep(500);
  await ta.eval("(() => { const s = document.querySelector('#rl-f select[name=role]'); s.value = 'org_admin'; s.dispatchEvent(new Event('change')); document.querySelector('#rl-f').requestSubmit(); return true; })()");
  await sleep(1500);
  const stale = await ta.text("#rl-recap");
  await ta.eval("document.querySelector('[data-close]')?.click(), true"); await sleep(1000);
  const afterStale = await memberRow(ta);
  ok("B10", "ancien formulaire : modification faite ailleurs détectée, rien n'est envoyé", /modifié ou retiré entre-temps/.test(stale) && afterStale.includes("Analyste") && !afterStale.includes("Administrateur"), afterStale.replace(/\s+/g, " "));
  // B11 dernier administrateur (soi-même)
  await ta.eval(`(() => { const r = [...document.querySelectorAll('#mb-rows tr')].find((x) => x.querySelector('.badge.accent')); r.querySelector('[data-role-of]').click(); return true; })()`);
  await ta.waitFor("!!document.querySelector('#rl-f')", 8000);
  const last = await ta.eval("({ t: document.querySelector('#rl-recap').innerText, d: document.querySelector('#rl-f button[type=submit]').disabled })");
  await ta.eval("document.querySelector('[data-close]').click(), true"); await sleep(600);
  ok("B11", "dernier administrateur : changement signalé refusé, bouton indisponible (le serveur refuse aussi : 409)", /dernier administrateur/.test(last.t) && last.d);
  // B12 retrait d'accès
  await openDialog(ta, "remove");
  await ta.waitFor("!!document.querySelector('#rm-go')", 8000); await sleep(200);
  const rmFocus = await ta.eval("document.activeElement?.hasAttribute('data-close')");
  const rmText = await ta.eval("document.querySelector('.modal').innerText");
  await ta.click("#rm-go"); await sleep(1800);
  ok("B12", "retrait : cible nommée, conséquences, focus sur « Annuler », membre retiré",
    rmFocus && rmText.includes(`Retirer l'accès de ${NAME}`) && /n'est pas supprimé/.test(rmText) && !(await memberRow(ta)), rmText.split("\n")[0]);
  // B13 le membre n'a plus rien
  await tm.eval("location.hash = '#/" + S + "/sales', true"); await sleep(2500);
  const gone = await tm.waitFor("!!document.querySelector('#auth-form')", 15000);
  await tm.login(base, memberCred).catch(() => {});
  await sleep(1500);
  const noSpace = await tm.eval("document.body.innerText");
  ok("B13", "après retrait : session fermée, puis « Aucun espace disponible » à la reconnexion", gone && /Aucun espace disponible/.test(noSpace));
  // B14 déconnexion puis retour arrière : aucune donnée restaurée
  await ta.view(base, S, "sales"); await ta.waitFor("!!document.querySelector('#view h1')", 20000); await sleep(800);
  await ta.click(".ident-out"); await ta.waitFor("!!document.querySelector('#auth-form')", 15000);
  const spaceKey = await ta.eval("localStorage.getItem('horizon.space')");
  await ta.history(-1); await sleep(1500);
  const back = await ta.eval("({ form: !!document.querySelector('#auth-form'), view: (document.querySelector('#view')?.innerText || '').length })");
  ok("B14", "déconnexion : dernier espace oublié ; le retour arrière ne réaffiche aucune donnée", spaceKey === null && back.form && back.view === 0, JSON.stringify(back));
  // B15 changement rapide d'organisation dans l'administration (réponse tardive ignorée)
  await ta.login(base, creds.a);
  await admin(ta, "organisation");
  const orgs = await ta.eval("[...document.querySelectorAll('#adm-org option')].map((o) => [o.value, o.textContent])");
  const other = orgs.find(([, n]) => n !== ORG_A);
  await ta.eval(`(() => { const s = document.querySelector('#adm-org'); s.value = ${JSON.stringify(other[0])}; s.dispatchEvent(new Event('change')); return true; })()`);
  await sleep(60);
  await ta.eval(`(() => { const s = document.querySelector('#adm-org'); if (s) { s.value = ${JSON.stringify(orgs.find(([, n]) => n === ORG_A)[0])}; s.dispatchEvent(new Event('change')); } return true; })()`);
  await ta.waitFor("!!document.querySelector('#og-h')", 15000); await sleep(1500);
  const shown = await ta.eval("({ h: document.querySelector('#og-h').innerText, lead: document.querySelector('.page-head p').innerText, sel: document.querySelector('#adm-org option:checked').textContent })");
  ok("B15", "changement rapide d'organisation : seule la dernière choisie est affichée", shown.h === ORG_A && shown.lead.includes(ORG_A) && shown.sel === ORG_A, JSON.stringify(shown));
  // B16 préférences : thème sombre conservé au rechargement, « système » efface la préférence
  await ta.view(base, S, "account", "?tab=preferences"); await ta.waitFor("!!document.querySelector('#prefs')", 15000);
  await ta.eval("(() => { const r = document.querySelector('input[name=theme][value=dark]'); r.checked = true; r.dispatchEvent(new Event('change', {bubbles: true})); return true; })()");
  await ta.goto(`${base}/#/${S}/account?tab=preferences`); await ta.waitFor("!!document.querySelector('#prefs')", 15000);
  const dark = await ta.eval("document.documentElement.dataset.theme");
  await ta.eval("(() => { const r = document.querySelector('input[name=theme][value=system]'); r.checked = true; r.dispatchEvent(new Event('change', {bubbles: true})); return true; })()");
  const sys = await ta.eval("({ attr: document.documentElement.dataset.theme || null, stored: localStorage.getItem('horizon.theme') })");
  ok("B16", "préférences : thème sombre conservé au rechargement ; « système » retire la préférence", dark === "dark" && sys.attr === null && sys.stored === null, JSON.stringify(sys));
  // B17 stockage du navigateur : aucune donnée commerciale ni secret
  for (const v of ["dashboard", "sales", "forecasts", "stocks"]) { await ta.view(base, S, v); await sleep(1500); }
  const storage = await ta.eval(`(() => { const out = {}; for (const s of [localStorage, sessionStorage]) for (let i = 0; i < s.length; i++) { const k = s.key(i); out[k] = (s.getItem(k) || '').slice(0, 200); } return out; })()`);
  const keys = Object.keys(storage);
  const allowed = /^horizon\.(theme|mode|space|horizon|single_keys|recent\..+|stkReturn|fcView.*|view\..+)$|^horizon-session/;
  const suspicious = Object.entries(storage).filter(([k, v]) => !allowed.test(k) || /password|token|csrf|session_hash/i.test(v) || v.length > 190);
  ok("B17", "stockage du navigateur : préférences et contexte seulement, aucun secret ni donnée commerciale", suspicious.length === 0, JSON.stringify(keys));
  // B19 P-14 (correction L08) : fiche produit → saisie d'un relevé → retour, contexte conservé, aucun recalcul automatique
  const SP = "recette-l10-supermarche-2";
  await ta.view(base, SP, "stocks", `?tab=produits&sort=produit&p=${encodeURIComponent("M1|YAOURT")}`);
  await ta.waitFor("!!document.querySelector('[data-entry-link]')", 20000); await sleep(500);
  const sheetHash = await ta.hash();
  const setBefore = await ta.eval(`fetch('/api/spaces/${SP}/inventory/recommendations').then((r) => r.json()).then((d) => d.set?.set_id || null)`);
  await ta.click("[data-entry-link]");
  await ta.waitFor("!!document.querySelector('#stk-entry')", 20000); await sleep(500);
  const pre = await ta.eval("({ s: document.querySelector('#stk-entry [name=store_id]')?.value, p: document.querySelector('#stk-entry [name=product_id]')?.value, t: document.querySelector('#stk-entry [name=__table]').value, h: location.hash })");
  await ta.eval(`(() => { const f = document.querySelector('#stk-entry');
    const u = f.querySelector('[name=unit]'); if (u) { if (u.tagName === 'SELECT' && ![...u.options].some((o) => o.value === 'piece')) u.add(new Option('piece', 'piece')); u.value = 'piece'; }
    for (const el of f.querySelectorAll('[required]')) { if (el.value) continue;
      if (el.tagName === 'SELECT') el.value = [...el.options].find((o) => o.value)?.value || '';
      else if (el.type === 'date') el.value = '2025-08-23'; else el.value = '12'; }
    f.requestSubmit(); return true; })()`);
  await ta.waitFor("/Enregistrée|Déjà connue|Refusée/.test(document.querySelector('#stk-entry-out')?.innerText || '')", 15000);
  const saved = await ta.text("#stk-entry-out");
  const setAfter = await ta.eval(`fetch('/api/spaces/${SP}/inventory/recommendations').then((r) => r.json()).then((d) => d.set?.set_id || null)`);
  await ta.click("[data-back-after]"); await ta.waitFor("!!document.querySelector('[data-entry-link]')", 20000); await sleep(800);
  const backHash = await ta.hash();
  const sheet = await ta.text();
  ok("B19", "P-14 : fiche → relevé pré-rempli (M1, YAOURT) → enregistré → retour à la même fiche ; aucun nouveau calcul de recommandation",
    pre.s === "M1" && pre.p === "YAOURT" && pre.t === "stock_snapshot" && /Enregistrée|Déjà connue/.test(saved) && /périmées/.test(saved)
    && backHash === sheetHash && setBefore === setAfter && /Recommandation|recommandation/.test(sheet),
    JSON.stringify({ pre, saved: saved.slice(0, 90), same: backHash === sheetHash, setSame: setBefore === setAfter }));
  const errs = [...ta.errors, ...tm.errors, ...(tm2?.errors || [])];
  ok("B18", "aucune erreur JavaScript", errs.length === 0, JSON.stringify(errs));
} finally {
  for (const t of [ta, tm, tm2]) await t?.close();
  await A.close(); await M.close();
  const rep = { tag: TAG, resultats: res.map((r) => ({ ...r, detail: r.detail.split(email).join("<adresse synthétique>") })), bilan: `${res.filter((r) => r.ok).length}/${res.length}` };
  writeFileSync(OUT, JSON.stringify(rep, null, 2));
  console.log(rep.bilan);
}
