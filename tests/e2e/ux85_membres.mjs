// UX-85 : adresses et noms du tableau des membres (et des invitations) lisibles à toutes les largeurs, sans coupure
// caractère par caractère, sans perte ni troncature. Organisation synthétique (adresses longues, noms composés, Unicode,
// 72 membres + 8 invitations en attente) sur le serveur QA isolé.
// Deux organisations : une grande (plusieurs administrateurs) et une petite à administrateur unique (la note « dernier
// administrateur » élargit la colonne Rôle : c'est la situation qui réduisait la colonne Adresse à 1 caractère).
//   node tests/e2e/ux85_membres.mjs <port> <creds.json> <org_id[,org_id…]> <rapport.json> <dossier-captures>
import { readFileSync } from "node:fs";
import { launch, save, sleep } from "./cdp.mjs";

const [PORT, CREDS, ORGS, OUT, DIR] = process.argv.slice(2);
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const S = "recette-l10-supermarche-2";
const res = [];
const ok = (id, label, pass, detail = "") => {
  res.push({ id, label, ok: !!pass, detail: String(detail).slice(0, 300) });
  console.log(`${pass ? "OK" : "KO"} ${id} ${label}${detail !== "" ? " — " + String(detail).slice(0, 300) : ""}`);
};

// Mesures dans la page : lignes rendues de chaque cellule (rectangles du texte), largeur, texte complet.
const MEASURE = `(() => {
  const lines = (el) => { const r = document.createRange(); r.selectNodeContents(el);
    const ys = new Set([...r.getClientRects()].filter((x) => x.width > 0).map((x) => Math.round(x.top))); return Math.max(1, ys.size); };
  const cells = (sel) => [...document.querySelectorAll(sel)].map((el) => {
    const own = el.cloneNode(true); own.querySelectorAll('.badge,.adm-note,.sr-only').forEach((n) => n.remove());
    const text = own.textContent.trim();
    const node = el.firstChild && el.firstChild.nodeType === 3 && !el.querySelector('wbr') ? el : el;
    return { text, len: [...text].length, lines: lines(node), w: Math.round(el.getBoundingClientRect().width) };
  });
  const wraps = ['#mb-rows', '#iv-list tbody'].map((q) => document.querySelector(q)?.closest('.table-wrap')).filter(Boolean);
  return { sw: document.documentElement.scrollWidth, iw: window.innerWidth,
    hidden: wraps.map((w) => w.scrollWidth - w.clientWidth).filter((d) => d > 1),
    mails: cells('#mb-rows td[data-label="Adresse"]'), names: cells('#mb-rows th[data-label="Nom"]'),
    inv: cells('#iv-list th[data-label="Adresse"]'),
    buttons: [...document.querySelectorAll('#mb-rows [data-role-of]')].length };
})()`;

const CONFIGS = [];
for (const theme of ["light", "dark"]) for (const w of [320, 375, 390, 768, 1366, 1920]) CONFIGS.push({ w, h: 900, scale: 1, theme, label: `${w} px ${theme === "light" ? "clair" : "sombre"}` });
CONFIGS.push({ w: 640, h: 400, scale: 2, theme: "light", label: "zoom 200 % (1 280 px)" });
CONFIGS.push({ w: 320, h: 200, scale: 4, theme: "light", label: "zoom 400 % (1 280 px)" });

const B = await launch(9486);
const t = await B.open();
const expected = {};
try {
  let theme = null;
  for (const c0 of CONFIGS) for (const [n, ORG] of ORGS.split(",").entries()) {
    const c = { ...c0, label: `${c0.label} org ${n + 1}` };
    await t.size(c.w, c.h, c.scale);
    if (c.theme !== theme) { await t.login(base, creds.a, { theme: c.theme, mode: "expert" }); theme = c.theme; }
    await t.view(base, S, "admin", `?tab=membres&org=${ORG}`);
    await t.waitFor("document.querySelectorAll('#mb-rows td[data-label=Adresse]').length > 2 && !!document.querySelector('#iv-list')", 20000);
    await sleep(500);
    const m = await t.eval(MEASURE);
    expected[ORG] ??= m.mails.map((x) => x.text);
    const stacked = c.w <= 640;
    // Critère : une adresse n'est jamais coupée caractère par caractère. Moyenne de caractères par ligne ≥ 10
    // (ou adresse entière sur une ligne) ; en disposition empilée, la ligne prend toute la largeur.
    const perLine = (x) => x.len / x.lines;
    const badMail = m.mails.filter((x) => x.lines > 1 && perLine(x) < 10);
    const badName = m.names.filter((x) => x.lines > 1 && perLine(x) < 6);
    const badInv = m.inv.filter((x) => x.lines > 1 && perLine(x) < 10);
    const worst = m.mails.reduce((a, x) => Math.min(a, perLine(x)), Infinity);
    ok(`M-${c.label}`, `${c.label} : adresses lisibles (pire ${worst.toFixed(1)} car./ligne), noms et invitations`,
      m.mails.length > 2 && m.names.length === m.mails.length && !badMail.length && !badName.length && !badInv.length,
      badMail.concat(badName, badInv).slice(0, 2).map((x) => `${x.text} : ${x.lines} lignes, ${x.w} px`).join(" | ") || `${m.mails.length} adresses, ${m.inv.length} invitations${stacked ? ", empilé" : ""}`);
    ok(`T-${c.label}`, `${c.label} : adresses complètes et identiques, aucun débordement horizontal (page et tableaux)`,
      JSON.stringify(m.mails.map((x) => x.text)) === JSON.stringify(expected[ORG]) && m.sw <= m.iw + 1 && !m.hidden.length,
      `page ${m.sw} / ${m.iw} px ; tableaux débordant de leur conteneur : ${m.hidden.length ? m.hidden.join(", ") + " px" : "aucun"}`);
    if (c0.label === "1366 px clair" || n === 1 && ["390 px sombre", "320 px clair", "zoom 400 % (1 280 px)", "1920 px sombre", "768 px clair"].includes(c0.label)) {
      await t.eval("(document.querySelector('#mb-h').scrollIntoView({ block: 'start' }), true)");
      await sleep(250);
      await t.shot(DIR, `ux85-${c.label.replace(/[^0-9a-z]+/gi, "-").replace(/-+$/, "")}`);
    }
  }
  // Clavier : chaque action est atteignable et porte le nom du membre (le nom complet reste annoncé).
  await t.size(1366, 900, 1);
  await t.view(base, S, "admin", `?tab=membres&org=${ORGS.split(",")[0]}`);
  await t.waitFor("document.querySelectorAll('#mb-rows tr').length > 10", 20000); await sleep(400);
  const kb = await t.eval(`(() => { const b = document.querySelector('#mb-rows [data-role-of]'); b.focus();
    const name = b.closest('tr').querySelector('th[data-label="Nom"]').textContent.replace(/vous/, '').trim();
    return { focused: document.activeElement === b, label: b.textContent.trim(), name }; })()`);
  ok("K1", "clavier : l'action « Modifier le rôle » reçoit le focus et nomme le membre", kb.focused && kb.label.includes(kb.name), kb.label);
  const search = await t.eval(`(() => { const i = document.querySelector('#mb-q'); i.value = 'angstrom'; i.dispatchEvent(new Event('input', {bubbles: true}));
    return [...document.querySelectorAll('#mb-rows td[data-label="Adresse"]')].map((e) => e.textContent); })()`);
  ok("K2", "recherche sur l'adresse : les coupures d'affichage ne gênent pas la recherche", search.length > 0 && search.every((s) => s.includes("angstrom")), `${search.length} résultats`);
} finally {
  save(OUT, { name: "ux85_membres", checks: res });
  await B.close();
}
