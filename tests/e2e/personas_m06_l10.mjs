// M06-L10-D — parcours de 7 personas sur les entreprises synthétiques A-H, pilotés par de vrais clics (barre latérale,
// liens, listes). Ce ne sont PAS des utilisateurs réels : des scripts qui suivent un chemin prévu. Les durées sont des
// temps automatiques sur un poste de développement, jamais des temps humains.
//   node tests/e2e/personas_m06_l10.mjs <port> <creds.json> <rapport.json>
// Mesures par parcours : actions (clics, choix), pages distinctes, retours, erreurs (JS, alertes), impasses (élément
// attendu absent) — expliquées (message ou état vide rédigé) ou muettes —, contexte (organisation, espace, univers,
// titre visibles sur chaque page).
import { readFileSync, writeFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [PORT, CREDS, OUT, ONLY] = process.argv.slice(2);          // ONLY : personas séparés par des virgules (facultatif)
const base = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));
const ENTREPRISES = {
  A: ["recette-l10-supermarche-2", "supermarché : ventes, référentiel, stocks"],
  B: ["recette-l02-reseau-de-40-magasins", "réseau de 40 magasins"],
  C: ["recette-l03-deux-devises", "deux devises"],
  D: ["recette-l03-historique-court", "historique court"],
  E: ["recette-l03-intermittents", "ventes intermittentes"],
  F: ["recette-l07-promotions-et-replis", "promotions et replis"],
  G: ["recette-l08-mille-references", "référentiel de 50 000 références"],
  H: ["recette-l08-premiere-utilisation", "première utilisation"],
};
const nav = (label) => ({ nav: label });
const PERSONAS = {
  dg: { titre: "Direction générale", compte: "a", pas: [nav("Synthèse"), { expect: /Période prévue|Aucune donnée|Importez|importer/i },
    nav("Analyses des ventes"), { expect: /vente/i }, nav("Prévisions"), { expect: /prévision/i }] },
  magasin: { titre: "Directeur de magasin", compte: "a", pas: [nav("Prévisions"), { click: "#view tr.click[data-s], #view [data-open-s]", quoi: "première série" },
    { expect: /prévision|série/i }, { back: true }, { expect: /prévision/i }] },
  appro: { titre: "Approvisionnement", compte: "a", pas: [nav("Produits à suivre"), { click: "#view a[href*='p=']", quoi: "première référence" },
    { expect: /stock|projection|commande/i }, nav("Suivi des décisions"), { expect: /décision/i }, nav("Fournisseurs"), { expect: /fournisseur/i }] },
  analyste: { titre: "Analyste", compte: "a", pas: [nav("Prévisions"), { select: "#view select[data-cls=family]", quoi: "première famille" },
    { expect: /sur \d/ }, nav("Fiabilité des modèles"), { expect: /fiabilit|modèle|méthode/i }] },
  donnees: { titre: "Responsable des données", compte: "a", pas: [nav("Vue d'ensemble des données"), { expect: /donnée/i },
    nav("Qualité des données"), { expect: /qualité/i }, nav("Historique et versions"), { expect: /version/i },
    nav("Importer des données"), { expect: /Déposez|import/i }] },
  admin: { titre: "Administrateur", compte: "a", pas: [{ click: "a[href*='/admin?tab=membres']", quoi: "Membres et accès" }, { expect: /membre/i },
    { click: "a[href*='/admin?tab=espaces']", quoi: "Espaces de travail" }, { expect: /espace/i },
    { click: "a[href*='/admin?tab=activite']", quoi: "Activité administrative" }, { expect: /activité|événement/i }] },
  lecteur: { titre: "Lecteur", compte: "v", pas: [nav("Synthèse"), nav("Produits à suivre"), { noWrite: true },
    nav("Référentiel produits"), { noWrite: true }, nav("Prévisions"), { noWrite: true },
    nav("Fiabilité des modèles"), { noWrite: true }, nav("Analyses des ventes"), { noWrite: true }] },
};
const READY = "!!document.querySelector('#view h1') && !document.querySelector('#view .skel') && !document.querySelector('#view [aria-busy=true]')";
// « Enregistrer cette vue » : vue d'analyse PERSONNELLE, autorisée au lecteur par le serveur (permissions.py, « read ») : exclue
const WRITE = /^(Importer|Publier|Enregistrer(?! cette vue)|Supprimer|Inviter|Déposer|Lancer|Préparer les prévisions|Réactiver|Valider)/;

const br = await launch(9487);
// boîte de dialogue du navigateur (confirm, beforeunload) : fermée automatiquement et comptée, sinon elle bloquerait
// toute évaluation ; un parcours qui dépasse 90 s est compté « bloqué » (jamais masqué) et l'onglet est rouvert
let dialogs = [];
const openTab = async () => {
  const x = await br.open();
  const prev = x.ws.onmessage;
  x.ws.onmessage = (ev) => { prev(ev); const m = JSON.parse(ev.data);
    if (m.method === "Page.javascriptDialogOpening") { dialogs.push(m.params.message?.slice(0, 120)); x.send("Page.handleJavaScriptDialog", { accept: false }); } };
  await x.size(1366, 900);
  return x;
};
let t = await openTab();
const out = { note: "parcours automatiques ; personas ≠ utilisateurs réels ; durées automatiques ≠ temps humains", runs: [] };
try {
  await t.size(1366, 900);
  for (const [pid, P] of Object.entries(PERSONAS).filter(([k]) => !ONLY || ONLY.split(",").includes(k))) {
    await t.login(base, creds[P.compte], { theme: "light", mode: "simple" });
    const spaces = await t.eval("fetch('/api/spaces').then((r) => r.json()).then((x) => (x.spaces || x).map((s) => s.id || s.slug))");
    for (const [eid, [space, label]] of Object.entries(ENTREPRISES)) {
      const run = { persona: pid, titre: P.titre, entreprise: eid, espace: label, actions: 0, pages: 0, retours: 0, erreurs: [], impasses: [], contexte_ko: [] };
      if (!spaces.includes(space)) { run.hors_portee = true; out.runs.push(run); continue; }
      const errs0 = t.errors.length, seen = new Set(), t0 = Date.now();
      dialogs = [];
      const body = async () => {
      await t.view(base, space, "dashboard");
      const page = async (why) => {
        const ok = await t.waitFor(READY, 20000);
        if (!ok) { run.impasses.push({ pas: why, motif: "page non prête en 20 s", expliquee: false }); return false; }
        await sleep(250);
        const h = await t.eval("location.hash.split('&r=')[0]");
        if (!seen.has(h)) { seen.add(h); run.pages += 1; }
        const ctx = await t.eval("({ org: !!document.querySelector('.crumb-org')?.innerText.trim(), espace: !!document.querySelector('#space-btn')?.innerText.trim(), titre: !!document.querySelector('#view h1')?.innerText.trim() })");
        if (!ctx.org || !ctx.espace || !ctx.titre) run.contexte_ko.push({ pas: why, ...ctx });
        const al = await t.eval("[...document.querySelectorAll('#view [role=alert]')].map((x) => x.innerText.replace(/\\s+/g, ' ').slice(0, 120))");
        for (const a of al) run.erreurs.push({ pas: why, alerte: a });
        return true;
      };
      const explained = () => t.eval("(() => { const v = document.querySelector('#view'); return !!v.querySelector('.empty, [role=alert], [role=status], .banner, .stepper, .cls-scope') && v.innerText.trim().length > 40; })()");
      await page("ouverture");
      for (const s of P.pas) {
        if (s.nav) {
          const ok = await t.eval(`(() => { const a = [...document.querySelectorAll('#sidebar .nav-link')].find((x) => x.innerText.trim() === ${JSON.stringify(s.nav)}); if (!a) return false; a.click(); return true; })()`);
          if (!ok) { run.impasses.push({ pas: s.nav, motif: "entrée absente de la navigation", expliquee: false }); continue; }
          run.actions += 1; await sleep(150); await page(s.nav);
        } else if (s.click) {
          const ok = await t.click(s.click);
          if (!ok) { run.impasses.push({ pas: s.quoi, motif: "lien absent", expliquee: await explained() }); continue; }
          run.actions += 1; await sleep(150); await page(s.quoi);
        } else if (s.select) {
          const v = await t.eval(`(() => { const x = document.querySelector(${JSON.stringify(s.select)}); if (!x) return null; const o = [...x.options].find((o) => o.value); if (!o) return null; x.value = o.value; x.dispatchEvent(new Event('change', { bubbles: true })); return o.value; })()`);
          if (v === null) { run.impasses.push({ pas: s.quoi, motif: "filtre absent", expliquee: await explained() }); continue; }
          run.actions += 1; await sleep(150); await page(s.quoi);
        } else if (s.back) {
          await t.history(-1); run.retours += 1; await page("retour");
        } else if (s.expect) {
          const txt = await t.text();
          if (!s.expect.test(txt)) run.impasses.push({ pas: String(s.expect), motif: "contenu attendu absent", expliquee: await explained() });
        } else if (s.noWrite) {
          const w = await t.eval(`[...document.querySelectorAll('#view button:not([disabled]), #view a.btn')].map((b) => b.innerText.trim()).filter((x) => ${WRITE}.test(x))`);
          if (w.length) run.erreurs.push({ pas: "lecteur", action_ecriture_visible: w.slice(0, 5) });
        }
      }
      };
      let timer;
      const blocked = await Promise.race([body().then(() => false), new Promise((r) => { timer = setTimeout(() => r(true), 90000); })]);
      clearTimeout(timer);
      if (dialogs.length) run.erreurs.push({ pas: "dialogue", dialogues: dialogs.slice() });
      run.erreurs_js = t.errors.slice(errs0);
      if (blocked) {
        run.impasses.push({ pas: "parcours", motif: "parcours bloqué (90 s sans fin)", expliquee: false });
        try { await t.close(); } catch { /* onglet figé */ }
        t = await openTab();
        await t.login(base, creds[P.compte], { theme: "light", mode: "simple" });
      }
      run.duree_automatique_ms = Date.now() - t0;
      out.runs.push(run);
      console.log(`${pid}/${eid} actions ${run.actions} pages ${run.pages} retours ${run.retours} erreurs ${run.erreurs.length + run.erreurs_js.length} impasses ${run.impasses.length} (muettes ${run.impasses.filter((i) => !i.expliquee).length}) contexte_ko ${run.contexte_ko.length}`);
    }
  }
} catch (e) {
  out.invalid = String(e?.stack || e).slice(0, 400);
} finally {
  const r = out.runs.filter((x) => !x.hors_portee);
  out.synthese = { parcours: r.length, hors_portee: out.runs.length - r.length,
    impasses: r.reduce((a, x) => a + x.impasses.length, 0), impasses_muettes: r.reduce((a, x) => a + x.impasses.filter((i) => !i.expliquee).length, 0),
    erreurs_js: r.reduce((a, x) => a + (x.erreurs_js?.length || 0), 0), alertes: r.reduce((a, x) => a + x.erreurs.length, 0),
    contexte_ko: r.reduce((a, x) => a + x.contexte_ko.length, 0) };
  writeFileSync(OUT, JSON.stringify(out, null, 1));
  console.log(JSON.stringify(out.synthese), out.invalid || "");
  await t.close(); await br.close();
}
