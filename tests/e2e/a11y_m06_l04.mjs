// Audit automatique M06-L04 (V-A11Y-01, V-RESP-01), étendu en M06-L05 (Approvisionner, 1.4.12, 1.4.13) sur l'application RÉELLE servie par un serveur isolé (données
// synthétiques). Edge ou Chrome sans interface, par CDP, sans dépendance npm.
//   node tests/e2e/a11y_m06_l04.mjs <port> <creds.json> <espace> <rapport.json> [--rapide]
//   node tests/e2e/a11y_m06_l04.mjs --negatif <rapport.json>      (page de défauts volontaires : chaque règle doit sonner)
// Noms et rôles : arbre d'accessibilité calculé par le navigateur (CDP Accessibility), jamais une inspection de cet
// arbre présentée comme un essai avec un lecteur d'écran. Aucune écriture de données métier : lecture et navigation, sauf
// M06-L09-SEC (`secAudit`) qui crée puis révoque des invitations synthétiques (`a11y-sec-…@example.invalid`, jamais
// acceptées, jamais envoyées) dans l'organisation du compte d'audit.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { launch, sleep } from "./cdp.mjs";
import { pageAuditSource, SPACING_CSS } from "./a11y_rules.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const NEG = argv[0] === "--negatif";
const QUICK = argv.includes("--rapide");
const WARN_RULES = new Set(["tronque"]);                   // signalés, non bloquants
const INTERACTIVE = new Set(["button", "link", "textbox", "searchbox", "combobox", "checkbox", "radio", "switch",
  "menuitem", "menuitemcheckbox", "menuitemradio", "tab", "spinbutton", "slider", "listbox", "option", "treeitem"]);
const WIDTHS = QUICK ? [320, 390, 768, 1366, 1920] : [320, 360, 375, 390, 412, 414, 768, 1024, 1280, 1366, 1440, 1920];   // 414 : M06-L10

const findings = [];
const seen = new Set();
const record = (ctx, f) => {
  const key = `${f.rule}|${ctx.page}|${f.where}`;
  if (seen.has(key)) return;
  seen.add(key);
  findings.push({ ...f, page: ctx.page, config: ctx.config, level: WARN_RULES.has(f.rule) ? "avertissement" : "erreur" });
};
const checks = [];
const check = (id, ok, detail = "") => { checks.push({ id, ok: !!ok, detail: String(detail).slice(0, 300) }); console.log(`${ok ? "OK " : "KO "} ${id}${detail ? " — " + String(detail).slice(0, 160) : ""}`); };

// ------------------------------------------------------------------ primitives
async function audit(t, ctx, opts = {}) {
  const r = await t.eval(`(${pageAuditSource})(${JSON.stringify(opts)})`);
  for (const f of r.findings) record(ctx, f);
  for (const f of await axAudit(t)) record(ctx, f);
  return r;
}

/** Noms accessibles calculés par le navigateur : élément interactif ou tableau sans nom. */
async function axAudit(t) {
  const out = [];
  await t.send("Accessibility.enable");
  const { nodes } = await t.send("Accessibility.getFullAXTree");
  for (const n of nodes) {
    if (n.ignored) continue;
    const role = n.role?.value, name = (n.name?.value || "").trim();
    const isTable = role === "table" || role === "grid";
    if ((!INTERACTIVE.has(role) && !isTable) || name) continue;
    if (role === "option" || role === "listbox") continue;            // options natives : nom = valeur affichée
    let html = "";
    try {
      const { object } = await t.send("DOM.resolveNode", { backendNodeId: n.backendDOMNodeId });
      const res = await t.send("Runtime.callFunctionOn", { objectId: object.objectId, returnByValue: true,
        functionDeclaration: "function () { const r = this.getBoundingClientRect(); return (r.width > 0 && r.height > 0 ? '' : 'HIDDEN ') + this.outerHTML.slice(0, 110); }" });
      html = res.result.value || "";
    } catch { /* nœud détaché */ }
    if (html.startsWith("HIDDEN ")) continue;
    out.push({ rule: isTable ? "tableau-nom" : "nom-accessible", detail: `rôle ${role} sans nom`, where: html.replace(/\s+/g, " ") });
  }
  return out;
}

/** Parcours au clavier : focus visible, jamais perdu, jamais entièrement masqué par un élément fixe. */
async function focusWalk(t, ctx, steps = 40) {
  await t.eval("(document.activeElement && document.activeElement.blur(), window.scrollTo(0, 0), true)");
  let reached = 0;
  const visitedSet = new Set();
  for (let i = 0; i < steps; i++) {
    await tab(t);
    const s = await t.eval(`(() => {
      const ae = document.activeElement;
      if (!ae || ae === document.body || ae === document.documentElement) return { lost: true };
      const cs = getComputedStyle(ae);
      const ring = (cs.outlineStyle !== "none" && parseFloat(cs.outlineWidth) >= 1) || (cs.boxShadow && cs.boxShadow !== "none");
      const r = ae.getBoundingClientRect();
      const cx = Math.min(Math.max(r.left + r.width / 2, 0), innerWidth - 1), cy = Math.min(Math.max(r.top + r.height / 2, 0), innerHeight - 1);
      const hit = document.elementFromPoint(cx, cy);
      const covered = hit && !(ae === hit || ae.contains(hit) || hit.contains(ae) || hit.closest("label")?.contains(ae));
      const tag = ae.tagName.toLowerCase() + (ae.id ? "#" + ae.id : "") + " « " + (ae.getAttribute("aria-label") || ae.textContent || "").replace(/\\s+/g, " ").trim().slice(0, 30) + " »";
      return { ring, covered: !!covered, tag, by: covered ? hit.tagName.toLowerCase() + "." + String(hit.className).split(" ")[0] : "" };
    })()`);
    if (s.lost) { if (i > 0) break; continue; }
    if (visitedSet.has(s.tag)) break;                                        // tour complet
    visitedSet.add(s.tag); reached++;
    if (!s.ring) record(ctx, { rule: "focus-invisible", detail: "aucun contour ni ombre au focus clavier", where: s.tag });
    if (s.covered) record(ctx, { rule: "focus-masque", detail: `centre couvert par ${s.by}`, where: s.tag });
  }
  return reached;
}
const tab = (t, shift = false) => t.key("Tab", "Tab", { vk: 9, modifiers: shift ? 8 : 0 });
const esc = (t) => t.key("Escape", "Escape", { vk: 27 });

// ------------------------------------------------------------------ contrôles négatifs
async function negative(reportPath) {
  const br = await launch(9411);
  const t = await br.open();
  try {
    await t.size(1366, 768);
    await t.send("Page.navigate", { url: pathToFileURL(join(HERE, "fixtures", "a11y_defauts.html")).href });
    await sleep(800);
    const ctx = { page: "defauts", config: "1366" };
    await audit(t, ctx, { fixture: true });
    await focusWalk(t, ctx, 12);
    const got = (rule, id) => findings.some((f) => f.rule === rule && (!id || f.where.includes(id)));
    const expect = [["nom-accessible", "d-nom"], ["nom-accessible", "d-champ"], ["contraste", "d-contraste"], ["cible", "d-cible"],
      ["tableau-nom", "d-tableau"], ["tableau-entetes", "d-tableau"], ["graphique-nom", "d-graphique"], ["graphique-alternative", "d-graphique"],
      ["focus-invisible", "d-focus"], ["tronque", "d-coupe"], ["debordement", ""], ["titres", "d-titre"]];
    // 1.4.12 : même page avec l'espacement augmenté
    await t.eval(`(() => { const s = document.createElement("style"); s.textContent = ${JSON.stringify(SPACING_CSS)}; document.head.appendChild(s); return true; })()`);
    await audit(t, { page: "defauts", config: "1366 espacement" }, { fixture: true, spacing: true });
    expect.push(["espacement-texte", "d-espacement"]);
    for (const [rule, id] of expect) check(`négatif : « ${rule} » détecte ${id || "la page"}`, got(rule, id));
  } finally { await t.close(); await br.close(); }
  save(reportPath, { negatif: true });
}

// ------------------------------------------------------------------ audit de l'application
async function app(port, credsPath, space, reportPath) {
  const base = `http://127.0.0.1:${port}`;
  const creds = JSON.parse(readFileSync(credsPath, "utf8"));
  const br = await launch(9412);
  const t = await br.open();
  const t0 = Date.now();
  let configs = 0;
  const route = async (v, q = "") => {
    await t.eval(`(location.hash = ${JSON.stringify(`#/${encodeURIComponent(space)}/${v}${q}`)}, true)`);
    await sleep(150);
    await t.settled(20000);
    await t.waitFor("!document.querySelector('#view [aria-busy=true], #view .skel')", 8000);
    await sleep(350);
  };
  try {
    // 1. Connexion (déconnecté) : clair et sombre, trois largeurs
    for (const theme of ["light", "dark"]) {
      for (const w of [320, 390, 1366]) {
        await t.size(w, w < 800 ? 844 : 768);
        await t.goto(`${base}/`);
        await t.eval(`(localStorage.setItem("horizon.theme", "${theme}"), true)`);
        await t.goto(`${base}/`);
        await t.waitFor("!!document.querySelector('#auth-form')");
        await sleep(300);
        await audit(t, { page: "connexion", config: `${w} ${theme}` }, { mobile: w < 600 }); configs++;
      }
    }
    await focusWalk(t, { page: "connexion", config: "1366 clavier" }, 10);

    // 2. Pages de l'application
    const PAGES = [["dashboard", ""], ["forecasts", ""], ["events", ""], ["models", ""], ["data", ""], ["fill", ""],
      ["stocks", "?tab=apercu"], ["stocks", "?tab=produits"], ["stocks", "?tab=suivi"], ["stocks", "?tab=fournisseurs"],
      ["stocks", "?tab=preparation"], ["stocks", "?tab=imports"], ["stocks", FICHE],
      ["sales", ""], ["sales", "?tab=product&dim=series"], ["sales", "?tab=views"],   // M06-L06
      // M06-L07 : univers Prévoir (horizon long non évalué, préparation, fiche prévisionnelle)
      ["forecasts", "?h=28"], ["models", "?tab=preparer"], ["forecasts", FC_FICHE],
      // M06-L08 : centre de données (5 accès) et formulaire d'inventaire groupé
      ["data", "?tab=apercu"], ["data", "?tab=importer"], ["data", "?tab=qualite"], ["data", "?tab=historique"],
      ["stocks", "?tab=preparation&form=stock_snapshot"],
      // M06-L09 : Mon compte et Administration
      ["account", "?tab=profil"], ["account", "?tab=preferences"], ["account", "?tab=securite"], ["account", "?tab=droits"],
      ["admin", "?tab=organisation"], ["admin", "?tab=membres"], ["admin", "?tab=espaces"], ["admin", "?tab=parametres"],
      ["admin", "?tab=activite"],
      // M06-L09-BIS : référentiel produits (liste, non classés, fiche, import, historique) et analyses par classification
      ["catalog", ""], ["catalog", "?st=unclassified"], ["catalog", "?code=LAIT-001"], ["catalog", "?tab=importer"],
      ["catalog", "?tab=historique"], ["sales", "?tab=classif"], ["sales", "?tab=classif&dim=family"],
      // M06-L10-F : filtres par classification (« Non classé » existe dans tout espace)
      ["forecasts", "?family=__non_classe__"], ["stocks", "?tab=produits&family=__non_classe__"]];
    const MODES = [["light", "simple", 1366], ["dark", "expert", 1366]];
    for (const [theme, mode, w] of MODES) {
      await t.size(w, 768);
      await t.login(base, creds.a, { theme, mode });
      await t.view(base, space, "dashboard");
      for (const [v, q] of PAGES) {
        await route(v, q);
        await audit(t, { page: `${v}${q}`, config: `${w} ${theme} ${mode}` }); configs++;
        if (theme === "light") await focusWalk(t, { page: `${v}${q}`, config: `${w} clavier` }, QUICK ? 25 : 45);
      }
    }
    // largeurs (mode simple, clair) : débordement, cibles, troncatures, contraste à chaque largeur
    await t.login(base, creds.a, { theme: "light", mode: "simple" });
    await t.view(base, space, "dashboard");
    for (const w of WIDTHS) {
      await t.size(w, w < 800 ? 844 : 900);
      for (const [v, q] of PAGES) {
        if (QUICK && !["dashboard", "forecasts", "data"].includes(v) && q !== "?tab=produits" && q !== FICHE && !(v === "sales" && q === "")
          && !(v === "models" && q === "?tab=preparer") && q !== "?tab=membres" && q !== "?tab=preferences") continue;
        await route(v, q);
        await audit(t, { page: `${v}${q}`, config: `${w}` }, { mobile: w < 600 }); configs++;
      }
    }
    // zoom 200 % et 400 % d'un écran de 1 280 px (largeur CSS 640 et 320, facteur 2 et 4)
    for (const [w, h, f] of [[640, 400, 2], [320, 200, 4]]) {
      await t.size(w, h, f);
      for (const [v, q] of [["dashboard", ""], ["forecasts", ""], ["stocks", "?tab=produits"], ["data", ""], ["sales", ""],
        ["forecasts", FC_FICHE], ["events", ""], ["admin", "?tab=membres"], ["account", "?tab=preferences"], ["admin", "?tab=parametres"]]) {
        await route(v, q);
        await audit(t, { page: `${v}${q}`, config: `zoom ${f * 100} %` }, { mobile: w < 600 }); configs++;
      }
    }

    // 2 bis. Espace sans données (--vide <espace>) : états vides lisibles, aucun graphique sans alternative
    const vide = argv.includes("--vide") ? argv[argv.indexOf("--vide") + 1] : null;
    if (vide) {
      for (const w of [1366, 390]) {
        await t.size(w, w < 800 ? 844 : 768);
        for (const v of ["dashboard", "forecasts", "models", "data", "stocks", "data?tab=apercu", "data?tab=importer&kind=ventes", "catalog", "sales?tab=classif"]) {
          await t.goto(`${base}/#/${encodeURIComponent(vide)}/${v}`); await t.settled(20000); await sleep(400);
          await audit(t, { page: `vide:${v}`, config: `${w}` }, { mobile: w < 600 }); configs++;
        }
      }
    }

    // 2 ter. Approvisionner (M06-L05)
    configs += await stockAudit(t, base, space, route);
    configs += await adminAudit(t, base, space, route, creds);

    // 3. Dialogues, menus, tiroirs : nom, focus initial, Échap et restauration du focus
    await t.size(1366, 768);
    await route("dashboard");
    const dialog = async (id, open, inside, opener) => {
      await t.eval(`(document.querySelector(${JSON.stringify(opener)})?.focus(), true)`);
      await open();
      await sleep(500);
      const st = await t.eval(`(() => { const p = document.querySelector(${JSON.stringify(inside)}); const ae = document.activeElement;
        return { open: !!p, focusIn: !!(p && ae && p.contains(ae)) }; })()`);
      if (st.open) await audit(t, { page: id, config: "1366 ouvert" });
      await esc(t); await sleep(500);
      const back = await t.eval(`(() => { const o = document.querySelector(${JSON.stringify(opener)}); return { closed: !document.querySelector(${JSON.stringify(inside)}) || !!document.querySelector(${JSON.stringify(inside)})?.closest("[hidden], .hidden"), restored: document.activeElement === o }; })()`);
      check(`${id} : ouvert, focus à l'intérieur, Échap ferme et rend le focus à son bouton`, st.open && st.focusIn && back.closed && back.restored, JSON.stringify({ ...st, ...back }));
    };
    await dialog("palette", () => t.key("k", "KeyK", { vk: 75, modifiers: 2 }), ".palette, [role=dialog]", "[data-action=palette]");
    await dialog("menu des espaces", () => t.click("#space-btn"), "#space-menu:not(.hidden)", "#space-btn");
    // M06-L09 : dans un espace, l'ancien bouton « Membres de l'organisation » (fenêtre) est remplacé par le lien
    // « Membres et accès » du groupe Administration (page) ;
    // exigences : page atteinte, focus sur son titre (annoncé), retour par l'historique vers la page d'origine
    {
      const from = await t.hash();
      const link = await t.eval("(() => { const a = [...document.querySelectorAll('a[href]')].find((x) => /\\/admin\\?tab=membres/.test(x.getAttribute('href')) && x.closest('[aria-labelledby=nav-u-admin]')); if (!a) return false; a.focus(); a.click(); return true; })()");
      await t.waitFor("!!document.querySelector('#mb-rows')", 15000); await sleep(400);
      const st = await t.eval("({ h: location.hash, focus: document.activeElement?.tagName, inView: document.querySelector('#view')?.contains(document.activeElement) || document.activeElement === document.querySelector('#view h1') })");
      await t.history(-1); await sleep(1200);
      const back = await t.hash();
      check("membres : le lien « Membres et accès » ouvre Administration › Membres, focus déplacé dans la page, retour arrière vers l'origine",
        link && /\/admin\?tab=membres/.test(st.h) && st.inView && back === from, JSON.stringify({ link, ...st, back, from }));
      await route("dashboard");
    }
    await dialog("raccourcis", () => t.click("[data-action=shortcuts]"), "[role=dialog], .modal", "[data-action=shortcuts]");
    // fiche d'une série (tiroir) depuis les priorités
    if (await t.eval("!!document.querySelector('#view [data-series]')")) {
      await dialog("fiche série", () => t.click("#view [data-series]"), ".drawer", "#view [data-series]");
    }
    // tiroir de navigation (écran compact)
    await t.size(390, 844); await route("dashboard");
    await dialog("tiroir de navigation", () => t.click("[data-action=nav-open], .menu-btn, [aria-controls=sidebar]"), "#app.nav-open #sidebar", "[data-action=nav-open], .menu-btn, [aria-controls=sidebar]");
    await t.size(1366, 768); await route("dashboard");

    // 4. Raccourcis : sans effet pendant une saisie
    await route("forecasts");
    const typed = await t.eval(`(() => { const i = document.querySelector('#view input[type=search], #view input[type=text], #view input:not([type])'); if (!i) return null; i.focus(); return true; })()`);
    if (typed) {
      const rubrique = async () => (await t.hash()).split("?")[0];
      const before = await rubrique();
      await t.key("2", "Digit2", { vk: 50, text: "2" }); await sleep(400);
      const st = await t.eval("({ v: document.activeElement?.value || '', inField: !!document.activeElement?.matches('input') })");
      check("raccourci « 2 » ignoré pendant une saisie (rubrique inchangée, caractère saisi)", (await rubrique()) === before && st.inField && st.v.includes("2"), JSON.stringify(st));
    }
    // bascule graphique / tableau : contexte conservé
    await route("dashboard");
    const ctxBefore = await t.hash();
    await t.click("[data-tot=table]"); await sleep(300);
    const tb = await t.eval("(() => { const tb = document.querySelector('#tot-table table'); return tb ? { caption: tb.querySelector('caption')?.textContent || '', rows: tb.querySelectorAll('tbody tr').length } : null; })()");
    check("Synthèse : tableau équivalent nommé, mêmes valeurs, contexte conservé", tb && tb.caption && tb.rows > 0 && (await t.hash()) === ctxBefore, JSON.stringify(tb));
    await t.click("[data-tot=chart]"); await sleep(300);

    // 5. Mouvement réduit (préférence du système) : aucune transition, graphiques sans animation
    await t.send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
    await route("dashboard");
    const rm = await t.eval(`(() => { const els = [...document.querySelectorAll('.btn, .nav-link, .sidebar, .seg button, .sy-det > summary')];
      const moving = els.filter((e) => { const cs = getComputedStyle(e); return parseFloat(cs.transitionDuration) > 0.01 || parseFloat(cs.animationDuration) > 0.01; });
      return { matches: matchMedia('(prefers-reduced-motion: reduce)').matches, n: els.length, moving: moving.length }; })()`);
    check("mouvement réduit : préférence lue, aucune transition ni animation", rm.matches && rm.moving === 0, JSON.stringify(rm));
    await t.send("Emulation.setEmulatedMedia", { features: [] });

    // 6. Plus de 2 000 magasins : réponses du serveur simulées (résumé partiel, recherche) ; le dernier reste accessible
    await storesBeyondCap(t, base, space);

    const live = await t.eval("[...document.querySelectorAll('[aria-live], [role=status], [role=alert]')].length");
    check("régions d'annonce présentes (toasts, états)", live > 0, `${live}`);
    check("aucune erreur JavaScript", !t.errors.length, t.errors.join(" | "));
  } finally { await t.close(); await br.close(); }
  const errors = findings.filter((f) => f.level === "erreur");
  check("audit : aucun écart bloquant", errors.length === 0, `${errors.length} erreur(s), ${findings.length - errors.length} avertissement(s)`);
  save(reportPath, { configs, seconds: Math.round((Date.now() - t0) / 1000) });
}

async function storesBeyondCap(t, base, space) {
  const N = 2500, CAP = 2000;
  const codes = Array.from({ length: N }, (_, i) => `S${String(i + 1).padStart(4, "0")}`);
  const last = codes[N - 1];
  await t.send("Fetch.enable", { patterns: [{ urlPattern: `*/api/spaces/${encodeURIComponent(space)}`, requestStage: "Response" },
    { urlPattern: `*/api/spaces/${encodeURIComponent(space)}/stores*`, requestStage: "Request" }] });
  const handler = async () => {
    while (t.paused.length) {
      const p = t.paused.shift();
      const url = new URL(p.request.url);
      try {
        if (url.pathname.endsWith("/stores")) {
          const query = url.searchParams.get("q") || "", q = query.toLowerCase(), lim = Number(url.searchParams.get("limit") || 50);
          const hits = codes.filter((c) => c.toLowerCase().includes(q));
          const body = { query, n_stores: N, n_matches: hits.length, stores: hits.slice(0, lim), partial: hits.length > lim, exact: codes.includes(url.searchParams.get("q") || "") };
          await t.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "application/json" }], body: Buffer.from(JSON.stringify(body)).toString("base64") });
        } else {
          const raw = await t.send("Fetch.getResponseBody", { requestId: p.requestId });
          const s = JSON.parse(raw.base64Encoded ? Buffer.from(raw.body, "base64").toString("utf8") : raw.body);
          Object.assign(s, { stores: codes.slice(0, CAP), n_stores: N });
          await t.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "application/json" }], body: Buffer.from(JSON.stringify(s)).toString("base64") });
        }
      } catch { await t.send("Fetch.continueRequest", { requestId: p.requestId }).catch(() => {}); }
    }
  };
  const pump = setInterval(handler, 20);
  try {
    await t.size(1366, 768);
    await t.goto(`${base}/#/${encodeURIComponent(space)}/forecasts`); await t.settled();
    await sleep(500);
    const note = await t.eval("document.querySelector('.scope-note')?.textContent || ''");
    await t.eval(`(() => { const i = document.querySelector('[data-scope-q=side]'); i.focus(); i.value = ${JSON.stringify(last)}; i.dispatchEvent(new Event('input', { bubbles: true })); return true; })()`);
    const found = await t.waitFor(`[...document.querySelectorAll('.scope-side .scope-opt')].some((b) => b.textContent.includes(${JSON.stringify(last)}))`, 5000);
    await t.eval(`[...document.querySelectorAll('.scope-side .scope-opt')].find((b) => b.textContent.includes(${JSON.stringify(last)}))?.click()`);
    await sleep(800);
    const h = await t.hash();
    // lien direct vers ce magasin (hors des 2 000 premiers) : conservé après vérification par le serveur
    await t.goto(`${base}/#/${encodeURIComponent(space)}/forecasts?store=${last}`); await t.settled(); await sleep(1200);
    const kept = (await t.hash()).includes(`store=${last}`);
    check(`plus de 2 000 magasins (simulé, ${N}) : liste dite partielle, dernier magasin trouvé, choisi et conservé par lien`,
      /partielle/i.test(note) && found && h.includes(`store=${last}`) && kept, JSON.stringify({ note: note.slice(0, 60), found, h, kept }));
  } finally { clearInterval(pump); await t.send("Fetch.disable").catch(() => {}); }
}

// ------------------------------------------------------------------ M06-L05 : Approvisionner
// File, fiche, projection, simulateur, formulaire de décision, retour mobile, espacement du texte (1.4.12), info-bulles
// au clavier (1.4.13), graphiques entièrement nuls ou négatifs (réponses du serveur réécrites DANS le navigateur,
// serveur et données intacts), raccourcis à une touche désactivables (UX-45). Écriture : aucune (la simulation ne
// modifie aucune donnée ; le formulaire de décision n'est jamais soumis).
const FICHE = "?tab=produits&p=M1|LAIT-001";
// M06-L07 : fiche prévisionnelle d'une série de l'espace audité (même référence que la fiche Stocks)
const FC_FICHE = "?serie=M1|LAIT-001";
async function stockAudit(t, base, space, route) {
  let n = 0;
  await t.size(1366, 768);
  await route("stocks", FICHE);
  const ready = await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 15000);
  check("Approvisionner : fiche ouverte depuis la file (inventaire synthétique)", ready, "");
  if (!ready) return n;

  // 1.4.12 : espacement augmenté, aucun texte rogné
  for (const w of [1366, 390]) {
    await t.size(w, w < 800 ? 844 : 768);
    for (const q of ["?tab=apercu", "?tab=produits", FICHE, "?tab=suivi", "?tab=fournisseurs"]) {
      await route("stocks", q);
      await t.eval(`(() => { const s = document.createElement('style'); s.id = 'a11y-spacing'; s.textContent = ${JSON.stringify(SPACING_CSS)}; document.head.appendChild(s); return true; })()`);
      await sleep(250);
      await audit(t, { page: `stocks${q}`, config: `${w} espacement 1.4.12` }, { mobile: w < 600, spacing: true }); n++;
      await t.eval("(document.getElementById('a11y-spacing')?.remove(), true)");
    }
  }

  // 1.4.13 : info-bulle de la projection au clavier, annoncée, masquable par Échap sans déplacer le focus
  await t.size(1366, 768);
  await route("stocks", FICHE);
  const tipState = `(() => { const el = document.querySelector('#stk-proj'); if (!el) return null;
    const tip = [...el.querySelectorAll('div')].find((d) => d.style.zIndex === '9999999');
    const cs = tip && getComputedStyle(tip);
    return { vis: !!tip && cs.display !== 'none' && cs.visibility !== 'hidden' && Number(cs.opacity) > 0.05,
      live: document.querySelector('#stk-proj-live')?.textContent || '', focus: document.activeElement === el }; })()`;
  if (await t.eval("(() => { const el = document.querySelector('#stk-proj'); if (!el) return false; el.focus(); return document.activeElement === el; })()")) {
    await t.key("ArrowRight", "ArrowRight", { vk: 39 }); await sleep(400);
    const shown = await t.eval(tipState);
    await esc(t); await sleep(600);
    const hidden = await t.eval(tipState);
    check("1.4.13 : info-bulle de la projection au clavier (flèche), annoncée, masquée par Échap, focus conservé",
      shown?.vis && shown.live && hidden && !hidden.vis && hidden.focus && !hidden.live && (await t.hash()).includes("p="), JSON.stringify({ shown, hidden }));
  } else check("1.4.13 : graphique de projection focalisable", false, "absent");

  // Formulaire de décision : choix groupés (fieldset + légende), jamais soumis par l'audit
  const fb = await t.eval(`(() => { const f = document.querySelector('#stk-fb'); if (!f) return null;
    const radios = [...f.querySelectorAll('input[type=radio]')];
    return { radios: radios.length, grouped: radios.every((r) => r.closest('fieldset')?.querySelector('legend')?.textContent.trim()) }; })()`);
  check("décision : choix groupés et nommés (fieldset + légende)", fb && fb.radios >= 4 && fb.grouped, JSON.stringify(fb));

  // Simulateur : saisie invalide (état, message relié, aria-invalid, focus), puis résultat
  if (await t.eval("!!document.querySelector('#stk-sim')")) {
    await t.eval("(() => { const f = document.querySelector('#stk-sim'); f.reset(); f.quantity.value = '-5'; f.requestSubmit(); return true; })()");
    await sleep(300);
    const inv = await t.eval(`(() => { const i = document.querySelector('#sim-quantity'), e = document.querySelector('#sim-e-quantity');
      return { state: document.querySelector('#stk-sim-out').dataset.simState, invalid: i.getAttribute('aria-invalid'), msg: e.textContent.trim(),
        desc: i.getAttribute('aria-describedby'), focus: document.activeElement === i }; })()`);
    check("simulateur : saisie invalide signalée (état, message relié au champ, aria-invalid, focus)",
      inv.state === "invalide" && inv.invalid === "true" && inv.msg && inv.desc === "sim-e-quantity" && inv.focus, JSON.stringify(inv));
    await audit(t, { page: "stocks:simulateur-invalide", config: "1366" }); n++;
    await t.eval("(() => { const f = document.querySelector('#stk-sim'); f.quantity.value = '40'; f.receipt_delay_days.value = '2'; f.requestSubmit(); return true; })()");
    const done = await t.waitFor("['disponible', 'ancien', 'incompatible', 'erreur'].includes(document.querySelector('#stk-sim-out')?.dataset.simState) && !!document.querySelector('#stk-sim-out').textContent.trim()", 20000);
    const st = await t.eval("document.querySelector('#stk-sim-out')?.dataset.simState || ''");
    check("simulateur : résultat affiché avec un état explicite", done && ["disponible", "ancien"].includes(st), st);
    await audit(t, { page: "stocks:simulateur-resultat", config: "1366" }); n++;
  } else check("simulateur : présent pour l'administrateur", false, "absent");

  // UX-45 : j / k actifs par défaut, sans effet une fois désactivés
  await t.eval("(localStorage.removeItem('horizon.single_keys'), true)");
  await route("stocks", FICHE);
  await t.eval("(document.activeElement?.blur(), true)");
  const h0 = await t.hash();
  await t.key("j", "KeyJ", { vk: 74, text: "j" }); await sleep(900);
  const h1 = await t.hash();
  await t.eval("(localStorage.setItem('horizon.single_keys', 'false'), true)");
  await route("stocks", FICHE);
  await t.eval("(document.activeElement?.blur(), true)");
  const h2 = await t.hash();
  await t.key("j", "KeyJ", { vk: 74, text: "j" }); await sleep(900);
  const h3 = await t.hash();
  await t.eval("(localStorage.removeItem('horizon.single_keys'), true)");
  check("UX-45 : « j » passe à la référence suivante, puis reste sans effet une fois les raccourcis à une touche désactivés",
    h1 !== h0 && h3 === h2, JSON.stringify({ h0, h1, h2, h3 }));

  // Retour mobile : filtres, défilement et focus conservés
  await t.size(390, 844);
  await route("stocks", "?tab=produits&store=M1");
  const key = await t.eval("document.querySelector('#wq-table tbody tr[data-ref]')?.dataset.ref || ''");
  await t.eval("(document.querySelector('#wq-table tbody tr[data-ref] a')?.click(), true)");
  const opened = await t.waitFor("!!document.querySelector('#stk-detail .fi-sec') && document.activeElement?.id === 'fi-title'", 15000);
  await audit(t, { page: "stocks:fiche-mobile", config: "390" }, { mobile: true }); n++;
  await t.eval("(document.querySelector('[data-fi-back]')?.click(), true)");
  await sleep(900);
  const back = await t.eval(`(() => ({ h: decodeURIComponent(location.hash), row: document.activeElement?.closest('tr')?.dataset.ref || '' }))()`);
  check("mobile : fiche plein écran (focus sur son titre), retour à la file avec filtre conservé et focus sur la ligne",
    !!key && opened && back.h.includes("store=M1") && !/[?&]p=/.test(back.h) && back.row === key, JSON.stringify({ key, opened, ...back }));
  await t.size(1366, 768);

  // Graphiques entièrement nuls, puis relevé négatif (réponse réécrite dans le navigateur)
  for (const [label, kind] of [["entièrement nul", "zero"], ["relevé négatif", "neg"]]) {
    await t.send("Fetch.enable", { patterns: [{ urlPattern: "*/inventory/items/M1/LAIT-001*", requestStage: "Response" }] });
    const pump = setInterval(async () => {
      while (t.paused.length) {
        const p = t.paused.shift();
        try {
          const raw = await t.send("Fetch.getResponseBody", { requestId: p.requestId });
          const d = JSON.parse(raw.base64Encoded ? Buffer.from(raw.body, "base64").toString("utf8") : raw.body);
          for (const x of d.snapshots || []) if (typeof x.quantity === "number") x.quantity = kind === "zero" ? 0 : -3;
          if (kind === "zero" && d.recommendation) for (const x of d.recommendation.projection_days || []) { x.sellable_end = 0; x.shortfall = 0; x.receipts_confirmed = 0; x.receipts_planned = 0; }
          await t.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 200, responseHeaders: [{ name: "Content-Type", value: "application/json" }], body: Buffer.from(JSON.stringify(d)).toString("base64") });
        } catch { await t.send("Fetch.continueRequest", { requestId: p.requestId }).catch(() => {}); }
      }
    }, 20);
    try {
      await t.goto(`${base}/#/${encodeURIComponent(space)}/stocks${FICHE}`); await t.settled(20000);
      await t.waitFor("!!document.querySelector('#stk-detail .fi-sec')", 15000); await sleep(800);
      // M06-L06-A (B) : projection entièrement nulle = résumé compact + chronologie + tableau ; la courbe reste
      // accessible par « Afficher la courbe » et doit alors être nommée et tracée (aucune exigence retirée).
      const cp = await t.eval(`(() => { const c = document.querySelector('[data-proj-compact]'); const tb = document.querySelector('[aria-labelledby=fi-risk] details.chart-alt table');
        return { shown: !!c && !c.hidden, txt: c?.innerText || '', items: c ? c.querySelectorAll('.proj-timeline li').length : 0, rows: tb ? tb.querySelectorAll('tbody tr').length : 0,
          btn: !!c?.querySelector('button[data-proj-curve][aria-controls=stk-proj]') }; })()`);
      if (kind === "zero") {
        check("projection entièrement nulle : résumé compact (« nul »), chronologie, tableau complet et bouton « Afficher la courbe »",
          cp.shown && /nul/.test(cp.txt) && cp.items >= 2 && cp.rows > 0 && cp.btn, JSON.stringify(cp));
        await t.eval("(document.querySelector('[data-proj-curve]')?.click(), true)"); await sleep(600);
      } else check("projection avec relevé négatif : jamais en forme compacte (la courbe est gardée)", !cp.shown, JSON.stringify(cp));
      const g = await t.eval(`(() => { const box = document.querySelector('[aria-labelledby=fi-risk]'); const txt = box?.innerText || '';
        const ch = box?.querySelector('.chart'); const tb = box?.querySelector('table');
        return { chart: !!ch && (ch.getAttribute('aria-label') || '').length > 12, drawn: !!ch?.querySelector('canvas, svg'), rows: tb ? tb.querySelectorAll('tbody tr').length : 0,
          bad: /NaN|Infinity|undefined/.test(txt), neg: /n[ée]gatif/i.test(txt) && /[-−]\\s?3\\b/.test(tb?.textContent || '') }; })()`);
      const ok = g.chart && g.drawn && g.rows > 0 && !g.bad && (kind === "zero" || g.neg);
      check(`projection ${label} : graphique nommé et tracé, tableau complet, aucune valeur technique${kind === "neg" ? ", valeur négative affichée telle quelle et signalée" : ""}`, ok, JSON.stringify(g));
      await audit(t, { page: `stocks:projection-${kind}`, config: "1366" }); n++;
    } finally { clearInterval(pump); await t.send("Fetch.disable").catch(() => {}); }
  }
  return n;
}

// ------------------------------------------------------------------ M06-L09 : administration et compte
// Fenêtres de rôle et de retrait (ouvertes, jamais confirmées), formulaire de calendrier et de mot de passe en erreur
// (refus par le navigateur avant tout envoi), lecteur sur une adresse d'administration. Écriture : aucune.
async function adminAudit(t, base, space, route, creds) {
  let n = 0;
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  for (const w of [1366, 390]) {
    await t.size(w, w < 800 ? 844 : 768);
    await route("admin", "?tab=membres");
    await t.waitFor("!!document.querySelector('#mb-rows [data-role-of]')", 15000);
    const other = "[...document.querySelectorAll('#mb-rows tr')].find((r) => !r.querySelector('.badge.accent'))";
    await t.eval(`(${other}.querySelector('[data-role-of]').focus(), ${other}.querySelector('[data-role-of]').click(), true)`);
    await t.waitFor("!!document.querySelector('#rl-f')", 8000); await sleep(300);
    // rôle cible = la dernière option proposée (toujours différente du rôle actuel : le serveur de données peut avoir changé)
    await t.eval("(() => { const s = document.querySelector('#rl-f select[name=role]'); s.value = s.options[s.options.length - 1].value; s.dispatchEvent(new Event('change')); return true; })()");
    await sleep(200);
    const rl = await t.eval("({ inside: document.querySelector('.modal')?.contains(document.activeElement), recap: document.querySelector('#rl-recap')?.innerText || '', name: document.querySelector('[role=dialog]')?.getAttribute('aria-labelledby') || document.querySelector('[role=dialog]')?.getAttribute('aria-label') || '' })");
    await audit(t, { page: "admin:changement-de-role", config: `${w}` }, { mobile: w < 600 }); n++;
    await t.key("Escape", "Escape", { vk: 27 }); await sleep(400);
    const back = await t.eval("!document.querySelector('#rl-f') && !!document.activeElement?.hasAttribute('data-role-of')");
    check(`administration ${w} px : fenêtre de rôle nommée, focus dedans, récapitulatif « passera du rôle », Échap ferme et rend le focus au bouton`,
      rl.inside && /passera du rôle (Lecteur|Analyste|Administrateur) au rôle (Lecteur|Analyste|Administrateur)/.test(rl.recap)
        && !/rôle inconnu/.test(rl.recap) && rl.name.length > 0 && back, JSON.stringify({ ...rl, recap: rl.recap.slice(0, 80), back }));
    await t.eval(`(${other}.querySelector('[data-remove-of]').focus(), ${other}.querySelector('[data-remove-of]').click(), true)`);
    await t.waitFor("!!document.querySelector('#rm-go')", 8000); await sleep(300);
    const rm = await t.eval("document.activeElement?.hasAttribute('data-close') && /Annuler/.test(document.activeElement.innerText)");
    await audit(t, { page: "admin:retrait", config: `${w}` }, { mobile: w < 600 }); n++;
    await t.key("Escape", "Escape", { vk: 27 }); await sleep(400);
    const rmBack = await t.eval("!document.querySelector('#rm-go') && !!document.activeElement?.hasAttribute('data-remove-of')");
    check(`administration ${w} px : retrait, focus initial sur « Annuler » (action destructive jamais par défaut), Échap rend le focus`, rm && rmBack, JSON.stringify({ rm, rmBack }));
    // calendrier : déclaration incomplète refusée avant envoi, message relié
    await route("admin", "?tab=parametres");
    const hasForm = await t.waitFor("!!document.querySelector('#cl-f')", 15000);
    if (hasForm) {
      await t.eval("(document.querySelector('#cl-f').requestSubmit(), true)"); await sleep(500);
      const err = await t.eval("document.querySelector('#cl-err')?.innerText || ''");
      await audit(t, { page: "admin:calendrier-erreur", config: `${w}` }, { mobile: w < 600 }); n++;
      check(`calendrier ${w} px : déclaration incomplète refusée avant envoi, message explicite`, err.length > 10, err.slice(0, 100));
    } else check(`calendrier ${w} px : formulaire de déclaration présent pour un administrateur`, false, "");
    // mot de passe : confirmation différente refusée avant envoi, champs non mémorisés
    await route("account", "?tab=securite");
    await t.waitFor("!!document.querySelector('#pw')", 15000);
    await t.eval(`(() => { const f = document.querySelector('#pw'); f.current.value = 'x'.repeat(12); f.next.value = 'phrase de test synthétique un'; f.confirm.value = 'phrase de test synthétique deux'; f.requestSubmit(); return true; })()`);
    await sleep(400);
    const pw = await t.eval("({ err: document.querySelector('#pw-err')?.innerText || '', ac: [...document.querySelectorAll('#pw input[type=password]')].map((i) => i.autocomplete) })");
    await audit(t, { page: "account:mot-de-passe-erreur", config: `${w}` }, { mobile: w < 600 }); n++;
    check(`mot de passe ${w} px : confirmation différente refusée avant envoi ; autocomplete current/new-password`,
      pw.err.length > 10 && pw.ac.join() === "current-password,new-password,new-password", JSON.stringify(pw));
  }
  n += await secAudit(t, base, route, creds);
  // lecteur : Mon compte accessible, Administration refusée et expliquée
  await t.size(1366, 768);
  await t.login(base, creds.v, { theme: "dark", mode: "simple" });
  await route("account", "?tab=droits");
  await audit(t, { page: "account:droits-lecteur", config: "1366 dark" }); n++;
  await route("admin", "?tab=membres");
  const denied = await t.eval("({ txt: document.querySelector('#view')?.innerText || '', rows: !!document.querySelector('#mb-rows'), nav: !!document.querySelector('#nav-u-admin') })");
  await audit(t, { page: "admin:refus-lecteur", config: "1366 dark" }); n++;
  check("lecteur : aucune entrée Administration ; adresse forcée = refus expliqué, aucune liste de membres",
    /réservée aux administrateurs/.test(denied.txt) && !denied.rows && !denied.nav, JSON.stringify({ rows: denied.rows, nav: denied.nav }));
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  return n;
}

/** M06-L09-SEC : invitations (révocation, historique, pagination) et périmètre des pages d'administration. */
async function secAudit(t, base, route, creds) {
  let n = 0;
  const org = creds.a.org;
  const csrf = "decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '')";
  const api = (method, path, body) => `fetch(${JSON.stringify(path)}, { method: ${JSON.stringify(method)}, headers: { "Content-Type": "application/json", "X-CSRF-Token": ${csrf} }${body ? `, body: JSON.stringify(${body})` : ""} })`;
  // 27 invitations synthétiques en attente (page 1 de 25 + page 2) ; les liens renvoyés ne sont ni lus ni conservés
  const made = await t.eval(`(async () => { let ok = 0; const k = Date.now().toString(36);
    for (let i = 0; i < 27; i++) { const r = await ${api("POST", `/api/security/organizations/${org}/invitations`, '{ email: `a11y-sec-${k}-${i}@example.invalid`, role: "viewer" }')}; if (r.ok) ok++; } return ok; })()`);
  check("SEC : 27 invitations synthétiques créées pour l'essai (aucun envoi)", made === 27, made);
  const open = async () => {
    // rendu neuf à chaque passage (même adresse = vue conservée : l'historique resterait ouvert)
    await route("admin", `?tab=organisation&org=${encodeURIComponent(org)}`);
    await route("admin", `?tab=membres&org=${encodeURIComponent(org)}`);
    return t.waitFor("!!document.querySelector('#iv-list [data-revoke]')", 15000);
  };
  for (const [w, theme] of [[1366, "light"], [390, "light"], [390, "dark"]]) {
    if (theme === "dark") await t.login(base, creds.a, { theme: "dark", mode: "simple" });
    await t.size(w, w < 800 ? 844 : 768);
    await open();
    const cfg = `${w} ${theme}`;
    const per = await t.eval("({ txt: document.querySelector('#scopebar .adm-scope')?.innerText || '', store: !!document.querySelector('#scopebar .scope-btn'), sales: /Ventes connues/.test(document.querySelector('#scopebar')?.innerText || '') })");
    check(`SEC ${cfg} : administration = périmètre de l'organisation entière, ni magasin ni date de ventes`,
      /organisation/.test(per.txt) && /tous ses magasins/.test(per.txt) && !per.store && !per.sales, JSON.stringify(per));
    await audit(t, { page: "admin:invitations", config: cfg }, { mobile: w < 600 }); n++;
    // pagination des invitations en attente : le focus reste sur un bouton de pagination
    const pg = await t.eval("!!document.querySelector('[data-page=\"p:2\"]:not([disabled])')");
    if (pg) {
      await t.eval("(document.querySelector('[data-page=\"p:2\"]').focus(), document.querySelector('[data-page=\"p:2\"]').click(), true)");
      await t.waitFor("/Page 2 sur/.test(document.querySelector('#iv-list')?.innerText || '')", 8000); await sleep(300);
      const f = await t.eval("({ on: document.activeElement?.hasAttribute('data-page') || false, txt: document.activeElement?.innerText || '' })");
      check(`SEC ${cfg} : pagination « Page suivante », page 2 affichée, focus conservé sur la pagination`, f.on, JSON.stringify(f));
      await t.eval("(document.querySelector('[data-page=\"p:1\"]')?.click(), true)"); await sleep(600);
    } else check(`SEC ${cfg} : pagination présente au-delà de 25 invitations en attente`, false, "");
    // fenêtre de révocation : nommée, focus sur « Annuler », organisation et destinataire nommés, Échap rend le focus
    const mine = "[...document.querySelectorAll('#iv-list tr')].find((r) => /a11y-sec-/.test(r.innerText))?.querySelector('[data-revoke]')";   // seules les invitations d'essai sont touchées
    await t.waitFor(`!!${mine}`, 8000);
    await t.eval(`(${mine}.focus(), ${mine}.click(), true)`);
    await t.waitFor("!!document.querySelector('#rv-go')", 8000); await sleep(300);
    const dlg = await t.eval("({ cancel: document.activeElement?.hasAttribute('data-close') && /Annuler/.test(document.activeElement.innerText), txt: document.querySelector('[role=dialog]')?.innerText || '', named: !!(document.querySelector('[role=dialog]')?.getAttribute('aria-labelledby') || document.querySelector('[role=dialog]')?.getAttribute('aria-label')) })");
    await audit(t, { page: "admin:revocation", config: cfg }, { mobile: w < 600 }); n++;
    await t.key("Escape", "Escape", { vk: 27 }); await sleep(400);
    const back = await t.eval("!document.querySelector('#rv-go') && !!document.activeElement?.hasAttribute('data-revoke')");
    check(`SEC ${cfg} : révocation — focus initial sur « Annuler », organisation et destinataire nommés, conséquences, Échap rend le focus`,
      dlg.cancel && dlg.named && /Organisation/.test(dlg.txt) && /a11y-sec-/.test(dlg.txt) && /Aucun compte ni aucun accès existant/.test(dlg.txt) && back,
      JSON.stringify({ cancel: dlg.cancel, named: dlg.named, back }));
    if (w === 390 && theme === "light") {
      // révocation réelle : le lien devient inutilisable, la liste est relue, le focus va sur la section (jamais sur body)
      const before = await t.eval("document.querySelectorAll('#iv-list [data-revoke]').length");
      await t.eval(`(${mine}.click(), true)`);
      await t.waitFor("!!document.querySelector('#rv-go')", 8000); await sleep(200);
      await t.eval("(document.querySelector('#rv-go').click(), true)");
      await t.waitFor("!document.querySelector('#rv-go')", 8000); await sleep(800);
      const after = await t.eval("({ focus: document.activeElement?.id || document.activeElement?.tagName, toast: document.body.innerText.includes('Invitation révoquée'), sum: document.querySelector('#ih-sum')?.innerText || '' })");
      check(`SEC ${cfg} : révocation appliquée, annoncée, focus sur « En attente », historique compté`,
        after.focus === "ip-h" && after.toast && /1 révoquée|[0-9]+ révoquées/.test(after.sum), JSON.stringify({ ...after, before }));
    }
    // historique repliable, au clavier
    await t.eval("(document.querySelector('#iv-hist > summary').focus(), true)");
    await t.key("Enter", "Enter", { vk: 13, text: "\r" }); await sleep(900);
    await t.waitFor("!!document.querySelector('#ih-list table, #ih-list .card-body')", 8000);
    await t.eval("(() => { const s = document.querySelector('#ih-st'); s.value = 'revoked'; s.dispatchEvent(new Event('change')); return true; })()");
    await sleep(900);
    const h = await t.eval("({ open: document.querySelector('#iv-hist')?.open, rows: document.querySelectorAll('#ih-list tbody tr').length, txt: document.querySelector('#ih-list')?.innerText || '' })");
    await audit(t, { page: "admin:historique-invitations", config: cfg }, { mobile: w < 600 }); n++;
    check(`SEC ${cfg} : historique ouvert au clavier (Entrée), filtre « Révoquées » appliqué`,
      h.open && (h.rows === 0 ? /Aucune invitation/.test(h.txt) : /Révoquée/.test(h.txt) && !/En attente/.test(h.txt)),JSON.stringify({ open: h.open, rows: h.rows }));
  }
  // compte : périmètre personnel, sans magasin
  await route("account", "?tab=profil");
  const acc = await t.eval("({ txt: document.querySelector('#scopebar .adm-scope')?.innerText || '', store: !!document.querySelector('#scopebar .scope-btn') })");
  check("SEC : Mon compte = périmètre personnel, sans sélecteur de magasin", /compte personnel/.test(acc.txt) && !acc.store, JSON.stringify(acc));
  // nettoyage : les invitations d'essai encore en attente sont révoquées (historique conservé, aucune suppression)
  const cleanup = `(async (org) => { let n = 0;
    const h = { "X-CSRF-Token": ${csrf} };
    for (let k = 0; k < 5; k++) {
      const d = await (await fetch("/api/admin/organizations/" + org + "/invitations?status=pending&q=a11y-sec-&size=100")).json();
      if (!d.invitations.length) break;
      for (const i of d.invitations) {
        const r = await fetch("/api/security/organizations/" + org + "/invitations/" + i.id + "/revoke", { method: "POST", headers: h });
        if (r.ok) n++;
      }
    }
    return n; })(${JSON.stringify(org)})`;
  const left = await t.eval(cleanup);
  check("SEC : invitations d'essai restantes révoquées (aucune laissée en attente)", left >= 25, left);
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  return n;
}

function save(path, extra) {
  const by = {};
  for (const f of findings) by[f.rule] = (by[f.rule] || 0) + 1;
  const ko = checks.filter((c) => !c.ok).length;
  writeFileSync(path, JSON.stringify({ name: "a11y_m06_l04", ok: checks.length - ko, total: checks.length, ...extra,
    findings_by_rule: by, checks, findings }, null, 1));
  console.log(`\n${checks.length - ko}/${checks.length} contrôles ; constats : ${JSON.stringify(by)}`);
  process.exitCode = ko ? 1 : 0;
}

if (NEG) await negative(argv[1]);
else await app(argv[0], argv[1], argv[2], argv[3]);
