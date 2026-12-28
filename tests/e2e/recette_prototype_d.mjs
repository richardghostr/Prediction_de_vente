// Recette du prototype D « Horizon Signature Pro » (M06-L01) : fichiers locaux, aucun serveur, données synthétiques.
// Contrôles : erreurs JavaScript, débordement horizontal (320 → 1 920 px), interactions (filtres, recherche, thème,
// clavier sur les graphiques, légende, simulation), cohérence des filtres, contrastes de texte, états de démonstration.
// Usage : node tests/e2e/recette_prototype_d.mjs <dossier prototypes> <dossier captures> <rapport.json>
import { spawn } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [ROOT, OUT, REPORT] = process.argv.slice(2);
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9372;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-proto-d-${process.pid}-${Date.now()}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`, "--no-first-run",
  "--disable-extensions", "--allow-file-access-from-files", "--hide-scrollbars", "about:blank"], { stdio: "ignore" });
let ws, seq = 0; const pending = new Map(); const errors = []; const checks = []; const shots = [];
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise((res, rej) => pending.set(id, { res, rej })); };
const evaluate = async (e) => { const r = await send("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.text + " " + (r.exceptionDetails.exception?.description || "")); return r.result.value; };
const check = (name, ok, detail = "") => { checks.push({ name, ok: !!ok, detail }); console.log(`${ok ? "OK " : "KO "} ${name}${detail ? " — " + detail : ""}`); };
const BASE = pathToFileURL(resolve(ROOT, "d-signature-pro", "index.html")).href;
let W = 1366;
async function size(w, h = 900, mobile = false) { W = w; await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile }); }
async function open(hash, { theme = "light", state = "normal", mode = "simple" } = {}) {
  await send("Page.navigate", { url: `${BASE}?theme=${theme}&state=${state}&mode=${mode}&t=${Date.now()}#${hash}` });
  await sleep(700);
}
async function shot(name, { full = false } = {}) {
  let clip;
  if (full) {
    const hgt = await evaluate("Math.min(document.documentElement.scrollHeight, 4200)");
    clip = { x: 0, y: 0, width: W, height: hgt, scale: 1 };
  }
  const r = await send("Page.captureScreenshot", { format: "png", ...(clip ? { clip, captureBeyondViewport: true } : {}) });
  writeFileSync(join(OUT, `${name}.png`), Buffer.from(r.data, "base64"));
  shots.push(name);
}
const overflow = () => evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth");
const productKey = () => evaluate("(HZ.series.find(x => x.level === 'A' && x.situation === 'Rupture avant réception') || HZ.series.find(x => x.level === 'A')).key");

// Contraste WCAG du texte : couleur effective sur le premier fond opaque des ancêtres
const CONTRAST = `(() => {
  const parse = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p[3] ?? 1 }; };
  const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const bgOf = (el) => { for (let n = el; n; n = n.parentElement) { const c = parse(getComputedStyle(n).backgroundColor); if (c && c.a > 0.9) return c; } return parse(getComputedStyle(document.body).backgroundColor); };
  const out = [];
  const seen = new Set();
  for (const el of document.querySelectorAll("#page *, .top *, .side *")) {
    if (!el.childNodes.length || ![...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim())) continue;
    const cs = getComputedStyle(el); if (cs.visibility === "hidden" || cs.display === "none" || !el.offsetParent) continue;
    if (el.closest("[aria-disabled=true]")) continue;   // éléments non prototypés, volontairement atténués
    const fg = parse(cs.color), bg = bgOf(el); if (!fg || !bg) continue;
    const L1 = lum(fg), L2 = lum(bg), ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
    const big = parseFloat(cs.fontSize) >= 24 || (parseFloat(cs.fontSize) >= 18.66 && +cs.fontWeight >= 700);
    const key = cs.color + "|" + getComputedStyle(el).backgroundColor + "|" + big;
    if (ratio < (big ? 3 : 4.5) && !seen.has(key)) { seen.add(key); out.push({ text: el.textContent.trim().slice(0, 40), ratio: Math.round(ratio * 100) / 100, cls: el.className?.baseVal ?? el.className }); }
  }
  return out;
})()`;

async function main() {
  for (let i = 0; i < 60 && !ws; i++) { try { const r = await fetch(`http://127.0.0.1:${DBG}/json/new?about:blank`, { method: "PUT" }); if (r.ok) ws = new WebSocket((await r.json()).webSocketDebuggerUrl); } catch { await sleep(250); } }
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); } if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description?.slice(0, 300)); };
  await new Promise((r) => { ws.onopen = r; });
  await send("Page.enable"); await send("Runtime.enable");

  // 1. Captures principales (ordinateur)
  await size(1366, 900);
  for (const theme of ["light", "dark"]) {
    await open("accueil", { theme });
    await shot(`accueil-1366-${theme === "dark" ? "sombre" : "clair"}`, { full: true });
    const c = await evaluate(CONTRAST);
    check(`contrastes du texte, accueil ${theme === "dark" ? "sombre" : "clair"}`, c.length === 0, JSON.stringify(c).slice(0, 300));
  }
  for (const v of ["analyse", "previsions", "stocks"]) { await open(v); await shot(`${v}-1366-clair`, { full: true }); const c = await evaluate(CONTRAST); check(`contrastes du texte, ${v}`, c.length === 0, JSON.stringify(c).slice(0, 300)); }
  await open("stocks", { theme: "dark" }); await shot("stocks-1366-sombre"); check("contrastes du texte, stocks sombre", (await evaluate(CONTRAST)).length === 0, JSON.stringify(await evaluate(CONTRAST)).slice(0, 300));
  const key = await productKey();
  await open(`produit/${encodeURIComponent(key)}`); await shot("produit-1366-clair", { full: true });
  check("contrastes du texte, fiche produit", (await evaluate(CONTRAST)).length === 0, JSON.stringify(await evaluate(CONTRAST)).slice(0, 300));
  // simulation : la quantité change la projection
  const before = await evaluate("document.querySelector('#sim-r')?.textContent || ''");
  await evaluate("(() => { const r = document.querySelector('#sim-q'); r.value = r.max; r.dispatchEvent(new Event('input')); return true; })()");
  await sleep(200);
  const after = await evaluate("document.querySelector('#sim-r')?.textContent || ''");
  check("simulation : la quantité modifie la projection", before && after && before !== after, after.slice(0, 120));
  await evaluate("document.querySelector('#h-sim').scrollIntoView({ block: 'start' }), true"); await sleep(200);
  await shot("simulation-1366-clair");
  await open("accueil", { theme: "dark" }); await size(1920, 1080); await open("accueil"); await shot("accueil-1920-clair");

  // 2. Interactions
  await size(1366, 900); await open("accueil");
  const k0 = await evaluate("document.querySelector('.kpi.main .v').textContent");
  await evaluate("(() => { const s = document.querySelector('#f-store'); s.value = 'N'; s.dispatchEvent(new Event('change')); return true; })()"); await sleep(250);
  const k1 = await evaluate("document.querySelector('.kpi.main .v').textContent");
  const sub = await evaluate("document.querySelector('.head p').textContent");
  check("filtre magasin : indicateurs recalculés et contexte affiché", k0 !== k1 && /Magasin Nord/.test(sub), `${k0} → ${k1}`);
  await evaluate("location.hash = '#previsions'"); await sleep(400);
  const keep = await evaluate("document.querySelector('#f-store').value");
  check("filtre magasin conservé d'un écran à l'autre", keep === "N");
  const nprod = await evaluate("document.querySelectorAll('#f-prod option').length - 1");
  check("prévisions : produits limités au magasin filtré", nprod > 0 && nprod <= 18, `${nprod}`);
  await evaluate("(() => { const s = document.querySelector('#f-store'); s.value = ''; s.dispatchEvent(new Event('change')); return true; })()"); await sleep(250);
  // clavier sur le graphique
  await evaluate("document.querySelector('#c-fc svg').focus(), true");
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 });
  await sleep(150);
  const tip = await evaluate("(() => { const t = document.querySelector('#c-fc .tip'); return t && !t.hidden ? t.textContent : ''; })()");
  check("graphique : infobulle au clavier (flèche droite)", /prévision|Prévision|Ventes/.test(tip), tip.slice(0, 80));
  await shot("previsions-infobulle-1366");
  // légende
  const paths0 = await evaluate("document.querySelectorAll('#c-fc svg[role=img] path').length");
  await evaluate("document.querySelector('#c-fc .legend [data-k=hist]').click(), true"); await sleep(150);
  const paths1 = await evaluate("document.querySelectorAll('#c-fc svg[role=img] path').length");
  check("légende : masquer une série", paths1 === paths0 - 1, `${paths0} → ${paths1}`);
  // tableau alternatif
  await evaluate("document.querySelector('[data-view=table]').click(), true"); await sleep(200);
  check("vue tableau du graphique", await evaluate("!!document.querySelector('#t-fc table') && !document.querySelector('#t-fc').hidden"));
  await evaluate("document.querySelector('[data-view=chart]').click(), true"); await sleep(150);
  // unités : jamais deux unités sur un même graphique
  const unitsTxt = await evaluate("document.querySelector('#h-fc').textContent");
  check("prévisions : une seule unité par graphique", !/pièces.*kg|kg.*pièces/.test(unitsTxt), unitsTxt);
  // recherche
  await open("accueil");
  await evaluate("(() => { const q = document.querySelector('#q'); q.focus(); q.value = 'bana'; q.dispatchEvent(new Event('input')); return true; })()"); await sleep(150);
  const nres = await evaluate("document.querySelectorAll('#results [data-key]').length");
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 }); await sleep(400);
  check("recherche : résultat puis ouverture de la fiche au clavier", nres > 0 && (await evaluate("location.hash")).startsWith("#produit/"), `${nres} résultat(s)`);
  // Ctrl K
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "k", code: "KeyK", modifiers: 2, windowsVirtualKeyCode: 75 }); await sleep(100);
  check("raccourci Ctrl K : focus sur la recherche", await evaluate("document.activeElement.id === 'q'"));
  // thème
  await evaluate("document.querySelector('#theme').click(), true"); await sleep(100);
  check("bascule de thème", await evaluate("document.documentElement.dataset.theme === 'dark' && document.querySelector('#theme').getAttribute('aria-pressed') === 'true'"));
  await evaluate("document.querySelector('#theme').click(), true");
  // mode expert
  await open("previsions");
  await evaluate("document.querySelector('[data-mode=expert]').click(), true"); await sleep(250);
  check("mode expert : méthode affichée", await evaluate("/Méthode du prototype/.test(document.body.innerText)"));
  // navigation latérale rétractable
  await evaluate("document.querySelector('#collapse').click(), true"); await sleep(250);
  check("navigation latérale rétractable", await evaluate("document.querySelector('#app').classList.contains('collapsed') && document.querySelector('.side').getBoundingClientRect().width < 80"));
  await shot("navigation-reduite-1366");
  await evaluate("document.querySelector('#collapse').click(), true");
  // indicateur → écran
  await open("accueil");
  await evaluate("document.querySelectorAll('.kpi')[2].click(), true"); await sleep(300);
  check("indicateur « À traiter » → priorités", (await evaluate("location.hash")) === "#stocks");
  await evaluate("document.querySelector('.qi').click(), true"); await sleep(300);
  check("file de travail → fiche produit", (await evaluate("location.hash")).startsWith("#produit/"));
  // éléments non implémentés : jamais un lien ni un bouton
  check("écrans non prototypés non cliquables", await evaluate("[...document.querySelectorAll('.side [aria-disabled=true]')].every((n) => n.tagName === 'SPAN' && !n.querySelector('a,button'))"));
  check("aucun lien vide ou factice", await evaluate("![...document.querySelectorAll('a')].some((a) => !a.getAttribute('href') || a.getAttribute('href') === '#')"));
  check("titre principal h1 unique", await evaluate("document.querySelectorAll('h1').length === 1"));

  // 3. États de démonstration (accueil et prévisions)
  for (const s of ["premiere", "vide", "traitement", "insuffisant", "erreur", "sans-fourchette", "rupture", "conditionnelle"]) {
    for (const v of ["accueil", "previsions"]) {
      await open(v, { state: s });
      const h1 = await evaluate("document.querySelector('#page h1')?.textContent || ''");
      const band = await evaluate("document.querySelectorAll('#page .band').length");
      if (s === "sans-fourchette" || s === "insuffisant") check(`état ${s} (${v}) : aucune fourchette dessinée`, band === 0);
      else check(`état ${s} (${v}) : titre h1`, !!h1, h1);
      if (v === "accueil" || s === "sans-fourchette") await shot(`etat-${s}-${v}-1366`);
    }
  }
  await open("previsions", { state: "normal" });
  // la vue d'ensemble de tous les produits mêle des produits irréguliers : aucune fourchette commune
  check("prévisions agrégées sans fourchette commune quand un produit n'en a pas : motif affiché", await evaluate("/Pas de fourchette|Lire la fourchette/.test(document.querySelector('#band-note').textContent)"));

  // 4. Mobile et largeurs
  for (const [w, h] of [[320, 720], [375, 812], [390, 844], [768, 1024], [1366, 900], [1920, 1080]]) {
    await size(w, h, w < 800);
    for (const v of ["accueil", "analyse", "previsions", "stocks", `produit/${encodeURIComponent(key)}`]) {
      await open(v);
      const ov = await overflow();
      const inner = await evaluate("[...document.querySelectorAll('#page *')].filter((n) => { const r = n.getBoundingClientRect(); return r.width && r.right > document.documentElement.clientWidth + 1 && !n.closest('.tw') && getComputedStyle(n).position !== 'fixed'; }).slice(0, 3).map((n) => n.tagName + '.' + (n.className?.baseVal ?? n.className))");
      check(`${w} px, ${v.split("/")[0]} : aucun débordement`, ov <= 0 && inner.length === 0, `${ov} ${inner.join(" ")}`);
    }
  }
  await size(390, 844, true);
  for (const theme of ["light", "dark"]) { await open("accueil", { theme }); await shot(`accueil-390-${theme === "dark" ? "sombre" : "clair"}`); }
  await open(`produit/${encodeURIComponent(key)}`); await shot("produit-390-clair");
  await open("stocks"); await shot("stocks-390-clair");
  await open("accueil");
  await evaluate("document.querySelector('[data-act=filters]').click(), true"); await sleep(250);
  check("mobile : panneau de filtres", await evaluate("document.querySelector('#filters').classList.contains('open')"));
  await shot("filtres-390-clair");
  await evaluate("document.querySelector('[data-act=filters-close]').click(), true");
  await evaluate("document.querySelector('#more').click(), true"); await sleep(300);
  check("mobile : menu « Plus » (navigation complète)", await evaluate("document.querySelector('#app').classList.contains('menu-open')"));
  await shot("menu-390-clair");
  const tap = await evaluate("[...document.querySelectorAll('.bnav a, .bnav button')].every((n) => n.getBoundingClientRect().height >= 44)");
  check("mobile : cibles tactiles de la navigation ≥ 44 px", tap);
  await size(320, 720, true); await open("accueil"); await shot("accueil-320-clair");
  await size(768, 1024, true); await open("accueil"); await shot("accueil-768-clair");

  check("aucune erreur JavaScript", errors.length === 0, errors.join(" | ").slice(0, 300));
}
try { await main(); } catch (e) { console.error("ÉCHEC", e); check("exécution complète", false, String(e).slice(0, 300)); }
finally {
  writeFileSync(REPORT, JSON.stringify({ checks, errors, shots }, null, 1));
  const ko = checks.filter((c) => !c.ok).length;
  console.log(`${checks.length - ko}/${checks.length} OK`);
  try { ws?.close(); } catch { /* */ } edge.kill(); await sleep(800); try { rmSync(profile, { recursive: true, force: true }); } catch { /* verrou */ }
}
