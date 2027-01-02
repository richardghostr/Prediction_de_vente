// Recette de la piste S « scène de décision » (M06-L01) : fichiers locaux, aucun serveur, données FICTIVES.
// Contrôles : erreurs JS, débordement (320 → 1 920 px), scénarios 15/17/19 (passé fixe), clavier, Échap et focus
// restauré, filtres conservés à la fermeture, distinction zéro / inconnu / fermé / perte, contrastes, mouvement réduit.
// Sorties : captures PNG et images de la séquence (frames/) pour une courte vidéo silencieuse.
// Usage : node tests/e2e/recette_scene_m06.mjs <dossier prototypes> <dossier captures> <rapport.json> [dossier frames]
import { spawn } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [ROOT, OUT, REPORT, FRAMES] = process.argv.slice(2);
const EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const DBG = 9373;
mkdirSync(OUT, { recursive: true });
const profile = join(tmpdir(), `horizon-proto-s-${process.pid}-${Date.now()}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${DBG}`, `--user-data-dir=${profile}`, "--no-first-run",
  "--disable-extensions", "--allow-file-access-from-files", "--hide-scrollbars", "about:blank"], { stdio: "ignore" });
let ws, seq = 0; const pending = new Map(); const errors = []; const checks = []; const shots = [];
const send = (method, params = {}) => { const id = ++seq; ws.send(JSON.stringify({ id, method, params })); return new Promise((res, rej) => pending.set(id, { res, rej })); };
const evaluate = async (e) => { const r = await send("Runtime.evaluate", { expression: e, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.text + " " + (r.exceptionDetails.exception?.description || "")); return r.result.value; };
const check = (name, ok, detail = "") => { checks.push({ name, ok: !!ok, detail }); console.log(`${ok ? "OK " : "KO "} ${name}${detail ? " — " + detail : ""}`); };
const BASE = pathToFileURL(resolve(ROOT, "s-scene-decision", "index.html")).href;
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


// Contraste WCAG du texte : couleur effective sur le premier fond opaque des ancêtres
const CONTRAST = `(() => {
  const parse = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p[3] ?? 1 }; };
  const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const bgOf = (el) => { for (let n = el; n; n = n.parentElement) { const c = parse(getComputedStyle(n).backgroundColor); if (c && c.a > 0.9) return c; } return parse(getComputedStyle(document.body).backgroundColor); };
  const out = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(".bar *, .work *")) {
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
const past = "JSON.stringify([...document.querySelectorAll('.day.observed .fill, .day.closed .fill')].map((f) => f.style.getPropertyValue('--h')))";
const pick = (d) => evaluate(`document.querySelector('#seg [data-d="${d}"]').click(), true`);
const verdict = () => evaluate("document.querySelector('#verdict').textContent");
let frame = 0;
async function grab(n = 1, every = 40) {   // images de la séquence (format JPEG, réduit) pour la vidéo silencieuse
  if (!FRAMES) return;
  for (let i = 0; i < n; i++) {
    const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 80 });
    writeFileSync(join(FRAMES, `f${String(frame++).padStart(4, "0")}.jpg`), Buffer.from(r.data, "base64"));
    await sleep(every);
  }
}

async function main() {
  if (FRAMES) mkdirSync(FRAMES, { recursive: true });
  for (let i = 0; i < 60 && !ws; i++) { try { const r = await fetch(`http://127.0.0.1:${DBG}/json/new?about:blank`, { method: "PUT" }); if (r.ok) ws = new WebSocket((await r.json()).webSocketDebuggerUrl); } catch { await sleep(250); } }
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { const p = pending.get(m.id); pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); } if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description?.slice(0, 300)); };
  await new Promise((r) => { ws.onopen = r; });
  await send("Page.enable"); await send("Runtime.enable");

  // 1. Parcours ordinateur : liste filtrée → produit → 15 → 17 → 19 → retour → fermeture
  await size(1366, 900);
  await open("/liste?rayon=%C3%89picerie");
  check("liste : filtre « Épicerie » lu depuis l'URL", await evaluate("document.querySelector('#f-rayon').value === 'Épicerie' && document.querySelectorAll('#rows li').length === 2"));
  await shot("scene-liste-1366-clair");
  await evaluate("document.querySelector('button.row[data-id=cafe]').click(), true"); await sleep(400);
  check("ouverture : focus sur « Liste » (retour)", await evaluate("document.activeElement.id === 'close'"));
  check("état initial : 15 juin, aucune perte", (await verdict()).includes("aucune vente perdue"), await verdict());
  const p0 = await evaluate(past);
  await grab(12);
  await pick(17); await grab(14, 25);
  check("17 juin : juste suffisant, sans perte", (await verdict()).includes("juste suffisant"), await verdict());
  await grab(10);
  await pick(19); await grab(14, 25);
  check("19 juin : 12 ventes perdues les 17 et 18", /12.*17 et 18/.test(await verdict()), await verdict());
  check("passé fixe entre scénarios", (await evaluate(past)) === p0);
  check("perte sous la ligne, zéro distinct (16 : zéro sans perte)", await evaluate("!!document.querySelector('#plot [data-d=\"16\"] .zero-tick') && document.querySelector('#plot [data-d=\"16\"] .lost').classList.contains('none') && !document.querySelector('#plot [data-d=\"17\"] .lost').classList.contains('none')"));
  check("inconnu et fermé distincts", await evaluate("document.querySelector('#plot [data-d=\"6\"]').classList.contains('unknown') && document.querySelector('#plot [data-d=\"8\"]').classList.contains('closed') && !document.querySelector('#plot [data-d=\"6\"] .zero-tick')"));
  check("annotation datée visible", await evaluate("document.querySelector('#note').classList.contains('on') && /17–18 juin/.test(document.querySelector('#note-text').textContent)"));
  check("recommandation inchangée pendant la simulation", await evaluate("document.querySelector('.reco').textContent.includes('attendue le 15')"));
  check("fourchette indisponible annoncée, aucune bande", await evaluate("document.querySelector('.band-off').textContent.includes('Fourchette indisponible')"));
  await grab(10);
  // détail du 17 au clavier
  await evaluate("document.querySelector('#plot [data-d=\"17\"]').click(), true"); await sleep(300); await grab(10);
  const led = await evaluate("document.querySelector('#detail').hidden + ' ' + document.querySelector('#ledger').textContent");
  check("détail du 17 : 6 ventes perdues", led.includes("Ventes potentielles perdues6"), led.slice(0, 160));
  await shot("scene-1366-clair", { full: true });
  check("contrastes du texte (clair)", (await evaluate(CONTRAST)).length === 0, JSON.stringify(await evaluate(CONTRAST)).slice(0, 300));
  await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 }); await sleep(150);
  check("Échap ferme le détail et rend le focus au jour", await evaluate("document.querySelector('#detail').hidden && document.activeElement.dataset.d === '17'"));
  await send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "ArrowRight", code: "ArrowRight", windowsVirtualKeyCode: 39 }); await sleep(50);
  check("flèches dans le graphique", await evaluate("document.activeElement.dataset.d === '18'"));
  await evaluate("document.querySelector('#seg [aria-checked=true]').focus(), true");
  await send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "ArrowLeft", code: "ArrowLeft", windowsVirtualKeyCode: 37 }); await sleep(100);
  check("flèches dans le choix de date (19 → 17)", (await verdict()).includes("17 juin"));
  await evaluate("document.querySelector('#reset').click(), true"); await sleep(350); await grab(12);
  check("retour à l'état initial", (await verdict()).includes("aucune vente perdue") && await evaluate("document.querySelector('#reset').hidden && document.activeElement.dataset.d === '15'"));
  await evaluate("document.querySelector('#close').click(), true"); await sleep(200);
  check("fermeture : liste, filtres et focus retrouvés", await evaluate("location.hash.includes('rayon=') && document.querySelector('#f-rayon').value === 'Épicerie' && document.activeElement.dataset.id === 'cafe'"));
  await grab(6);

  // 2. Sombre
  await open("/produit/cafe", { theme: "dark" }); await pick(19); await sleep(400);
  await shot("scene-1366-sombre", { full: true });
  check("contrastes du texte (sombre)", (await evaluate(CONTRAST)).length === 0, JSON.stringify(await evaluate(CONTRAST)).slice(0, 300));

  // 3. Mobile : une action à la fois
  await size(390, 844, true);
  await open("/liste?motif=reception");
  check("mobile : liste seule", await evaluate("getComputedStyle(document.querySelector('.scene')).display === 'none'"));
  await evaluate("document.querySelector('button.row[data-id=cafe]').click(), true"); await sleep(300);
  check("mobile : produit seul", await evaluate("getComputedStyle(document.querySelector('.list')).display === 'none'"));
  await pick(19); await sleep(400);
  await shot("scene-390-clair");
  await shot("scene-390-clair-complet", { full: true });
  const tap = await evaluate("[...document.querySelectorAll('#seg button, #close')].every((n) => n.getBoundingClientRect().height >= 44)");
  check("mobile : cibles tactiles ≥ 44 px", tap);
  await evaluate("document.querySelector('#plot [data-d=\"18\"]').click(), true"); await sleep(300);
  check("mobile : feuille de détail, focus dedans", await evaluate("document.activeElement.id === 'detail'"));
  await shot("scene-390-detail");
  await evaluate("document.querySelector('#dt-close').click(), true");
  await evaluate("document.querySelector('#close').click(), true"); await sleep(200);
  check("mobile : retour liste, filtre conservé", await evaluate("document.querySelector('#f-motif').value === 'reception' && getComputedStyle(document.querySelector('.list')).display !== 'none'"));

  // 4. Débordement horizontal et mouvement réduit
  for (const [w, h, m] of [[320, 720, true], [375, 812, true], [390, 844, true], [768, 1024, true], [1366, 900, false], [1920, 1080, false]]) {
    await size(w, h, m); await open("/produit/cafe"); await pick(19); await sleep(350);
    const o = await overflow();
    const who = o > 0 ? await evaluate("[...document.querySelectorAll('body *')].filter((n) => n.getBoundingClientRect().right > document.documentElement.clientWidth + 1).slice(0, 3).map((n) => n.className || n.tagName).join(', ')") : "";
    check(`aucun débordement horizontal à ${w} px`, o <= 0, `+${o}px ${who}`);
    if (w === 320) await shot("scene-320-clair");
  }
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
  await size(1366, 900); await open("/produit/cafe");
  const dur = await evaluate("getComputedStyle(document.querySelector('.fill')).transitionDuration");
  await pick(19); await sleep(50);
  check("mouvement réduit : aucune transition, jours modifiés marqués", dur.split(",").every((t) => parseFloat(t) === 0) && await evaluate("document.querySelectorAll('.day.changed').length === 8"), dur);

  check("aucune erreur JavaScript", errors.length === 0, errors.join(" | ").slice(0, 300));
}
try { await main(); } catch (e) { console.error("ÉCHEC", e); check("exécution complète", false, String(e).slice(0, 300)); }
finally {
  writeFileSync(REPORT, JSON.stringify({ checks, errors, shots, frames: frame }, null, 1));
  const ko = checks.filter((c) => !c.ok).length;
  console.log(`${checks.length - ko}/${checks.length} OK`);
  try { ws?.close(); } catch { /* */ } edge.kill(); await sleep(800); try { rmSync(profile, { recursive: true, force: true }); } catch { /* verrou */ }
}
