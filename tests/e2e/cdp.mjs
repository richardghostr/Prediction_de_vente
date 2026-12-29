// Outils CDP partagés des recettes M06 (L03 et suivants) : Edge headless, plusieurs onglets dans le même contexte
// (cookies partagés, comme deux onglets d'une même personne), sans dépendance npm. Aucune donnée réelle.
import { spawn } from "node:child_process";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Navigateur : Edge sous Windows (poste de développement), Chrome ou Chromium ailleurs (CI Linux) ;
// HORIZON_BROWSER force un chemin. HORIZON_BROWSER_NO_SANDBOX=1 seulement pour un exécuteur de CI jetable.
import { existsSync } from "node:fs";
const EDGE = process.env.HORIZON_BROWSER || [
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser",
].find((x) => existsSync(x));
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export function report(name) {
  const checks = [];
  const check = (id, ok, detail = "") => {
    checks.push({ id, ok: !!ok, detail: String(detail).slice(0, 300) });
    console.log(`${ok ? "OK " : "KO "} ${id}${detail ? " — " + String(detail).slice(0, 200) : ""}`);
  };
  return { name, checks, check };
}

export async function launch(port = 9390) {
  const profile = join(tmpdir(), `horizon-cdp-${process.pid}-${Date.now()}`);
  const edge = spawn(EDGE, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--window-size=1366,768",
    ...(process.env.HORIZON_BROWSER_NO_SANDBOX === "1" ? ["--no-sandbox"] : []), "about:blank"], { stdio: "ignore" });
  const open = async () => {
    for (let i = 0; i < 80; i++) {
      try {
        const r = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" });
        if (r.ok) { const t = await r.json(); return Tab.connect(t.webSocketDebuggerUrl, t.id, port); }
      } catch { /* démarrage */ }
      await sleep(250);
    }
    throw new Error("Edge ne répond pas");
  };
  const close = async () => {
    edge.kill();
    await sleep(800);
    try { rmSync(profile, { recursive: true, force: true }); } catch { /* profil verrouillé */ }
  };
  return { open, close };
}

export class Tab {
  static async connect(url, id, port) {
    const t = new Tab();
    t.id = id; t.port = port; t.seq = 0; t.pending = new Map(); t.errors = []; t.paused = []; t.requests = []; t.nav = 0; t.bytes = 0;
    t.ws = new WebSocket(url);
    t.ws.onmessage = (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id && t.pending.has(m.id)) { const p = t.pending.get(m.id); t.pending.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); }
      if (m.method === "Runtime.exceptionThrown") t.errors.push(m.params.exceptionDetails?.exception?.description?.slice(0, 200));
      if (m.method === "Fetch.requestPaused") t.paused.push(m.params);
      if (m.method === "Network.requestWillBeSent") t.requests.push(m.params.request.url);
      if (m.method === "Network.loadingFinished") t.bytes += m.params.encodedDataLength || 0;
    };
    await new Promise((r) => { t.ws.onopen = r; });
    await t.send("Page.enable"); await t.send("Runtime.enable"); await t.send("Network.enable");
    return t;
  }
  send(method, params = {}) { const id = ++this.seq; this.ws.send(JSON.stringify({ id, method, params })); return new Promise((res, rej) => this.pending.set(id, { res, rej })); }
  async eval(expression) {
    const r = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  }
  async waitFor(expr, timeout = 30000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeout) { try { if (await this.eval(expr)) return true; } catch { /* chargement */ } await sleep(100); }
    return false;
  }
  settled(timeout = 30000) {
    return this.waitFor("!!document.querySelector('#view') && !document.querySelector('#view .skel') && !document.querySelector('#boot')", timeout);
  }
  async goto(url) {
    const u = new URL(url); u.searchParams.set("r", String(++this.nav));
    await this.send("Page.navigate", { url: u.toString() });
    await sleep(300);
    await this.waitFor("document.readyState === 'complete' && !document.querySelector('#boot')");
  }
  async size(width, height, scale = 1) {
    await this.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile: width < 800 });
    await sleep(300);
  }
  async shot(dir, name, full = false) {
    mkdirSync(dir, { recursive: true });
    await sleep(300);
    const r = await this.send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full });
    writeFileSync(join(dir, `${name}.png`), Buffer.from(r.data, "base64"));
  }
  async key(k, code, extra = {}) {
    const base = { key: k, code, windowsVirtualKeyCode: extra.vk || k.toUpperCase().charCodeAt(0), modifiers: extra.modifiers || 0 };
    await this.send("Input.dispatchKeyEvent", { type: "keyDown", ...base, text: extra.text });
    await this.send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
    await sleep(120);
  }
  /** Précédent (-1) ou suivant (+1) par l'historique du navigateur (sans évaluer de script pendant la navigation). */
  async history(step) {
    const h = await this.send("Page.getNavigationHistory");
    const e = h.entries[h.currentIndex + step];
    if (e) await this.send("Page.navigateToHistoryEntry", { entryId: e.id });
    await sleep(1200);
    await this.waitFor("document.readyState === 'complete'", 10000);
  }
  text(sel = "#view") { return this.eval(`(document.querySelector(${JSON.stringify(sel)})?.innerText || "")`); }
  click(sel) { return this.eval(`(() => { const e = document.querySelector(${JSON.stringify(sel)}); if (!e) return false; e.click(); return true; })()`); }
  hash() { return this.eval("location.hash"); }
  async login(base, cred, { theme = "light", mode = "simple" } = {}) {
    await this.goto(`${base}/`);
    // session ouverte (vue, ou compte sans espace) : déconnexion puis retour à l'écran de connexion
    if (!(await this.waitFor("!!document.querySelector('#auth-form')", 8000))) {
      await this.eval("fetch('/api/auth/logout', {method: 'POST', headers: {'X-CSRF-Token': decodeURIComponent((document.cookie.match(/horizon_csrf=([^;]+)/) || [])[1] || '')}}).then(() => true)");
      await this.goto(`${base}/`);
      await this.waitFor("!!document.querySelector('#auth-form')");
    }
    await this.eval(`(() => { const f = document.querySelector('#auth-form');
      const set = (n, v) => { const i = f.querySelector('[name=' + n + ']'); i.value = v; i.dispatchEvent(new Event('input', {bubbles: true})); };
      set('email', ${JSON.stringify(cred.email)}); set('password', ${JSON.stringify(cred.password)});
      f.requestSubmit(); return true; })()`);
    await this.waitFor("!document.querySelector('#auth-form') && !document.querySelector('#boot') && !!document.querySelector('#view')");
    await this.eval(`localStorage.setItem('horizon.mode', JSON.stringify(${JSON.stringify(mode)})), localStorage.setItem('horizon.theme', ${JSON.stringify(theme)}), true`);
  }
  async view(base, space, v, params = "") {
    await this.goto(`${base}/#/${encodeURIComponent(space)}/${v}${params}`);
    await this.settled();
    await sleep(400);
  }
  close() { try { this.ws.close(); } catch { /* */ } return fetch(`http://127.0.0.1:${this.port}/json/close/${this.id}`).catch(() => {}); }
}

/** Session HTTP Node séparée (administrateur, autre appareil). */
export async function httpSession(base, cred) {
  const r = await fetch(`${base}/api/auth/login`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email: cred.email, password: cred.password }) });
  const cookies = (r.headers.getSetCookie?.() || []).map((c) => c.split(";")[0]);
  const csrf = decodeURIComponent((cookies.find((c) => c.startsWith("horizon_csrf=")) || "=").split("=")[1] || "");
  const call = (method, path, body, raw = false) => fetch(`${base}/api${path}`, { method, headers: { Cookie: cookies.join("; "),
    ...(raw ? {} : { "Content-Type": "application/json" }), ...(method === "GET" ? {} : { "X-CSRF-Token": csrf }) },
    body: raw ? body : body ? JSON.stringify(body) : undefined });
  return { ok: r.ok, call };
}

export function save(path, rep, extra = {}) {
  const ko = rep.checks.filter((c) => !c.ok).length;
  writeFileSync(path, JSON.stringify({ name: rep.name, ok: rep.checks.length - ko, total: rep.checks.length, checks: rep.checks, ...extra }, null, 1));
  console.log(`\n${rep.checks.length - ko}/${rep.checks.length} contrôles réussis`);
  return ko;
}
