// Préparation des données de la recette M06-L02 sur l'instance QA isolée (jamais le port 8000 ni workspaces/) :
// un espace synthétique « réseau » de 40 magasins (recherche du périmètre, listes longues) et des espaces vides
// (menu des espaces au-delà de 8). Idempotent : un espace existant n'est ni recréé ni réimporté s'il a déjà des données. Données fabriquées
// par une graine fixe, aucune donnée personnelle. Usage : node tests/e2e/setup_m06_l02.mjs <port> <creds.json>
import { readFileSync } from "node:fs";

const [PORT, CREDS] = process.argv.slice(2);
const BASE = `http://127.0.0.1:${PORT}`;
const creds = JSON.parse(readFileSync(CREDS, "utf8"));

const r = await fetch(`${BASE}/api/auth/login`, { method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ email: creds.a.email, password: creds.a.password }) });
if (!r.ok) throw new Error(`connexion ${r.status}`);
const cookies = (r.headers.getSetCookie?.() || []).map((c) => c.split(";")[0]);
const csrf = decodeURIComponent((cookies.find((c) => c.startsWith("horizon_csrf=")) || "=").split("=")[1] || "");
const call = (method, path, body, raw = false) => fetch(`${BASE}/api${path}`, { method,
  headers: { Cookie: cookies.join("; "), ...(raw ? {} : { "Content-Type": "application/json" }), ...(method === "GET" ? {} : { "X-CSRF-Token": csrf }) },
  body: raw ? body : body ? JSON.stringify(body) : undefined });

const spaces = await (await call("GET", "/spaces")).json();
const byName = (n) => spaces.find((s) => s.name === n);

async function space(name) {
  const got = byName(name);
  if (got) return { id: got.id, created: false };
  const c = await call("POST", "/spaces", { name, organization_id: creds.a.org });
  if (c.status !== 201) throw new Error(`création ${name} : ${c.status} ${await c.text()}`);
  return { id: (await c.json()).id, created: true };
}

// Générateur congruentiel à graine fixe (aucune graine scientifique réservée n'est concernée : rejeu d'interface).
let seed = 6202;
const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);

const net = await space("Recette L02 réseau de 40 magasins");
if (!(await (await call("GET", `/spaces/${net.id}`)).json()).has_data) {
  const lines = ["Jour;Magasin;Article;Qte;Prix;Promo"];
  const start = Date.UTC(2025, 4, 1);
  for (let d = 0; d < 150; d++) {
    const day = new Date(start + d * 86400000);
    const ds = `${String(day.getUTCDate()).padStart(2, "0")}/${String(day.getUTCMonth() + 1).padStart(2, "0")}/${day.getUTCFullYear()}`;
    for (let m = 1; m <= 40; m++) for (const p of ["A1", "B2"]) {
      lines.push(`${ds};R${String(m).padStart(2, "0")};${p};${1 + Math.floor(rnd() * 9)};${p === "A1" ? "2,50" : "4,10"};0`);
    }
  }
  const fd = new FormData();
  fd.append("file", new Blob([lines.join("\n")], { type: "text/csv" }), "reseau.csv");
  const up = await call("POST", `/spaces/${net.id}/upload`, fd, true);
  if (!up.ok) throw new Error(`upload ${up.status} ${await up.text()}`);
  const u = await up.json();
  const mapping = { ...u.mapping, date: "Jour", store_id: "Magasin", product_id: "Article", quantity: "Qte" };
  const imp = await call("POST", `/spaces/${net.id}/import`, { upload_id: u.upload_id, mapping, missing_days: "zero", holidays: "FR" });
  if (!imp.ok) throw new Error(`import ${imp.status} ${(await imp.text()).slice(0, 400)}`);
}
for (let i = 1; i <= 4; i++) await space(`Recette L02 espace vide ${i}`);
const after = await (await call("GET", "/spaces")).json();
const s = await (await call("GET", `/spaces/${net.id}`)).json();
console.log(JSON.stringify({ reseau: net.id, n_stores: s.n_stores, espaces: after.length }));
