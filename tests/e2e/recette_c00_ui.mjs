// Recette C00 : texte affiché par une page (lecture seule).
//   node tests/e2e/recette_c00_ui.mjs <port> <creds.json> <espace> <texte attendu> [vue] [paramètres]
import { readFileSync } from "node:fs";
import { launch, sleep } from "./cdp.mjs";

const [port, credsPath, space, expected, view = "stocks", params = "?tab=apercu"] = process.argv.slice(2);
const base = `http://127.0.0.1:${port}`;
const creds = JSON.parse(readFileSync(credsPath, "utf8"));
const b = await launch();
let text = "";
try {
  const t = await b.open();
  await t.login(base, creds.a, { theme: "light", mode: "simple" });
  await t.view(base, space, view, params);
  for (let i = 0; i < 40 && !text.includes(expected); i++) {
    await sleep(500);
    text = await t.text();
  }
} finally { await b.close(); }
console.log(text.includes(expected) ? `trouvé : ${expected}` : text.slice(0, 600));
process.exitCode = text.includes(expected) ? 0 : 1;
