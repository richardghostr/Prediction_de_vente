// M06-L03 : composants de production (components.js). Sens métier des variations, échappement, aucune valeur
// inventée. Le module importe ui.js : copie dans un dossier temporaire avec un document minimal (aucun rendu).
import { test } from "node:test";
import assert from "node:assert/strict";
import { cpSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const JS = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "src", "web", "assets", "js");
const dir = mkdtempSync(join(tmpdir(), "horizon-components-"));
for (const f of ["components.js", "ui.js", "errors.js", "capabilities.js"]) cpSync(join(JS, f), join(dir, f));
writeFileSync(join(dir, "package.json"), '{"type": "module"}');
globalThis.document = { addEventListener() {}, querySelector() { return null; }, querySelectorAll() { return []; }, documentElement: { dataset: {} } };
globalThis.window = globalThis;
globalThis.localStorage = { getItem() { return null; }, setItem() {} };
const C = await import(pathToFileURL(join(dir, "components.js")).href);
process.on("exit", () => rmSync(dir, { recursive: true, force: true }));

test("variation : couleur selon le sens métier, flèche et texte toujours présents", () => {
  assert.match(C.variation(0.12, { sense: "up" }), /class="var favorable"/);
  assert.match(C.variation(-0.12, { sense: "up" }), /class="var defavorable"/);
  assert.match(C.variation(0.12, { sense: "down" }), /class="var defavorable"/);   // ex. ruptures en hausse
  assert.match(C.variation(0.12), /class="var neutral"/);
  assert.match(C.variation(-0.114, { sense: "up" }), /−11,4\u00a0%/); // M06-L04 (D-M06-40) : espace insécable avant %
  assert.match(C.variation(0.001, { sense: "up" }), /class="var neutral".*stable/s); // variation négligeable : « stable », jamais « −0,0 % »
  assert.match(C.variation(0.2, { sense: "up" }), /évolution favorable/);         // jamais la couleur seule
});

test("variation absente : rien n'est affiché (jamais un zéro inventé)", () => {
  assert.equal(C.variation(null), "");
  assert.equal(C.variation(undefined), "");
  assert.equal(C.variation(Number.NaN), "");
});

test("échappement des textes venus des données", () => {
  const evil = '<img src=x onerror="alert(1)">';
  for (const html of [C.statusItem({ level: "warning", title: evil, detail: evil, action: { href: '"><script>', label: evil } }),
    C.kpiAction({ label: evil, reason: evil, action: { href: "#/x", label: evil } }),
    C.kpiCell({ label: evil, value: "1", meta: [evil] }), C.sectionHead(evil)]) {
    assert.doesNotMatch(html, /<img|<script/);
  }
});

test("indicateur non calculable : une raison et une action, jamais « — »", () => {
  const html = C.kpiAction({ label: "Chiffre d'affaires prévu", reason: "Prix absents.", action: { href: "#/s/fill", label: "Compléter les prix" } });
  assert.doesNotMatch(html, /—/);
  assert.match(html, /Compléter les prix/);
  assert.doesNotMatch(C.kpiAction({ label: "x", reason: "y" }), /<a /);           // lecteur : aucune action proposée
});
