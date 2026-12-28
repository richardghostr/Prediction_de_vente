// Chargeur des modules purs de l'interface (M06-L01) : ils n'importent rien, donc une URL `data:` suffit et
// évite toute dépendance au type de paquet (ESM / CommonJS) de la version de Node installée.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const JS = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "src", "web", "assets", "js");

export async function load(name) {
  const src = readFileSync(join(JS, name), "utf8");
  if (/^\s*import\s/m.test(src)) throw new Error(`${name} importe un autre module : il n'est plus pur`);
  return import("data:text/javascript;charset=utf-8," + encodeURIComponent(src));
}
