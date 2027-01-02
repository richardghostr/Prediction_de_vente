"""M06-L10-BIS (lot K) : construit docs/module_06/revue_l10_bis/index.html (hors ligne, autonome).

Entrées : captures/avant/captures.json et captures/apres/captures.json (même outil `captures_m06_l10.mjs`, mêmes données,
même rôle, mêmes résolutions et thèmes ; seul le code servi change), et facultativement
captures/commercial/captures.json (scénario commercial, `captures_m06_l10_bis_commercial.mjs`).
La police Inter est copiée dans le dossier : la page ne lit rien hors de lui.

  python tests/e2e/build_gallery_m06_l10_bis.py docs/module_06/revue_l10_bis
"""
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out_dir = Path(sys.argv[1])
cap = out_dir / "captures"


def load(name):
    p = cap / name / "captures.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


avant, apres, com = load("avant"), load("apres"), load("commercial")
views = {}
for side, m in (("avant", avant), ("apres", apres)):
    for c in (m or {}).get("captures", []):
        v = views.setdefault(c["id"], {"id": c["id"], "title": c["title"], "caption": c["caption"], "variants": {}})
        v["variants"].setdefault(f'{c["device"]}-{c["theme"]}', {})[side] = {"w": c["width"], "h": c["height"],
                                                                              "js": c.get("js_errors", 0)}
commercial = [{"id": c["id"], "title": c["title"], "caption": c["caption"], "device": c["device"], "theme": c["theme"]}
              for c in (com or {}).get("captures", [])]
data = {"avant": {k: (avant or {}).get(k) for k in ("sha", "taken_on", "browser")},
        "apres": {k: (apres or {}).get(k) for k in ("sha", "taken_on", "browser")},
        "commercial": {"sha": (com or {}).get("sha"), "captures": commercial},
        "views": [views[k] for k in sorted(views)]}
(out_dir / "fonts").mkdir(parents=True, exist_ok=True)
shutil.copyfile(ROOT / "src/web/assets/fonts/inter-latin.woff2", out_dir / "fonts/inter-latin.woff2")
tpl = (Path(__file__).parent / "gallery_m06_l10_bis.template.html").read_text(encoding="utf-8")
sha = html.escape(str(data["apres"]["sha"]))
(out_dir / "index.html").write_text(tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__SHA__", sha),
                                    encoding="utf-8")
print(len(views), "vues comparées,", len(commercial), "captures commerciales")
