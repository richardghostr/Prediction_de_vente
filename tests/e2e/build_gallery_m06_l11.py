"""M06-L11 §9 : construit docs/module_06/revue_l11/index.html (hors ligne, autonome) depuis captures/captures.json.

La police Inter est copiée dans le dossier ; la page ne lit rien hors de lui. Trois parcours (pilotage,
approvisionnement, import) sont des suites de captures déjà prises, sans son ni animation.

  python tests/e2e/build_gallery_m06_l11.py docs/module_06/revue_l11
"""
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out_dir = Path(sys.argv[1])
m = json.loads((out_dir / "captures" / "captures.json").read_text(encoding="utf-8"))
views = {}
for c in m["captures"]:
    v = views.setdefault(c["id"], {"id": c["id"], "title": c["title"], "caption": c["caption"], "url": c["url"], "variants": []})
    v["variants"].append({"size": c["size"], "theme": c["theme"], "w": c["width"], "h": c["height"], "js": c.get("js_errors", 0)})
SEQ = [("Pilotage", "Chiffre d'affaires, comparaison de périodes, famille en baisse, donnée inconnue, prévisions.",
        ["01", "03", "05", "15", "07", "08"]),
       ("Approvisionnement", "Situation, file de travail, proposition actuelle, simulation, jeu périmé, suivi.",
        ["10", "11", "12", "16", "13", "14", "17"]),
       ("Import", "État des données, import, qualité, versions, référentiel produits.", ["22", "19", "23", "24", "25", "18"])]
data = {"sha": m["sha"], "date": m["taken_on"], "browser": m["browser"], "server": m["server"],
        "views": [views[k] for k in sorted(views)],
        "seq": [{"name": n, "text": t, "ids": [i for i in ids if i in views]} for n, t, ids in SEQ],
        "js_errors": sum(c.get("js_errors", 0) for c in m["captures"]), "count": len(m["captures"])}
(out_dir / "fonts").mkdir(parents=True, exist_ok=True)
shutil.copyfile(ROOT / "src/web/assets/fonts/inter-latin.woff2", out_dir / "fonts/inter-latin.woff2")
tpl = (Path(__file__).parent / "gallery_m06_l11.template.html").read_text(encoding="utf-8")
(out_dir / "index.html").write_text(tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
                                    .replace("__SHA__", html.escape(str(m["sha"]))), encoding="utf-8")
print(len(views), "vues,", data["count"], "captures,", data["js_errors"], "erreur(s) JS")
