"""M06-L10-M : construit docs/module_06/revue_finale/index.html à partir de captures/captures.json (hors ligne).

  python tests/e2e/build_gallery_m06_l10.py docs/module_06/revue_finale tests/e2e/gallery_m06_l10.template.html
"""
import json, sys, html
from pathlib import Path
root = Path(sys.argv[1]); out = root / "index.html"
m = json.loads((root / "captures" / "captures.json").read_text(encoding="utf-8"))
GROUP = {"Accès": "Accès", "Piloter": "Piloter", "Analyser": "Piloter", "Prévoir": "Prévoir", "Approvisionner": "Approvisionner",
         "Préparer": "Données et modèles", "Compte": "Compte et administration", "Administrer": "Compte et administration"}
views = {}
for c in m["captures"]:
    v = views.setdefault(c["id"], {"id": c["id"], "title": c["title"], "group": GROUP.get(c["universe"], c["universe"]), "caption": c["caption"],
                                   "url": c.get("url", ""), "variants": {}})
    v["variants"][f'{c["device"]}-{c["theme"]}'] = {"w": c["width"], "h": c["height"], "js": c.get("js_errors")}
BEFORE = {"01": "01-connexion-1366.png", "02": "18-dashboard-1366-clair-simple.png", "03": "19-forecasts-1366-clair-simple.png",
          "05": "33-fiche-serie-1366.png", "07": "22-models-1366-clair-simple.png", "11": "20-stocks-1366-clair-simple.png",
          "12": "28-stocks-produits-1366.png", "14": "35-fiche-stock-1366.png", "16": "29-stocks-suivi-1366.png",
          "17": "30-stocks-fournisseurs-1366.png", "19": "21-data-1366-clair-simple.png", "29": "38-membres-1366.png"}
for k, f in BEFORE.items():
    if k in views: views[k]["before"] = f
SEQ = [("Piloter", "Lire la semaine, puis comparer les ventes.", ["01", "02", "09", "10", "03"]),
       ("Approvisionner", "De la situation des stocks à une fiche, sa projection et le suivi.", ["11", "12", "13", "14", "15", "16"]),
       ("Préparer", "Données, qualité, versions, référentiel, puis préparation des prévisions.", ["19", "21", "22", "23", "25", "08"])]
data = {"sha": m["sha"], "date": m["taken_on"], "browser": m["browser"], "server": m["server"], "views": list(views.values()),
        "seq": [{"name": n, "text": t, "ids": ids} for n, t, ids in SEQ]}
tpl = (Path(sys.argv[2])).read_text(encoding="utf-8")
out.write_text(tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False)).replace("__SHA__", html.escape(m["sha"])), encoding="utf-8")
print(len(views), "vues")
