"""Assemble un prototype M06 en un seul fichier HTML (CSS et JS en ligne), ouvrable hors ligne par double-clic.

Usage : python docs/module_06/prototypes/build_standalone.py
Aucune dépendance ; aucune ressource externe ; le résultat est régénéré à l'identique depuis les sources.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGETS = {"d-signature-pro": "horizon-signature-pro.html", "s-scene-decision": "horizon-scene-decision.html"}


def build(folder: str, out_name: str) -> Path:
    base = ROOT / folder
    html = (base / "index.html").read_text(encoding="utf-8")

    def css(m: re.Match) -> str:
        return "<style>\n" + (base / m.group(1)).resolve().read_text(encoding="utf-8") + "</style>"

    def js(m: re.Match) -> str:
        code = (base / m.group(1)).resolve().read_text(encoding="utf-8").replace("</script", "<\\/script")
        return "<script>\n" + code + "</script>"

    html = re.sub(r'<link rel="stylesheet" href="([^"]+)">', css, html)
    html = re.sub(r'<script src="([^"]+)"></script>', js, html)
    if re.search(r'(src|href)="(?!#|https?:)[^"]+\.(js|css)"', html):
        raise SystemExit(f"{folder} : ressource locale non intégrée")
    out = ROOT / out_name
    out.write_text(html, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    for folder, name in TARGETS.items():
        p = build(folder, name)
        print(f"{p.name} : {p.stat().st_size // 1024} Kio")
