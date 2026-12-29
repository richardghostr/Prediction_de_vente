"""Fixtures IDENTIFIÉES de la recette M06-L05 (scénarios absents des jeux M05 réutilisés).

  python tests/e2e/make_m06_l05_fixtures.py        # réécrit tests/e2e/fixtures/m06_l05_motifs.json

Chaque motif est copié du catalogue réel (`src.inventory.recommend._reason`, lui-même tiré de
`src.inventory.eligibility.CATALOG`) : la recette n'invente aucun texte. Les fixtures ne servent qu'à réécrire, DANS
le navigateur, la réponse d'une fiche existante pour vérifier son affichage ; elles ne touchent ni le serveur, ni les
moteurs, ni les données. `tests/unit/test_m06_l05_fixtures.py` vérifie que le fichier suit le catalogue.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "fixtures" / "m06_l05_motifs.json"

# scénario §15 → motif(s) du catalogue appliqué(s) à la fiche réécrite
SCENARIOS = {
    "05-reception-incertaine": ["date_reception_inconnue"],
    "07-stock-ancien": ["releve_trop_ancien"],
    "08-disponible-negatif": ["disponible_negatif_declare"],
    "10-reprise-activite": ["reprise_apres_absence"],
    "12-historique-court": ["historique_court_ML45", "historique_insuffisant"],
    "14-contraintes-incompatibles": ["contraintes_incompatibles"],
    "15-fournisseur-variable": ["melange_delais_non_controle"],
    "16-plusieurs-fournisseurs": ["fournisseur_non_determine"],
    "18-devise-inconnue": ["devise_inconnue"],
    "20-quantite-fractionnaire": ["pas_de_commande_inconnu"],
}


def build() -> dict:
    sys.path.insert(0, str(ROOT))
    from src.inventory import recommend as R
    codes = sorted({c for v in SCENARIOS.values() for c in v})
    return {"source": "src.inventory.recommend._reason (catalogue eligibility.CATALOG)", "scenarios": SCENARIOS,
            "motifs": {c: R._reason(c) for c in codes}}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"écrit : {OUT.relative_to(ROOT)}")
