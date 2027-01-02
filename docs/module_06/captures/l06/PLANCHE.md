# Planche M06-L06 : Analyses des ventes et fiche Stocks corrigée

Conditions :
- instance QA isolée (port 8061, `HORIZON_TODAY=2025-08-23`), Edge sans interface ;
- données synthétiques :
  - espace « Recette L06 analyses », importé par le parcours guidé M03 (`setup_m06_l06.py`, graine
    d'interface 6403) : EUR et XOF, pièces et kg, 3 % de prix absents, retours, une référence nouvelle, une
    référence arrêtée ;
  - espace M05-L10 réutilisé pour la Synthèse et la fiche Stocks.

Captures produites par `node tests/e2e/planche_m06_l06.mjs`, sans erreur JavaScript, et toutes relues.

Lien GitHub : `https://github.com/richardghostr/Prediction_de_vente/blob/feature/module-06-ux-ui/docs/module_06/captures/l06/`.

| # | Vue | Fichier | À observer |
|---|---|---|---|
| 1 | Synthèse | `01-synthese.png` | page d'accueil, seule vue chargée au démarrage (76 Kio gzip) |
| 2 | Analyse générale | `02-analyse-generale.png` | synthèse en 3 phrases sans causalité, indicateurs avec statut, période bleue / référence grise en tirets |
| 3 | Comparaison N-1 | `03-comparaison-n-1.png` | mêmes dates l'année précédente, dates des deux périodes écrites |
| 4 | Année en cours par mois | `04-annee-en-cours-par-mois.png` | « année en cours » signalée, granularité mensuelle |
| 5 | Par magasin | `05-par-magasin.png` | contributions par magasin, réconciliation, exploration vers les produits |
| 6 | Par produit, détail magasin × produit | `06-par-produit-detail.png` | liens « fiche stock » et « prévision », statut et « partiel » |
| 7 | Contributions | `07-contributions.png` | barres divergentes étiquetées, points dont la somme égale la variation en % |
| 8 | Prix-volume | `08-prix-volume.png` | volume, prix, interaction, non décomposables, nouvelles, absentes ; formule ; aucune cause |
| 9 | Périmètre commun (N-1) | `09-perimetre-commun-n-1.png` | comparables, nouvelles, absentes ; périmètre commun chiffré |
| 10 | Période incomplète | `10-periode-incomplete.png` | début hors historique : « partiel », trou dans la courbe, moyenne par jour « non calculable » |
| 11 | Vues enregistrées | `11-vues-enregistrees.png` | vue personnelle, période relative, renommer et supprimer |
| 12 | Tableau et export | `12-tableau-et-export.png` | « Exporter tout (CSV) », valeur inconnue en fin de liste |
| 13 | Mobile 390 px | `13-mobile.png` | aucun débordement, filtres empilés |
| 14 | Sombre, expert, chiffre d'affaires | `14-sombre-expert.png` | contrat et version de données dans la méthode, devise analysée nommée |
| 15 | Fiche Stocks corrigée | `15-fiche-stocks-commande-recue.png` | commandes : commandé 24, **reçu 10** (auparavant « inconnue »), reste 14 |

Preuves jointes :
- `recette_m06_l06.json` (43/43) ;
- `recette_m06_l05.json` (77/77) ;
- `audit_l06_rapide.json` et `audit_l06_complet.json` (24/24, 0 constat) ;
- `perf_moteur_l06.json`, `perf_navigateur_l06.json`, `perf_ux52_1000.json` ;
- `m05_l10_http.json` (46/46) ;
- `m05_l10_navigateur_passe1.json`, `…passe2.json` et `…passe3_code_final.json` (86/86 chacun).

Les trois lignes S-04 de la capture 15 viennent des passes successives de la recette L05 sur l'espace QA : chaque
passe publie une nouvelle commande avec un identifiant unique.
