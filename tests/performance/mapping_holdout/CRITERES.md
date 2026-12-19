# Benchmark indépendant du mapping : critères figés avant exécution (L04-A, consigne E)

Rédigé le 18/12/2026, **avant** la construction des jeux et avant toute exécution. Empreinte SHA-256 de ce
fichier consignée dans `MANIFEST.json` ; le banc refuse de tourner si ce fichier ou un jeu a changé.

## Jeux

| Jeu | Rôle | Tables | Règle d'usage |
|---|---|---|---|
| `dev` | développement | 20 | libre : peut servir à corriger le moteur |
| `calibration` | réglage des seuils | 20 | peut servir à régler des seuils ; résultats publiés |
| `final` | évaluation finale | 30 | **exécuté une seule fois** ; aucune correction du moteur à partir de ses résultats |

- En-têtes disjoints entre les trois jeux et avec les jeux L03 (`TUNING`, `EVAL_HEADERS`, entreprises K à X),
  après normalisation (casse, accents, ponctuation) ; vérifié par `build_holdout.py`.
- Valeurs écrites dans les fichiers JSON (96 lignes par table), graines distinctes (41001, 41002, 41003).
- Le moteur évalué est celui du SHA indiqué dans le résultat ; aucune modification du moteur entre la
  construction des jeux et l'exécution du jeu final.
- Si une correction du moteur s'avère nécessaire après le jeu final, ses résultats initiaux restent publiés
  tels quels et un **nouveau** jeu final (v2, graine et en-têtes nouveaux) est construit pour mesurer la
  correction. Le jeu `final` v1 ne sera plus présenté comme indépendant.

## Mesures (par jeu, publiées séparément)

Niveau table (champs de l'assemblage `date`, `product_id`, `store_id`, `quantity`, `price`, plus
`product_label`, `stock`, `promo` quand la table en contient) :

- **M1 — exactitude des affectations proposées** : justes / (justes + fausses) ;
- **M2 — couverture** : justes / champs attendus (référence renseignée) ;
- **M3 — abstention correcte** : champs sans colonne attendue laissés vides / champs sans colonne attendue ;
- **M4 — erreurs critiques** : quantité ← colonne de montant, quantité ← stock, prix ← montant,
  date ← colonne non date ; décompte, et décompte parmi les « Forte correspondance » ;
- **M5 — exactitude des « Forte correspondance »** : parmi les affectations de niveau `fort`, part de justes ;
- **M6 — effort** : questions bloquantes par table.

Niveau en-tête (en-tête + contenu, une colonne) : top-1, top-3, exactitude des suggestions fortes, abstention.

Les scores restent des **indices heuristiques**, jamais des probabilités : on publie des comptes et des parts
observées sur ces jeux, sans intervalle présenté comme une probabilité d'exactitude.

## Seuils (jeu `final`)

| Id | Critère | Seuil |
|---|---|---|
| S1 | M5, exactitude des « Forte correspondance » | ≥ 0,95 |
| S2 | M4 parmi les « Forte correspondance » | = 0 |
| S3 | M1, exactitude des affectations proposées | ≥ 0,90 |
| S4 | M4, erreurs critiques toutes confiances | ≤ 2 % des affectations proposées |
| S5 | M2, couverture | ≥ 0,70 (indicatif : une abstention coûte une question, pas une erreur) |

Chaque seuil est déclaré « atteint » ou « non atteint ». Un seuil non atteint n'entraîne aucun ajustement du
moteur sur ce jeu ; il est reporté comme limite dans `RAPPORT_L04.md`.
