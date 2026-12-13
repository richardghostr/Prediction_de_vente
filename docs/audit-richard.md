# Audit des prévisions — entreprise RICHARD (13/12/2026)

Run audité : `20261213-012420` (espace `workspaces/richard`, seul run de cette entreprise).
Toutes les valeurs ci-dessous ont été recalculées à partir des fichiers du run ; aucune n'est estimée.

## 1. Chaîne de traitement vérifiée

| Étape | Constat |
|---|---|
| Fichier importé | export ERP ligne à ligne, 195 656 lignes, 2023-12-14 → 2026-12-13 (63 types d'anomalies injectées, liste `CORRIGE_anomalies_injectees.csv`) |
| Nettoyage | vérifié ligne à ligne contre le corrigé : doublons 1 360/1 360, tests 45/45, dates 1970/2062 45/45, quantités ×100 106/106 sans toucher les 119 ventes pro, prix en centimes 157 sans faux positif, annulations 2 767/2 771 (4 au statut vide, indétectables) |
| Historique quotidien | 91 séries (7 magasins × 13 produits), 92 883 jours, 33 % de jours sans vente, 2,6 ventes/jour/série en moyenne |
| Périodes non fiables | panne S02 (10–14/06/2025) et fermeture S05 (05–25/08/2024) détectées, validées par l'utilisateur : 338 jours exclus de l'apprentissage |
| Découpage | train 2023-12-14 → 2026-06-14, validation 13 semaines (→ 2026-09-13), test 13 semaines (→ 2026-12-13) ; chronologique, origines hebdomadaires, horizon 7 jours |
| Sélection | sur la validation seulement ; le test n'a servi qu'à mesurer |
| Reproductibilité | ré-entraînement à l'identique sur une copie : mêmes scores à 4 décimales |

## 2. Performances mesurées (test, 13 semaines jamais vues)

| Modèle | WAPE jour | WAPE semaine | biais |
|---|---|---|---|
| naïf (veille) | 0,768 | 0,675 | −46,6 % |
| même jour semaine passée | 0,704 | 0,352 | −2,4 % |
| moyenne par jour de semaine | 0,569 | 0,287 | −8,8 % |
| ETS | 0,539 | 0,297 | −6,1 % |
| **LightGBM (retenu)** | **0,464** | **0,209** | **−4,2 %** |
| ensemble | 0,499 | — | — |

Le modèle retenu bat toutes les références de 18 à 40 %. Total magasin (somme des produits) :
WAPE 0,173 au jour, 0,091 à la semaine.

Par profil de demande : régulier 0,364 (semaine 0,167) ; irrégulier 0,432 (0,196) ;
intermittent 0,727 (0,317) ; par à-coups 0,775 (0,337). Les erreurs les plus fortes sont sur
les produits les moins vendus (P09 : 0,5 vente/jour ; P99, code absent du référentiel : 0,02/jour).

## 3. Diagnostic

### Confirmé — l'erreur journalière est surtout due au hasard des achats
Si les ventes d'un jour suivent une loi de Poisson autour de la vraie demande, même une prévision
parfaite de cette demande s'écarterait de **43 %** au jour et **17 %** à la semaine (formule exacte
E|Y−λ| = 2λ·P(Y=⌊λ⌋), appliquée aux prévisions du test). Le modèle est à **46 %** et **21 %**.
L'écart réellement améliorable est donc de l'ordre de 3 points au jour et 4 à la semaine — au plus :
la variance des résidus vaut 2 fois la moyenne (achats par lots), le vrai plancher est plus haut.
**Conséquence : aucun changement d'algorithme ne peut ramener l'erreur journalière par produit
sous ~43 %.** C'est une propriété des données (faibles volumes), pas un défaut du pipeline.

### Confirmé — sous-prévision de la montée de fin d'année
Biais négatif sur 11 semaines sur 13, jusqu'à −12,8 % la semaine du 7/12. Les ventes montrent une
forte saisonnalité annuelle répétée chaque année (Black Friday ×2,5, montée de décembre, soldes de
janvier et juillet) et une croissance de +8 % sur un an pendant le test (+5,9 % pendant la validation,
où le biais n'était que de +0,3 %). Le modèle n'avait aucune variable « même période l'an dernier » :
retards ≤ 8 semaines, moyennes ≤ 364 jours, mois et semaine de l'année.

### Confirmé — stock conseillé légèrement sous-dimensionné en fin d'année
Le quantile 90 % hebdomadaire, étalonné sur juin–septembre, couvre la demande 85 % du temps sur
septembre–décembre (promis : 90 %). Conséquence directe du biais saisonnier ci-dessus.

### Écarté — problèmes non confirmés
- Fuite de données : tests anti-fuite (historique falsifié au-delà de l'origine) inchangés.
- Validation : chronologique, test indépendant de la sélection, early stopping sur la fin du train.
- Sur-apprentissage : validation 0,484, test 0,464 — pas de dégradation hors échantillon.
- Hyperparamètres / autres algorithmes (XGBoost, CatBoost, Optuna, deep learning) : avec 3 points
  au plus à gagner au jour, rien ne justifie leur coût ; non retenus faute de preuve d'un gain.

## 4. Corrections apportées et mesure avant/après

Mêmes données, mêmes périodes, même graine ; seule différence : les variables « an dernier ».

| | avant | après |
|---|---|---|
| WAPE jour (test) | 0,4643 | 0,4623 |
| WAPE semaine (test) | 0,2091 | 0,2055 |
| biais (test) | −4,2 % | −3,5 % |
| semaine du Black Friday | −4,9 % | −0,3 % |
| semaine du 7/12 | −12,8 % | −9,4 % |
| couverture stock conseillé (90 % promis) | 85,0 % | 85,8 % |
| WAPE validation | 0,4843 | 0,4839 |

Gain réel mais modeste, cohérent avec le plancher ci-dessus. Certaines semaines d'octobre sont
légèrement moins bonnes. Une seule période de test : l'écart de 0,002 au jour n'est pas
statistiquement établi ; la baisse du biais de fin d'année est l'effet visé et observé.

1. **Variables « même période l'an dernier »** (`src/models/global_gbm.py`) : ventes de la série
   autour du même jour l'an dernier, et évolution l'an dernier (entreprise, magasin) entre le
   moment équivalent à l'origine et le jour visé. Sans fuite (jours ≤ t − 351). Activées seulement
   avec ≥ 2 ans d'apprentissage. Les totaux sont mémorisés à l'apprentissage : la simulation d'une
   série seule donne la même prévision que le panel complet.
2. **Plancher de hasard** dans le rapport de test (`noise_floor`) et dans la page Fiabilité :
   quand l'erreur est proche de ce plancher, l'utilisateur lit que l'écart vient du hasard des
   achats et non d'un défaut, et qu'il doit se fier au total de la semaine.

## 5. Limites restantes
- Biais de −3,5 % encore présent : croissance de +8 % sur un an que le modèle suit avec retard.
- Les produits à moins d'une vente par jour restent imprévisibles au jour ; seule la semaine a un sens.
- Favorita (plus de 4 ans d'historique), mesuré dans les mêmes conditions (LightGBM seul, mêmes
  périodes ; la référence reproduit le run en service à 4 décimales) : WAPE jour 0,1235 → 0,1261
  (moins bien), semaine 0,0721 → 0,0691, biais −2,6 % → +1,0 %, sans plan des promotions
  0,1833 → 0,1494 ; validation 0,1536 → 0,1529. Décision (13/12/2026) : variables gardées pour
  Favorita aussi, les décisions s'y prenant à la semaine.
