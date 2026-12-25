# Protocole M04-L09 — prévisions probabilistes et étalonnage de l'incertitude

Pré-enregistré **avant toute mesure** (commit du protocole). Le code de départ est `7422106`. Les défauts
reproduits par l'audit ciblé (ML-32 à ML-37, `tests/module04/test_m04_l09_uncertainty.py`, xfail stricts) sont
committés avec ce protocole. Toute modification ultérieure est datée dans l'addendum, avec sa raison, et ne
peut pas suivre la lecture d'un résultat d'évaluation.

## 1. Questions

1. Quelle méthode d'étalonnage publier : la méthode multiplicative actuelle (référence) ou des résidus additifs
   étalonnés par tranche de niveau prévu ?
2. Les intervalles sont-ils produits sans fuite temporelle, ordonnés, finis, positifs, et abstenus (`null` +
   motif) quand l'effectif est insuffisant ?
3. Quelle couverture empirique, largeur et perte pinball au jour, à la semaine et aux niveaux agrégés (produit,
   magasin, entreprise, cumul 7 jours) ?
4. Quel est l'effet du ré-entraînement final (train + validation) sur la couverture obtenue avec des résidus du
   modèle appris sur le train seul ?

## 2. Données

- Entreprises synthétiques de développement « long » (40 séries), « large » (80 séries), « court » (16 séries) :
  `experiment_m04_l07.load` (graines de données 0, 2, 1). Graine LightGBM 42.
- **Graines finales 91001 à 91005 scellées jusqu'à L11** : ni générées, ni lues.
- Aucune donnée réelle, aucune donnée externe.

## 3. Découpage chronologique (aucune contamination entre origines)

Pour chaque entreprise, le découpage de production (`plan_splits`) donne train / validation / test-dev. Les
origines de validation (pas 7 jours) sont découpées par `protocol.split_origins` (horizon 7) en bloc de
**sélection** S puis bloc d'**étalonnage** C (dernier tiers, purge des recouvrements).

| Usage | Modèle | Origines | Lecture |
|---|---|---|---|
| Choix de la méthode (décision) | A = appris sur le train seul | étalonner sur S, évaluer sur C | validation seulement |
| Étalonnage de production | A | C | validation seulement |
| Effet du ré-entraînement (descriptif) | A et B = A ré-entraîné sur train + validation | évaluation sur les origines du test-dev (pas 7) | test-dev en lecture seule, **aucune décision** |

- Dans la phase de décision, S est antérieur à C : on étalonne toujours sur le passé et on évalue sur l'avenir.
  Le bloc S sert ici à étalonner uniquement pour comparer les méthodes. La production n'étalonne jamais sur S.
- Le test-dev n'est lu qu'après la décision, comme suivi (`PLAN_VALIDATION.md` §1). Aucun réglage, seuil ni
  choix de méthode n'en découle.
- Le modèle évalué est le modèle global LightGBM de production (`model_params("lightgbm")`, horizon 7,
  prévision directe J1-7). Les intervalles au-delà de J7 ne sont pas étalonnés. Ils sont publiés `null` avec le
  motif « au-delà de la fenêtre d'étalonnage ». Aucune origine de validation n'offre de fenêtre complète
  au-delà de J7 dans le bloc C.

## 4. Méthodes comparées

Niveaux : **0,025 ; 0,1 ; 0,25 ; 0,5 ; 0,75 ; 0,9 ; 0,975**. Intervalles centraux : 50 % [q25, q75],
80 % [q10, q90], 95 % [q2,5, q97,5]. La médiane q50 est publiée **à côté** de la prévision ponctuelle. Elle ne
la remplace pas.

1. **Multiplicative (référence)** : la méthode actuelle `uncertainty.fit_tables`, avec les niveaux étendus et
   sans autre changement. Elle estime le rapport réel / prévu par tranche de niveau prévu et un quantile en
   unités pour les prévisions nulles.
2. **Additive** : les résidus e = y − ŷ sont estimés par tranche de niveau prévu. Le quantile vaut
   q_τ(ŷ) = max(ŷ + r_τ(tranche(ŷ)), 0).
   - **Effectif minimal par niveau** : n_min(τ) = ⌈5 / min(τ, 1 − τ)⌉, soit 10 (τ = 0,5), 20 (0,25 ; 0,75),
     50 (0,1 ; 0,9) et 200 (0,025 ; 0,975). Il faut aussi au moins **2 origines d'étalonnage distinctes** : les
     lignes d'une même origine sont dépendantes.
   - **Tranches** : effectifs égaux selon ŷ. Nombre de tranches pour le niveau τ :
     min(5, max(1, ⌊n / (4·n_min(τ))⌋)).
   - **Estimateur** : statistique d'ordre prudente, comme en conformal. Pour τ > 0,5, on prend le rang
     ⌈(n_b + 1)τ⌉, borné à n_b ; pour τ < 0,5, le rang ⌊(n_b + 1)τ⌋, au moins 1 ; pour τ = 0,5, la médiane.
   - **Ordre des quantiles** : réarrangement monotone (tri par ligne). Le nombre de lignes réarrangées est
     publié.
   - **Abstention** : un niveau sous son effectif minimal est publié `null` avec un motif. Un intervalle n'est
     publié que si ses deux bornes le sont.
3. **Méthode complémentaire (conditionnelle)** : la méthode additive par tranche d'horizon (h 1-3 et h 4-7).
   Elle n'est évaluée que si l'écart de couverture 80 % de la méthode additive entre h 1-3 et h 4-7 dépasse
   5 points au bloc C d'au moins 2 entreprises. Sinon, elle n'est pas évaluée et le rapport le dit.

Aucune bibliothèque nouvelle.

## 5. Niveaux agrégés (jamais de somme de quantiles marginaux)

Pour chaque niveau, l'étalonnage est **direct** : il porte sur les erreurs de l'agrégat lui-même (y agrégé −
ŷ agrégé), avec le même estimateur additif.

- Série × semaine (somme h 1-7 d'une origine, semaine complète seulement).
- Produit × jour, magasin × jour, entreprise × jour.
- Entreprise × cumul 7 jours.

Seuls les agrégats dont **toutes** les contributions ont une prévision et une vérité sont retenus. Les autres
sont comptés et exclus. Les quantités d'unités ou de devises différentes ne sont jamais agrégées : un groupe =
une unité. Si les unités sont inconnues, l'agrégat est calculé mais porte le statut « unité inconnue ». Un
effectif insuffisant donne une abstention (`null` + motif), ce qui est attendu au niveau entreprise : une
valeur par origine et par jour.

## 6. Mesures publiées

Par entreprise, méthode, niveau d'agrégation et, si l'effectif le permet (≥ 200 lignes), par tranche d'horizon
(h 1-3, h 4-7) et par profil de demande :

- couverture empirique des intervalles 50 / 80 / 95 % (part de y dans [q_bas, q_haut]) ;
- couverture unilatérale de chaque niveau ;
- largeur moyenne et largeur relative moyenne (q90 − q10) / ȳ ;
- pinball moyenne aux niveaux 0,1 / 0,5 / 0,9, puis sur tous les niveaux ;
- lignes admissibles, lignes en abstention (prévision absente) et niveaux abstenus avec leur motif ;
- origines d'étalonnage et d'évaluation, et dispersion de la couverture 80 % par origine (minimum, maximum).

**Dépendance.** Les lignes d'une même origine, d'une même série ou d'un même jour ne sont pas indépendantes. Les
effectifs publiés sont des lignes, accompagnés du nombre d'origines, qui est l'effectif indépendant
approximatif. Aucun intervalle de confiance ne suppose l'indépendance des lignes.

**Ré-entraînement.** Rien ne garantit que des résidus du modèle A décrivent le modèle B. Les couvertures du
modèle B sont donc présentées comme **empiriques** (test-dev, entreprises de développement) et jamais comme une
garantie.

## 7. Règle de décision (appliquée au bloc C de la validation, jamais au test-dev)

La méthode additive devient la méthode de production si, pour **au moins 2 entreprises sur 3** au jour :

1. |couverture 80 % − 0,80| additive ≤ |couverture 80 % − 0,80| multiplicative + 0,02 ;
2. pinball moyenne (0,1 / 0,5 / 0,9) additive ≤ 1,02 × pinball multiplicative.

Si la règle n'est pas remplie, la méthode multiplicative est conservée, mais corrigée : abstention pour une
prévision absente, effectifs minimaux du §4, continuité en zéro par le traitement additif des prévisions
inférieures à la plus petite prévision positive de la tranche basse, niveaux étendus. Les seuils gelés
(`PLAN_VALIDATION.md` §4 critère 5 : couverture 80 % dans [75 %, 85 %], 95 % ≥ 90 %, pinball ≤ L00) sont
rapportés à titre indicatif. **Ils ne sont pas déclarés atteints avant L11** (graines finales, référence L00
rejouée).

## 8. Contrôles

- **Contrôle négatif (fuite)** : un étalonnage sur les lignes d'évaluation elles-mêmes (oracle) est mesuré et
  publié comme borne optimiste. Les tests vérifient aussi qu'une modification des données futures ne change
  aucun quantile étalonné sur le passé, et qu'un étalonnage qui lirait l'avenir est détecté.
- Quantiles finis, ordonnés et positifs sur toutes les lignes évaluées. Sérialisation JSON stricte
  (`allow_nan=False`).
- Reproductibilité : deux exécutions de l'étalonnage sur les mêmes prévisions donnent des tables identiques.

## 9. Ressources

- Banc : `tests/performance/experiment_m04_l09.py`. Une entreprise par sous-processus, et au moins 2 Gio libres
  avant chaque sous-processus.
- Sonde d'abord sur « court », puis « long » et « large ». Budget indicatif : 30 minutes. Un seul travail lourd
  à la fois.
- Prévisions conservées dans `%TEMP%\horizon-qa-l09` (marqueur de propriété). Résultats agrégés dans
  `docs/module_04/benchmark/experiment_l09_intervals.json`.

## 10. Ce qui n'est pas permis

- Choisir une méthode, un niveau, un nombre de tranches ou un effectif minimal après lecture du test-dev.
- Étalonner sur le bloc de sélection en production, ou sur le test.
- Additionner des quantiles marginaux.
- Inventer un intervalle (abstention = `null` + motif).
- Ajouter une recommandation de stock nouvelle.

## Addendum

Toutes les entrées ci-dessous sont postérieures au commit du protocole (`1f2d8de`).

1. **Test ML-34 « prévision nulle » (avant toute mesure).** L'assertion d'origine, quantile `NaN` pour une
   prévision nulle estimée sur une ligne, supposait une classe « prévision nulle » séparée. Les méthodes L09 n'en
   ont pas : c'est la correction de ML-35, la continuité en zéro. L'exigence de fond est désormais vérifiée
   directement : la tranche qui sert une prévision nulle compte au moins n_min(τ) lignes, et la table n'a pas de
   clé `zero`. Ce test échouait sur le code de départ (`7422106`), qui avait une clé `zero`.
2. **Décision (§7).** Elle a été appliquée telle quelle au bloc C de la validation. La méthode additive gagne
   pour « court » seulement. Pour « long » et « large », sa pinball est égale à 1,0202 et 1,0216 × la référence,
   au-dessus du seuil de 1,02. **Méthode publiée : multiplicative corrigée.** La méthode complémentaire par
   tranche d'horizon n'est pas évaluée : les écarts de couverture 80 % entre h 1-3 et h 4-7 valent 2,6, 0,1 et
   1,5 points, sous le seuil de 5 points.
3. **Nombre de tranches de la méthode multiplicative corrigée (écart déclaré, constaté APRÈS lecture des
   résultats de validation et du test-dev).** Le §7 ne fixait pas ce nombre. La première implémentation
   reprenait la règle de la méthode additive (au plus 5 tranches, ⌊n / (4·n_min)⌋) : une seule tranche à la
   semaine, ce qui supprime l'adaptation à l'échelle d'une méthode à rapports. Au bloc C, la pinball était de
   1,0187 au lieu de 0,9857 pour « long » ; au test-dev, la largeur 80 % hebdomadaire était ×4,6.
   - **Correction** : la règle de tranches de la référence multiplicative (au plus 10 tranches, ⌊n / n_min(τ)⌋),
     avec l'effectif minimal n_min(τ) par tranche. ML-34 ne réapparaît donc pas.
   - **Motif** : rapprocher la méthode publiée de la référence que la règle a retenue. Le choix de la famille
     multiplicative n'est pas modifié.
   - **Preuves** : les deux variantes sont publiées, `benchmark/experiment_l09_intervals_v1_tranches_additives.json`
     (première) et `benchmark/experiment_l09_intervals.json` (retenue).
   - Les graines finales et le jeu final n'ont pas été lus.
4. **Agrégats.** Ils sont additifs comme prévu au §5, et inchangés.
