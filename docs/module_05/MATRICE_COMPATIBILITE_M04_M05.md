# Matrice de compatibilité effective M04 → M05 (STK-19, M05-L08-B §2)

**Statut :** observé le 27/12/2026, graine de développement 50593. **Ce document ne vaut pas validation
scientifique.**

**Mesures publiées :**
- `benchmark/l08b/compatibilite_modeles.json` (`tests/performance/compat_m05_l08b.py`) ;
- `benchmark/l08b/accumulation.json` (`tests/performance/accumulation_m05_l08b.py`).

**Panel de mesure :**
- import M03 réel du fichier de caisse « supermarché » : 8 séries, 3 ans, jours de rupture ou de fermeture absents ;
- puis `load_sales` ;
- réglages déclarés de l'espace : horizon 42, décalages ≥ 42 ;
- reconstitution `backcast` jusqu'au dernier jour connu, origines hebdomadaires.

## 1. Matrice

| Modèle | Nature | Reconstitution | Temps | Origines prévues | Abstentions | Repli M04 | Statut M05 |
|---|---|---|---|---|---|---|---|
| naive | sans état | glissante, données ≤ origine | 3,7 s | 155 | 0 | 0 % | **compatible** |
| seasonal_naive | sans état | idem | 6,4 s | 155 | 0 | 14,3 % (série) | **compatible** |
| weekday_mean | sans état | idem | 6,2 s | 155 | 0 | 14,3 % (série) | **compatible** |
| ets | sans état (fenêtre 365 j) | idem | 115 s | 155 | 0 | 5,2 % (série) | **compatible** ; coût mesuré, acceptable |
| lightgbm | à état | **réentraînements espacés déclarés** (91 j) : 11 entraînements (79 s), réutilisés entre deux | 87 s | 142 | 0 | 0 % | **compatible sous cadence déclarée** ; sinon C `etalonnage_historique_indisponible` |
| ensemble (weekday_mean, ets, lightgbm) | à état | idem, membres entraînés sur les mêmes lignes ≤ date de grille | 202 s | 142 | 0 | 14,3 % (`repli_membre`) | **compatible sous cadence déclarée** ; sinon C |

**Lecture des colonnes :**
- *Repli M04* : part des prévisions produites par le repli de M04 (`fallback_method` hors `modele`, abstention et
  non déclaré). Ce repli est publié tel quel ; il ne remplace jamais un modèle.
- *LightGBM et ensemble* : 13 origines manquent. Le premier point de grille (14 jours d'historique) est **refusé**,
  avec le code `entrainement_impossible`, la cause et l'historique disponible. Ces origines restent sans prévision ;
  elles ne sont jamais servies par un autre modèle.

## 2. Ordre d'étude (mission §2)

1. **Prévisions émises archivées** (journal M04). Elles sont réutilisables si le run, la version de données et le
   scénario sont compatibles. Sur les données synthétiques, il n'y a aucun journal ; les espaces réels sont
   interdits. Résultat : **non évalué sur données réelles**.
2. **Prévisions hors échantillon d'un run** : 9 origines, toutes dans l'année de contrôle. **Insuffisant** (STK-19
   inchangé sur ce point).
3. **Accumulation en exploitation** : délai minimal **conditionnel**, voir le §3.
4. **Reconstitution à réentraînements espacés.** Elle est retenue pour les modèles à état, si et seulement si la
   cadence de réentraînement est déclarée par l'espace : c'est le scénario de déploiement.
5. **Réentraînement complet à chaque origine.** Il est non retenu : 155 entraînements contre 11, sans autre bénéfice
   que d'éviter une hypothèse de cadence que l'espace déclare de toute façon.

## 3. Accumulation : délai minimal conditionnel

Hypothèses, toutes nécessaires :
- une émission par semaine, sans interruption ;
- même procédure, même version compatible ;
- portée groupée de 8 séries.

Ce délai est un **minimum théorique, jamais une date promise**. La qualification exige aussi une couverture de
contrôle conforme et l'homogénéité, qui ne se prédisent pas.

| Durée protégée | τ = 0,90, groupe de 8 | τ = 0,95, groupe de 8 | τ = 0,90, série seule |
|---|---|---|---|
| 5 j | 426 j (61 sem.) | 468 j (67 sem.) | 727 j |
| 7 j | 428 j (62 sem.) | 470 j (68 sem.) | 729 j |
| 12-14 j | 475-477 j (68-69 sem.) | 559-561 j (80-81 sem.) | impossible |
| 28 j | 575 j (83 sem.) | 743 j (107 sem.) | impossible |

« Impossible » : l'année de contrôle ne contient jamais n_min fenêtres disjointes d'une même série. La règle de
contrôle sur un an n'est pas modifiée.

## 4. Garanties (tests `tests/module05/test_m05_l08a_bis_backcast.py`, 14 tests)

- **Grille d'entraînement.** Chaque modèle à état est entraîné sur des lignes ≤ sa date de grille, et cette date est
  ≤ toute origine servie. La colonne `retrained_at` est publiée.
- **Aucune fuite.** Modifier les ventes postérieures à une origine ne change rien à ses prévisions.
- **Calcul incrémental.** Il est identique au calcul complet, et les modèles déjà entraînés sont réutilisés.
- **Refus sans cadence.** Un modèle à état sans cadence déclarée est refusé (`ModeleAvecEtat`).
- **Échec d'entraînement.** Il est publié ; les origines concernées n'ont aucune prévision et aucun autre modèle.
- **Ensemble.** Ses membres sont entraînés sur les mêmes lignes.
- **Sélection glissante.** Elle se fait sur la population commune des candidats, sans choix rétroactif du gagnant
  courant.
- **Inchangé :** les empreintes v2 des procédures sans état, le cache et son invalidation tracée, l'absence de
  recalcul à la consultation (L08-A-BIS).

## 5. Ce qui reste non démontré

- Le **service** obtenu avec LightGBM ou l'ensemble reconstitués : seule la compatibilité technique est mesurée ici.
  La sélection L08-B utilise le moteur simplifié.
- La pertinence d'une cadence de 91 jours. C'est une déclaration de l'espace, à exposer en L09 ; aucune valeur par
  défaut n'est imposée.
- La réutilisation de journaux réels.
