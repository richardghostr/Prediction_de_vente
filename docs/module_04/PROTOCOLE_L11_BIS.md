# Module 04 — Protocole L11-BIS (pré-enregistré avant toute mesure)

Date : 26/12/2026. Départ : `68266a0`. Autorisation : mission « Consolidation finale du module 04 » du propriétaire.
Ce protocole est commité **avant** l'exécution du banc ; toute modification ultérieure est datée et motivée.

## 0. Règles communes

- Le résultat L11 (7/9, C2 et C5 non satisfaits, NO GO) est **historique et inchangé**. Les graines finales du
  premier jeu sont consommées : jamais régénérées, jamais relues, aucune règle n'en est dérivée.
- Données : `m04_synth` seulement, **nouvelles graines de développement** :
  - **A (ajustement)** : 30101, 30102, 30103 — choix des variantes ;
  - **B (vérification indépendante de développement)** : 30201, 30202, 30203 — confirmation, jamais utilisées
    pour choisir.
- Séparation : apprentissage (train) → sélection (bloc de sélection) → étalonnage (bloc d'étalonnage, et origines
  antérieures pour V2) → mesure au **test-dev** de chaque entreprise. Le profil du générateur n'est **jamais** une
  entrée du moteur ; il ne sert qu'à **ventiler les mesures**. Le routage éventuel utilise les classes calculées
  par le moteur à l'origine (`selection.classes_at`).
- Ressources : un sous-processus lourd à la fois, ≥ 2 Gio libres avant chacun, `OMP_NUM_THREADS` = 4, RSS de l'arbre
  publié. Budget indicatif 30 min ; une mesure non faite est publiée « non mesurée ».

## 1. ML-45 — étalonnage sur historique court

**Constat (audit du code, `src/evaluation/protocol.py`, `src/workspace/ingest.py`)** : un historique de 140 à 364
jours reçoit 28 jours de validation à pas de 7 jours, soit **4 origines** ; le bloc d'étalonnage prend
`max(1, n // 3)` = **1 origine**, la purge n'en retire aucune (pas = horizon = 7), et `uncertainty` exige
**2 origines** (`MIN_ORIGINS`) : abstention sur tous les niveaux. Moins de 140 jours : import refusé
(`MIN_DAYS`), aucune prévision. Au moins 365 jours : 8 ou 13 origines, 2 ou 4 d'étalonnage, pas d'abstention due
aux origines.

**Hypothèse** : on peut obtenir 2 origines d'étalonnage indépendantes de la sélection sans abaisser aucun minimum.

**Variantes** (option `validation.calibration_strategy`, défaut `bloc` = comportement actuel) :

| Id | Règle | Coût | Risque |
|---|---|---|---|
| V0 `bloc` | actuel | — | abstention |
| V1 `partage` | si le bloc d'étalonnage a moins de 2 origines et qu'il reste au moins 2 origines de sélection : 2 dernières origines à l'étalonnage | aucun | sélection sur 2 origines seulement |
| V2 `anterieur` | bloc inchangé, complété par 2 origines **antérieures à la validation** (fin du train − 7 et − 14 jours) : le modèle retenu (même famille, mêmes réglages) est réappris sur les seules données antérieures à chaque origine et prévoit 7 jours, tous inclus dans le train (disjoints des jours cibles de la sélection) | 2 apprentissages du modèle retenu | résidus d'un modèle appris sur moins de données (plus prudents) |

Aucune variante ne réduit `MIN_ORIGINS`, `n_min(τ)`, la purge, ni ne réutilise les prévisions de sélection. Les
variantes ne s'appliquent que si le bloc par défaut a moins de 2 origines : les historiques ≥ 365 jours sont
**inchangés par construction** (vérifié par un test).

**Historiques mesurés** : 90 et 120 jours (refus attendu, publié) ; 160 et 180 jours (V0, V1, V2 ; graines A et B) ;
365 et 730 jours (V0 seulement, descriptif ; graines A). Mesures au test-dev, par historique : origines
disponibles, lignes admissibles, couverture 50/80/95 % (95 % = P2,5-P97,5 central), largeur moyenne et relative,
pinball moyenne 10/50/90, taux d'abstention par niveau, dispersion de la couverture 80 % entre origines de test,
temps, RSS ; et weekly_WAPE h1-7 du modèle retenu (effet de V1 sur la sélection).

**Règle d'adoption** (graines A, historiques 160 et 180 jours, test-dev) :
1. la variante publie les niveaux 10/90 **et** 2,5/97,5 pour chaque entreprise (aucune abstention) ;
2. couverture 80 % moyenne dans [75 %, 85 %] et 95 % centrale moyenne ≥ 90 % ;
3. V1 seulement : weekly_WAPE du modèle retenu pas plus de 2 % (relatif) au-dessus de V0 en moyenne ;
4. entre deux variantes admissibles : pinball la plus faible ; écart < 2 % → la plus simple (V1 avant V2).

**Vérification** : la variante retenue sur A doit satisfaire 1 et 2 sur les graines B, sinon elle est **rejetée** et
ML-45 reste ouvert, l'abstention étant conservée. Aucune autre variante n'est essayée après lecture de B.

## 2. ML-46 — saisonnalité et tendance

**Constat** : au jeu L11, profil `saison_tendance` (« long ») M04 0,0832 contre `weekday_mean` 0,0790 (1,053), biais
−5,7 % (sous-prévision). Audit des variables : la tendance (`m7/m56`), les fenêtres 7 à 364 jours, les variables
« an dernier » (≥ `YEARLY_MIN_DAYS`) et le calendrier existent déjà ; ETS est déjà à tendance amortie et
saisonnalité hebdomadaire (`baselines.py`).

**Mesures** : entreprises de 730 jours, graines A puis B, configuration livrée (un apprentissage par graine) ;
toutes les familles ci-dessous sont évaluées **sans réapprentissage**, à partir des prévisions de validation et de
test-dev de tous les candidats (`validation_predictions.csv`, `test_predictions.csv`) :

| Famille | Variante | Décision interne (validation seulement) |
|---|---|---|
| C — combinaison | C1 : moyenne pondérée de `weekday_mean`, `ets`, `lightgbm`, poids ∝ 1 / weekly_WAPE du bloc de sélection | poids estimés sur la sélection |
| C — repli par classe | C2 : `selection.learn_routing` (outil expérimental L07, classes calculées par le moteur), exceptions conservées seulement si confirmées sur le bloc d'étalonnage (`nested`) | sélection puis étalonnage |
| B — statistique | B1 : `weekday_mean` corrigé d'une tendance amortie : moyenne par jour de semaine des 4 dernières semaines × (1 + φ·g), g = croissance des 4 dernières semaines sur les 4 précédentes, φ = 0,5, g borné à ±30 % | aucune (règle fixe) |
| A — variables | aucune sonde : les variables de tendance et de saison existent déjà ; une sonde ne serait ouverte que si B1 ou C1 corrige le biais **et** que le diagnostic montre une tendance non captée par LightGBM | — |

**Règle d'adoption** (graines A, test-dev, moyenne des graines, population commune) :
1. `saison_tendance` : rapport à la meilleure baseline ≤ 1,05 ;
2. aucun autre profil dégradé de plus de 2 % (relatif) par rapport au modèle retenu actuel ; intermittent,
   promotions, nouveau produit inclus ;
3. weekly_WAPE global non dégradé ;
4. gain global < 1 % et non systématique (moins de 3 graines sur 3) → **rejet** pour complexité.

**Vérification** : confirmation de 1-3 sur les graines B, sinon rejet. Une variante adoptée doit ensuite être
**implémentée dans le moteur** et requalifiée par les tests ; sinon ML-46 reste ouvert.

## 3. Intégrité du runner (sans toucher aux résultats L11)

Audit de `interval_summary` et `_pinball` (`tests/validation/runner_m04_l11.py`). Défauts à reproduire par un test
avant correction :
- **R1** : la pinball de L00 et de M04 est calculée niveau par niveau sur les lignes finies de **chaque** niveau,
  alors que le contrôle de population ne porte que sur le niveau 0,1 : une valeur absente en 0,5 ou 0,9 change la
  population d'un seul moteur ;
- **R2** : effectifs non publiés par niveau.

Correction dans un runner L15 distinct ; le runner L11 et `l11_validation_finale.json` restent inchangés. L'effet
sur L11 est **vérifié sans rejouer** le jeu final : le calcul exige déjà que toutes les lignes soient finies pour
publier une pinball (`ok_rows.all()`, 18 131 lignes « long ») ; seules les valeurs 0,5 / 0,9 de L00 pourraient être
concernées, ce qui est contrôlé en lisant le code L00 (`uncertainty.quantile` de `3b1f1b7`).

## 4. Défaut d'affichage constaté avant mesure

**ML-47** : `train.calibration_tables` publie `status: "évalué"` dès qu'un bloc d'étalonnage existe, même si tous les
niveaux sont `null` (une seule origine) ; la fiche explicative reprend ce statut. À reproduire par un xfail strict,
puis corriger : statut dérivé des niveaux réellement disponibles.
