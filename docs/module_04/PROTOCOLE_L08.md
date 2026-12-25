# Module 04 — Protocole expérimental L08 : multi-horizons et hiérarchies

Ce protocole est pré-enregistré avant toute mesure. Il est commité avec :

- les tests de reproduction des défauts ML-28 à ML-31 (`tests/module04/test_m04_l08_horizons.py`, xfail stricts) ;
- l'inscription de ces défauts au registre.

Le banc `tests/performance/experiment_m04_l08.py` est commité avant son exécution. Une règle n'est jamais modifiée
après lecture d'un résultat ; un écart au protocole est publié comme tel dans `RAPPORT_L08.md`.

## 1. Objet

- **ML-04.** Mesurer séparément la précision aux horizons 7, 14, 28 et 90. Un horizon non mesurable est déclaré
  « non évalué », jamais déduit de la configuration d'entraînement.
- **ML-09.** Rendre les agrégats cohérents :
  - niveaux : produit × magasin, produit tous magasins, magasin, entreprise ;
  - périodes : jour, semaine, mois ;
  - sans additionner des unités ou des devises incompatibles.
- **Audit de `src/inference/predict.py`.** Il a reproduit quatre défauts, tous démontrés par un test avant
  correction :
  - **ML-28.** Une prévision réinjectée est lue comme une vente observée.
  - **ML-29.** Les séries dont le dernier jour diffère sont désalignées.
  - **ML-30.** Un prix inconnu est compté comme un chiffre d'affaires nul.
  - **ML-31.** Le « weekly_WAPE » est calculé sur tout l'horizon.
- **Stratégies.** Comparer la prévision directe, la prévision récursive par blocs, les références et ETS, sans
  nouveau réglage d'hyperparamètres. On reprend les réglages L06 et la sélection globale L07.

## 2. Corrections fixées avant la mesure (indépendantes des résultats)

1. **Origine commune (ML-29).** La prévision part du dernier jour du jeu, commun à toutes les séries.
   - Une série arrêtée plus tôt reçoit des jours inconnus (cible absente) jusqu'à cette origine. Ces jours ne sont
     jamais inventés ; leur nombre est signalé.
   - Chaque série reçoit exactement les jours h = 1 … horizon.
2. **Stratégie de prévision par nature du modèle (ML-28).**
   - Les références (naïf, saisonnier, moyenne par jour de semaine), ETS et les modèles intermittents sont
     **directs** : un seul appel depuis la vraie origine, sur tout l'horizon. Aucune réinjection.
   - Les modèles à décalages (`lightgbm`, `xgboost`) avancent **par blocs de H jours** au-delà de leur horizon
     d'entraînement H.
     - Les valeurs réinjectées sont marquées comme prévisions (`_prevision`).
     - Elles servent de décalages, ce qui est la définition d'une prévision récursive, et rien d'autre.
     - Elles ne sont jamais comptées comme jours observés : niveaux de repli, détection des séries sans
       historique, ajustement ETS.
     - Le niveau de repli reste ancré à la dernière observation réelle.
   - Un ensemble prévoit chaque membre selon sa propre stratégie, puis fait la moyenne (abstention si un membre
     s'abstient, règle L05).
3. **Chiffre d'affaires (ML-30).** Un total dont une contribution a un prix inconnu vaut `null`, avec la somme
   connue et le nombre de contributions sans prix. Jamais 0, jamais présenté comme complet.
4. **Semaines (ML-31).** L'erreur hebdomadaire est calculée sur des semaines de 7 jours, h = 7k+1 … 7k+7, par
   série × origine.
   - Une semaine que la fenêtre de prévision ne couvre pas entièrement est **partielle** : exclue et comptée.
   - À h ≤ 7 sur des fenêtres complètes, la valeur est identique à celle d'avant L08 : le critère gelé de
     sélection, la semaine h1-7, ne change pas.
   - Les jours non admissibles d'une semaine couverte (rupture, inconnu) restent exclus comme avant.
5. **Préfixes.** Pour un modèle direct, la prévision à 7 jours est le préfixe exact de la prévision à 90 jours
   (même appel, même origine).
   - Pour la stratégie récursive, le préfixe est exact par construction : les blocs suivants ne modifient pas
     les précédents.
   - Une stratégie directe entraînée par horizon (un modèle par h) n'a **pas** de préfixe commun. Si elle était
     retenue, cela serait documenté.

## 3. Données et origines

- **Entreprises de développement** (`m04_synth`, graines `DEV_SEED + k` ; jamais les graines finales, scellées
  jusqu'à L11) : « long » (40 séries), « large » (80 séries) et « court » (16 séries, 160 jours).
- **Période lue** : train + validation de développement, soit **jusqu'à la fin de la validation** (`v1`). Le
  test-dev et le jeu final ne sont pas lus. La vérité de chaque fenêtre est la cible de `engine_view` : jours de
  rupture inconnus, non admissibles.
- **Origines « à fenêtre complète ».** Une origine o est retenue si o + 90 ≤ v1 (o + 28 pour « court »).
  - Origines : la dernière admissible, puis tous les 14 jours en remontant. Elles tombent toutes le même jour de
    semaine ; c'est une limite publiée.
  - « long » et « large » : 4 origines (2025-11-19, 2025-12-03, 2025-12-17, 2025-12-31) ; fenêtres jusqu'au
    2026-03-31.
  - « court » : 3 origines (2026-04-07, 2026-04-21, 2026-05-05) ; horizons 7, 14 et 28. **Horizon 90 non
    évalué** : aucune origine n'a 90 jours de vérité avant v1 et au moins 56 jours d'historique.
  - Les mêmes origines servent à tous les horizons d'une entreprise : les horizons sont comparables entre eux.
- **Ré-apprentissage à chaque origine.** Chaque modèle est appris sur les données ≤ o (fenêtre croissante). Aucun
  jour de la fenêtre évaluée n'entre dans l'apprentissage.
- Les fenêtres de 90 jours se recouvrent (origines à 14 jours d'intervalle). Les origines ne sont pas
  indépendantes ; aucune significativité n'est revendiquée. Toutes les origines tombent en fin d'année (limite
  publiée).

## 4. Stratégies comparées

| Nom | Description |
|---|---|
| `gbm_recursif` | `lightgbm` appris à H = 7, blocs de 7 jours réinjectés (chemin de production corrigé) |
| `gbm_direct` | `lightgbm` appris à H = h (un modèle par horizon 14, 28, 90 ; à h = 7 identique à `gbm_recursif`) |
| `ets` | Holt-Winters direct sur tout l'horizon |
| `seasonal_naive`, `weekday_mean`, `naive` | références directes |
| `ensemble` | moyenne `weekday_mean`, `ets`, `gbm_recursif` (membres L07) |
| `ets_recursif_ancien` | **diagnostic** : ETS par blocs de 7 jours réinjectés comme avant L08 (effet de ML-28), jamais candidat |

- Réglages : ceux de `configs/pipeline.yaml` après L06 et L07 (`model_params`), graine 42, scénario `sans_plan`.
  Aucun réglage nouveau.
- Les prévisions plus courtes sont les préfixes de la prévision à 90 jours, sauf pour `gbm_direct` (un modèle par
  horizon).

## 5. Métriques (par entreprise × stratégie × horizon h)

Toutes sont calculées sur la **population commune** : lignes dont la vérité est admissible et que toutes les
stratégies comparées ont prévues. Abstentions, replis et lignes non admissibles sont comptés à part.

- **Par tranche d'horizon** : J1-7, J8-14, J15-28, J29-90, seulement les tranches ≤ h. On publie la MAE, la WAPE
  et le biais quotidiens, le nombre de lignes et le nombre d'origines.
- **Semaines complètes** de 7 jours (h = 7k+1 … 7k+7). On publie la WAPE hebdomadaire par tranche et sur tout
  l'horizon. À h = 90, la semaine 13 (j85-90) est partielle : exclue et comptée. Un bloc de 28 jours n'est jamais
  appelé semaine.
- **Erreur cumulée à h** : par série × origine, |Σ prévu − Σ réel| / Σ réel sur j1 … h (WAPE cumulée).
- **Mois civils** entièrement couverts par la fenêtre : WAPE mensuelle. Les mois partiels sont exclus et
  comptés.
- **Couverture** : origines, lignes admissibles, replis, abstentions. Moins de 3 origines ou moins de 200 lignes
  pour une tranche donne **« non évalué »** (`null` + motif).

## 6. Hiérarchie (bottom-up)

- Les agrégats se construisent par somme des séries de base, sans réconciliation optimisée. On ne la justifie
  pas tant que les sommes bottom-up sont cohérentes par construction.
  - Niveaux : produit tous magasins, magasin, entreprise.
  - Périodes : jour, semaine de 7 jours depuis l'origine, mois civil.
- **Contrôles exacts** (tolérance 1e-9 relative) :
  - Σ produits = total magasin ;
  - Σ magasins = Σ produits = total entreprise ;
  - Σ jours = semaine = mois, sur les périodes complètes.
- **Agrégat partiel** : une contribution absente (abstention) ou une période incomplète (semaine ou mois partiel)
  rend l'agrégat partiel. Il est marqué, avec le nombre de contributions manquantes, et jamais présenté comme
  complet.
- **Unités et devises.** Si des colonnes `unit` ou `currency` existent, on agrège par unité et par devise, jamais
  entre elles. Les quantiles ne sont jamais additionnés (intervalles agrégés : L09).
- **Précision agrégée (diagnostic)** : WAPE des totaux magasin et entreprise, semaine et mois. Seuls les agrégats
  complets (toutes contributions prévues et admissibles) sont mesurés. Aucune décision n'en dépend.

## 7. Règles de décision (fixées avant la mesure)

- **D1 — Qualification d'un horizon.** Un horizon h est qualifié pour une entreprise et une stratégie s'il est
  mesuré selon le §5 : au moins 3 origines et au moins 200 lignes par tranche. Sinon : « non évalué ».
  - La qualification est une **mesure publiée**, pas un seuil de qualité.
  - Elle est accompagnée de la comparaison à la meilleure référence (`seasonal_naive`, `weekday_mean`) sur la
    même population.
  - Une tranche où la stratégie retenue fait moins bien que la meilleure référence de plus de 5 % (WAPE
    hebdomadaire, relative) est publiée comme telle, avec un avertissement dans le contrat de prévision.
- **D2 — Stratégie de production au-delà de 7 jours.** On adopte `gbm_direct` (un modèle par horizon, coût
  d'entraînement multiplié) **seulement si** :
  - il réduit la WAPE hebdomadaire de **J8-90** d'au moins **5 %** (relatif) par rapport à `gbm_recursif`, sur
    « long » **et** sur « large » ;
  - et il ne dégrade pas J1-7 de plus de 1 %.
  - Sinon, on garde la récursion corrigée : un modèle, préfixes cohérents.
  - « court » est indicatif.
- **D3 — Effet de ML-28.** `ets_recursif_ancien` contre `ets` est publié comme diagnostic. La correction de ML-28
  ne dépend pas de ce résultat : c'est une règle d'intégrité.
- **D4 — Qualification publiée par chaque run.** Elle sert à la production, indépendamment du banc.
  - À l'entraînement, le modèle retenu est évalué sur les origines de validation dont la fenêtre est complète, par
    le chemin de prévision de production, aux horizons 14, 28 et 90 quand ils dépassent H.
  - Chaque horizon est publié dans `run.json` (`horizons`) : « évalué » avec tranches, couverture et nombre
    d'origines, ou « non évalué » avec motif. Moins de 3 origines donne « non évalué ».
  - La prévision publie pour l'horizon demandé le statut mesuré, jamais un statut déduit de H.
  - Ancien run sans `horizons` : « non évalué au-delà de H » (comportement d'avant).
- **D5 — Abstention et sélection (sonde).** Sur les prévisions L07 de développement (« long »), on construit le
  meilleur candidat rendu abstentionniste sur les séries les plus difficiles, pour deux parts de séries.
  - 4 % des séries : sous l'écart de couverture de 5 points.
  - 12 % des séries : au-delà de cet écart.
  - Attendu : non admissible à 12 %. À 4 %, il est comparé sur la population commune ; son avantage éventuel est
    publié. Toute victoire due à la seule abstention serait un défaut à corriger.

## 8. Budget et ressources

- **Un seul traitement lourd à la fois** : une entreprise par sous-processus, l'une après l'autre. Garde-fou
  `MIN_FREE_GIB` (2 Gio libres), 4 fils.
- **Apprentissages `lightgbm`** :
  - « long » et « large » : 4 origines × 4 modèles (H = 7, 14, 28, 90) = 16 chacune ;
  - « court » : 3 origines × 3 modèles = 9 ;
  - total : 41.
- **Budget annoncé** : 45 minutes au total, pic mémoire sous 3 Gio par sous-processus. Au-delà de 45 minutes ou en
  cas de mémoire insuffisante, on arrête. Les horizons non couverts sont déclarés « non évalués » ; on n'en force
  aucun.
- Aucun Docker local, aucun nouvel environnement, aucune dépendance.
- Suite complète par la CI ; tests ciblés en local.
