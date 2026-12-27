# M05-L03 — Contrat de protection et d'éligibilité

**Code :**
- `src/inventory/protection.py` : durée de protection, étalonnage, stock de sécurité ;
- `src/inventory/eligibility.py` : niveaux A, B et C.

**Tests :** `tests/module05/test_m05_l03_protection.py`.
**Mesure de développement :** `tests/performance/experiment_m05_l03.py`.

Les seuils (§5) et le protocole de mesure (§7) sont **publiés avant toute mesure de développement**, dans un commit
distinct de celui des résultats.

**Ce que ce lot ne fait pas.** Il ne calcule aucune quantité à commander. Il n'adopte aucune politique et n'ajoute aucune
route.

Le niveau A qualifie la *possibilité* d'une recommandation future (L04). Ce n'est pas la validation d'une politique de
stock.

## 1. Durée de protection

| Révision | Durée de consommation protégée `P` (jours calendaires, à partir du jour de décision `t` inclus) |
|---|---|
| continue | délai `L` |
| périodique | période de révision `R` + délai `L` (délai compté depuis la prochaine révision) |

**Convention du délai.** Elle doit être **déclarée**. Deux conventions sont reconnues :

- `jours_calendaires` ;
- `jours_de_livraison` : le délai est compté sur le calendrier de livraison du magasin. Un jour inconnu dans le
  décompte entraîne une abstention (`calendrier_livraison_incomplet`).

Sans convention : abstention (`convention_delai_inconnue`).

Les délais observés (`temporal.observed_lead_times`) se mesurent en jours calendaires, de la date de commande à la
dernière réception.

**Ordre du jour d'arrivée.**
- Réceptions avant les ventes : `P` reste inchangé.
- Ventes avant les réceptions : un jour de plus.
- Ordre non déclaré (conditionnel) : un jour de plus, avec le motif B `ordre_intrajournalier_conditionnel`.

**Jour d'arrivée.** Il est contrôlé sur le calendrier de livraison :
- s'il est inconnu, motif `calendrier_livraison_inconnu` ;
- s'il est fermé, motif `arrivee_jour_livraison_ferme`.

Aucune date d'arrivée n'est inventée.

**Délai variable.** Dans cet ordre :
1. la distribution observée, si au moins 10 lignes entièrement reçues sont connues à `t` (source `mesure`) ;
2. sinon, le délai déclaré (source `declare`, ou `hypothese` s'il est saisi comme hypothèse, ce qui donne le niveau B) ;
3. sinon, des scénarios déclarés (niveau B) ;
4. sinon, abstention (`delai_inconnu`).

**Garde-fou.** `P` n'est jamais ramené à 7 jours. Si `P` dépasse l'horizon évalué de la prévision M04, le motif B
`horizon_non_evalue` s'applique (règle C5 de l'architecture).

## 2. Étalonnage direct de la consommation cumulée

- **Matière.** Ce sont des prévisions hors échantillon (format des prévisions de backtest M04 : `series_key`,
  `origin`, `h`, `y_true`, `y_pred`, et en option `closed` et `censored`). Chaque prévision est émise à son origine,
  avant les jours qu'elle prévoit.
- **Fenêtre.** Une fenêtre `P` couvre les jours h = 1 … P d'une origine. On retient le total réel et le total prévu.
  - Un jour fermé confirmé compte pour un réel nul (`with_closed_truth` de M04).
  - Les fenêtres incomplètes, censurées (une rupture) ou contenant un jour inconnu sont **exclues et comptées**.
- **Jamais une somme de quantiles journaliers.** Le quantile porte directement sur le total, ce qui respecte la
  corrélation entre les jours (test `direct_cumulative_quantile_is_never_a_sum_of_daily_quantiles`).
- **Chevauchement.** On ne garde que des fenêtres disjointes par série. Le nombre de fenêtres retirées est publié.
- **Méthode.** On prend le rapport `total réel / total prévu` et, pour le niveau τ, la statistique d'ordre prudente
  de M04 (rang ⌈(n + 1)τ⌉). Quantile = total prévu × rapport.
  - C'est la famille de méthodes que M04 publie (rapport réel / prévu).
  - Le rapport ne dépend pas de l'échelle : on peut regrouper des séries de volumes différents d'un même profil.
  - Aucune méthode supplémentaire n'est introduite.
- **Prévision nulle.** Une fenêtre à total prévu nul n'a pas de rapport. Elle est exclue et comptée, avec à part
  celles qui ont eu des ventes (reprises).
- **Chronologie.** Il y a trois blocs :
  1. l'estimation, faite par le modèle qui a produit les prévisions ;
  2. l'étalonnage : fenêtres dont le dernier jour précède `calibration_end` ;
  3. le contrôle : fenêtres dont l'origine suit `calibration_end` et dont le dernier jour précède `t`.

  Aucune fenêtre qui se termine le jour `t` ou après n'est lue (test `no_window_ending_on_or_after_decision_is_read`).
- **Portées.** On calcule une table par série, une par profil et une table globale.
  - La règle de choix est fixée d'avance : série qualifiée au contrôle, sinon profil qualifié, sinon global qualifié.
  - Le global seul donne au mieux le niveau B (`etalonnage_commun_seulement`).
  - **Un étalonnage commun n'est jamais présenté comme une preuve de fiabilité individuelle.** Le contrôle publie la
    dispersion par série : nombre de séries dont la couverture est inférieure à τ − 10 points.

## 3. Sortie par série (`protection.protect`)

| Champ | Sens |
|---|---|
| `central` | prévision centrale cumulée sur `P` ; délai variable : moyenne pondérée par les probabilités des durées |
| `central_kind` | `moyenne` ou `mediane` (déclaré). Jamais converti de l'un vers l'autre |
| `quantile` | quantile étalonné au niveau τ de la consommation cumulée. Délai variable : quantile du **mélange** des totaux de chaque durée, jamais une moyenne de quantiles |
| `target_stock` | stock cible théorique = `quantile` |
| `safety_stock` | `quantile − central`, avec la définition écrite (`safety_stock_definition`). Absent si la nature de la prévision centrale est inconnue. Un stock négatif est publié et signalé |
| `scope`, `calibration`, `control` | portée, effectifs (fenêtres, séries, origines), période, exclusions ; couverture empirique, largeur relative, verdict |
| `nominal_cycle_service` | τ : niveau **nominal** de service par cycle |
| `service_obtenu`, `fill_rate` | `null` : mesurés en exploitation et en simulation (L07, L08) |
| `operational` | vrai seulement si un quantile qualifié existe et que la prévision est disponible et non nulle |

**Ce que τ ne signifie pas.** Un quantile à 95 % n'est pas une garantie de servir 95 % des unités : le taux de
service par cycle et le taux de satisfaction des quantités sont deux mesures distinctes.

**Absence de quantité.** Sans quantile qualifié, ou sans prévision, aucune quantité n'est publiée : `quantile`,
`target_stock` et `safety_stock` valent `null`.

## 4. Contrôle d'un étalonnage

On mesure la couverture inclusive `P(Y ≤ q)` sur le bloc de contrôle, avec un effectif minimal n_min(τ).

| Résultat | Verdict | Effet |
|---|---|---|
| \|couverture − τ\| ≤ 5 points | `qualifie` | quantité possible |
| couverture > τ + 5 points et critère discret C5-D satisfait (`P(Y < q) ≤ τ + m`) | `qualifie_discret` | quantité possible : l'excès vient seulement de l'atome de probabilité sur la borne |
| couverture > τ + 5 points sans le critère discret | `couverture_excessive` | B si aucune autre portée n'est qualifiée |
| couverture < τ − 5 points | `couverture_insuffisante` | C si aucune autre portée n'est qualifiée |
| moins de n_min(τ) fenêtres | `non_mesurable` | aucune quantité ; pas un constat, donc aucun motif si une autre portée est qualifiée |
| profil ou global : séries sous τ − 10 points plus nombreuses que l'attendu binomial + 2 écarts-types (§8) | `etalonnage_heterogene` | aucune quantité à cette portée ; C si aucune portée plus fine n'est qualifiée |

## 5. Seuils (fixés avant mesure, configurables dans `protection.Thresholds`)

Toute valeur différente change l'empreinte des décisions.

| Seuil | Valeur | Justification |
|---|---|---|
| Effectif minimal d'étalonnage et de contrôle | n_min(τ) = ⌈5 / (1 − τ)⌉ fenêtres disjointes (50 à 90 %, 100 à 95 %), et au moins 2 origines | Règle M04 (ML-34) : au moins 5 dépassements attendus dans la queue |
| Tolérance de couverture | ±5 points | Critère L00 (`PLAN_IMPLEMENTATION.md`, L03) |
| Groupe homogène | même classe de demande M04 (`profile.classes.demande`) connue à la fin de l'étalonnage ; au moins 5 séries ; aucune série au-delà de 50 % des fenêtres | Un « profil » d'une ou deux séries est une série déguisée ; le rapport ne dépend pas de l'échelle à l'intérieur d'une classe |
| Fraîcheur du relevé | 1 jour (fin de `t − 1` ou début de `t`) | La projection L02 comble les jours manquants avec la prévision, pas avec les ventes réelles. Au-delà d'un jour, le stock de départ est reconstruit : niveau B. Une entreprise qui ne relève son stock qu'une fois par semaine peut déclarer un autre seuil, qui entre dans l'empreinte |
| Censure | part des jours en rupture sur la dernière année connue > 5 % : C ; entre 0 et 5 % : B (`censure_partielle`) | Les ruptures surviennent surtout quand la demande est forte : exclure les fenêtres censurées biaise vers le bas la queue qu'on cherche à mesurer. Au-delà de 1 − τ (5 % pour τ ≤ 95 %), les jours censurés sont plus fréquents que les dépassements que le quantile doit décrire |
| Horizon qualifié | `P` ≤ plus grand horizon mesuré de la prévision, **et** un étalonnage qualifié pour `P` | Règle C5 de l'architecture |
| Délais mesurés | au moins 10 lignes entièrement reçues | Chaque délai observé pèse alors au plus 10 % |
| Historique court | moins de 182 jours : B ; classe « insuffisant » de M04 (moins de 28 jours observés) : C | ML-45 ; `PLAN_VALIDATION.md` §2 (« moins de 6 mois : B ou C seulement ») |
| Z1 et reprise | 56 derniers jours observés et nuls : C ; ventes reprises dans les 56 derniers jours après au moins 56 jours observés nuls : C | Règle Z1 de M04 (D-M04-83, D-M04-105) ; contrat C3 |
| Distributions discrètes | critère C5-D de M04 (Czado, Gneiting et Held, 2009), marge `2·√(τ(1−τ)/n) + 0,01` | Une couverture excessive due au seul atome sur la borne n'est pas une sur-protection |

**Aucun seuil ne sera modifié après la mesure de développement pour produire davantage de niveaux A.**

## 6. Niveaux A, B et C (`eligibility.qualify`)

**Fonctionnement.**
- Qualification centralisée et déterministe.
- Chaque motif publie son code, son niveau, son message, l'information manquante et l'action attendue.
- **Un motif C l'emporte toujours.** Le motif principal publié suit la priorité du catalogue : Z1 et reprise d'abord.
- Un motif inconnu du catalogue est traité comme B : jamais ignoré, jamais A.

**Niveau C** (abstention ou revue humaine) :
- Z1, reprise après absence, prévision nulle ;
- unités incompatibles ;
- relevés contradictoires ;
- stock inconnu sans hypothèse déclarée ;
- prévision ou consommation indisponible ;
- censure excessive ;
- historique insuffisant (ML-45) ;
- profil intermittent ou sporadique (REEL-BIAIS) sans étalonnage qualifié à la portée série ou profil ;
- couverture insuffisante, étalonnage hétérogène (§8), quantile non qualifié ;
- délai inconnu, convention du délai inconnue, calendrier de livraison incomplet, période de révision inconnue.

**Niveau B** (conditionnel) :
- hypothèses de stock ou de délai, scénarios de délais ;
- relevé ancien ou heure de relevé supposée ;
- réservations inconnues, disponible négatif ;
- commandes ouvertes non renseignées ; reste à recevoir inconnu ; retard sans date ; livraison un jour interdit ;
- calendrier inconnu ; ordre intrajournalier conditionnel ;
- horizon non évalué ;
- étalonnage commun seulement, couverture excessive ;
- historique de moins de 6 mois ;
- saisonnier avec tendance (ML-46) ; profil intermittent étalonné (REEL-BIAIS, à qualifier en L06) ;
- nature de la prévision centrale inconnue, stock de sécurité négatif ;
- censure partielle ;
- délai variable dont le mélange n'a pas de contrôle propre (`melange_delais_non_controle`, §8).

**Niveau A :** aucun motif.

**Un B ne devient jamais A par lui-même.** Seul le remplacement de l'hypothèse par une donnée connue change les
entrées, donc l'empreinte (test `declared_stock_is_b_and_never_becomes_a_by_itself`).

**Empreinte d'audit.** Elle lie :
- l'épinglage de la projection L02 ;
- la ligne de projection ;
- le résultat de protection (tables, contrôle, niveau, durées, prévisions) ;
- l'historique, le profil, les commandes, l'horizon évalué et les seuils.

**Correction L02 (démontrée par test).** L'épinglage de `position.project` n'incluait ni les paramètres (stock déclaré,
seuil de fraîcheur, règle de report, unités) ni le contenu des données. Deux scénarios différents avaient donc la même
empreinte. `pins.parameters` et `pins.inputs_digest` les y ajoutent.

## 7. Protocole de la mesure de développement (pré-enregistré)

Script : `tests/performance/experiment_m05_l03.py`.

**Données.**
- Données synthétiques, avec les graines de développement 50510 (ventes) et 50511 (délais).
- Aucune donnée réelle, privée ni finale. Aucun entraînement M04.

**Profils générés** (30 séries chacun, 3 ans quotidiens avant `t`) :

| Profil | Génération |
|---|---|
| régulier | Poisson 20 |
| saisonnier | semaine et année |
| saisonnier avec tendance | idem, plus une tendance de +40 % par an |
| faible volume | Poisson 0,5 |
| commandes rares | 3 % des jours, 40 unités |
| corrélé | Poisson 8 × choc hebdomadaire log-normal σ = 0,4 commun aux 7 jours |
| Z1 et reprise | Poisson 5, puis 90 jours sans vente ; reprise dans les 30 derniers jours pour la moitié des séries, absence persistante pour l'autre moitié |
| historique court | 150 jours |
| censure forte | ruptures sur 10 % des jours environ |

**Prévision.** Une prévision simple de développement est émise à chaque origine hebdomadaire avec le passé seulement :
moyenne des 28 derniers jours observés non censurés × facteurs de jour de semaine sur 84 jours. Sa nature est déclarée :
`moyenne`.

Ce n'est **pas** le modèle M04 : la mesure éprouve la méthode d'étalonnage et les règles, pas la qualité de la
prévision.

**Paramètres mesurés.**
- Durées :
  - `P` = 5 (révision continue, `L` = 5) ;
  - `P` = 12 (révision périodique, `L` = 5, `R` = 7) ;
  - délai variable mesuré, `L` uniforme sur 3 … 7 et `R` = 7, soit `P` de 10 à 14.
- Niveaux τ = 90 % et 95 %.
- Groupes : classe de demande M04 calculée à la fin de l'étalonnage.
- Chronologie : étalonnage sur les fenêtres terminées avant `t − 365 j`, contrôle sur la dernière année avant `t`.

**Publication** (`docs/module_05/benchmark/m05_l03_developpement.json`), par profil et par portée (série, profil,
global) :
- effectifs, exclusions (censure, chevauchement, prévision nulle) ;
- couverture de contrôle, critère discret, largeur relative ;
- dispersion par série ;
- verdict ;
- parts A, B et C à `t`, avec des données opérationnelles standard : relevé du 09/12 (final et disponible),
  commandes déclarées nulles, délai déclaré, calendriers ouverts.

**Référence de comparaison** (jamais une méthode du moteur) : la couverture de la somme des quantiles journaliers sur
les profils « régulier » et « corrélé ».

**Critère.** Couverture par profil à ±5 points de la cible (ou critère discret), sinon abstention motivée. Tous les
résultats sont publiés, y compris les échecs. Aucune série n'est exclue en silence.

## 8. Durcissements décidés après la mesure de développement (D-M05-28)

La mesure faite selon le §7, avec les seuils du §5 inchangés, a mis en évidence un défaut de la règle
pré-enregistrée. Les résultats obtenus avec cette règle sont archivés tels quels dans
`benchmark/m05_l03_developpement_regle_initiale.json`.

**Le défaut.** À τ = 95 % et `P` = 12, le groupe M04 « régulier » est juste en moyenne : 95,1 % de couverture sur
4 284 fenêtres. Il réunit pourtant des produits que le même quantile ne décrit pas :
- profil régulier : 100 % ;
- profil corrélé (chocs hebdomadaires) : 80,4 %.

La règle initiale donnait le niveau A aux 30 séries « corrélées ». La dispersion était publiée (28 séries sur 180
sous 85 %), mais **sans effet** sur le résultat.

**Deux durcissements**, sans aucun assouplissement :

1. **Dispersion par série bloquante** pour les portées profil et global (`Thresholds.heterogeneity_z = 2`).
   - Pour chaque série mesurée (au moins 5 fenêtres de contrôle), on calcule la probabilité qu'une série
     parfaitement étalonnée soit couverte à moins de τ − 10 points : `P(X < (τ − 0,10)·n)`, avec
     X ~ Binomiale(n, τ).
   - Le groupe est `etalonnage_heterogene` si le nombre observé de séries sous ce seuil dépasse la somme de ces
     probabilités + 2 écarts-types.
   - Une série isolée dans le bruit attendu reste tolérée, mais publiée (test
     `one_undercovered_series_within_binomial_noise_is_tolerated`).
   - Limite : la sur-couverture par série (protection excessive) n'est pas bloquante. Elle est publiée par le
     diagnostic.
2. **Délai variable.** Chaque durée du mélange est contrôlée, mais pas le mélange lui-même. La mesure trouve 85,5 %
   pour les commandes rares à τ = 95 %. Un quantile de mélange porte donc le motif B `melange_delais_non_controle`.

**Conséquence.** Aucun niveau A sur les données de développement (§9 et `RAPPORT_L03.md`). C'est l'abstention motivée
prévue par le critère L00. Le seuil de tolérance (±5 points) et les autres seuils du §5 sont inchangés.

## 9. Résultats de développement

Voir `RAPPORT_L03.md` §4 et `benchmark/m05_l03_developpement.json`.

## 10. Compléments L06 (27/12/2026, D-M05-49 à 51)

- **Changement de régime (R1b)** : `history_flags` publie `regime_change` (True, False, None = non évaluable). Calcul
  avec les jours < t seulement : m28 (28 derniers jours observés) et mb ([t − 364, t − 28)) ; alerte si
  m28 / mb ∉ [2/3 ; 3/2] et |m28 − mb| > 3 écarts-types des moyennes de blocs de 28 jours de la série (au moins 6 blocs
  de 14 jours observés). True → motif B `changement_de_regime_recent`. Paramètres dans `Thresholds` (empreinte).
  Exploratoire vérifiée : détection 100 %, fausses alertes 1,7 % sur graines indépendantes.
- **Mélange de délais (G1)** : `control_mixture(cases, level, t, calibration_end=…)` contrôle la consommation sur la
  durée **réalisée** de chaque commande reçue contre le quantile du mélange calculé à l'origine (mêmes verdicts que
  `control`). `protect(..., mixture_control=…)` ne retire `melange_delais_non_controle` que si le contrôle est
  qualifié, au même τ, et terminé avant `decision_date` (publiée par `protection_period`).
- **Regroupements** : la portée « profil » reste la classe de demande M04. Les groupes homogènes
  (`grouping.homogeneous_groups`, calculés sur l'étalonnage seulement) ont été évalués et rejetés (C6) ; ils restent
  disponibles comme description, sans effet sur les niveaux.
