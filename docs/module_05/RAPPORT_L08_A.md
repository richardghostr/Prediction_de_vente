# M05-L08-A — Rapport : consolidation scientifique et correction des défaillances opérationnelles

- **Autorisation** : propriétaire, 27/12/2026. L07 validé au SHA `9d4f4d0` (CI 6/6, run 52115767897, consigné dans
  `RAPPORT_L07.md` §1). Seul L08-A est autorisé ; **L08-B n'est pas commencé**.
- **Données** : synthétiques seulement. Graines L08-A, jamais utilisées auparavant et désormais consommées :
  - 50584 : mise au point du banc et de la recette, jamais publiée comme mesure ;
  - 50583 : audit et ajustement ;
  - 50585 : vérification, une exécution ;
  - 50587 : recette M04.

  La graine de réserve 50586 n'a pas été utilisée. Aucune graine de sélection (52001-52020) ni finale (95001-95010,
  91001-91005, 33201) n'a été ouverte. Campagnes L07 non rejouées ; M2 non relancée.
- **Protocole** : `PROTOCOLE_L08_A.md`.
  - §1-§11 commités avant toute mesure (`f849001`).
  - Addendum §12 commité après la lecture de 50583 et **avant** la vérification 50585 (`2859a7b`).
  - Aucun critère n'a été modifié.
- **Ce qui n'a pas changé** :
  - moteur M04 et ses verdicts historiques ;
  - seuils L03 (couverture, hétérogénéité, censure de référence) ;
  - Z1 et protections M04 ;
  - protections M02 ;
  - aucune route HTTP, aucune interface, aucune commande réelle, aucune politique par défaut adoptée.
- Recette graphique : **non réalisée** (aucune interface modifiée).

## 1. SHA et CI

| Étape | SHA |
|---|---|
| Départ (L07) | `9d4f4d0` |
| 1. Protocole, indicateur de besoin, banc ; CI de L07 consignée | `f849001` |
| 2. Corrections STK-14a, 15 (variante), 16, 17, 18 (outil) ; 22 tests de reproduction | `75c0150` |
| 3. Recette M04 (code), synthèse, critères, fichiers « avant », défaut de mesure corrigé | `755c21f` |
| 4. Recette M04 exécutée (50587) | `80f86a1` |
| 5. Addendum §12, choix F1, campagne 50583 « après » | `2859a7b` |
| 6. Vérification 50585, rapport, registre, décisions (ce rapport) | voir la PR #31 |

Le résultat de la CI sur le SHA final est consigné dans la description de la PR #31 et dans le §10 ci-dessous.

## 2. Causes exactes (audit A1)

Méthode :
- journal complet de la chaîne (une ligne par série et par jour de décision) ;
- indicateur de besoin calculé sur la vérité par l'évaluateur seul (`sim_metrics.order_needs`, protocole §5) ;
- matrice « catégorie de la chaîne × réponse » sur les jours de besoin.

Fichiers « avant » : code `f849001`. Leur ventilation A+/A0 est faussée par un défaut de mesure (§8, M-1) ; les autres
indicateurs sont exacts.

| Cause | Mécanisme démontré | Preuve |
|---|---|---|
| **STK-14a** | L'adaptateur repliait l'attente clients dans un disponible négatif. La chaîne passait alors en B `disponible_negatif_declare` exactement quand une commande était nécessaire. Le contrat n'avait aucune mesure d'attente. | 50583 avant, e-commerce : 125 jours de besoin sans commande Horizon au motif `disponible_negatif_declare`. Tests `test_stk14a_*`. |
| **STK-14b** | Le secours n'agit que le lundi. Un besoin détecté un autre jour attend jusqu'à 7 jours. | 50583 avant, e-commerce H_F0 : 187 jours de besoin sur 246 sans aucune réponse, tous suivis d'une rupture vraie. |
| **STK-14c** | Réseau : aucune capacité de stockage déclarée, donc logistique `non_verifiable` (comportement voulu, D-M05-56). | 50585, réseau : 218 A avec commande positive, 0 exécutable, 98 besoins couverts par le secours. |
| **STK-14d** (nouveau) | E-commerce : aucun pas de commande déclaré. Le contrat L05 propose alors la quantité « telle quelle » (fractionnaire), que le monde simulé, en unités entières, ne peut exécuter. | 50583 après, H_F0 : 260 A positives, 0 exécutable ; sonde : 21 sur 21 avec logistique démontrée, conformes, quantité non entière. |
| **STK-15** | Un seul jour censuré sur 364 donne B `censure_partielle`. Les ruptures d'une politique dégradent donc ses propres A. | Supermarché : 121 B `censure_partielle` (50585). |
| **STK-16** | La reprise exigeait des jours calendaires tous observés. Un dimanche fermé ou un jour censuré la masquait. | Tests `test_stk16_*` (brutale, progressive, intermittente, avec et sans rupture). |
| **STK-17** | Les délais observés incluaient des reports dus à des fermetures connues (supermarché j120-125, réseau S2). Cela créait un « mélange » de durées que G1 ne contrôle jamais. La période de protection n'appliquait pas non plus le report. | 50583 avant : mélange supermarché 88, réseau 57 ; après : **0 et 0**. |
| Fournisseur variable | 100 % C `etalonnage_heterogene`, avant comme après. C'est le contrôle d'hétérogénéité L03 (délais réellement variables) ; protection conservée. | 1 680 décisions sur 1 680 (50583 et 50585). |

**Matrice des sept situations** (vérification 50585, code corrigé, jours de besoin par catégorie et réponse) :

| Entreprise | A sans commande | A positive exécutable | A positive non exécutable | B | C | Secours | Sans réponse |
|---|---|---|---|---|---|---|---|
| e-commerce (pas déclaré) | 31 (aucune réponse) | 34 | 0 | 11 | 0 | 5 | 37 sur 76 |
| fournisseur variable | 0 | 0 | 0 | 0 | 38 | 16 | 22 sur 38 |
| périssables | 0 | 0 | 0 | 15 | 18 | 20 | 13 sur 33 |
| supermarché | 0 | 43 | 0 | 10 | 0 | 10 | 0 sur 53 |
| réseau | 1 | 0 | 98 | 6 | 0 | 104 | 1 sur 105 |

Motifs dominants des besoins sans commande Horizon :
- e-commerce : `melange_delais_non_controle` (9) ;
- fournisseur variable : `etalonnage_heterogene` (38) ;
- périssables : `censure_excessive` (18) et `censure_partielle` (15) ;
- supermarché : `censure_partielle` (7).

## 3. Corrections démontrées

Chaque défaut a d'abord été reproduit par un test ciblé : 22 tests, dont 21 échouaient et 1 réussissait sur `f849001`.
Les 22 réussissent après correction. Un 23ᵉ test couvre le défaut de mesure M-1.

| Défaut | Correction | Fichiers |
|---|---|---|
| STK-14a | Mesure `attente_clients` (≥ 0), jamais repliée dans le disponible ; la projection part de l'attente en mode commandes en attente ; motif B `attente_clients_hors_mode` en ventes perdues | `contract.py`, `position.py`, `eligibility.py`, `sim_deciders.py`, `CONTRAT_INVENTAIRE.md` |
| STK-14b | Secours F1 (quotidien) et F2 (sur risque), avec admissibilité propre et alerte de revue humaine. **Évalués, F1 rejeté (§4)** ; F0 reste la référence | `sim_deciders.Fallback` |
| STK-15 | Règle alternative R15 (`censure_rule="qualite_fenetres"`), pré-enregistrée ; la référence reste le défaut | `protection.Thresholds`, `eligibility.qualify` |
| STK-16 | Reprise calculée sur les jours non fermés. Une rupture avec ventes compte comme vente ; une rupture sans vente ou un jour inconnu n'est jamais un zéro. Statut C `inactivite_indeterminee`. Z1 inchangée. | `protection.history_flags` |
| STK-17 | Délais non ambigus seulement (`unambiguous_leads` : report calendaire, autre fournisseur, non reçue exclus et comptés). Report connu à t appliqué à la période de protection (`delivery_postponement`). G1 inchangé quand l'incertitude est réelle. | `protection.py`, `sim_deciders.py` |
| STK-18 | Outil `perishability.shelf_life_cap` (FEFO, lots et dates connus, sinon « non vérifiable »). Variante P1 **rejetée (§4)** | `perishability.py`, `simulate.InfoView.lots` |
| STK-14d | Aucune correction de code : c'est une déclaration de scénario (`_pas1`, addendum §12). Recommandation produit au §9. | `experiment_m05_l08a.py` |

## 4. Avant / après et verdicts pré-enregistrés (vérification 50585, une exécution)

**Corrections communes** (avant = `f849001` ; après = code corrigé, référence F0) :

| Entreprise | Satisfaction | Stock moyen | Coût comparable | Couverture des besoins | Commandes A exécutées |
|---|---|---|---|---|---|
| e-commerce (après avec pas déclaré) | 0,866 → **0,951** | 85,2 → 108,4 | 3 419 → 3 822 | 0,254 → 0,513 | 0 → 84 |
| fournisseur variable | 0,980 → 0,980 | 149,2 → 149,2 | identique | identique | 0 → 0 |
| périssables | 0,885 → 0,885 | 115,7 → 115,7 | identique | identique | 6 → 6 |
| supermarché | 0,999 → 0,998 | 278,9 → **256,5** | 13 341 → **12 679** | 1,000 → 1,000 | 50 → 64 |
| réseau | 1,000 → 1,000 | 161,7 → 155,9 | 11 598 → 11 048 | 0,990 → 0,990 | 0 → 0 |

Sur 50583, e-commerce H_F0 a une trajectoire **identique avant et après** la correction STK-14a seule (0,859). Le gain
vient de la déclaration du pas (H_F0_pas1 : 0,967). STK-14a change la qualification (B 741 → 589, 260 A positives)
mais pas l'exécution tant que STK-14d subsiste.

**Verdicts** (`benchmark/l08a/50585/criteres.json`) :

| Candidat | Critères | Résultat |
|---|---|---|
| Secours F1 (choisi sur 50583 : satisfaction moyenne 0,969 contre 0,948 pour F2) | V1-V5 contre F0 | **Rejeté**. V2 échoue chez fournisseur variable (couverture 0,421 → 0,389) ; V4 échoue chez périssables (stock 115,7 → 171,0, × 1,48, et péremption 13 480 → 20 552). E-commerce satisfait tout (0,951 → 0,965). **F0 conservé.** |
| Règle de censure R15 | R1-R3 | **Candidate pour L08-B**. R1 : 43 cycles sans rupture sur 50 = 0,86 ≥ 0,85. R2 : supermarché 0,998 → 0,994 (−0,47 point, dans la tolérance de 0,5). R3 : stock 256,5 → 195,2. Périssables inchangé (aucune décision nouvellement A : part censurée > 1 %). Service par cycle du supermarché 0,990 → 0,952. Aucune adoption en L08-A. |
| Plafond de péremption P1 | pertes ≤ 0,75 × P0 et satisfaction ≥ P0 − 1 point | **Rejeté**. Pertes 13 480 → 657, mais satisfaction 0,885 → 0,846 (−3,9 points). |

Sur 50583, R15 donnait 20 cycles sans rupture sur 25 (0,80) en supermarché, sous le seuil. Le verdict reste celui de 50585 ;
l'écart entre graines est publié comme une fragilité.

## 5. Résultats par entreprise (vérification 50585)

Le gain Horizon se lit contre le secours seul, sur les mêmes trajectoires ; il n'est jamais crédité du secours.

| Entreprise | Secours seul (F0) : satisfaction / stock | Horizon + F0 : satisfaction / stock | Lecture |
|---|---|---|---|
| e-commerce (pas déclaré) | 0,977 / 121,7 | 0,951 / 108,4 | Horizon **perd 2,6 points** de satisfaction pour −11 % de stock. Les cycles qui suivent une commande A n'atteignent pas τ : 54 sans rupture sur 74 (0,73). 31 jours de besoin ont reçu A « sans commande » (promotions inconnues de la prévision). |
| fournisseur variable | 0,980 / 149,2 | 0,980 / 149,2 | Horizon n'agit jamais (C `etalonnage_heterogene`). |
| périssables | 0,883 / 116,4 | 0,885 / 115,7 | 6 commandes A en tout ; B et C dominés par la censure. |
| supermarché | 1,000 / 314,2 | 0,998 / 256,5 | −18 % de stock, −11 % de coût. Cycles A sans rupture : 41 sur 43. |
| réseau | 1,000 / 167,4 | 1,000 / 155,9 | Aucune commande A exécutable (capacité non déclarée). |

Fichiers sources :
- détail complet : `benchmark/l08a/<graine>/<étiquette>_<entreprise>.json` ;
- tableaux : `synthese_<étiquette>.json` ;
- choix du secours : `50583/choix_secours.json` ;
- lecture « pas déclaré » : `50583/apres_pas1_ecommerce.json`.

## 6. Vérification M04 → M05 (recette A7, graine 50587)

Outils : `tests/e2e/recette_m05_l08a_m04.py`, résultat dans `benchmark/l08a/50587/recette_m04.json`.

Le moteur M04 réel a été exécuté dans un dossier QA marqué puis supprimé : import, `run_training` (naive,
seasonal_naive, weekday_mean), `evaluate_test`, `fit_production`, `predict.forecast` à 42 jours.

| Contrôle | Résultat |
|---|---|
| Aucun entraînement sur le futur | Contrôlé : données ≤ 2027-01-31 = t − 1 ; entraîné jusqu'au 2027-01-31 ; origine de la prévision 2027-01-31 |
| Prévision émise à l'origine | Oui, `issued_at` = t − 1, version `m04` dans la consommation |
| Séries prévues | Supermarché 8 sur 8, e-commerce 8 sur 8, pièces 8 sur 8 (Z1 : repli M04 `zero_observe`) ; historique court : **refus M04** (120 jours < 140), aucune prévision, chaîne en C `prevision_indisponible` |
| Horizon | Entraîné à 42. Qualification M04 : tranche 90 « non évaluée » (validation trop courte). **La chaîne M05 ne lit pas cette qualification** |
| Unités | M04 : « inconnue » (pas de colonne d'unité dans la vue moteur) ; M05 : unité déclarée de la série. Pas d'incohérence, mais aucune vérification croisée |
| Calendrier | M04 : aucun calendrier dans ce mode ; fermetures déclarées connues à t mises à 0 par l'adaptateur (48 jours-série chez supermarché), règle publiée |
| Quantiles | Absents de `predict.forecast` ; intervalles M04 présents dans `run.json` mais non consommés ; M05 utilise son propre étalonnage L03 |
| Version de données / autorisation | Non exercées au niveau pipeline (`dataset_version_id` nul) : réserve |
| Niveaux | **100 % C** : `quantile_non_qualifie` (7 sur 8 au supermarché, 8 sur 8 en e-commerce), `z1_revue_humaine` (5), `profil_intermittent_non_qualifie` (3), `censure_excessive` (1), `prevision_indisponible` (6). Tout passe au secours (30 commandes de secours le jour 0). |

**Cause du 100 % C** : le run M04 ne publie des prévisions hors échantillon que pour 9 origines, du 2026-08-02 au
2026-09-27, toutes dans l'année de contrôle M05. L'étalonnage L03, qui exige des fenêtres antérieures au bloc de
contrôle d'un an, n'a donc aucune table. Avec le moteur réel, aucune décision A n'est aujourd'hui possible (**STK-19, P1**).

Incident publié : un premier lancement s'est arrêté sur une exception non gérée (refus M04 « historique court »). Rien
n'a été enregistré ni lu ; le refus est désormais publié et la recette a été relancée une fois.

## 7. Performance et ressources

- Coût d'une trajectoire Horizon (210 jours, 8 séries, révision continue) : 150 à 260 s, une valeur isolée à 392 s.
  En révision périodique : 31 à 34 s. Secours seuls : moins de 4 s.
- Mémoire Python au pic : 22 à 28 Mio par processus ; RAM libre au lancement : 3,3 à 3,8 Gio ; garde-fou de 1,5 Gio
  conservé.
- Temps de calcul total :
  - « avant » : environ 21 min ;
  - 50583 « après » : 36 min ;
  - lecture `_pas1` puis vérification : 38 min ;
  - recette M04 : moins de 1 min ;
  - rejeu L04 : 26 s.

  Total : **environ 1 h 37**, au-delà du budget indicatif de 45 min. Les campagnes ont été limitées (variantes ciblées,
  humain simulé sur 50583 seulement), sans aucune réduction de critère ni de protection.
- **Aucune optimisation** n'a été faite, faute de budget : la projection, `constraints.propose` et `history_flags`
  dominent le profil L07. C'est un préalable recommandé à L08-B (vingt graines).
- Non-régression L04 : rejeu de `experiment_m05_l04.py` avec **0 écart sur 126 valeurs**, décision identique.
  L'empreinte des seuils change (`636718c5…` → `9026e857…`) par l'ajout des champs R15, dont les défauts reproduisent
  la référence.

## 8. Défauts résolus et réserves

**Résolus :**
- STK-14a (mesure d'attente) ;
- STK-16 (reprise et inactivité indéterminée) ;
- STK-17 en révision périodique (mélange 88 → 0 et 57 → 0 sur 50583) ;
- **M-1**, défaut de mesure L08-A : la catégorie comparait le statut à « commande » au lieu de `commande_theorique`.
  Corrigé avant la campagne « après » et testé ; les fichiers « avant » le gardent (publié).

**Ouverts ou partiels :**

| ID | État |
|---|---|
| STK-14 (P1) | **Partiel**. Cause a corrigée ; cause b évaluée (F1 rejeté) ; cause c voulue ; cause d = déclaration. E-commerce : Horizon + F0 reste sous le secours seul (−2,6 points) et la fiabilité des cycles A (0,73) est sous τ. |
| STK-15 | R15 candidate pour L08-B ; référence en vigueur. |
| STK-18 | Outil livré ; P1 rejetée. Aucune promesse d'optimisation de la péremption. |
| STK-19 (P1, nouveau) | Étalonnage M05 impossible sur les artefacts d'un run M04 (fenêtres hors échantillon insuffisantes et toutes dans l'année de contrôle). |
| STK-20 (P2, nouveau) | M05 ne consomme ni la qualification d'horizon, ni les unités, ni les intervalles publiés par M04. |
| STK-21 (P2, nouveau) | Fournisseur variable : 100 % C `etalonnage_heterogene` ; G1 inaccessible. |

Réserves de la recette : autorisation d'entraînement et version de données non exercées au niveau pipeline ;
promotion pendant une rupture non étudiée (aucune information de promotion dans la chaîne de développement).

## 9. Recommandations pour L08-B

1. **Ne pas ouvrir L08-B avant STK-19** : sans étalonnage sur le moteur réel, toute sélection porterait sur le moteur
   simplifié seulement. Proposition : faire publier par le run M04 des prévisions hors échantillon glissantes sur une
   période suffisante (au moins un an plus le bloc de contrôle), sans réentraînement sur le futur ; ou un étalonnage M05
   adapté à des origines courtes, pré-enregistré.
2. Demander à l'entreprise son **pas de commande** quand l'unité est dénombrable (STK-14d) : question explicite,
   jamais d'arrondi caché.
3. Candidat R15 seulement (F1 et P1 rejetés) ; protocole proposé dans `PROPOSITIONS_PROTOCOLE_L08_B.md`.
4. Optimiser le banc (§7) avant vingt graines ; un processus par entreprise et configuration.
5. E-commerce : étudier les promotions inconnues de la prévision (fiabilité des cycles A 0,73) avant toute
   recommandation.

## 10. CI

SHA final `08cceb8` : run GitHub Actions 52136216761, **6/6 verts** (`test` 9 min 0 s, GitGuardian,
`windows-import-worker` 3.11 et 3.14, `windows-qa-script`, `windows-training`), consigné en L08-A-BIS.
