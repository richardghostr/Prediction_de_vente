# M05 — Registre des défauts de stock (STK)

Gravité :

- **P1** : décision de stock trompeuse ou dangereuse ;
- **P2** : décision biaisée ou mal qualifiée ;
- **P3** : limite à documenter.

Les preuves renvoient au code de `64ca303`, aux tests `tests/module05/test_m05_l00_caracterisation.py` et à la sonde
`docs/module_05/benchmark/m05_l00_couverture.json`.

| ID | Gravité | Défaut | Preuve | Impact métier | Lot | État |
|---|---|---|---|---|---|---|
| STK-01 | P1 | Aucune donnée opérationnelle : stock courant daté, commandes ouvertes, délais, contraintes de commande, coûts | `DataConfig` sans ces champs (test `no_operational_inventory_fields`) ; `quantity_delivered` et `cost_price` non importés | Aucune quantité à commander n'est calculable aujourd'hui ; toute consigne « commandez » est extrapolée | L01, puis L02-L05 | **contrat livré (L01)** : `horizon.inventory` (8 tables, provenance, temporalité), import transactionnel. **projection (L02) et protection / éligibilité (L03) livrées** : `position.py` (disponibilité, position, projection journalière tel que connu à t, `CONTRAT_PROJECTION.md`). **Politiques (L04) livrées** : quantités théoriques (`policies/`, `CONTRAT_POLITIQUES.md`). **Contraintes et coûts (L05) livrés** : quantités admissibles, EOQ refusée sans coûts déclarés (`constraints.py`, `economics.py`). **L06** : statuts de conformité et de faisabilité logistique publiés séparément, capacité vérifiée sur la projection. Encore ouvert : validation des politiques (L07-L08), import par l'interface et statut « contrainte absente » dans le contrat (L09) |
| STK-02 | P1 | Stock conseillé tiré d'une table **commune à toutes les séries** : la promesse « 9 sur 10 » ne vaut pas par produit | test `stock_90_depends_only_on_the_weekly_forecast` ; sonde : 98,7 % des semaines couvertes (commandes rares) contre 86,9 % (reprise Z1) | Surstock sur les commandes rares (stock ≈ 5 × la demande moyenne), ruptures sur les reprises | L03 | **traité dans le nouveau moteur (L03)** : étalonnage par série, puis par profil homogène (dispersion par série bloquante, D-M05-28), le global ne donnant que B ; mesure de développement : le groupe commun cachait un profil couvert à 80 %. **Ouvert pour l'existant** : `stock_90` (table commune) reste affiché jusqu'à son remplacement (L09) |
| STK-03 | P1 | Une série à prévision nulle (Z1) reçoit un petit stock calculé sur l'ensemble de l'espace, qui ne couvre pas une reprise | test `zero_forecast_still_gets_a_small_pooled_stock` ; sonde : 2,5 u. de stock, 7,9 % des unités servies | Arrêt de fait du réapprovisionnement, contraire au contrat M04 (REEL-Z1) | L03, L06 | **traité dans le nouveau moteur (L03)** : Z1, reprise après absence et prévision nulle = C (revue humaine, action publiée). **L06** : scénario B sur stock minimal **déclaré** (`scenarios.py`), Z1 reste C, jamais d'arrêt automatique ; diagnostic : m = 5 réduit de 20 % les unités perdues à une reprise forte. **Ouvert** : `stock_90` existant inchangé (L09) |
| STK-04 | P2 | La couverture publiée exclut les semaines contenant un jour inconnu ou de rupture, et juge des ventes, pas la demande | test `weekly_coverage_ignores_weeks_with_an_unknown_or_censored_day` | Couverture optimiste justement sur les semaines où le stock a manqué | L03, L08 | **traité dans le nouveau moteur (L03)** : fenêtres censurées exclues et comptées, part de jours en rupture > 5 % = C, entre 0 et 5 % = B ; couverture publiée avec ses exclusions. Demande non censurée estimée : non (L07-L08). **Ouvert pour l'existant** (`uncertainty.weekly`) |
| STK-05 | P1 | Fiche produit : « 9 fois sur 10 (mesuré) » en texte fixe ; tableau : « couvre la **demande** … 9 fois sur 10 » | test `ui_states_nine_out_of_ten_per_product` ; `series.js` l. 69, `forecasts.js` l. 75 | Promesse de service par produit non mesurée, et confusion entre ventes et demande | confinement L01, puis L03 et L09 | **confiné** (L01) : promesse par produit retirée, quantile présenté comme nominal et commun ; couverture affichée avec population, effectif, période et exclusions. Non résolu : table commune (L03) |
| STK-06 | P1 | « Commandez le stock conseillé » (profil `lumpy`, biais négatif) sans stock présent ni délai | test `ui_tells_to_order_the_advised_stock` ; `ui.js` l. 136, `service.py` l. 844 | Commander ce niveau **en plus** du stock existant peut doubler le stock | confinement L01, puis L04 et L09 | **confiné** (L01) : plus aucune consigne « commandez… » ; API `stock_90_meaning` (`order_quantity: false`). **Traité dans le nouveau moteur (L04)** : quantité théorique = max(0, cible − position), jamais la cible seule (test), C sans quantité, inconnue jamais 0. Contraintes appliquées (L05) : la quantité proposée respecte minimum, multiples, conditionnement, plafond et capacité déclarée, sinon conflit publié. **Ouvert** : branchement interface et API (L09) ; l'existant reste confiné |
| STK-07 | P2 | Rupture lue seulement dans le stock de fin de journée ≤ 0 ; stock disponible, initial et final confondus dans un même champ | test `stockout_rule_reads_end_of_day_stock_only` ; `concepts.py` l. 97-99 | Ruptures intrajournalières non vues, demande sous-estimée ; le sens du stock varie selon le fichier | L01, L02 | **en partie traité (L01)** : mesures distinctes dans le contrat ; ancienne colonne non réinterprétée sans qualification explicite (`legacy_stock_status`). **traité pour la projection (L02)** : ruptures totales, partielles et temporaires (manque puis réception) distinguées ; ordre intrajournalier obligatoire, jamais inventé (`conditionnel` = deux ordres) ; une fin de journée à 0 constatée n'est jamais datée dans la journée (`observed_end_of_day_zero`) ; un manque simulé n'est jamais une demande observée. Encore ouvert : la règle de censure du moteur M04 (`concepts.py`) reste fondée sur la fin de journée ; seuils de censure en L03 |
| STK-08 | P2 | Stock conseillé toujours sur 7 jours, affiché à côté d'une prévision sur H jours | test `stock_90_stays_a_7_day_quantity_whatever_the_horizon` | Protection fausse si délai + période de révision ≠ 7 jours | L03, L04 | **traité dans le nouveau moteur (L03)** : durée de protection L ou R + L, convention déclarée, jamais ramenée à 7 jours, horizon non évalué = B. Quantités L04 sur la même durée P (fenêtre de position = durée de protection). **Ouvert** : `stock_90` existant reste sur 7 jours (L09) |
| STK-09 | P2 | « Compléter votre fichier » écrit la somme des prévisions **moyennes** dans une colonne « Qté à commander » ou « besoin » | `fill.py` l. 5-10 et 46 | Une prévision moyenne devient une commande, sans stock ni marge, jusqu'à 90 jours | confinement L01, puis L09 | **confiné** (L01) : colonne de commande jamais remplie, colonne distincte « Prévision de ventes » et avertissement. Non résolu : export de quantités à commander (L09) |
| STK-10 | P2 | Conseils globaux « commandez un peu moins / légèrement moins » tirés d'un seul biais ou d'une seule couverture de test | `models.js` l. 214-217, `service.py` l. 846-848 | Règle uniforme appliquée à des produits hétérogènes | confinement L01, puis L09 | **confiné** (L01) : conseils remplacés par « tenez-en compte avant de décider de vos commandes ». Non résolu : conseils par profil (L09) |
| STK-11 | P3 | Suivi de couverture global à l'espace ; une absence d'alerte ne prouve pas la stabilité | `tracking.py` l. 160-171 ; D-M04-106 | Dérive d'un profil minoritaire invisible | L10 | ouvert |
| STK-12 | P3 | Historique court : aucun quantile, donc aucun stock conseillé (ML-45) | `uncertainty.fit_ratio_corrected` (MIN_ORIGINS) | Abstention correcte, mais l'utilisateur n'a aucune aide | L06 (simulation conditionnelle seulement) | **limite assumée, mesurée (L06-D)** : aucune table propre sous un an d'historique ; deux blocs exigent 730 j à plus de 4 ans selon τ et P ; aucune promesse non mesurable (D-M05-54) |

## Confinement (M05-L01, commit distinct)

Le confinement a été réalisé en L01 pour STK-05, STK-06, STK-09 et STK-10. Il ne touche que les textes, l'API et le
remplissage de fichiers, sans modifier le moteur M04. Les tests de caractérisation STK-05 et STK-06 ont été inversés
(`tests/module05/test_m05_l00_caracterisation.py`). Les tests de confinement sont dans
`tests/module05/test_m05_l01_confinement.py`.

Un défaut confiné **n'est pas résolu** : sa cause disparaît seulement avec le lot indiqué.
| STK-13 | P2 | Capacité de stockage vérifiée le seul jour d'arrivée : une réception prévue plus tard pouvait faire dépasser la capacité avec une quantité proposée en A ; capacité déjà dépassée sans commande publiée en A | `test_m05_l06_feasibility.py` (reproduction écrite avant correction) | Proposition non exécutable présentée comme commandable | L06 | **corrigé (L06-A, D-M05-48)** : borne sur chaque jour de la projection, C `capacite_stockage_depassee`, statuts de faisabilité |
| STK-14 | P1 | Biais de sélection de l'exécution : en boucle fermée, les A exécutables sont surtout des « aucune commande nécessaire » ; quand une commande est nécessaire, la chaîne passe en B (`disponible_negatif_declare`, mélange non contrôlé) ou propose un A dont la faisabilité logistique est `non_verifiable`, et le repli n'agit que le jour de revue | `benchmark/l07/50577/ecommerce.json` (575 A exécutés, 0 unité ; satisfaction 0,979 → 0,912) ; réseau : 0 commande A exécutée sur 194 A | Le taux de A n'indique pas la valeur ; dégradation du service quand Horizon s'abstient au mauvais moment | L08 | **partiel (L08-A)** : a corrigée (mesure `attente_clients`), b évaluée (F1 rejeté, F0 conservé), c voulue (capacité non déclarée), d = pas de commande non déclaré (e-commerce) ; e-commerce Horizon + F0 sous le secours seul (−2,6 pts, 50585) ; `RAPPORT_L08_A.md` §2-§5 ; **L08-A-BIS** : quantités exécutables résolues (nature d'unité déclarée, B `pas_de_commande_inconnu` + question L09, règle d'exécutabilité unique chaîne = simulateur, `test_m05_l08a_bis_quantities.py`) ; biais d'exécution e-commerce et réseau **toujours ouvert** (`RAPPORT_L08_A_BIS.md` §6) ; **L08-B** (52001-52020) : 0 A positive exécutée sur 20 graines pour réseau, fournisseur variable et pièces ; e-commerce H_F0 −1,0 pt face au repli seul ; **ouvert** (`RAPPORT_L08_B.md` §5-§6) |
| STK-15 | P2 | Auto-dégradation par la censure : un seul jour censuré dans les 364 derniers jours donne B `censure_partielle`, si bien que les ruptures d'une politique dégradent ses propres A | supermarché 50577 : 55 décisions `censure_partielle` ; addendum §11 de `PROTOCOLE_L07.md` | Une politique qui rompt perd sa qualification ; boucle de rétroaction | L08 | **candidate L08-B (L08-A)** : R15 satisfait R1-R3 sur 50585 (0,86 sur 50 cycles) ; référence en vigueur, aucune adoption ; **L08-B : R15 rejetée** (supermarché : arrêt anticipé à 52004, 1/4 conforme, Δsat −0,30 pt ; réseau : arrêt à 52019 ; ailleurs identique à la référence) ; défaut **ouvert**, protection conservée (`RAPPORT_L08_B.md` §7) |
| STK-16 | P2 | `reprise_apres_absence` exige 56 jours nuls observés consécutifs ; un jour censuré les interrompt et masque la reprise | `test_m05_l07_decisions.py::test_z1_jamais_A…` ; addendum §11 | Reprise non signalée après une rupture longue ; la série reste protégée par Z1 (C), jamais A | L08 | **résolu (L08-A)** : reprise sur jours non fermés, rupture sans vente jamais zéro, C `inactivite_indeterminee` ; Z1 inchangée ; tests `test_stk16_*` |
| STK-17 | P3 | G1 jamais qualifié en révision périodique : supermarché 0 sur 88 et réseau 0 sur 57 décisions sur mélange ; mélange créé par les réceptions reportées un jour de livraison fermé | `benchmark/l07/50577/supermarche.json`, `reseau.json` (bloc G1) | Décisions B là où le mélange est déterministe | L08 | **résolu en révision périodique (L08-A)** : cause = reports de fermetures connues comptés comme délais ; délais non ambigus + report appliqué ; mélange 88 → 0 et 57 → 0 (50583) |
| STK-18 | P3 | Péremption non traitée par les politiques : environ 13 600 unités périmées sur 36 000 commandées chez « périssables », toutes stratégies confondues (stock_90 : 4 000) | `benchmark/l07/50577/perissables.json` | Aucune politique de péremption ne peut être revendiquée | L08 (critère), au-delà de M05 | **outil livré, P1 rejetée (L08-A)** : pertes 13 480 → 657 mais satisfaction −3,9 pts ; aucune promesse d'optimisation |
| STK-19 | P1 | Étalonnage M05 impossible sur les artefacts d'un run M04 : 9 origines hors échantillon (2 mois), toutes dans l'année de contrôle M05 ; aucune table L03, 100 % C avec le moteur réel | `benchmark/l08a/50587/recette_m04.json` | Avec le moteur réel, Horizon ne peut produire aucun A | L08-B (préalable) | **résolu techniquement (L08-A-BIS)** pour les modèles M04 sans état : procédure glissante `backcast` v2 ; recette réelle 50592 : supermarché 27 A dont 20 commandes positives exécutées ; modèles à état → C `etalonnage_historique_indisponible` (non résolu pour eux) ; `RAPPORT_L08_A_BIS.md` §3 ; **L08-B** : compatibilité effective des 6 modèles M04 (50593) ; LightGBM et ensemble reconstitués avec réentraînements espacés à cadence déclarée (11 entraînements, refus publiés), accumulation seule ≥ 61 semaines (conditionnel) ; service avec le M04 réel non démontré (`MATRICE_COMPATIBILITE_M04_M05.md`, D-M05-75) |
| STK-20 | P2 | M05 ne consomme ni la qualification d'horizon, ni les unités, ni les intervalles publiés par M04 | recette 50587 (`qualification_lue_par_m05` faux) | Horizon non qualifié ou unité inconnue non signalés dans la décision | M06 | **résolu (L08-A-BIS)** : contrat versionné `forecast_contract` v1 (`CONTRAT_M04_M05.md`), 19 tests, recette 50592 (isolation, unité absente, plafonnement) |
| STK-21 | P2 | Fournisseur variable : 100 % C `etalonnage_heterogene` avant et après ; G1 inaccessible | 50583, 50585 (1 680 sur 1 680) | Aucune décision Horizon pour un fournisseur à délais variables | L08-B | ouvert (protection conservée) ; **L08-A-BIS** : diagnostic par contrefactuels 50591 et recette réelle 50592 (C `quantile_non_qualifie`) ; `RAPPORT_L08_A_BIS.md` §7 ; **L08-B** : 0 A sur 52001-52020, Horizon identique au repli, verdict « aucune politique recommandable » |
| M-1 | P2 | Mesure L08-A : catégorie de chaîne comparée à « commande » au lieu de `commande_theorique` | `test_categorie_de_chaine_lit_le_statut_publie_par_la_politique` | Fichiers « avant » : A+ et A0 confondus | L08-A | **résolu** avant la campagne « après » (fichiers « avant » publiés tels quels) |

## Intégration L09 (27/12/2026)

Aucun défaut n'est déclaré résolu sur la seule présence d'une interface. Suivi des défauts visés par L09 :

| ID | État après L09 | Preuve |
|---|---|---|
| STK-01 | **en partie traité** : import par l'interface (aperçu → correspondance → publication), saisie manuelle tracée et contraintes explicitement inexistantes (`item_setting`, contrat v1.1) livrés et testés. Reste : validation finale (L11) | `test_m05_l09_api.py`, recette HTTP 53/53 |
| STK-02, STK-03, STK-08 | **ouverts pour l'existant** : le nouvel onglet Stocks n'affiche jamais `stock_90` ; l'ancien affichage des prévisions (`stock_90`, table commune, 7 jours) n'est pas retiré en L09 | `src/web/assets/js/views/stocks.js` ; ancien affichage inchangé |
| STK-05 | **confiné** (L01) ; l'onglet Stocks n'affiche aucune promesse par produit, aucun score ni probabilité (contrôle de la recette navigateur) | `browser_recette_m05_l09.mjs` |
| STK-06 | **en partie traité** : une quantité n'est affichée et exportée que pour une proposition A calculée ; B = quantité conditionnelle ; C = aucune quantité ; jamais « commandez » | recette navigateur, export CSV |
| STK-09 | **confiné** : export dédié des recommandations (quantité seulement en A, mention « pas un bon de commande », jeu périmé signalé, cellules protégées) ; « Compléter votre fichier » inchangé et confiné | `views.export`, `test_m05_l09_api.py` |
| STK-10 | **confiné** : aucun conseil global ; motifs par série | recette navigateur |
| STK-14, STK-15, STK-18, STK-21 | **ouverts** (décision du propriétaire, L08-B) | `RAPPORT_L08_B.md` |
| STK-11 | ouvert (L10, non commencé) | — |

Défauts trouvés et corrigés pendant L09 (avant publication) :

| ID | Défaut | Correction |
|---|---|---|
| L09-1 | Calcul des recommandations sur un espace sans configuration de pipeline : erreur 500 | 409 `aucune_vente` (`recommend.compute`) |
| L09-2 | Plusieurs fournisseurs candidats sans choix déclaré : aucun motif dédié | C `fournisseur_non_determine` en tête des motifs |
| L09-3 | Vue d'ensemble froide quadratique (44 s pour 10 000 références) ; simulation d'un produit projetant toutes les séries (12 s pour 1 000) | regroupement unique par série : 2,1 s ; projection restreinte : 0,25 s (`RAPPORT_L09.md` §9) |
| L09-4 | La fiche de stock se refermait au routage (paramètre `p`) | exception de route pour `stocks` |
| L09-5 | Débordement horizontal des onglets à 375 px | `.stk-tabs` défilant |


## Intégration L10 (28/12/2026)

| ID | État après L10 | Preuve |
|---|---|---|
| STK-01 | **en partie traité** : promotions annoncées (contrat 1.2), information du jour comptée ; reste la validation finale (L11) | `test_m05_l10_promotions.py`, recette HTTP 46/46 |
| STK-02, STK-03, STK-08 | **résolus dans les parcours** : `stock_90` n'est plus affiché en mode simple (prévisions, fiche série, fiabilité, suivi) ; en mode expert seulement, sous « quantile 90 % des ventes sur 7 jours » avec périmètre et limites. **Confiné dans l'API** (champ conservé pour la compatibilité, `display` = `expert_seulement`) | `test_m05_l10_stock90.py` |
| STK-05, STK-06, STK-10 | **résolus** : aucune promesse par produit, aucun « commandez », aucun conseil global ; quantité seulement pour une A, B conditionnelle, C sans quantité | `test_m05_l10_stock90.py`, `test_m05_l10_ux.py`, recette navigateur 52/52 |
| STK-09 | **confiné** (inchangé) : export des recommandations marqué « pas un bon de commande » et selon la fraîcheur (« Décision du jour », « CONSULTATION HISTORIQUE », « JEU PÉRIMÉ ») | recette HTTP (export) |
| STK-11 | **traité (L10-E)** : journal des décisions, réponses, rapprochement, métriques avec effectif, alertes par produit à règles versionnées (`alertes-1`), filtre par profil (mode expert), « aucune alerte ne signifie pas une bonne performance ». **Reste** : la dérive d'un profil minoritaire n'est détectable qu'une fois l'effectif atteint (20 cycles suivis par produit) ; aucune alerte de dérive par profil agrégé | `test_m05_l10_journal.py` (19), `CONTRAT_SUIVI_DECISIONS.md` |
| STK-12 | limite assumée (inchangée) | — |
| STK-14, STK-15, STK-18, STK-21 | **ouverts** (décision du propriétaire, L08-B) ; non traités en L10 | `RAPPORT_L08_B.md` |
| STK-22 | **nouveau, ouvert (P2)** : à 1 000 références sur le banc L10, 900 séries sont C `etalonnage_heterogene` (volumes λ = 2 à 12 dans un même profil ; le test d'homogénéité gagne en puissance avec l'effectif). Aucun seuil abaissé | `benchmark/l10/performance.json` (A 0, B 69, C 931) ; `RAPPORT_L10.md` §5 |
| STK-23 | **nouveau, ouvert (P2)** : objectifs de performance non atteints à 1 000 références (86,8 s et 1 874 Mio contre < 20 s et < 500 Mio) ; point chaud principal : reconstitution M04 (43 s) | `benchmark/l10/performance.json` |

Défauts trouvés et corrigés pendant L10 :

| ID | Défaut | Correction |
|---|---|---|
| L10-1 | « NaN » et valeurs d'objet affichées (YAOURT) : `step` et `admissible` publiés comme objets, formatés comme nombres | schéma `/2` à plat, `num()` refuse objets et non-finis (`d76c6c5`) |
| L10-2 | Un jeu ancien mais cohérent présenté comme décision actuelle | fraîcheur à trois états, `verify` 409 `consultation_historique` (`d76c6c5`) |
| L10-3 | Après un recalcul le même jour, la réponse et le rapprochement saisis disparaissaient du suivi (« Sans réponse ») | la décision répondue prime (D-M05-99, `df27545`) |
| L10-4 | Une information importée le jour de la décision (promotion, commande, relevé) n'était pas lue et rien ne le disait | comptée et signalée ; promotion du jour publiée (D-M05-97, `df27545`) |
| L10-5 | Mode simple : noms de tables (`purchase_order_line`…) en Préparation, classes de profil (`baisse_de_niveau`) dans le filtre du suivi | libellés ; filtre de profil en mode expert (`df27545`) |
| L10-6 | Mots courts coupés (« inconnu / e ») dans les tableaux (`overflow-wrap: anywhere`) | `break-word` (`df27545`) |
| L10-7 | À 320 px, étiquettes « Décision » / « Rupture projetée » superposées aux graduations | étiquettes à droite du trait (`df27545`) |
| L10-8 | La formule « Non évalué — historique insuffisant. » n'était pas affichée dans l'interface (seulement un décompte) | affichée par règle (`df27545`) |
| L10-9 | À 320 px, bandeau des recommandations comprimé par le bouton | bouton à la ligne (`df27545`) |
| L10-10 | **ouvert (mineur)** : à 320 px, le bouton « Ce qu'il manque et comment le compléter » dépasse légèrement de sa carte (aucun débordement de page) | capture `15-320-01-vue-ensemble.png` |
| L10-11 | Motif de surveillance sans « stock conseillé » : 2 tests M04/unitaires en échec en CI (`38e0c31`), non lancés en local | motif « … (ancien libellé « stock conseillé ») » rétabli, assertions inchangées |

## Stabilisation L10-BIS (28/12/2026) — matrice définitive avant le gel L11

| ID | État après L10-BIS | Preuve |
|---|---|---|
| STK-01 | en partie traité (inchangé) : reste la validation finale L11 | `RAPPORT_L10_BIS.md` |
| STK-02, STK-03, STK-08 | résolus dans les parcours (inchangé) | `test_m05_l10_stock90.py` |
| STK-04 | ouvert (P2, M04) : couverture de suivi hebdomadaire | `tracking.py` |
| STK-05, STK-06, STK-10 | résolus (inchangé) ; le motif de surveillance ne cite plus « stock conseillé » (contrat textuel migré, assertions renforcées) | `test_m04_l13_monitoring.py`, `tests/unit/test_tracking.py`, `test_m05_l10bis_ui.py` |
| STK-07 | ouvert (P2, M03/M04) | — |
| STK-09 | confiné (inchangé) | recette HTTP L10-BIS |
| STK-11 | traité (L10-E, inchangé) | — |
| STK-12 | limite assumée | — |
| STK-13, STK-16, STK-17, STK-19, STK-20 | état L08 à L10 inchangé | `RAPPORT_L10.md` |
| STK-14, STK-15, STK-18, STK-21 | **ouverts** (décision du propriétaire) ; non jugés par L11 | `RAPPORT_L08_B.md` |
| STK-22 | **diagnostiqué, ouvert (P2)** : pas un défaut d'implémentation ; inadéquation du regroupement aux volumes hétérogènes, déclassement collectif, puissance croissante avec N ; aucun seuil changé ; pistes renvoyées à un protocole distinct | `DIAGNOSTIC_STK22.md` |
| STK-23 | **amélioré, ouvert (P2)** : 1 000 réf. 91,5 s / 1 873 Mio → 58,8 s / 1 101 Mio (premier calcul) et 39,6 s / 852 Mio (second calcul, cache) ; cible intermédiaire atteinte au second calcul seulement ; équivalence complète à 100, 500, 1 000 | `RAPPORT_PERFORMANCE_STK23.md` |
| STK-24 | **nouveau, résolu** : annulation d'un calcul relu du cache terminée en « erreur interne » ; `os.replace` de `job.json` refusé sous Windows pendant une lecture concurrente de l'état (défaut L10 rendu fréquent par le calcul plus rapide) ; écriture et lecture de l'état réessayées brièvement (motif M01) | recette HTTP L10-BIS (« échec » puis « annulé ») ; `test_job_state_write_and_read_survive_a_concurrent_reader`, `test_cancel_after_cached_reconstitution_is_a_clean_cancel` |
| STK-25 | **nouveau, ouvert, bloquant pour l'exécution scientifique** : runner L11 inexécutable sous Windows avec un venv ; le contrôle « verrou détenu par le parent direct » (`os.getppid()`) échoue car le parent direct d'une unité est le lanceur `venv\Scripts\python.exe` ; 70/70 unités refusées avant toute génération ; L11 close non concluante, 95001-95010 consommées | `RAPPORT_L11.md` §3 ; `benchmark/l11/journal.jsonl` |
| STK-25 | **résolu dans le runner L11-BIS** (runner L11 gelé conservé tel quel) : unité rattachée à la campagne par un jeton aléatoire du contrôleur (empreinte dans le verrou, transmis par l'environnement à travers le lanceur) et un contrôleur vivant ; perte du contrôleur = fin du tube d'entrée, arrêt sans publication ; arrêt systémique au premier refus d'autorisation | `test_m05_l11_bis_runner.py` (17 tests, vrais sous-processus, lanceur venv et interpréteur direct ; CI Windows 3.11/3.14 natif et venv, Linux) ; `benchmark/l11_bis_repetition.json` (70/70) |
| STK-26 | **nouveau, ouvert, bloquant pour P-RÉEL** : le fil de surveillance du runner L11-BIS lit en bloquant l'entrée standard héritée ; sous Windows, une lecture synchrone en attente bloque toute création de sous-processus héritant de cette entrée ; le ré-entraînement M04 de T2 se bloque (CPU nul) ; 4 unités P-RÉEL au délai, 1 interrompue, 5 jamais commencées ; P-SIMPLIFIÉ (sans sous-processus) intacte | `RAPPORT_L11_BIS.md` §2 ; `benchmark/l11_bis/journal.jsonl` |
| STK-26 | **résolu dans le runner L11-TRANSFERT** (runners L11 et L11-BIS conservés tels quels) : stdin de l'unité = `DEVNULL`, sortie et erreurs séparées ; surveillance par un canal DÉDIÉ dont l'unité ne reçoit que la lecture, non héritable ; descendance confinée (Job Windows « tuer à la fermeture », groupe + marqueur hérité sous POSIX) ; reproduit avant correction (chaîne réelle bloquée > 300 s au ré-entraînement M04, 46 s sans la surveillance) puis disparu (46 s avec la surveillance active) | `test_m05_l11_transfert_runner.py` (reproduction avec la surveillance gelée, chaîne M04 imbriquée, interruption pendant l'entraînement) ; `benchmark/l11_transfert_repetition.json` ; CI Windows natif et venv, Linux |

Défauts trouvés et corrigés pendant L10-BIS :

| ID | Défaut | Correction |
|---|---|---|
| L10-10 | **résolu** : à 320 px, bouton de carte plus large que sa carte | boutons de carte et de fiche repliés sur plusieurs lignes (`app.css`) ; contrôle automatique `componentOverflow` à 320, 375, 768 et 1 366 px, deux modes, deux thèmes, données extrêmes : 86/86 |
| L10-12 | Tiroir en `width: min(920px, 100vw)` : avec une barre de défilement visible, ≈ 15 px de son bord gauche hors de la fenêtre (768 px) | `min(920px, 100%)` ; détecté par le nouveau contrôle (`test_drawer_never_wider_than_the_viewport_without_scrollbar`) |
| L10-13 | Empreinte de code du cache limitée à dix fichiers : un changement d'un autre module de modèle ou de caractéristique aurait pu laisser relire une reconstitution périmée (avant toute livraison) | empreinte de tous les modules de `src/forecasting`, `src/evaluation`, `src/models`, `src/features`, `src/data`, `src/utils` (`test_cache_code_digest_covers_every_module_of_the_reconstitution`) |

## Clôture (28/12/2026)

État final de STK-01 à STK-26 : `MATRICE_CLOTURE_STK.md` (fait foi). Ce registre reste l'historique.
