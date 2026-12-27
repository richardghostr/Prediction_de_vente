# M05 — Registre des défauts de stock (STK)

Gravité :

- **P1** : décision de stock trompeuse ou dangereuse ;
- **P2** : décision biaisée ou mal qualifiée ;
- **P3** : limite à documenter.

Les preuves renvoient au code de `64ca303`, aux tests `tests/module05/test_m05_l00_caracterisation.py` et à la sonde
`docs/module_05/benchmark/m05_l00_couverture.json`.

| ID | Gravité | Défaut | Preuve | Impact métier | Lot | État |
|---|---|---|---|---|---|---|
| STK-01 | P1 | Aucune donnée opérationnelle : stock courant daté, commandes ouvertes, délais, contraintes de commande, coûts | `DataConfig` sans ces champs (test `no_operational_inventory_fields`) ; `quantity_delivered` et `cost_price` non importés | Aucune quantité à commander n'est calculable aujourd'hui ; toute consigne « commandez » est extrapolée | L01, puis L02-L05 | **contrat livré (L01)** : `horizon.inventory` (8 tables, provenance, temporalité), import transactionnel. **projection livrée (L02)** : `position.py` (disponibilité, position, projection journalière tel que connu à t, `CONTRAT_PROJECTION.md`). Encore ouvert : aucune politique ni quantité à commander (L03-L05), import par l'interface (L09) |
| STK-02 | P1 | Stock conseillé tiré d'une table **commune à toutes les séries** : la promesse « 9 sur 10 » ne vaut pas par produit | test `stock_90_depends_only_on_the_weekly_forecast` ; sonde : 98,7 % des semaines couvertes (commandes rares) contre 86,9 % (reprise Z1) | Surstock sur les commandes rares (stock ≈ 5 × la demande moyenne), ruptures sur les reprises | L03 | ouvert |
| STK-03 | P1 | Une série à prévision nulle (Z1) reçoit un petit stock calculé sur l'ensemble de l'espace, qui ne couvre pas une reprise | test `zero_forecast_still_gets_a_small_pooled_stock` ; sonde : 2,5 u. de stock, 7,9 % des unités servies | Arrêt de fait du réapprovisionnement, contraire au contrat M04 (REEL-Z1) | L03, L06 | ouvert |
| STK-04 | P2 | La couverture publiée exclut les semaines contenant un jour inconnu ou de rupture, et juge des ventes, pas la demande | test `weekly_coverage_ignores_weeks_with_an_unknown_or_censored_day` | Couverture optimiste justement sur les semaines où le stock a manqué | L03, L08 | ouvert |
| STK-05 | P1 | Fiche produit : « 9 fois sur 10 (mesuré) » en texte fixe ; tableau : « couvre la **demande** … 9 fois sur 10 » | test `ui_states_nine_out_of_ten_per_product` ; `series.js` l. 69, `forecasts.js` l. 75 | Promesse de service par produit non mesurée, et confusion entre ventes et demande | confinement L01, puis L03 et L09 | **confiné** (L01) : promesse par produit retirée, quantile présenté comme nominal et commun ; couverture affichée avec population, effectif, période et exclusions. Non résolu : table commune (L03) |
| STK-06 | P1 | « Commandez le stock conseillé » (profil `lumpy`, biais négatif) sans stock présent ni délai | test `ui_tells_to_order_the_advised_stock` ; `ui.js` l. 136, `service.py` l. 844 | Commander ce niveau **en plus** du stock existant peut doubler le stock | confinement L01, puis L04 et L09 | **confiné** (L01) : plus aucune consigne « commandez… » ; API `stock_90_meaning` (`order_quantity: false`). Non résolu : aucune quantité à commander calculable (L04) |
| STK-07 | P2 | Rupture lue seulement dans le stock de fin de journée ≤ 0 ; stock disponible, initial et final confondus dans un même champ | test `stockout_rule_reads_end_of_day_stock_only` ; `concepts.py` l. 97-99 | Ruptures intrajournalières non vues, demande sous-estimée ; le sens du stock varie selon le fichier | L01, L02 | **en partie traité (L01)** : mesures distinctes dans le contrat ; ancienne colonne non réinterprétée sans qualification explicite (`legacy_stock_status`). **traité pour la projection (L02)** : ruptures totales, partielles et temporaires (manque puis réception) distinguées ; ordre intrajournalier obligatoire, jamais inventé (`conditionnel` = deux ordres) ; une fin de journée à 0 constatée n'est jamais datée dans la journée (`observed_end_of_day_zero`) ; un manque simulé n'est jamais une demande observée. Encore ouvert : la règle de censure du moteur M04 (`concepts.py`) reste fondée sur la fin de journée ; seuils de censure en L03 |
| STK-08 | P2 | Stock conseillé toujours sur 7 jours, affiché à côté d'une prévision sur H jours | test `stock_90_stays_a_7_day_quantity_whatever_the_horizon` | Protection fausse si délai + période de révision ≠ 7 jours | L03, L04 | ouvert |
| STK-09 | P2 | « Compléter votre fichier » écrit la somme des prévisions **moyennes** dans une colonne « Qté à commander » ou « besoin » | `fill.py` l. 5-10 et 46 | Une prévision moyenne devient une commande, sans stock ni marge, jusqu'à 90 jours | confinement L01, puis L09 | **confiné** (L01) : colonne de commande jamais remplie, colonne distincte « Prévision de ventes » et avertissement. Non résolu : export de quantités à commander (L09) |
| STK-10 | P2 | Conseils globaux « commandez un peu moins / légèrement moins » tirés d'un seul biais ou d'une seule couverture de test | `models.js` l. 214-217, `service.py` l. 846-848 | Règle uniforme appliquée à des produits hétérogènes | confinement L01, puis L09 | **confiné** (L01) : conseils remplacés par « tenez-en compte avant de décider de vos commandes ». Non résolu : conseils par profil (L09) |
| STK-11 | P3 | Suivi de couverture global à l'espace ; une absence d'alerte ne prouve pas la stabilité | `tracking.py` l. 160-171 ; D-M04-106 | Dérive d'un profil minoritaire invisible | L10 | ouvert |
| STK-12 | P3 | Historique court : aucun quantile, donc aucun stock conseillé (ML-45) | `uncertainty.fit_ratio_corrected` (MIN_ORIGINS) | Abstention correcte, mais l'utilisateur n'a aucune aide | L06 (simulation conditionnelle seulement) | limite assumée |

## Confinement (M05-L01, commit distinct)

Le confinement a été réalisé en L01 pour STK-05, STK-06, STK-09 et STK-10. Il ne touche que les textes, l'API et le
remplissage de fichiers, sans modifier le moteur M04. Les tests de caractérisation STK-05 et STK-06 ont été inversés
(`tests/module05/test_m05_l00_caracterisation.py`). Les tests de confinement sont dans
`tests/module05/test_m05_l01_confinement.py`.

Un défaut confiné **n'est pas résolu** : sa cause disparaît seulement avec le lot indiqué.
