# M05 — Registre des défauts de stock (STK)

Gravité :

- **P1** : décision de stock trompeuse ou dangereuse ;
- **P2** : décision biaisée ou mal qualifiée ;
- **P3** : limite à documenter.

Les preuves renvoient au code de `64ca303`, aux tests `tests/module05/test_m05_l00_caracterisation.py` et à la sonde
`docs/module_05/benchmark/m05_l00_couverture.json`.

| ID | Gravité | Défaut | Preuve | Impact métier | Lot | État |
|---|---|---|---|---|---|---|
| STK-01 | P1 | Aucune donnée opérationnelle : stock courant daté, commandes ouvertes, délais, contraintes de commande, coûts | `DataConfig` sans ces champs (test `no_operational_inventory_fields`) ; `quantity_delivered` et `cost_price` non importés | Aucune quantité à commander n'est calculable aujourd'hui ; toute consigne « commandez » est extrapolée | L01 | ouvert |
| STK-02 | P1 | Stock conseillé tiré d'une table **commune à toutes les séries** : la promesse « 9 sur 10 » ne vaut pas par produit | test `stock_90_depends_only_on_the_weekly_forecast` ; sonde : 98,7 % des semaines couvertes (commandes rares) contre 86,9 % (reprise Z1) | Surstock sur les commandes rares (stock ≈ 5 × la demande moyenne), ruptures sur les reprises | L03 | ouvert |
| STK-03 | P1 | Une série à prévision nulle (Z1) reçoit un petit stock calculé sur l'ensemble de l'espace, qui ne couvre pas une reprise | test `zero_forecast_still_gets_a_small_pooled_stock` ; sonde : 2,5 u. de stock, 7,9 % des unités servies | Arrêt de fait du réapprovisionnement, contraire au contrat M04 (REEL-Z1) | L03, L06 | ouvert |
| STK-04 | P2 | La couverture publiée exclut les semaines contenant un jour inconnu ou de rupture, et juge des ventes, pas la demande | test `weekly_coverage_ignores_weeks_with_an_unknown_or_censored_day` | Couverture optimiste justement sur les semaines où le stock a manqué | L03, L08 | ouvert |
| STK-05 | P1 | Fiche produit : « 9 fois sur 10 (mesuré) » en texte fixe ; tableau : « couvre la **demande** … 9 fois sur 10 » | test `ui_states_nine_out_of_ten_per_product` ; `series.js` l. 69, `forecasts.js` l. 75 | Promesse de service par produit non mesurée, et confusion entre ventes et demande | **confinement proposé** (voir ci-dessous), puis L09 | ouvert |
| STK-06 | P1 | « Commandez le stock conseillé » (profil `lumpy`, biais négatif) sans stock présent ni délai | test `ui_tells_to_order_the_advised_stock` ; `ui.js` l. 136, `service.py` l. 844 | Commander ce niveau **en plus** du stock existant peut doubler le stock | **confinement proposé**, puis L04 et L09 | ouvert |
| STK-07 | P2 | Rupture lue seulement dans le stock de fin de journée ≤ 0 ; stock disponible, initial et final confondus dans un même champ | test `stockout_rule_reads_end_of_day_stock_only` ; `concepts.py` l. 97-99 | Ruptures intrajournalières non vues, demande sous-estimée ; le sens du stock varie selon le fichier | L01, L02 | ouvert |
| STK-08 | P2 | Stock conseillé toujours sur 7 jours, affiché à côté d'une prévision sur H jours | test `stock_90_stays_a_7_day_quantity_whatever_the_horizon` | Protection fausse si délai + période de révision ≠ 7 jours | L03, L04 | ouvert |
| STK-09 | P2 | « Compléter votre fichier » écrit la somme des prévisions **moyennes** dans une colonne « Qté à commander » ou « besoin » | `fill.py` l. 5-10 et 46 | Une prévision moyenne devient une commande, sans stock ni marge, jusqu'à 90 jours | L09 | ouvert |
| STK-10 | P2 | Conseils globaux « commandez un peu moins / légèrement moins » tirés d'un seul biais ou d'une seule couverture de test | `models.js` l. 214-217, `service.py` l. 846-848 | Règle uniforme appliquée à des produits hétérogènes | L09 | ouvert |
| STK-11 | P3 | Suivi de couverture global à l'espace ; une absence d'alerte ne prouve pas la stabilité | `tracking.py` l. 160-171 ; D-M04-106 | Dérive d'un profil minoritaire invisible | L10 | ouvert |
| STK-12 | P3 | Historique court : aucun quantile, donc aucun stock conseillé (ML-45) | `uncertainty.fit_ratio_corrected` (MIN_ORIGINS) | Abstention correcte, mais l'utilisateur n'a aucune aide | L06 (simulation conditionnelle seulement) | limite assumée |

## Confinement proposé pour STK-05 et STK-06

Ce confinement n'est pas appliqué en L00 et attend l'arbitrage du propriétaire. Il ne change que des textes, sans
toucher au calcul.

1. **Fiche produit et tableau** :
   - remplacer « 9 fois sur 10 (mesuré) » et « couvre la demande » par « niveau de **ventes** que 9 semaines sur 10
     n'ont pas dépassé, **en moyenne sur tous vos produits** » ;
   - ajouter la couverture mesurée de l'espace si elle existe ;
   - ne plus afficher de promesse sur les profils `lumpy` et `intermittent`, ni sur les séries Z1.
2. **Conseils** : remplacer « commandez le stock conseillé » par « visez un stock disponible d'environ ce niveau
   pour les 7 prochains jours, **stock déjà présent et commandes en cours compris** ».
3. Inverser dans le même commit les tests de caractérisation STK-05 et STK-06, puis passer ces défauts à
   « confinés ».
