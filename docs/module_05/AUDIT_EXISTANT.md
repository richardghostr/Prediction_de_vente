# M05-L00 — Audit de l'existant (stocks, planification, recommandations)

Base : `main` au SHA `64ca303` (modules 01 à 04 intégrés). Audit du **code et des tests**, pas seulement de la
documentation. Légende : [CODE] lu dans le code, [TEST] vérifié par un test exécuté, [SONDE] mesuré par
`tests/performance/sonde_m05_l00_couverture.py`, [DOC] documentation seulement.

## 1. Inventaire fonctionnel

| Domaine | Ce qui existe | Où | Preuve |
|---|---|---|---|
| Stock conseillé | `stock_90` : quantile 90 % des **ventes** des 7 prochains jours (h 1 à 7) d'une série. Il est lu dans la table hebdomadaire `quantiles.json["week"]`, étalonnée sur le bloc d'étalonnage de la validation. `null` si ce niveau n'est pas étalonné. | `src/serve/service.py` (`forecast_table`, `week_quantiles`), `src/models/uncertainty.py` | [CODE] [TEST] |
| Quantiles utilisés | Niveaux 2,5 à 97,5 %, méthode RATIO_V2 : rapport réel / prévu par tranche de prévision, **commune à toutes les séries d'un espace**. Abstention motivée si l'effectif ou le nombre d'origines manque (ML-45). Agrégats étalonnés directement, jamais de somme de quantiles. Jours fermés : quantiles nuls. | `uncertainty.py`, `CONTRAT_PREVISION.md` §5-§8 | [CODE] [TEST] |
| Couverture affichée | Page Fiabilité : « Le stock conseillé a suffi X semaines sur 10 », X = `quantile_coverage.week["0.9"]` mesuré sur le **test**, toutes séries confondues. Fiche produit et tableau : texte fixe « 9 fois sur 10 ». | `models.js` l. 189-217, `series.js` l. 67-69, `forecasts.js` l. 75 | [CODE] [TEST] |
| Suivi | Alerte si la couverture pondérée des 2 dernières semaines tombe sous `MIN_COVERAGE`, et seulement si l'effectif atteint n_min(0,9). Seuil de biais H-K2b publié. | `src/evaluation/tracking.py` | [CODE] [TEST M04] |
| Disponibilité des stocks | Une seule colonne facultative `stock_col` (stock de fin de journée). Si stock ≤ 0 et vente connue, le jour devient « rupture » et sa demande est inconnue. Le jour sort de l'apprentissage et des métriques. La colonne est interdite comme variable connue à l'avance (pas de fuite). | `src/data/load.py` `censor_stockouts`, `src/forecasting/target.py`, `availability.forbidden_known_future` | [CODE] [TEST] |
| Mapping de stock | Les concepts `stock_available` et `stock_end` vont au même champ `stock`. `stock_start` y va aussi, avec confirmation. `quantity_ordered` peut remplacer `quantity` (avec confirmation). `quantity_delivered` et `cost_price` sont reconnus mais **non importés**. | `src/ingestion/concepts.py` l. 76-100 | [CODE] |
| Commandes, livraisons, délais, contraintes, coûts | **Absents** du contrat de données et du moteur. Aucun champ de délai, de commande ouverte, de minimum de commande, de conditionnement, de coût de possession ou de coût de rupture (ING-18, D-M04-72). | `src/config.py` `DataConfig` | [TEST] |
| Planification | « Plan futur » : promotions et prix décidés à l'avance, appliqués aux prévisions. Ce n'est pas un plan d'approvisionnement. | `src/workspace/plan.py` | [CODE] |
| « Compléter votre fichier » | La colonne à remplir est reconnue à son nom (« Prévision », « besoin », « Qté à commander »…). Elle reçoit la **somme des prévisions ponctuelles** de la période (jusqu'à 90 jours). | `src/workspace/fill.py` | [CODE] |
| Simulations | Aucune simulation de stock. | — | [CODE] |
| Routes API | `GET /api/spaces/{space}/forecasts` (`stock_90`), `/series` (`week.q50/q90/q95/q975`), `/performance` (couverture), `/fill`. Aucune route d'inventaire. | `src/serve/web.py` | [CODE] |
| Calendrier | Fermetures déclarées : prévision 0, quantiles 0. Un jour inconnu n'est jamais fermé. Pas de calendrier de **livraison** distinct. | `src/forecasting/calendar.py` | [CODE] [TEST M04] |
| Journal | Prévisions émises, archivables. Pas de journal de décisions de stock. | `src/evaluation/journal.py` | [CODE] |

## 2. Les affirmations « 9 fois sur 10 » sont-elles encore fondées ?

| Affirmation (interface) | Ce qu'elle mesure vraiment | Valide ? |
|---|---|---|
| Fiabilité : « Le stock conseillé a suffi X semaines sur 10 » | La couverture du q90 hebdomadaire est mesurée **une fois, sur le test du run**. Elle est globale à l'espace et compte les semaines, pas les unités. Les semaines contenant un jour inconnu ou de rupture sont exclues (`uncertainty.weekly`). | **Partiellement.** La mesure existe, mais elle est globale. Elle juge les **ventes**, pas la demande, et elle exclut justement les semaines de rupture (STK-04). |
| Fiche produit : « aurait couvert les ventes de la semaine 9 fois sur 10 (mesuré, sans garantie) » | Un **texte fixe**, affiché pour chaque produit quelle que soit la mesure. | **Non** : l'interface parle de mesure alors qu'elle affiche une cible nominale (STK-05). |
| Tableau : « quantité qui couvre la **demande** des 7 prochains jours 9 fois sur 10 » | Le même quantile, calculé sur les ventes et toutes séries confondues. | **Non** : le mot « demande » est faux, et la promesse est faite par produit (STK-05). |

Sonde [SONDE], `docs/module_05/benchmark/m05_l00_couverture.json` (graine 50501, synthétique). La prévision est la vraie
moyenne, donc aucune erreur de modèle. La table est celle du moteur, étalonnée sur 26 origines et contrôlée sur
26 autres origines indépendantes.

| Profil | Stock conseillé (médiane) | Demande hebdo moyenne | Semaines couvertes | Unités servies |
|---|---|---|---|---|
| Régulier (Poisson 20/j) | 155 | 140,3 | 89,5 % | 99,5 % |
| Faible volume (0,5/j) | 6 | 3,5 | 93,0 % | 96,8 % |
| Commandes rares (3 % des jours, 40 u.) | 40 | 7,6 | 98,7 % | 91,9 % |
| Reprise après Z1 (réassort de 30 u., 1 semaine sur 10) | **2,5** | 4,2 | 86,9 % | **7,9 %** |
| **Global** | — | — | **92,1 %** | 98,6 % |

Lecture. Le chiffre global peut sembler proche de 90 % alors qu'aucun profil ne correspond à la promesse :

- pour les commandes rares, le stock vaut environ 5 fois la demande moyenne (surstock) ;
- pour une reprise après une longue période sans vente, le stock ne sert presque rien de ce qui est demandé.

Il s'agit d'une caractérisation sur **un** mélange synthétique, pas d'une estimation réelle. Elle suffit à démontrer
que l'affirmation par produit n'est pas fondée.

## 3. Règles métier implicites relevées

1. « Commandez le stock conseillé » : profil `lumpy` (`ui.js` l. 136) et biais négatif (`service.py` l. 844).
   Ce conseil traite un niveau de ventes probable comme une **quantité à commander**, sans le stock présent, les
   commandes en cours ni le délai (STK-06).
2. « Commandez un peu moins que la prévision » (biais positif) et « vous pouvez commander légèrement moins »
   (couverture > 95 %) : règle globale tirée d'un seul biais ou d'une seule couverture de test (STK-10).
3. Le stock conseillé couvre toujours 7 jours, quel que soit l'horizon affiché, le délai fournisseur ou la
   périodicité de commande (STK-08).
4. Une rupture se lit **uniquement** dans le stock de fin de journée ≤ 0. Une rupture en cours de journée suivie d'un
   réassort le même jour n'est pas vue (STK-07).
5. « Compléter votre fichier » écrit une prévision moyenne dans une colonne « à commander » (STK-09).

## 4. Données manquantes, fuites temporelles, agrégations, unités, devises

- **Manquants** : un jour inconnu n'est jamais un zéro ni un jour fermé (M03, M04). L'absence de fourchette donne
  `null` avec son motif. Le stock conseillé est `null` si le niveau 90 % n'est pas étalonné : c'est le cas sur un
  historique court (ML-45), ce qui est conforme.
- **Fuites** : le stock est interdit comme variable connue à l'avance. L'étalonnage est fait sur la validation et la
  couverture contrôlée sur le test. **Aucune fuite constatée.** Risques à venir en M05 :
  - un stock ou un délai lu à une date postérieure à la décision ;
  - des délais fournisseurs estimés avec des réceptions futures ;
  - une politique réglée sur le jeu de validation final.
- **Agrégations** : les quantiles journaliers ne sont jamais additionnés pour le stock (vérifié par un test). Le
  stock d'un produit sur plusieurs magasins n'existe pas. Le total du tableau additionne seulement les prévisions
  ponctuelles, ce qui est légitime pour des moyennes.
- **Unités et devises** : `unit` et `currency` sont publiées par série, sans conversion ni fusion (M04, ML-32). Le
  stock de l'historique est supposé dans la même unité que les ventes, sans contrôle explicite (à traiter en L01).

## 5. Conformités à conserver

Ces garanties existantes sont à conserver :

- abstention motivée ;
- quantiles nuls les jours fermés ;
- jour inconnu ≠ jour fermé ;
- aucune somme de quantiles ;
- agrégats étalonnés directement ;
- stock interdit dans les variables futures ;
- ruptures censurées à l'apprentissage ;
- unités et devises tracées ;
- journal des prévisions émises ;
- `bias_threshold` publié.

Aucune fonction n'est supprimée en L00.
