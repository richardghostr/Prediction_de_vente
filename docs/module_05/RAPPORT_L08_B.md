# RAPPORT M05-L08-B — Sélection des politiques de stock, compatibilité M04 et qualification opérationnelle

Date : 27/12/2026. Branche `feature/module-05-inventory-optimization`, PR brouillon #31 (non fusionnée).
Protocole : `PROTOCOLE_L08_B.md` (**gelé** au commit `24fe8a9`, avant toute graine de sélection).
Résultats bruts : `benchmark/l08b/selection/` (120 fichiers `<graine>/<entreprise>.json`, `journal.jsonl`,
`analyse.json`), `benchmark/l08b/compatibilite_modeles.json`, `benchmark/l08b/accumulation.json`,
`benchmark/l08b/essai_50593/`, `benchmark/l08b/historique_court_admis_50593.json`.

Niveaux de preuve employés : **documenté** / **implémenté** / **testé** (pytest) / **mesuré** (campagne).

## 1. SHA et CI

| Élément | Valeur |
|---|---|
| L08-A-BIS validé | `b821cc5`, CI run 52146917263 : 6/6 verte (consigné dans `RAPPORT_L08_A_BIS.md` §1) |
| Gel du protocole et du runner | `24fe8a9` (poussé avant l'ouverture ; le runner refuse les graines 52001-52020 si protocole ou runner diffèrent du commit, ou si « Statut : **gelé** » manque) |
| Campagne de sélection | 27/12/2026 19:38:47 → 22:12:11, code de sortie 0, **0 incident**, sur `24fe8a9` sans modification des fichiers importés |
| Premier push des résultats | `9f75f07`, CI run 52172642407 : 5/6 ; `test` (Linux) en échec sur 2 tests de `test_m05_l08b_qa_cleanup.py` : sous POSIX, retirer un fichier exige l'écriture sur son dossier parent, rendu inscriptible trop tard (parcours ascendant). Défaut réel de `qa_owned.remove_owned`, invisible sous Windows |
| Correction | dossiers rendus inscriptibles par un parcours descendant AVANT la suppression ; tests inchangés |
| SHA final et CI finale | voir la description de la PR #31 |

## 2. Compatibilité M04 → M05 (STK-19, par modèle)

Détail : `MATRICE_COMPATIBILITE_M04_M05.md` ; mesure `tests/performance/compat_m05_l08b.py` (supermarché,
graine de développement 50593, import M03 réel puis `load_sales`, horizon 42).

Ordre d'étude appliqué : (1) prévisions émises archivées : journal D-M04-85, vide sur un espace neuf, donc
inutilisable aujourd'hui ; (2) prévisions hors échantillon existantes : seulement le bloc de test M04, trop court
pour étalonner ; (3) accumulation en exploitation : délai conditionnel publié ci-dessous ; (4) reconstitution à
réentraînements espacés, seulement sous cadence déclarée ; (5) réentraînement à chaque origine : non retenu
(coût mesuré ci-dessous, D-M05-75).

| Modèle | Classe | Reconstitution | Temps | Origines | Repli M04 |
|---|---|---|---|---|---|
| naive | sans état | origine par origine | 3,7 s | 155 | 0 % |
| seasonal_naive | sans état | origine par origine | 6,4 s | 155 | 14,3 % |
| weekday_mean | sans état | origine par origine | 6,2 s | 155 | 14,3 % |
| ETS | sans état (réestimé à l'origine) | origine par origine | 115 s | 155 | 5,2 % |
| LightGBM | à état | cadence déclarée 91 j : 11 réentraînements (79 s), 1 refus publié | 87 s | 142 | 0 % |
| ensemble | à état | idem, membres entraînés à chaque réentraînement | 202 s | 142 | 14,3 % (`repli_membre`) |

Garanties **testées** (`test_m05_l08a_bis_backcast.py`, 14 tests) : aucun modèle entraîné après l'origine (assertion
`train max ≤ r ≤ origine`), refus sans cadence (`ModeleAvecEtat` → C `etalonnage_historique_indisponible`), échec
d'entraînement publié `entrainement_impossible` et jamais remplacé par une baseline, identité incrémentale, membres de
l'ensemble entraînés. Le refus au premier point de grille de LightGBM est légitime (14 jours d'historique, décalage 56
indisponible). Prévisions reconstituées marquées `retrained_at`, jamais confondues avec le journal des prévisions
émises. Les caches sont invalidés par empreinte et tracés. Les pages ne déclenchent aucun recalcul.

**Accumulation** (`accumulation.json`, minimum conditionnel, portée groupée de 8 séries) : délai pour étalonner à
partir des seules prévisions émises, à τ = 0,90 : 426 j (durée 5 j), 428 j (7 j), 475-477 j (12-14 j), 575 j (28 j) ;
série seule : 727 j à 5 j, impossible au-delà de 7 j. Ce sont des délais **conditionnels** (émission quotidienne,
aucune interruption). Ce ne sont pas des dates promises.

**Historique court admis** (160 j, chaîne réelle M03 → M04 → M05, 50593) : M03 accepte, M04 s'entraîne (horizons
« non évalués »), M05 répond C `quantile_non_qualifie` sur 24 décisions ; seul le repli agit ; conservation 0 écart,
0 double commande. Les seuils d'éligibilité L03 sont inchangés.

## 3. Défauts corrigés et restants

Corrigés pendant L08-B (avant le gel, **testés**) : reconstitution des modèles à état sous cadence (STK-19
partiel → par modèle), refus d'entraînement publié, colonnes `retrained_at` conservées, membres de l'ensemble,
procédure de nettoyage QA (marqueur supprimé en dernier, fichiers en lecture seule, `test_m05_l08b_qa_cleanup.py`),
verdict « aucune A positive » → « aucune politique recommandable » (correction avant gel, `PROTOCOLE_L08_B.md` §12).

| Défaut | État après L08-B |
|---|---|
| STK-14 (biais d'exécution) | **ouvert** : réseau, fournisseur variable et pièces : 0 A positive exécutée sur 20 graines ; e-commerce : référence −1,0 pt de satisfaction face au repli seul |
| STK-15 (auto-dégradation par censure) | **R15 rejetée** ; défaut ouvert, protection conservée |
| STK-16, STK-17, STK-20 | prérequis vérifiés (conservation, distinction service / couverture / cycles, aucune B/C exécutée comme A, aucune double commande, aucune contrainte violée, quantités entières) : 0 violation sur les 343 blocs (120 unités ; R15 retirée après arrêt anticipé), tous admissibles |
| STK-19 | **partiel** : résolu pour les modèles sans état ; modèles à état seulement sous cadence déclarée ; prévisions émises en accumulation |
| STK-21 (fournisseur variable 100 % C) | **ouvert** : 0 A sur 20 graines, Horizon identique au repli |

10 dossiers résiduels `horizon-qa-m05-l08a-bis-*` (~6 Mo, sans marqueur) **conservés** et documentés (D-M05-77) :
aucune preuve d'appartenance admise par les règles. Horizon n'a pas été arrêté.

## 4. Configurations comparées (gelées)

| Code | Description | Rôle |
|---|---|---|
| `repli_F0` | secours F0 seul (aucune décision Horizon) | comparateur opérationnel |
| `H_F0` | configuration L07 corrigée + F0 | **référence** |
| `H_F0_R15` | référence + règle de censure R15 (`qualite_fenetres`) | **seule candidate** |

F1, P1, M1, M2 restent rejetées ; R1b reste un déclassement prudent. Graines 52001-52020, 210 jours, moteur
**simplifié** (suffisant pour sélectionner, pas pour une recommandation commerciale).

## 5. Résultats par entreprise (20 graines, moyennes ; min entre parenthèses)

| Entreprise | Seuil | Satisfaction repli | Satisfaction H_F0 | Cycles H_F0 (τ 0,90) | A positives H_F0 | Verdict |
|---|---|---|---|---|---|---|
| supermarché | 0,95 | 1,000 (1,000) | 0,9976 (0,9947) | 0,921, 20/20 graines évaluables | 1 576 | **référence conservée** |
| e-commerce | 0,95 | 0,9872 (0,9575) | 0,9772 (0,9520) | 0,833, 16/20 graines évaluables | 1 472 | **données insuffisantes** |
| réseau | 0,95 | 1,000 | 0,9997 | aucun cycle évaluable | 0 | **aucune politique recommandable** |
| fournisseur variable | 0,95 | 0,9925 (0,9731) | 0,9925 | aucun cycle évaluable | 0 | **aucune politique recommandable** |
| périssables | 0,95 | 0,8775 (0,8711) | 0,8797 (0,8736) | 0/20 graines évaluables (< 20 cycles) | 111 | **aucune politique recommandable** |
| pièces | 0,90 | 0,727 (0,650) | 0,727 | aucun cycle évaluable | 0 | **aucune politique recommandable + revue humaine obligatoire** |

Lecture : e-commerce manque le seuil d'évaluabilité (16 < 18 graines) et, sur les graines évaluables, la couverture
par cycle (0,833) reste sous 0,85. Le verdict « données insuffisantes » n'est **pas** un succès. Périssables : seuil
absolu non atteint par aucune configuration, et la référence **augmente le gaspillage** face au repli (moyenne +7
unités, médiane +8, IQR 63). Pièces : coût inconnu = inconnu.

**Recommandation globale : aucune** (verdicts par entreprise seulement ; des entreprises indispensables échouent).

## 6. Valeur ajoutée face au repli seul (H_F0 − repli_F0, appariée)

| Entreprise | Δ satisfaction | Δ fréquence de rupture | Coût comparable | Stock moyen | Commandes |
|---|---|---|---|---|---|
| supermarché | −0,24 pt | +0,48 pt | inférieur 20/20, −14,5 % | inférieur 20/20, −23,0 % | équivalent |
| e-commerce | −1,00 pt | +0,95 pt | inférieur 17/20, −7,6 % | inférieur 17/20, −8,0 % | inférieur, −8,1 % |
| réseau | −0,03 pt | +0,11 pt | inférieur 20/20, −10,7 % | inférieur 20/20, −7,4 % | inférieur, −13,6 % |
| fournisseur variable | 0 | 0 | équivalent | équivalent | équivalent |
| périssables | +0,22 pt | −0,42 pt | équivalent | équivalent | équivalent ; **gaspillage en hausse** |
| pièces | 0 | 0 | inconnu | équivalent | équivalent |

Supermarché : Horizon garde le service au-dessus du seuil (min 0,9947) et réduit le stock et le coût sur 20 graines
sur 20. C'est la seule valeur ajoutée démontrée (moteur simplifié). Réseau : la baisse de stock et de commandes ne
vient d'aucune A positive exécutée. Elle ne démontre donc aucune valeur des décisions Horizon (STK-14). E-commerce :
l'économie se paie d'une perte de service d'un point. Le taux de A n'a servi à aucun choix.

## 7. Verdict R15

**R15 rejetée** (règles gelées, sans modification après lecture) :
- supermarché : arrêt anticipé, plus de 2 graines non conformes dès 52004 (1 conforme sur 4 ; Δsat moyen −0,30 pt,
  Δcouverture −1,06 pt, Δfréquence de rupture +0,52 pt, Δdurée +0,12 j). Plus de A (511 sur 4 graines) mais moins
  de service : le taux de A ne compte pas ;
- réseau : arrêt anticipé à 52019 (16 conformes sur 19) ;
- e-commerce, fournisseur variable, périssables, pièces : R15 **identique** à la référence sur 20/20 graines (aucune
  décision touchée) ; aucune valeur ajoutée, rejetée par les règles de cycles ou de seuil absolu.

STK-15 reste ouvert ; la référence (censure en vigueur) est conservée. Aucune nouvelle graine ne sera tirée pour R15.

## 8. Niveau de preuve

| Énoncé | Niveau |
|---|---|
| Garanties de reconstitution M04 (pas de futur, pas de substitution) | **testé** (14 tests backcast) |
| Compatibilité par modèle, coûts, accumulation | **mesuré** (50593, développement) |
| Verdicts par entreprise et rejet de R15 | **mesuré** sur 52001-52020, moteur **simplifié** |
| Transfert vers le M04 réel | **non démontré** : préparé seulement (ci-dessous) |
| Recommandation commerciale | **aucune** |
| Recette graphique | **non réalisée** (facultative) |

Préparation du transfert (non exécutée sur graine de sélection) : `tests/e2e/recette_m05_l08a_bis.py --graine <dev
50501-50599> --censure reference|R15 --out <fichier>` rejoue la chaîne réelle M03 → M04 → M05 sur une graine de
développement. La recette couvre les modèles M04 sans état, pas les modèles à état (cadence non déclarée par la
recette). Aucun jeu final n'est utilisé.

## 9. Temps, mémoire, disque

| Mesure | Valeur |
|---|---|
| Campagne | 120 unités (20 graines × 6 entreprises), 9 203 s (2 h 33), séquentielle, un processus par unité |
| Temps par unité | supermarché 10-21 s, réseau 10-21 s, périssables 82-89 s, pièces 104-108 s, e-commerce 107-131 s, fournisseur variable 115-127 s |
| Pic mémoire par processus | 98,2 à 110,3 Mio (mesure légère, sans tracemalloc) |
| Disque | 3,3 Mo pour `selection/` |
| Reprise | vérifiée à l'essai 50593 (6 « déjà présent », aucun recalcul) |
| Compatibilité (6 modèles) | ~7 min ; dans le budget de 30 min |

## 10. Conditions pour L09

L09 n'est **pas** commencé. Conditions proposées avant toute ouverture :
1. Seul le supermarché a une politique recommandable (la référence H_F0), et seulement sur le moteur simplifié. Il
   faut une vérification de transfert sur le M04 réel, avec graines de développement seulement, avant toute
   recommandation.
2. STK-14 (réseau, fournisseur variable, pièces : 0 A positive) et STK-21 doivent être traités, sinon ces entreprises
   restent « aucune politique recommandable ».
3. E-commerce : plus de cycles évaluables (≥ 18 graines) ou une horizon de simulation plus long, fixé à l'avance ;
   aucun nouveau tirage de 52001-52020.
4. Périssables : un critère de gaspillage explicite et un niveau de service atteignable doivent être déclarés avant
   mesure.
5. Modèles à état : cadence de réentraînement déclarée par l'espace ; sinon C `etalonnage_historique_indisponible`.
6. Graines finales 95001-95010 : jamais ouvertes sans autorisation datée du propriétaire.
