# Module 04 — Rapport de la consolidation métier finale (26/12/2026)

Branche `feature/module-04-consolidation-complementaire`, PR brouillon #29. Le travail part de `b4f6ea1`,
validé par le propriétaire. Protocole pré-enregistré : `PROTOCOLE_CONSOLIDATION_METIER.md`, au commit
`f76bd20`, avant toute mesure.

**Périmètre tenu** :

- aucune fusion, aucun déploiement ;
- L15 non ouvert, parties réelles finales jamais lues ;
- module 05 non commencé ;
- aucune donnée privée, aucun espace personnel touché.

## 1. Synthèse

| Lot | Résultat | Statut |
|---|---|---|
| A — calendrier d'activité (ML-55) | Calendrier déclaré par espace et par magasin, avec source et date de disponibilité. Une fermeture confirmée donne une prévision 0 motivée pour tout modèle et tout repli ; le jour compte pour un réel nul dans les semaines et les agrégats. Aucune fermeture n'est déduite des données. | **adopté, ML-55 résolu** (D-M04-98, D-M04-99) |
| B — biais Iowa | Diagnostic publié. H-B1, H-B2 et H-B3 réduisent le biais mais dégradent toutes le weekly_WAPE au-delà de +2 %. | **aucune hypothèse adoptée** (D-M04-101) |
| C — « signal insuffisant » | Le candidat tient C-a, C-c, C-d et C-e, mais pas C-b à l'ajustement. | **non adopté**, retiré du moteur (D-M04-102) |
| D — commande d'archivage | `python -m src.evaluation.journal_cli archive` : simulation par défaut, portée explicite, verrous, conflits détectés. | **adopté** (D-M04-100) |
| E — préparation de validation | Critères commerciaux pré-enregistrés pour L15 (§8) et pour la validation réelle. | **fait, rien n'est ouvert** (D-M04-103) |
| Défaut mobile | Sous 600 px, les badges passent sous le titre. | **corrigé** (D-M04-104) ; recette graphique non réalisée (facultative) |

## 2. Lot A — Calendrier d'activité (ML-55)

**Reproduction avant correction.** Les tests ML-55 ont été reformulés pour une fermeture **confirmée**. Au code
`b4f6ea1`, ils échouaient sur leurs assertions : 2 xfail stricts, échecs vérifiés avec `--runxfail`. Après
correction, ils sont passés en XPASS ; les marqueurs ont été retirés et ML-55 inscrit dans `RESOLVED_DEFECTS`.

**Principe.** L'absence de transactions, même répétée, ne prouve pas une fermeture. Horizon peut **proposer**
une fermeture : un jour de semaine sans aucune valeur connue depuis au moins 8 semaines est présenté « à
confirmer ». Seule la déclaration de l'utilisateur, avec sa source et sa date `known_since`, l'applique.

| Mesure (Online Retail II, développement, h 1-7) | M04 sans calendrier | M04 + hypothèse « samedi fermé » |
|---|---|---|
| Part du volume prévu le samedi | 12,6 % | **0 %** |
| Semaines strictement évaluables | 0 | **420** |
| Effectif de l'étalonnage hebdomadaire | 0 | 120 |
| weekly_WAPE | 0,449 | 0,450 |
| Biais | −11,5 % | −9,9 % |
| MAE des jours ouverts | 37,64 | 37,96 |

Ce tableau est **descriptif**. Dans le moteur, les samedis d'Online Retail II restent des jours inconnus : la
fermeture est une hypothèse d'étude, pas un fait établi. Les jours ouverts n'ont pas la même MAE dans les deux
colonnes, parce que l'entraînement change aussi (les samedis inconnus y deviennent des zéros connus). Source :
`benchmark/metier_online_retail_calendrier.json`, journal 324.

**Scénarios vérifiés.** Les tests synthétiques A1 à A11 couvrent :

- la fermeture hebdomadaire ;
- des magasins aux calendriers différents ;
- l'ouverture exceptionnelle ;
- la fermeture temporaire ;
- l'activité intermittente sans fermeture ;
- les données manquantes ;
- le calendrier modifié ;
- les anciens espaces ;
- l'isolation entre organisations (lecteur 403, autre organisation 404, sans CSRF 403).

S'y ajoutent la validation des documents, les réglages (schéma 1.2, conservés au réimport), l'API et
l'ensemble (motif « fermeture » conservé, correctif `45b12d3`).

## 3. Lot B — Biais sur Iowa (commandes de détaillants)

Les quantités d'Iowa sont des **commandes de détaillants** auprès du distributeur. Ce n'est pas une demande de
consommateurs. Runs K5 reproduits (journal 325) : `lightgbm` retenu, weekly_WAPE 0,912, biais −36,6 %.

**Diagnostic** (journal 326, développement jusqu'à la fin de la validation, test exclu) :

- 93 % de zéros, dont 91,7 % tombent un jour où le magasin n'a rien commandé du tout. Les zéros suivent donc le
  calendrier de commande.
- Médiane : 0,97 jour de commande par semaine et par magasin.
- 93 % des quantités sont des multiples de 6 (caisses).
- Niveau trimestriel global stable, de 23 577 à 28 632 unités par trimestre.
- **Z1** prévoit 0 sur 11,9 % des lignes, qui portent 20 % du volume réel du test. Ces lignes expliquent 56 %
  du biais de test. Pour des commandes espacées, 56 jours sans commande ne signifient pas un arrêt.
- Par modèle, sur la validation : biais de `lightgbm` −42,8 %, ensemble −19,0 %, ETS −7,6 %,
  `seasonal_naive` −3,2 %.

**Hypothèses** (journal 327, règle B-a à B-f fixée avant mesure) :

| Variante | Biais (ajust. / vérif.) | weekly_WAPE (ajust. / vérif.) | MAE vérif. | Verdict |
|---|---|---|---|---|
| M04 | −42,8 % / −36,6 % | 0,897 / 0,912 | 2,32 | référence |
| H-B1 hebdomadaire directe | −5,5 % / +0,4 % | 1,143 / 1,254 | non applicable | B-b, B-d, B-e non tenues |
| H-B2 facteur prudent (r = 1,28 intermittent ; 2,0 sporadique) | −21,2 % / −8,8 % | 0,964 / 1,013 | 2,59 | B-b, B-c, B-e non tenues (et B-d à la vérification) |
| H-B3a taux moyen intermittent | −7,4 % / −3,3 % | 1,126 / 1,217 | 4,27 | B-b, B-c, B-d, B-e non tenues |
| H-B3b moyenne avec M04 | −25,1 % / −20,0 % | 0,987 / 1,053 | 3,26 | B-b, B-c, B-d non tenues (et B-e à l'ajustement) |
| L00 (vérif.) | −31,2 % | 0,953 | 2,46 | — |
| Meilleure baseline (`weekday_mean`, vérif.) | +1,9 % | 1,278 | 3,17 | — |

**Aucune hypothèse n'est adoptée.** Chacune achète la baisse du biais par une erreur nettement plus forte. Le
moteur est inchangé ; aucun contrôle sur Online Retail II n'était donc nécessaire. Le biais est publié comme
limite (REEL-BIAIS). L'effet de Z1 sur les commandes devient un risque distinct (REEL-Z1), qui appelle une
hypothèse pré-enregistrée. Sources : `benchmark/metier_iowa_diagnostic.json`,
`benchmark/metier_iowa_hypotheses.json`.

## 4. Lot C — Statut « signal insuffisant »

**Candidat.** Il remplace seulement « stable ». Il se déclenche si l'une des conditions suivantes est vraie :

- S1 : moins de 4 semaines mesurables ;
- S2 : seuil T supérieur à 50 % ;
- S3 : au moins 2 des 4 dernières semaines indéfinies.

Il publie la condition, T, l'écart minimal détectable et le nombre de semaines.

**Banc K2 `--signal`** : graine 33101, 200 tirages, 12 semaines (journal 328, reproduit à l'identique en 329).

| Condition | Résultat | Tenue |
|---|---|---|
| C-a stable, 30 séries : signal insuffisant à 8 semaines ≤ 5 % | 0 % | oui |
| C-b intermittent, 4 séries : signal insuffisant ≥ 80 % des tirages sans alerte | 41,9 % ; intermittent_hausse 20,9 % | **non** |
| C-c hausse et baisse, 30 séries : ≤ 5 % | 0 % | oui |
| C-d alertes identiques à H-K2b | 0 écart | oui |
| C-e « stable » à tort pendant une dérive : pas en hausse | 46,0 % → 46,0 % (hausse) ; 77,5 % contre 98,0 % (intermittent_hausse) | oui |

En intermittent à 4 séries, le seuil T médian vaut 0,47, juste sous le déclencheur de 50 %. Sur les scénarios
descriptifs, « ventes rares » est signalé dans 100 % des tirages sans alerte, et « petits volumes » dans 30 %.

**Non adopté.** Le seuil n'est pas ajusté après lecture. Le candidat est conservé au SHA `ade7043`, d'où le
banc le relit. Le moteur revient à l'identique de `67d672c`. La vérification (graine 33201) n'a pas été
exécutée, ce qui garde ses graines vierges pour un protocole amendé (risque SUIVI-SIGNAL).

## 5. Lot D — Commande d'archivage du journal

```text
python -m src.evaluation.journal_cli archive --space <espace> --before AAAA-MM-JJ [--run <run>] [--execute] [--json]
```

- **Simulation par défaut.** Elle inventorie les émissions concernées (origine, modèle, octets) et estime la
  taille de l'archive et l'espace récupérable. Rien n'est écrit.
- **Portée.** Un identifiant d'espace, jamais un chemin, et une date de coupure. Liens symboliques et jonctions
  sont refusés, y compris sous Python 3.11 sous Windows, et les chemins réels sont contrôlés sous le dossier des
  espaces.
- **Concurrence.** Le verrou d'opération de l'espace est calculé sur la racine explicite. Un verrou propre au
  journal est pris dans le dossier du run. Les deux sont tentés sans attente ; s'ils sont occupés, la commande
  sort avec le code 3 sans rien toucher. Avant le retrait, une seconde lecture des fichiers libres détecte une
  écriture concurrente : le mois est annulé, l'archive neuve retirée et les fichiers restent en place (code 4).
- **Idempotence.** Une seconde exécution ne trouve plus rien. Il n'y a aucune purge.

Les tests (`test_m04_metier_journal_cli.py`, 15 cas) portent sur des espaces synthétiques dans un dossier
temporaire. Une exécution de bout en bout par `python -m` a été faite sur un espace synthétique du dossier QA :
simulation, exécution, seconde exécution vide, refus d'un chemin.

## 6. Lot E — Préparation de validation

- **`PROTOCOLE_L15.md` §8.** Une lecture commerciale est ajoutée, distincte du verdict technique : biais
  global ≤ 15 %, biais par classe ≤ 25 %, baselines, abstentions, unités, fermetures. Unités et fermetures ne
  s'appliquent pas au générateur synthétique.
- **`PROTOCOLE_VALIDATION_REELLE.md`.** Il fixe les verrous à implémenter avant ouverture et les critères R-*.
  Il publie aussi les attentes avant mesure : le biais d'Iowa ne satisfera probablement pas R-biais. Les samedis
  d'Online Retail II restent inconnus, sauf confirmation écrite du propriétaire.
- **Inchangés** : les 9 critères, C5-D comme indicateur, le verdict L11 7/9, les sceaux et les résultats
  historiques. ML-45 et ML-46 restent ouverts.

## 7. Tests et vérifications (exécutés)

| Journal | Commande et code | Résultat |
|---|---|---|
| 322 | `pytest tests/module04 tests/unit tests/integration`, code du lot A | 947 réussis, 10 ignorés |
| 323 | `pytest tests/module03 tests/validation tests/e2e`, code du lot A | 1 005 réussis |
| — | lot D : `test_m04_metier_journal_cli.py` et `test_m04_k1_journal_archive.py` | 27 réussis |
| — | lot D, voisinage (L14, K1, L06 versionnement, atomicité des imports) | 114 réussis ; `test_job_concurrency.py` 26 réussis, 2 ignorés |
| — | lot C, après retrait : `test_tracking.py`, K2, L13 | 16 réussis |
| 330 | `pytest tests/module04 tests/unit/test_tracking.py tests/unit/test_job_concurrency.py`, sur `c4eba8a` plus la documentation (`c7448b8`) | 574 réussis, 2 ignorés (mutex des workers Windows) |
| — | `flake8 src tests --select=E9,F63,F7,F82` | 0 |

La suite complète tourne en CI (Linux 3.11 et Windows), sur la PR #29. Son résultat est relevé dans la
description de la PR.

## 8. Ressources

Un seul traitement lourd à la fois. Mémoire libre avant les bancs : environ 3,6 à 4,1 Go.

| Banc | Durée | RSS max de l'arbre |
|---|---|---|
| Online Retail II M04 | 54 s | 5,3 Gio |
| Online Retail II L00 | 27 s | 2,1 Gio |
| Online Retail II M04 + calendrier | 51 s | 3,7 Gio |
| Iowa M04 | 63 s | 3,6 Gio |
| Iowa L00 | 35 s | 2,3 Gio |

Les analyses du lot B (pandas) et le banc K2 tournent chacun en moins d'une minute.

Artefacts dans `%TEMP%\horizon-qa-m04-metier`, marqué `.horizon-owner.json`, nettoyés par `horizon-clean.bat`.
Journaux QA 322 à 330.

## 9. Limites restantes

- **REEL-BIAIS / REEL-Z1** : le biais négatif sur les commandes d'Iowa reste entier. Une hypothèse sur Z1 reste
  à pré-enregistrer.
- **SUIVI-SIGNAL** : à 4 séries intermittentes, « stable » peut s'afficher alors que l'écart de biais minimal
  détectable avoisine 47 %. Ce point est publié dans le guide de lecture.
- **ML-45, ML-46** : ouverts, inchangés.
- **SEC-06, SEC-07** : maintenus ; aucune exposition publique.
- **Fermetures** : jamais devinées. Un espace sans calendrier déclaré garde le comportement antérieur.

## 10. Intégration de #28 et #29 (proposition, aucune fusion faite)

- #28 (`feature/module-04-data-science`, `d239c39`) est un **ancêtre** de #29. Les deux PR sont des brouillons,
  fusionnables, et ciblent `main` (`3b1f1b7`).
- #28 porte 71 commits par rapport à `main` ; #29 en ajoute 31.

**Option recommandée** : fusionner #28 d'abord, sa CI étant verte au SHA cité. #29 ne montre alors plus que ses
propres commits, ce qui facilite la relecture ; on la fusionne ensuite, après une CI verte sur son dernier SHA.

**Alternative** : fusionner #29 seule. Elle intègre #28 en entier, et #28 est ensuite fermée.

Dans les deux cas, il faut une sauvegarde avant fusion (comme pour M03) et une décision datée du propriétaire.

## 11. Arbitrage final de Z1 (26/12/2026, protocole §8 enregistré avant mesure, `88cd6d6`)

Pipeline complet lancé deux fois, l'effet de Z1 sur la sélection compris : Z1 active (défaut), puis
`forecasting.zero_rule: false`. Graine 42, données de développement seulement. Journaux 331 à 334 ;
`benchmark/m04_z1_final.json`.

| Jeu (test du développement, h 1-7) | Modèle retenu (avec / sans) | weekly_WAPE avec / sans | MAE avec / sans | Biais avec / sans | Ventes manquées sur les lignes éligibles à Z1 |
|---|---|---|---|---|---|
| Iowa | lightgbm / lightgbm | 0,912 / 0,934 (+2,5 %) | 2,32 / 2,38 (+2,4 %) | −36,6 % / −31,9 % | 3 183 / 2 999, pour 3 183 vendues |
| « alimentaire » | ets / ets | 0,181 / 0,181 | 7,61 / 7,61 | −1,6 % / −1,6 % | 43 / 43 |
| « pieces_detachees » | lightgbm / lightgbm | 1,566 / 1,597 (+1,9 %) | 0,245 / 0,251 | +21,1 % / +26,7 % | 5,0 / 4,8 |

Prévisions positives sur les séries toujours nulles (« alimentaire ») : 0 % avec ou sans Z1. Le modèle retenu
(ETS) y prévoit déjà 0.

**Décision (règle fixée avant mesure).**

| Condition | Résultat | Tenue |
|---|---|---|
| Z-a (Iowa) | weekly_WAPE dégradé de 2,5 %, MAE +2,4 %, biais réduit de 4,7 points seulement | non |
| Z-b (séries toujours nulles) | 0 % de prévisions positives | oui |
| Z-c (synthétiques) | weekly_WAPE ×1,000 et ×1,019 | oui |

**Z1 reste active par défaut**, désactivable par espace. Sa désactivation n'est pas recommandée pour les données
de type Iowa : elle n'y améliore pas l'erreur.

**Avertissement ajouté.** La prévision et la fiche explicative disent désormais qu'une longue période sans vente
ne prouve pas l'arrêt du produit. Pour des commandes très espacées, ces jours peuvent être sous-prévus. La règle
reste désactivable pour l'espace.

**Correction de lecture du lot B.** Les « 56 % du biais » attribués à Z1 (§3) mesuraient où tombait l'erreur
(lignes prévues à 0 par Z1), pas ce que Z1 en causait. Sans Z1, le modèle ne prévoit que 735 unités sur ces
lignes, pour 3 183 vendues. Le biais d'Iowa vient donc surtout du modèle face à des commandes rares et
volumineuses. Z1 n'en est pas la cause principale.

**Ressources.** Six runs, de 29 à 53 s chacun. RSS maximal de l'arbre de processus : 250 Mio pour les
synthétiques, 2,3 Gio pour Iowa. Un premier lancement a été refusé par la garde mémoire (1,8 Gio libres) ; la
garde a ensuite été adaptée par jeu au RSS mesuré (0,75 Gio pour les synthétiques, 4 Gio pour Iowa).

## 12. Surveillance : « aucune alerte ne garantit pas la stabilité »

Sans nouveau seuil ni nouveau banc. `tracking.status` publie `bias_threshold`, le seuil déjà appliqué par H-K2b,
et `measured_weeks`. La règle est inchangée : alertes identiques et tests K2/L13 verts.

Au statut « Stable », la carte de suivi affiche l'écart de ventes en deçà duquel rien n'est signalé. Exemple tiré
des tests : environ 97 % pour 5 unités par semaine (dispersion 3), 10 % pour 2 000 unités par semaine. Avant 4 semaines mesurées, elle indique
qu'une dérive ne peut pas encore être jugée. Les résultats du lot C sont conservés (statut « signal
insuffisant » non adopté).
