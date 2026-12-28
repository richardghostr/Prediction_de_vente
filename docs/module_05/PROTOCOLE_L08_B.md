# Protocole M05-L08-B — sélection des politiques de stock

Statut : **gelé** le 27/12/2026, avant toute graine de sélection (le runner refuse les graines 52001-52020 si ce fichier ou lui-même n'est pas commité tel quel).
Autorisation : mission M05-L08-B du propriétaire (27/12/2026). Base : L08-A-BIS validé, `b821cc5`, CI run
52146917263 (6/6). Texte issu de `PROPOSITIONS_PROTOCOLE_L08_B.md`, complété par la mission ; en cas d'écart, ce
protocole fait foi.

## 1. Objet et limites

Choisir, par entreprise type, entre la référence (configuration L07 corrigée, secours F0) et la seule candidate R15,
avec le repli F0 seul comme comparateur opérationnel. Le moteur de sélection est le **moteur simplifié** du
simulateur : il suffit pour sélectionner, jamais à lui seul pour une recommandation commerciale. Le transfert vers le
M04 réel est préparé (§11), pas démontré.

Toujours distingués : moteur simplifié, M04 réel, politique, secours, humain simulé.

## 2. Compatibilité M04 (STK-19), préparée avant la sélection

Ordre d'étude imposé par la mission, pour ETS, LightGBM et l'ensemble :

1. **Prévisions émises et archivées** (journal M04, `src/evaluation/journal.py`) : réutilisables seulement si le run,
   la version de données et le scénario d'information sont compatibles. Aucun journal n'existe sur les données
   synthétiques ; les espaces réels sont interdits. Rien à réutiliser dans ce lot.
2. **Prévisions hors échantillon existantes** (`validation_predictions` d'un run) : 9 origines, toutes dans l'année
   de contrôle M05 (STK-19). C'est insuffisant, cela reste vrai et c'est publié.
3. **Accumulation en exploitation** : le délai minimal conditionnel est calculé (`accumulation_m05_l08b.py`).
4. **Reconstitution chronologique à réentraînements espacés** : seulement avec une cadence DÉCLARÉE
   (`Procedure.refit_every_days`). C'est le scénario de déploiement déclaré : un modèle M04 est réentraîné
   périodiquement, puis réutilisé entre deux réentraînements.
5. **Réentraînement complet à chaque origine** : non retenu. Son coût est d'environ 155 entraînements par
   reconstitution, contre 11 pour une cadence de 91 jours.

Garanties testées (`test_m05_l08a_bis_backcast.py`) :

- les lignes d'entraînement sont ≤ la date de grille, elle-même ≤ toute origine servie ;
- modifier le futur ne change rien ;
- le calcul incrémental est identique au calcul complet ;
- un modèle à état sans cadence est refusé ;
- un échec d'entraînement est publié et ses origines restent SANS prévision, jamais remplacées par une référence ;
- l'ensemble a ses membres entraînés sur les mêmes lignes.

La sélection reste glissante, sur la population commune des candidats (aucun choix rétroactif du gagnant courant).

## 3. Graines

- Sélection : 52001-52020, ouvertes **une fois**, après le commit de ce protocole marqué « gelé » et du script
  `tests/performance/experiment_m05_l08b.py`. Le script refuse les graines de sélection si l'un des deux fichiers
  n'est pas commité ou a été modifié.
- Développement : 50593 (essai du runner, compatibilité, historique court). Les graines finales M05 restent
  interdites.
- Trajectoires exogènes (demande, calendrier, délais, perturbations) identiques entre configurations d'une même
  graine. Un écart rend le résultat inadmissible.

## 4. Configurations comparées (aucun ajout après ouverture)

| Nom | Contenu |
|---|---|
| `repli_F0` | secours hebdomadaire F0 seul (comparateur opérationnel) |
| `H_F0` | **référence** : Horizon (configuration L07 corrigée STK-14a/16/17 et L08-A-BIS) + secours F0 |
| `H_F0_R15` | **candidate** : référence + règle de censure R15 (`censure_rule="qualite_fenetres"`) |

- **Rejetées, absentes :** F1, P1, M1, M2.
- **Hors comparaison :** R1b, déclassement prudent seulement.
- **Niveau nominal :** τ = 0,90.
- **Entreprise sans contrainte déclarée** (e-commerce, réseau, pièces) : elle déclare un pas d'une unité (`_pas1`,
  scénario L08-A §12) dans les trois configurations.

| Entreprise | Seuil absolu de satisfaction des quantités |
|---|---|
| supermarché, e-commerce, réseau, fournisseur variable, périssables | 0,95 |
| pièces intermittentes | 0,90, avec revue humaine obligatoire |

Ces seuils sont des exigences expérimentales du projet, pas des normes du secteur.

## 5. Règles, dans cet ordre

**5.1 Admissibilité absolue.** Une seule violation, sur une seule graine, rend la configuration inadmissible pour
l'entreprise. Écarts mesurés (0 attendu) :

- conservation ;
- trajectoires exogènes différentes ;
- quantité exécutée qui viole le multiple, le minimum ou le maximum déclaré ;
- B ou C exécutée comme A ;
- double commande (même jour, même série) ;
- quantité non entière.

Garanties par construction et par tests, citées au rapport :

- information future (InfoView) ;
- mélange d'unités ;
- prévision incompatible (moteur simplifié) ;
- attribution du secours (sources séparées).

Un indicateur obligatoire absent rend la configuration « insuffisamment documentée », ce qui vaut inadmissibilité.

**5.2 Veto individuel.** La candidate est rejetée si, sur une seule graine, sa satisfaction est inférieure de plus de
2 points à celle de la référence.

**5.3 Non-régression conjointe.** Exigée sur au moins 18 graines sur 20, les quatre conditions à la fois sur chaque
graine :

- satisfaction ≥ référence − 0,5 point ;
- couverture des besoins ≥ référence − 1 point ;
- fréquence de rupture ≤ référence + 0,5 point ;
- durée moyenne de rupture ≤ référence + 0,5 jour.

**5.4 Agrégation.** Moyenne ET médiane de Δsatisfaction ≥ −1 point.

**5.5 Seuil absolu de service**, vérifié pour chaque configuration recommandable :

- moyenne ≥ seuil ;
- médiane ≥ seuil ;
- stabilité : au moins 18 graines ≥ seuil − 1 point.

Une référence sous le seuil n'est pas recommandable. Une candidate au-dessus du seuil, qui satisfait tout le reste,
peut être retenue.

**5.6 Cycles.** Sont publiés séparément :

- le niveau nominal τ ;
- la couverture statistique de contrôle (décisions A) ;
- la satisfaction des quantités ;
- la part de cycles sans rupture.

Définitions, fixées avant ouverture (`cycles()` du script) :

- **Cycle.** Il commence à la première réception d'une commande A positive exécutée. Il finit à la première
  réception suivante de la même série, quelle que soit sa source.
- **Succès.** Aucun jour de vente perdue ni de nouvelle mise en attente dans le cycle.
- **Cycles exclus et comptés :**
  - incomplet en fin de simulation (aucune réception suivante) ;
  - hors de la fenêtre d'évaluation ;
  - commande sans réception.
- **Chevauchement.** Une autre commande de la série est en cours à l'ouverture du cycle. Le cycle est gardé, et le
  chevauchement est compté.
- **Secours.** Un cycle clos par une réception du secours est gardé et attribué à la commande A d'origine ; il est
  compté à part.
- **Graine évaluable.** Elle a au moins 20 cycles complets pour l'entreprise.
- **Seuil de conclusion.** Il faut au moins 18 graines évaluables ; sinon la conclusion est « données
  insuffisantes » (une absence de données n'est jamais un succès).
- **Critère.** Moyenne ET médiane de la part de cycles sans rupture ≥ 0,85 (minimum expérimental pour τ = 0,90).
- Une configuration sans aucune A positive exécutée n'est pas recommandable.

**5.7 Économie et gaspillage** (seulement si 5.1 à 5.6 sont satisfaits). Comparaison graine par graine de l'écart
relatif à la référence, sur le coût comparable, le stock moyen et le nombre de commandes :

- **Règle de différence** (fixée avant mesure, ce n'est pas une dispersion brute) : la différence est retenue
  seulement si le signe est le même sur au moins 15 graines sur 20 (test des signes, 5 %) ET si |médiane relative|
  ≥ 2 %.
- **Sinon : équivalence.** La configuration la plus simple, la référence, est conservée.
- **Coût inconnu.** Il reste inconnu. Une baisse de stock n'est jamais convertie en économie sans coût documenté.
- **Périssables.** La candidate est rejetée si la moyenne ou la médiane de Δpérimés est > 0.
- **Publiés sans décision :** stock maximal, immobilisation, charge humaine (part B/C, alertes du secours).

**5.8 Valeur ajoutée face au repli seul.** Sont publiés, par paires de graines : Δsatisfaction, Δrupture et économie
de la référence contre `repli_F0`. Une configuration Horizon dont la médiane de Δsatisfaction contre le repli seul est
< −1 point devient « simulation conditionnelle seulement ». Aucun choix n'est fait sur le taux de A.

## 6. Verdicts possibles, par entreprise

- candidate retenue expérimentalement ;
- référence conservée ;
- simulation conditionnelle seulement ;
- revue humaine obligatoire (toujours pour les pièces, en plus du verdict) ;
- aucune politique recommandable (référence sous le seuil ou sous le minimum de cycles, et candidate non retenue) ;
- données insuffisantes (moins de 20 graines, ou moins de 18 graines évaluables pour les cycles).

Aucune recommandation globale si une entreprise échoue. Toutes les entreprises du §4 sont jugées indispensables.

## 7. Résultats publiés, par entreprise et configuration

Indicateurs :

- service des quantités ;
- cycles sans rupture ;
- fréquence et durée des ruptures ;
- stock moyen et maximal ;
- ventes perdues ou mises en attente ;
- commandes positives exécutées par source ;
- A positives ;
- A sans commande ;
- B et C ;
- besoins sans réponse ;
- interventions du secours ;
- périmés ;
- coûts déclarés ;
- temps ;
- pic mémoire du processus.

Les différences appariées sont publiées avec moyenne, médiane, minimum, maximum et intervalle interquartile.

Fichiers :

- un JSON par graine et entreprise : `benchmark/l08b/selection/<graine>/<entreprise>.json` ;
- `journal.jsonl` ;
- `analyse.json`.

## 8. Exécution, reprise, arrêt anticipé

**Exécution**

- Un processus par graine × entreprise, séquentiel, garde-fou RAM 1,5 Gio, aucun autre calcul lourd en parallèle.
- Les écritures sont atomiques.
- Un résultat existant n'est jamais recalculé ni écrasé.
- Relancer la même commande reprend la campagne.
- Un échec est journalisé comme incident, sans nouvelle exécution automatique ni nouveau tirage.

**Arrêt anticipé** (rejets irréversibles de R15 pour une entreprise seulement), après chaque graine terminée :

- violation d'admissibilité ;
- veto atteint ;
- plus de 2 graines non conformes à 5.3.

R15 n'est alors plus exécutée pour cette entreprise. La référence et le repli seul continuent sur toutes les graines,
et l'arrêt est publié avec son motif et sa graine.

**Interdits**

- Aucun gagnant n'est déclaré avant les 20 graines.
- Une campagne interrompue ne permet aucune conclusion positive.

**Après lecture des résultats**

- Aucun changement de code métier ni de seuil.
- Les incidents sont consignés.

## 9. Budget

Campagne autorisée d'environ 4 h séquentielles ; projection mesurée : environ 2 h 30 (§12).

## 10. Prérequis vérifiés avant ouverture

| Prérequis | Preuve |
|---|---|
| STK-14 (quantités) | `test_m05_l08a_bis_quantities.py` |
| STK-16 | `test_m05_l08a_reproduction.py` (`test_stk16_*`) |
| STK-17 | idem, et 50583 |
| STK-19 par modèle | §2 et matrice `MATRICE_COMPATIBILITE_M04_M05.md` |
| STK-20 | `test_m05_l08a_bis_contract.py` |
| Conservation, ordres doubles, isolation | `test_m05_l07_simulator.py`, recette 50592 |
| Données connues à la décision | tests InfoView |
| Reproductibilité | graines fixes, trajectoires exogènes comparées |
| Historique court admis par M03 (160 jours) | recette réelle 50593 (`benchmark/l08b/historique_court_admis_50593.json`) : M03 accepte, M04 entraîne (horizons « non évalués »), M05 protège : 24 C `quantile_non_qualifie`, 0 A, repli seul, conservation 0, double commande 0 |

Les seuils d'éligibilité de L03 ne sont pas modifiés.

## 11. Vérification de transfert (préparée, non exécutée)

La configuration retenue sera rejouée avec la chaîne réelle :

- M03 (import, version, autorisation) ;
- M04 (`run_job`, `backcast` avec réentraînements espacés déclarés pour les modèles à état) ;
- M05.

Elle passera par `recette_m05_l08a_bis.py --graine <dev>` avec la règle de censure de la configuration, sur des
graines de développement seulement, sans jeu final.

## 12. Mesures avant ouverture (essai du runner, graine de développement 50593)

Résultats : `benchmark/l08b/essai_50593/`. L'essai vérifie l'outil. Ce n'est pas une mesure de sélection, et aucun
réglage n'en est tiré.

**Temps par entreprise** (3 configurations, 210 jours) :

| Entreprise | Temps |
|---|---|
| supermarché | 18 s |
| e-commerce | 111 s |
| réseau | 19 s |
| fournisseur variable | 119 s |
| périssables | 83 s |
| pièces | 103 s |
| **Total par graine** | **454 s** |

- **Budget projeté :** environ 2 h 30 pour 20 graines, sous le budget autorisé de 4 h.
- **Pic mémoire par processus :** 100 à 109 Mio.
- **Disque :** 172 Ko par graine (environ 3,5 Mo au total).
- **Reprise :** relancer la commande donne 6 « déjà présent » et aucun recalcul.
- **Admissibilité :** les 18 blocs sont admissibles.
- **Correction avant gel :** un essai de l'analyse sur des copies de l'essai a montré qu'une référence sans A positive
  tombait en « données insuffisantes » au lieu de « aucune politique recommandable », ce que le §5.6 exige. Le script
  est corrigé pour suivre le texte et un test est ajouté. Aucun seuil ni aucune règle n'a changé.

Commande d'ouverture (une fois) :

    python -X utf8 tests/performance/experiment_m05_l08b.py campagne --seeds 52001-52020
    python -X utf8 tests/performance/experiment_m05_l08b.py analyse
