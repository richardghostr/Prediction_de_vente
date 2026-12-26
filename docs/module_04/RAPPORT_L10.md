# Module 04 — Rapport du lot L10 : explicabilité, intégration et préparation de la validation finale

| | |
|---|---|
| Départ | `1849e8a` (L09 validé conditionnellement) |
| Commits | `fe6bf18`, `020058b`, `268a826` (reproductions ML-38 à ML-41) ; `1889c9f` (fiche explicative, corrections ML-38 à ML-40) ; `793981b` (runner L11) ; `b81eebc` → `df28938` (ML-42, ML-43) ; `8254ef4` (recette, ML-41) → `d79458f` (ML-44) ; `89fd0ae`, `ce16e4d` (recette) ; commit de ce rapport |
| Données | synthétiques uniquement : espaces de recette générés à la volée, entreprises de développement « long » et « court » ; graines finales 91001-91005 **jamais ouvertes** |
| Recette graphique manuelle | **non réalisée** (facultative) ; recette navigateur automatisée (Edge headless) réalisée |

## 1. Verdict

**L10 livré.**
- **Fiche explicative.** Elle est lue dans les artefacts du run et présentée en deux lectures (métier et experte).
- **Défauts.** Sept défauts ont été constatés pendant le lot (ML-38 à ML-44). Tous sont reproduits en xfail strict puis corrigés : `KNOWN_DEFECTS` est vide. Deux d'entre eux n'ont été trouvés que par la recette de bout en bout, dont ML-43 (P1) : le tableau de bord ne s'affichait plus du tout dès que les produits avaient plusieurs unités.
- **Runner L11.** Il est prêt et testé. Un essai technique sur les données de développement a été fait, sans en tirer de conclusion.
- **Graines finales.** Elles n'ont été ni générées ni évaluées.

**Ce que L10 n'a pas résolu**, sans nouvelle preuve :
- la **sur-couverture** des intervalles 80 % de l'entreprise « long » (86,3 %, au-dessus de la bande [75, 85]) ;
- l'**abstention** des intervalles sur historique court (une seule origine d'étalonnage) ;
- l'**incertitude** sur les séries courtes.

## 2. Consolidation scientifique de L09 (partie A)

Décisions du propriétaire, enregistrées dans D-M04-73 et `PROTOCOLE_L11.md` §1 :
- le critère 95 % désigne l'intervalle **central** P2,5-P97,5 ;
- le P95 unilatéral reste une information distincte ;
- aucun seuil gelé n'a été modifié ;
- le changement de tranches de L09 est un écart de protocole, et ses résultats sont exploratoires ;
- la méthode actuelle reste la candidate pour L11, sans nouvelle optimisation sur le test-dev ;
- une abstention compte comme un critère échoué quand le plan l'exige.

Vérifications faites :

| Point | Résultat | Preuve |
|---|---|---|
| Unités contradictoires dans une série | publication **bloquée** (jamais additionnées) | recette HTTP, espace « unités mêlées » |
| Unités différentes entre séries | totaux par unité, aucun total commun | recette HTTP et navigateur (`473 kg · 700 pièce`) |
| Devise inconnue ou mêlée | `null` + motif, jamais l'euro par défaut (ML-38, ML-42) | `test_m04_l10_defects.py`, recette |
| Total présenté comme homogène | refusé dès que l'homogénéité n'est pas démontrée ; chiffre d'affaires « partiel » s'il manque un prix | recette (espace intermittent : série B3 sans prix exploitable) |
| Intervalles artificiels | aucun : avec une seule origine d'étalonnage, la fiche affiche « Fourchettes indisponibles » et donne le motif de chaque niveau | recette, espace « court » ; `test_uncalibrated_interval_is_never_presented` |

## 3. Explicabilité (partie B)

`src/serve/explain.py` et `GET /api/spaces/{space}/explain`. Le contrat est dans `CONTRAT_EXPLICABILITE.md` et le guide utilisateur dans `GUIDE_UTILISATEUR_FIABILITE.md`.
- **Contenu.** La fiche présente :
  - la cible (des ventes, pas la demande) ;
  - la méthode retenue et les méthodes comparées ;
  - la qualité des données et la performance au test, sur la population commune ;
  - le gain jour par jour face à « même jour de la semaine précédente », avec le gain par semaine nommé à part ;
  - les limites par horizon et les intervalles (critère 95 % central) ;
  - les promotions (utilisées, ignorées ou inconnu) ;
  - les replis et abstentions, et les méthodes non déclarées, qui ne sont pas des replis ;
  - la version des données, la méthodologie et les bibliothèques.
- **Lecture métier.** Des cartes sans jargon (contrôlées par un test). L'importance des variables est présentée comme une **association, pas une cause**. Quand la méthode retenue n'en publie pas (par exemple ETS), la fiche l'indique avec un motif.
- **Origine des données.** Rien n'est recalculé : une pièce absente est déclarée absente. Aucun LLM ni aucune dépendance nouvelle.

## 4. Intégration (partie C)

Distinctions affichées, vérifiées par l'API et dans le navigateur :
- modèle entraîné / modèle actif : un entraînement interrompu n'est jamais promu (test ajouté) ;
- modèle aligné / désaligné sur la version des données : badges et alertes ; ML-40 couvre la correction ou le retour arrière à date égale ;
- prévision ponctuelle / médiane : en-têtes explicites ;
- horizon évalué / non évalué : export `evaluation`, fiche experte ;
- fourchette étalonnée / « non étalonnée » ;
- total complet / partiel ;
- ventes observées / demande réelle ;
- méthode actuelle / partielle / ancienne.

L'avertissement L07 « Promotions non prises en compte » est conservé, et LightGBM n'est pas forcé : la recette a retenu ETS.

## 5. Défauts constatés et corrigés

| Défaut | Gravité | Constaté par | Correction |
|---|---|---|---|
| ML-38 Devise affichée en euros | P2 | test (lecture du code) | devise publiée ou `null` + motif ; `ui.money` sans euro imposé |
| ML-39 Méthode non déclarée annoncée comme repli | P3 | test | `fallback.UNDECLARED`, exclue des décomptes de repli |
| ML-40 Changement de version à date égale non signalé | P2 | test | alerte de désalignement |
| ML-41 Unités et devises additionnées (page Prévisions) | P2 | code | synthèse par unité et par devise ; preuve navigateur |
| ML-42 Sentinelle « inconnue » publiée comme devise | P3 | recette HTTP | `service.currency_code` |
| ML-43 Tableau de bord inutilisable avec plusieurs unités | **P1** | recette navigateur | `forecastChart` sans `Array(-1)` ; aucun total commun tracé |
| ML-44 Deux gains contradictoires sur la page Fiabilité | P3 | recette navigateur | gain jour par jour aligné, gain par semaine nommé |

ML-43 venait de L09 (`8b1cda5`). Aucun test unitaire ne l'avait vu, car l'interface n'était pas exercée avec plusieurs unités.

## 6. Runner de validation finale (partie F, préparée, non exécutée)

- **Ce que fait le runner.** `tests/validation/runner_m04_l11.py` (D-M04-78) :
  - il rejoue la référence L00 exacte, extraite par `git archive 3b1f1b7` ;
  - il fait tourner le moteur M04 sur les graines d'entraînement 42 et 7, dans des sous-processus ;
  - il calcule les 9 critères gelés sur la population commune, avec des résultats par entreprise et par graine ;
  - il mesure le temps et le pic de mémoire, rend un verdict automatique et écrit un JSON strict.
- **Ce qui garde les graines finales.** Elles ne sont accessibles qu'avec une autorisation et la variable `HORIZON_M04_L11_AUTORISE=1`. Un sceau interdit tout rejeu, et un arbre modifié est refusé. Le protocole et la politique d'échec sont dans `PROTOCOLE_L11.md`.
- **Défaut du runner trouvé par l'essai.** Sous Windows, le pic de mémoire des sous-processus n'était pas mesuré (pseudo-handle sans `argtypes`), ce qui rendait le critère 7 « non vérifiable ». C'est corrigé, et un test exige désormais une mesure réelle.

**Essai technique sur les données de développement** (`benchmark/l11_runner_essai_dev.json`, SHA `793981b` propre, journal 268). Aucune conclusion sur les critères ne doit en être tirée.

| Critère | Essai dev | Lecture |
|---|---|---|
| 1 Non-régression | satisfait | weekly_WAPE M04 0,085 / L00 0,086 (« long ») ; 0,098 / 0,121 (« court ») |
| 2 Par profil | non satisfait | « court », profil promotions : 0,112 > 1,05 × la meilleure baseline |
| 3 Biais | non satisfait | « court » : +3,1 % ; profil intermittent : +90 % |
| 4 Horizons | satisfait | 7/14/28 évalués ; 90 non évalué avec motif |
| 5 Intervalles | non satisfait | « long » : couverture 80 % = 86,3 % (sur-couverture connue) ; « court » : abstention de tous les niveaux |
| 6 Stabilité | satisfait | écart maximal entre graines : 1,6 % |
| 7 Ressources | satisfait | M04 « long » 122 s (limite 508,6 s) ; pic 357 Mio (limite 1 024) |
| 8 Scénario | satisfait | `sans_plan` partout |
| 9 Suite de non-régression | non vérifiable | preuve CI à fournir (`--ci-evidence`) |

**Durée estimée de L11** : l'essai a pris 356 s pour une graine par entreprise. Avec 5 graines finales sur 2 entreprises, il faut compter environ **30 minutes**, une entreprise à la fois et un seul traitement lourd.

**À valider par le propriétaire avant L11** : les précisions d'application a à i de `PROTOCOLE_L11.md` §4, en particulier la question ouverte (b) : une abstention de M04 sur une ligne prévue par L00 doit-elle compter contre M04 au-delà de sa publication ?

## 7. Compatibilité et migrations (partie D)

Aucune migration destructive et aucun recalcul silencieux. Ce qui est couvert, et par quoi :
- **Anciens espaces, modèles, rapports et prévisions.** Tests existants, rejoués :
  - `test_old_serialized_models_predict_identically` ;
  - `test_legacy_workspace_models_and_forecasts_survive_migration_and_move` ;
  - `test_old_run_without_units_declares_unknown_units` ;
  - `test_old_run_without_measured_horizons_says_not_evaluated` ;
  - `test_old_run_is_explained_without_recalculation`.
- **Configurations personnalisées.** Tests L06 et L07 : l'ancienne valeur par défaut suit la nouvelle, le choix de l'utilisateur est conservé.
- **Versions de données historiques et retour arrière.** Recette :
  - import incrémental → modèle « désaligné » → nouvelle autorisation exigée → réentraînement aligné ;
  - retour arrière vers la version 1 → modèle désaligné et alerte affichée ;
  - retour à la version 2 → de nouveau aligné.
- **Interruption et reprise d'un entraînement.**
  - Nouveau test `test_interrupted_training_never_replaces_the_active_model`.
  - Tests existants de reprise de file : `test_orphan_recovery_requires_worker_lock_evidence`, `test_training_worker_recovers_under_its_lock_before_reading`.
- **Conditions réelles de retour arrière.** Un retour arrière de données ne réentraîne rien : le modèle en service reste celui de son run, et il est signalé comme désaligné jusqu'à un réentraînement autorisé. Le retour arrière du code reste la restauration de sauvegarde décrite pour M03.

## 8. Recette fonctionnelle (partie E)

Elle a tourné sur le runtime natif : API `uvicorn` et worker de file persistant (`HORIZON_PERSISTENT_QUEUE=1`), isolés sur le port 8019, avec un `WORKSPACES_DIR` synthétique sous `%LOCALAPPDATA%\Horizon-QA\` (marqueur d'appartenance), arrêtés par PID (y compris les processus enfants du lanceur du venv). Résultats dans `benchmark/recette_l10.json` (exécution finale, `ce16e4d`, journal 273), journaux 269 à 273.

- **HTTP** (`tests/e2e/recette_m04_l10.py`). Le parcours complet comprend :
  1. l'import guidé et la publication ;
  2. l'entraînement refusé sans autorisation, puis l'autorisation ;
  3. un entraînement réel par le worker ;
  4. les prévisions à 7, 14, 28 et 56 jours (57 → 422) et à 90 jours par fichier à compléter ;
  5. la fiche explicative, la performance et la simulation de promotion ;
  6. l'export CSV (médiane, fourchettes, unité, devise, « non évalué » au-delà de l'horizon évalué, aucun €) ;
  7. l'import incrémental, le désalignement et le réentraînement ;
  8. le retour arrière.
  
  Cas couverts :
  - historique long (unités kg et pièce, devise XOF) ;
  - historique trop court (77 j, refus motivé) et court (151 j) ;
  - ventes intermittentes avec une série en devises mêlées ;
  - unités mêlées dans une série (bloqué) ;
  - isolation entre deux organisations (404) et rôle lecteur (403 à l'entraînement).
- **Navigateur** (Edge headless, `tests/e2e/browser_recette_m04_l10.mjs`). Contrôles :
  - fiche métier sans jargon, badges d'alignement et de méthode, fiche experte (horizons, critère 95 % central) ;
  - tableau de bord en F CFA sans €, totaux par unité (ML-41), aucun graphique total en unités mêlées (ML-43), un seul gain affiché (ML-44) ;
  - mobile 390 px sans défilement horizontal ;
  - accessibilité de base (noms accessibles, étiquettes, titres, `lang`) ;
  - aucune exception JavaScript ni erreur console.

Historique des exécutions, publié tel quel :

| Exécution | Résultat | Suite donnée |
|---|---|---|
| 1 (journal 269) | HTTP 59/63 ; navigateur arrêté (tableau de bord : « Impossible d'afficher cette vue ») | ML-42 et ML-43 reproduits et corrigés ; 3 assertions de recette erronées corrigées (importance absente motivée, refus d'un historique de 77 j, clé du motif multi-devise) |
| 2 (journal 270) | HTTP 70/71 ; navigateur 28/29 | 2 assertions erronées corrigées (statut d'intervalle lu au mauvais niveau ; « € » légitime pour des séries réellement en EUR) ; ML-44 vu sur capture |
| 3 (journal 271) | HTTP 71/71 ; navigateur 29/29 | ML-44 reproduit puis corrigé |
| 4 (journal 272) | HTTP 71/71 ; navigateur 30/31 | le contrôle ML-44 ne lisait pas l'espace insécable d'`Intl` ; les deux gains affichés valaient 34 % (produit cohérent) ; motif corrigé |
| **5 (journal 273, `ce16e4d`)** | **HTTP 71/71 ; navigateur 31/31**, aucune exception JS ni erreur console | preuve archivée |

## 8 bis. Tests

- **Ensemble ciblé** sur `ce16e4d` (Windows, Python 3.14, journal 274). Commande :
  `pytest -o addopts="" -q tests/module04 tests/integration/test_api_ui.py tests/integration/test_web_api.py tests/integration/test_phase2_flow.py tests/unit/test_training_queue.py tests/module03`.
  Résultat : **1 447 réussis, 1 ignoré, 0 échec, 0 xfail**, en 10 min 49 s. Le test ignoré est `test_phase2_flow.py:45` : l'abstention hebdomadaire n'est pas exercée sur ce jeu.
- **Nouveaux tests L10** :
  - `test_m04_l10_explain.py` : 20 tests ;
  - `test_m04_l10_defects.py` : 10 tests, dont l'exécution par Node de `charts.js` (ignorée si Node est absent) ;
  - `test_m04_l10_runner.py` : 22 tests.
- **Défauts.** `KNOWN_DEFECTS` est vide. ML-38 à ML-44 sont dans `RESOLVED_DEFECTS`, en concordance avec le registre (`test_registry_matches_document`).
- **Lint bloquant** (`flake8 --select=E9,F63,F7,F82`) : 0.
- **Suite complète** : CI Linux et Windows sur le SHA final (PR #28).

## 9. Sécurité et non-régression (partie G)

Les protections suivantes sont inchangées :
- RBAC (route explicative en lecture, lecteur 403 à l'entraînement), CSRF, isolation multi-tenant (404 entre organisations, test croisé étendu à `/explain`) ;
- autorisation d'entraînement par version ;
- quotas et limites (identifiant de run borné : 40 caractères, motif `^[0-9A-Za-z_-]+$`, 422 sinon) ;
- intégrité des versions M03 ;
- `vercel.json` sans déploiement automatique.

Aucune exposition publique. Réserves maintenues : SEC-06, SEC-07, ING-16 et ING-24.

## 10. Ressources (partie H)

- **Charge.** Un seul traitement lourd à la fois : runner ou recette, jamais les deux. Aucun nouveau venv, aucun Docker local. La suite complète est déléguée à la CI.
- **Runner** (essai dev). 356 s au total. M04 « long » : 122 s par graine, pic 357 Mio ; M04 « court » : 19 s, pic 238 Mio ; L00 « long » : 65 s.
- **Recette.** Partie HTTP en 118 s environ (quatre entraînements réels de 12 à 25 s). Pics : API 218 Mio, worker 95 Mio (le processus d'entraînement est un sous-processus du worker et n'est pas mesuré séparément).
- **Nettoyage.** Les dossiers QA du runner et des recettes, tous à moi et portant un marqueur, sont supprimés après archivage des preuves. Aucun processus de recette ne reste actif.

## 11. Réserves

- Sur-couverture des intervalles 80 % (« long ») et abstention sur historique court : **non résolues**, publiées comme telles.
- Question ouverte (b) et précisions a à i du protocole L11 : à valider avant L11.
- Le jeu final est synthétique : le réussir ne prouvera pas, à lui seul, la généralisation à des entreprises réelles.
- La recette graphique manuelle n'a pas été réalisée (facultative).
- SEC-06, SEC-07, ING-16 et ING-24 restent ouvertes, ainsi que GAIN-NA et l'avertissement LightGBM `eval_set` hérités.
- **L11 n'est pas commencé** : les graines finales n'ont jamais été ouvertes.
