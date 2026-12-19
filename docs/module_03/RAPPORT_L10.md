# Module 03 — Rapport du lot L10 : consolidation et validation finale

Branche `feature/module-03-data-engineering`, PR #19 (brouillon, **non fusionnée**). SHA de départ `2179ea8` ;
SHA de code final `e7ea8ab` (commits suivants : documentation et résultats de mesure seulement) ; SHA de
validation finale `81defb9`. `main` = `0606f28`, contenu dans la branche.
Machine : Windows 11, 16 Go partagés, Python 3.14.1, exécution native, sans Docker. Données synthétiques
uniquement ; aucune donnée, organisation, espace, modèle ou rapport réel touché.

## 1. Résumé

| Sous-lot | Résultat |
|---|---|
| A — audit ING | registre final [REGISTRE_ING.md](REGISTRE_ING.md) : 33 résolus, 2 partiels (ING-16, ING-24) ; contradictions de documents corrigées |
| B — anciennes routes | conservées en façades dépréciées, mêmes garanties (D76) ; l'interface ne les appelle plus |
| C — autorisation et transition | politique unique « required » ; espaces antérieurs : autorisation demandée au prochain entraînement ; registre absent ou illisible = aucune autorisation ; contrôle à la demande et au démarrage effectif (D75) |
| D — entreprises synthétiques | A à CL et jeux L08/L09 rejoués par la suite complète ; valeurs spéciales couvertes |
| E — parcours guidé | recette HTTP par `/imports` ; CSV, XLSX, ZIP, multi-fichiers, incrémental ; deux ordres d'exécution |
| F — file | révocation pendant `check`, double soumission, isolation de l'annulation (nouveaux tests) |
| G — accessibilité, mobile | 171 contrôles à 375, 768 et 1 366 px ; 3 défauts corrigés ; pas de lecteur d'écran réel |
| H — double normalisation | conservée et différée (D77), coût mesuré |
| I — pipeline ML réel | entraînement léger réel en 14 étapes dans la recette HTTP |
| J — benchmark | 10 k → 500 k lignes, CSV/ZIP/incrémental, XLSX 10 k-100 k, ancien et guidé, même empreinte |
| K — nettoyage | voir § 11 |
| L — campagne finale | suite 1 408 réussis, 0 échec, 9 ignorés (Windows, Python 3.14.1, 12 min 41 s, journal 197) ; CI 6/6 verte sur `81defb9` (Linux 3.11 : 1 404 réussis, 13 ignorés ; Windows ; worker 3.11/3.14 ; PowerShell 5.1/7 ; GitGuardian) |
| M — fusion | branche à jour, PR mergeable, procédure d'intégration et de retour arrière |
| N — documentation | voir § 12 |

## 2. Audit ING (L10-A)

Invariants vérifiés par la suite complète et la matrice ([MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md), § 2
nonies ; `test_m03_traceability.py` vérifie que chaque test cité existe). Pour chaque ING, le registre donne :
priorité, cause, correction, test de reproduction, test de non-régression, statut, réserve. Un défaut n'est
« résolu » que si un test le reproduisait puis passe. ING-28 a été établi par une sonde dédiée (`FutureWarning`
en erreur, filtres de pytest désactivés, 1 025 tests, journal 192) : aucune `FutureWarning` pandas ; la seule levée
vient de LightGBM (`eval_set`), transmise au module 04.

Contradictions corrigées : `CLAUDE.md` (état du module), `PLAN_IMPLEMENTATION.md` (« L08-L10 non commencés »),
`PLAN_VALIDATION.md`, `docs/application.md` (« 4 étapes »), `docs/entreprise.md` (« pas de comptes ni de
droits », transition de l'autorisation), matrice (test L09 retiré), `RAPPORT_L09.md` (note de remplacement),
`TRANSMISSION_MODULE_04.md` (1 M lignes mesuré en L08).

## 3. Anciennes routes (L10-B, D76)

| Route | Statut | Raison | Comportement | Indicateur | Condition de retrait |
|---|---|---|---|---|---|
| `POST /api/spaces/{s}/upload` | dépréciée, conservée | clients scriptés et tests existants | même lecteur, mêmes limites, même file | `Deprecation: true`, `Link: </api/spaces/{s}/imports>; rel="successor-version"`, journal `horizon.deprecated` | aucun appel observé sur une période définie avec l'utilisateur |
| `POST /api/spaces/{s}/assemble` | idem | idem | même plan, mêmes questions ; une correction à l'aveugle est refusée (422 `plan_required`) | idem | idem |
| `POST /api/spaces/{s}/import` | idem | idem | même publication atomique, même versionnement, même contrôle de droits | idem | idem |

Appelants inventoriés : l'interface (retirés de `api.js` : `importData`, `assemble`, `upload`, `uploadMany`),
les tests d'intégration historiques, `benchmark_ingestion.py` (scénarios « anciens » pour la comparaison).
**L'usage réel en production n'est pas mesuré** : aucune télémétrie fiable n'existe ; le journal
`horizon.deprecated` permettra de l'observer localement. Parité : `test_m03_l10_routes.py` (5 tests).

## 4. Autorisation d'entraînement et transition (L10-C, D75)

Règle : toute nouvelle demande d'entraînement exige une autorisation explicite de **la version de données active**,
pour cette organisation et cet espace, vérifiée à la demande **et** au démarrage effectif dans le worker de file.

| Cas | Comportement | Test |
|---|---|---|
| Espace antérieur alimenté par les anciennes routes | modèles, rapports, prévisions consultables ; autorisation demandée avant le prochain entraînement | `l10_consent::test_space_fed_only_by_the_old_routes_needs_consent_before_its_next_training` |
| Espace sans version (avant L06) | version historique créée **seulement** sur autorisation explicite (`initialize_historical`), tracée (`historical_initialization`, `training_consent_granted`) ; données, réglages, anciens modèles inchangés octet pour octet ; aucune version attribuée après coup | `::test_pre_versioning_space_gets_a_traced_historical_version_only_on_explicit_consent` |
| Registre supprimé | aucune autorisation ; jamais de retour à une politique moins restrictive | `::test_deleted_registry_never_reactivates_a_permissive_policy` |
| Registre illisible, schéma inconnu, politique `legacy`, structure invalide | 409 `consent_unreadable` ; une nouvelle autorisation le répare en conservant une copie | `::test_unreadable_registry_blocks_training_*` (5 variantes) |
| Affichage et contrôle | une seule règle de correspondance (version, organisation, espace) | `::test_status_and_training_check_use_the_same_matching_rule` |
| Version changée entre l'affichage et l'autorisation | refus | `::test_consent_for_a_version_that_changed_meanwhile_is_refused` |
| Publication interrompue | version et autorisation précédentes conservées | `::test_interrupted_publication_keeps_the_previous_version_and_its_consent` |
| Restauration d'une version antérieure | l'autorisation donnée pour cette version exacte s'applique | `::test_restoring_an_older_version_uses_the_consent_given_for_that_exact_version` |
| Entraînement en file dont l'autorisation ne tient plus | refusé au démarrage | `::test_queued_training_is_refused_at_start_when_consent_no_longer_holds` |
| Entraînement en file autorisé | démarre | `::test_queued_training_with_valid_consent_starts` |
| Refus | rien ne change dans l'espace | `::test_refused_training_changes_nothing_in_the_space` |
| Copie de sauvegarde sans registre | refus | `::test_backup_copy_without_registry_is_refused` |
| Droits retirés | refus à la demande et au démarrage (`assert_training_authorized`) | tests M02, `l08_api` |
| Nouvelle version | nouvelle autorisation exigée | recette HTTP L10 (étape 14), `l09_api` |

24 tests dans `test_m03_l10_consent.py`. Trois tests d'intégration qui entraînaient sans autorisation ont reçu
l'autorisation explicite ; le test L09 qui affirmait l'ancien comportement permissif a été retiré (règle changée
par la consigne L10, pas pour masquer une régression).

## 5. Entreprises synthétiques (L10-D)

A à CL et les jeux L08/L09 sont rejoués par la suite complète (`tests/module03`), avec des valeurs attendues
calculées par les générateurs, indépendamment du moteur (`m03_synth.py`, `m03_expected`). Scénarios
représentatifs rejoués par l'API ou le navigateur : A (CSV simple), C (multi-fichiers), E (volume), F (mobile,
navigateur), H (incrémental). Valeurs spéciales couvertes (5 à 42 fichiers de test chacune) : Unicode, zéros
initiaux, entiers > 2^53, caractères invisibles et octet nul, quantités négatives, retours, promotions, prix
absents, produits ou magasins manquants, recouvrements, interruptions.

## 6. Parcours guidé et recettes (L10-E)

La recette HTTP appelle directement `/imports` (dépôt, correspondance, contrôle, publication) en CSV, XLSX, ZIP,
multi-fichiers et incrémental, et contrôle que le contrôle préalable ne publie rien.

| Recette | Ordre 1 (HTTP → L08 → L09) | Ordre 2 (L09 → L08 → HTTP) | SHA final `81defb9` |
|---|---|---|---|
| HTTP | 144/144 (183) | 144/144 (188) | 144/144 (199) |
| Edge L08 | 60/60 (184) | 59/60 (187) puis 60/60 (189) après correction d'une expression de la recette | 60/60 (200) |
| Edge L09 | 45/45 (185) | 45/45 (186) | 45/45 (201) |
| Accessibilité L10 | — | 153/171 (190) avant corrections, 171/171 (191) | 171/171 (202) |

Le seul écart dû à l'ordre venait de la recette elle-même (l'expression `/écart/` reconnaissait « mémoire
écartée », laissée par la recette HTTP) ; elle cible désormais la cellule du tableau. La recette HTTP oublie la
mémoire des correspondances au début (16 entrées oubliées dans l'ordre 2) : l'ordre ne change plus le résultat.

## 7. File (L10-F)

Couverts par `l08_queue`, `l08_api` (L08) et `test_m03_l10_queue.py` (L10) : position, affichage, annulation,
expiration, saturation (429), équité entre organisations, version changée pendant l'attente (`plan_stale`), droits
retirés pendant l'attente, **droits retirés pendant `check`** (L10 : 401/403, session `mapped`, aucune version,
aucune vue de contrôle), **double soumission** (409), annulation par une autre organisation (404), rechargement
(reprise de session, recette Edge L09), redémarrage brutal (ticket clos, jamais rejoué), libération des
ressources. Barrière déterministe (`Hold`) ; une seule tâche lourde à la fois.

## 8. Accessibilité et mobile (L10-G)

`tests/e2e/browser_a11y_l10.mjs` (Edge headless, CDP) aux largeurs 375, 768 et 1 366 px : débordement
horizontal, noms accessibles (DOM et arbre d'accessibilité CDP), libellés, alertes, contraste calculé, parcours
complet au clavier (Tab, Entrée, Espace), focus sur le titre après navigation, retour, fenêtre d'autorisation
(focus piégé, Échap ferme), absence d'erreur JavaScript et de violation CSP. Défauts corrigés : piège du focus
absent dans les fenêtres (`ui.js`), libellé du choix de dossier (`data.js`), contraste des numéros d'étapes
(`app.css`). **Ce contrôle porte sur l'arbre d'accessibilité ; aucun test avec un lecteur d'écran réel (NVDA,
VoiceOver) n'a été fait. Aucune conformité n'est revendiquée.**

## 9. Double normalisation (L10-H, D77)

Le contrôle préalable normalise toute la table, puis la publication la renormalise. Réutiliser le résultat
exigerait de prouver l'identité de toutes les entrées liées (fichiers, correspondance, réponses, réglages,
version active, mémoire, version du code) entre les deux étapes ; ce lien n'est pas encore complet. **Conservée
et différée.** Coût mesuré (§ 10) : +0,9 s à 10 k lignes, +8,6 s à 500 k (CSV) ; pics mémoire inchangés.

## 10. Performance (L10-J)

Arbre figé `231fb2b` (code identique à `e7ea8ab`), une tâche lourde à la fois, journaux 193-196, résultats
`tests/performance/results/final_l10_{csv_guided,zip,incremental,xlsx}.json`. CSV : médianes de 3 ; autres : une
exécution (écart entre exécutions jusqu'à ±20 % sur cette machine).

| Format | Lignes | Ancien | Guidé | Contrôle | Worker (RSS) | API (RSS) | Combiné | Temporaire | Empreinte (ancien = guidé) |
|---|---|---|---|---|---|---|---|---|---|
| CSV | 10 000 | 2,22 s | 3,14 s | 0,94 s | 104 Mio | 140 Mio | 254 Mio | 1,6 Mio | `eaef3c56` |
| CSV | 100 000 | 5,74 s | 8,07 s | 2,53 s | 183 Mio | 173 Mio | 346 Mio | 15 Mio | `57ec06ad` |
| CSV | 500 000 | 21,92 s | 30,56 s | 9,74 s | 463 Mio | 380 Mio | 686 Mio | 76 Mio | `c6e60275` |
| ZIP | 10 000 | 2,49 s | 3,41 s | 0,96 s | 108 Mio | 140 Mio | 254 Mio | 2,0 Mio | `16a875ce` |
| ZIP | 100 000 | 7,40 s | 9,90 s | 2,86 s | 205 Mio | 169 Mio | 364 Mio | 18 Mio | `6f22d847` |
| ZIP | 500 000 | 30,87 s | 42,58 s | 13,22 s | 523 Mio | 360 Mio | 729 Mio | 90 Mio | `11312166` |
| XLSX | 10 000 | 4,46 s | 5,66 s | 1,11 s | 109 Mio | 146 Mio | 263 Mio | 2,2 Mio | `eaef3c56` |
| XLSX | 100 000 | 22,53 s | 26,67 s | 3,68 s | 206 Mio | 178 Mio | 374 Mio | 20 Mio | `57ec06ad` |
| Incrémental (4 imports) | 10 000 | 8,94 s | 13,28 s | — | 103 Mio | 145 Mio | 257 Mio | 2,6 Mio | `119432b7` |
| Incrémental (4 imports) | 100 000 | 20,95 s | 32,23 s | — | 166 Mio | 194 Mio | 362 Mio | 23 Mio | `44d31ce9` |
| Incrémental (4 imports) | 500 000 | 74,93 s | 126,10 s | — | 456 Mio | 476 Mio | 777 Mio | 112 Mio | `abcfbced` |

- Totaux (lignes, séries, quantité) exacts dans tous les cas ; empreinte stable sur les répétitions ;
  incrémental : issues `initial`, `append`, `correction`, `unchanged` dans les deux parcours.
- **ZIP** : l'empreinte guidée égale celle de l'ancienne route ZIP ; elle diffère de celle du CSV parce que
  l'archive du benchmark répartit les lignes en plusieurs membres (identité source différente), pas parce que
  les données diffèrent (totaux identiques).
- **Comparaison L09** (même protocole, CSV, médianes de 3) : ancien 2,49 → 2,22 s, 9,73 → 5,74 s, 23,50 → 21,92 s ;
  guidé 4,31 → 3,14 s, 10,26 → 8,07 s, 36,08 → 30,56 s ; pics worker identiques (± 1 Mio). Aucune régression ; les
  gains restent dans le bruit de la machine.
- **Non mesuré** : 1 M lignes (consigne : jamais forcé ; mesuré en L08 pour CSV), XLSX 500 k (100 k prennent
  déjà 27 s), Docker / cgroup, Linux natif, charge HTTP soutenue.

ING-16 reste **partiel** (formats, limites et plan dans le registre ING). SEC-06 et SEC-07 : section L10 du
[rapport de sécurité](../security/SECURITY_TEST_REPORT.md), toutes deux ouvertes.

## 11. Nettoyage (L10-K)

- Serveurs de recette (port 8017) arrêtés par leur identifiant de tâche ; port 8017 libre ; aucun processus QA
  restant ; port 8000 (instance de l'utilisateur) jamais touché.
- Aucun nouveau venv, aucun conteneur, aucune tâche planifiée ; profils Edge des recettes supprimés par les
  scripts eux-mêmes.
- Répertoires de recette L10 (`Horizon-QA/recette-l10/run1`, `run2`, `final`, 125 Mio) : preuves (captures,
  journaux serveur, 20 Mio) déplacées dans `maintenance/logs/203-l10-preuves-recettes` ; espaces, fichiers et
  identifiants **synthétiques** supprimés : **≈ 105 Mio récupérés**.
- Conservés : recettes des lots précédents (`recette-l06` à `recette-l09`, preuves), dossiers `HeadlessEdge*` du
  répertoire temporaire datés des 11 et 12 décembre (provenance non démontrée, 119 Mio), `%TEMP%\pytest-of-*`.
- Fichiers de résultats du benchmark renommés (double extension `.json.json` produite par l'option `--save`).
- Checkout principal : `main` à `0606f28`, seul `reports/20261215-235024/` non suivi, inchangé.

## 12. Campagne finale (L10-L)

- Suite complète sur `81defb9` : **1 408 réussis, 0 échec, 9 ignorés (Windows, Python 3.14.1, 12 min 41 s, journal 197)**. Les 9 ignorés, tous liés à l'environnement :
  - 3 × `test_clean_horizon.py` (151, 166, 174) : PowerShell 7 (`pwsh`) absent du poste ; **exécutés** par la CI
    Windows (étape « Native runtime and cleanup tests », 10 réussis, aucun ignoré) ;
  - 1 × `test_clean_horizon.py:195` : création de liens symboliques interdite sur ce poste (mode développeur
    désactivé) ; exécuté par la même étape CI ;
  - 3 × `test_import_limits.py` (79, 156, 180) : mécanismes Linux (RLIMIT_AS, signal de mort du parent, Job Object
    côté Linux) ; exécutés par la CI Linux ;
  - 2 × `test_job_concurrency.py:412` : verrou POSIX, sous Windows chaque worker a son mutex ; exécutés par la CI
    Linux.
- CI 6/6 verte sur `81defb9` (Linux 3.11 : 1 404 réussis, 13 ignorés ; Windows ; worker 3.11/3.14 ; PowerShell 5.1/7 ; GitGuardian) : lint (`flake8` E9/F63/F7/F82), suite complète Linux (sécurité, files, espaces antérieurs,
  multi-organisation, CSP/CSRF), worker Windows 3.11 et 3.14 avec imports CSV/XLSX/ZIP réels, scripts PowerShell
  5.1 et 7 (29 auto-tests chacun), cycle de vie Windows. Journal 204.
- GitGuardian : contrôle de la PR « pass » sur `81defb9` ; aucune nouvelle détection attribuable au module 03. Les
  **4 incidents historiques** restent distincts, non classifiés et non déclarés résolus (pas d'accès au tableau
  de bord).
- Recettes sur `81defb9`, serveur isolé : HTTP 144/144, Edge L08 60/60, Edge L09 45/45, accessibilité 171/171
  (journaux 198-202).

## 13. Préparation de la fusion (L10-M)

- `main` (`0606f28`) contenu dans la branche ; PR #19 : `MERGEABLE`, `CLEAN`, brouillon ; aucun conflit.
- Périmètre du diff : code d'ingestion (`src/ingestion`, `src/workspace`, `src/serve`), interface, tests, docs ;
  l'essentiel des lignes ajoutées vient du jeu synthétique `tests/performance/mapping_holdout` (graine 41003,
  régénérable par `build_holdout.py`).
- Aucun secret, aucune base SQLite, aucun modèle (`.pkl`), aucune donnée réelle, aucun `.xlsx`/`.zip` dans le diff.
- `vercel.json` = `{"git":{"deploymentEnabled":false}}`, inchangé.
- Tous les commits poussés ; CI verte sur le SHA validé.
- Plan d'intégration, sauvegarde, retour arrière et tests de compatibilité M01/M02 → M03 :
  [PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md](PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md). Aucune migration
  réelle. **Non fusionnée.**

## 14. Documentation (L10-N)

Créés : ce rapport, [RAPPORT_CLOTURE_MODULE_03.md](RAPPORT_CLOTURE_MODULE_03.md),
[PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md](PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md) (installation, mise à
jour, sauvegarde, retour arrière), [SYNTHESE_VALIDATION.md](SYNTHESE_VALIDATION.md),
[REGISTRE_RISQUES.md](REGISTRE_RISQUES.md), [REGISTRE_ING.md](REGISTRE_ING.md),
[TRANSMISSION_MODULE_04.md](TRANSMISSION_MODULE_04.md). Mis à jour : `CLAUDE.md`, plans d'implémentation et de
validation, matrice, décisions (D75-D77), guides utilisateur, rapport de sécurité. README : aucune mention d'état
du module à corriger.
