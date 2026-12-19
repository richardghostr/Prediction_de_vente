# Rapport M03-L09 — Parcours d'import guidé, sécurisé et cohérent

Lot autorisé le 18/12/2026, à partir de `dc70afd`. Objectif : transformer les briques L00 à L08 en un parcours
utilisateur complet (dépôt → lecture → décisions → contrôle → récapitulatif → publication → autorisation
d'entraînement), en consolidant sans reconstruire. Architecture détaillée :
[PARCOURS_IMPORT_GUIDE.md](PARCOURS_IMPORT_GUIDE.md) ; décisions D68 à D74
([DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md)) ; traçabilité : [MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md) §2 octies.

## 1. Résumé exécutif

- **ING-23 résolu** : la logique d'import est sortie de `web.py` (`src/ingestion/service.py`) ; le worker d'import
  ne charge plus aucun module HTTP ; les anciennes routes restent des façades aux réponses inchangées.
- **Imports à états côté serveur** (`src/ingestion/imports.py`) : une étape sautée, une double soumission, une
  révision dépassée ou un import d'une autre organisation sont refusés par le serveur ; reprise après
  rechargement ; expiration 24 h ; journal des transitions.
- **Parcours en 5 écrans couvrant les 10 étapes** de la mission, avec un **récapitulatif avant toute
  publication**, calculé par un contrôle complet **sans publication** (`dry_run`) et lié à la publication par un
  jeton.
- **Autorisation d'entraînement par version**, vérifiée par le serveur, jamais transférée, sans rétroactivité.
- **ING-26 et ING-29 résolus.**
- **Constats corrigés dans le lot** : (1) le contrôle acceptait un historique trop court que la publication
  aurait refusé ; (2) le dépôt guidé était plafonné à 2 Mio par le middleware (découvert par le benchmark) ;
  (3) le benchmark laissait des dossiers temporaires (blobs en lecture seule).
- **Coût mesuré** : contrôle préalable = une normalisation de plus ; mémoire, stockage et résultats identiques
  à l'ancien parcours (§13).
- **Restent ouverts** : ING-16 (partiel), SEC-06, SEC-07 (non traités dans ce lot).

## 2. SHA initial et final

| | SHA |
|---|---|
| Initial (fin L08, CI 6/6) | `dc70afd574a45261aa5a3a5d1c27f9037e837591` |
| `main` (inchangé) | `0606f28` |
| Code testé (suite, recettes) | `e20729e` |
| Final L09 | commit de ce rapport (documentation seule) ; CI : §20 |

## 3. Commits poussés (branche `feature/module-03-data-engineering`, PR #19)

| Commit | Contenu |
|---|---|
| `d2796fc` | service d'ingestion sans HTTP, sessions d'import, routes guidées, autorisation, ING-26, ING-29 |
| `2c3dbab` | interface du parcours guidé, récapitulatif, reprise, file d'attente, autorisation ; recettes |
| `f51ca52` | scénario de benchmark `guided` |
| `e56baaa` | limite de taille du dépôt guidé (constat du benchmark) |
| `626f4c9` | tests des limites, contournement de l'autorisation, contrôle sans publication à l'échelle |
| `6e67767` | documentation, rapport, nettoyage des temporaires du benchmark, résultats |
| `e20729e` | la matrice vérifie aussi les tests L09 cités |
| dernier | chiffres finaux de ce rapport |

## 4. Audit de départ (L09-A)

- Parcours L08 : 4 écrans ; publication directe par `POST /import` ; état du parcours uniquement dans le
  navigateur (rechargement = tout recommencer) ; aucune étape vérifiée par le serveur au-delà de la validité du
  corps de requête ; autorisation d'entraînement inexistante.
- `web.py` portait transport, logique d'import et mémoire (ING-23) ; le worker importait le module HTTP.
- Captures « avant » : recette L08 (`Horizon-QA/recette-l08/edge/preuves/01..20-*.png`, interface identique à
  `dc70afd`). Captures « après » : §18.

## 5. Service d'ingestion (L09-B, ING-23, D68)

- 40 blocs déplacés tels quels de `web.py` (extraction par l'arbre syntaxique), `HTTPException` remplacée par
  `IngestionError(status_code, detail)` ; `web.py` garde des façades (mêmes noms) qui convertissent l'erreur.
- Preuves : `test_service_module_imports_no_http_framework` (service, sessions, worker importés sans FastAPI,
  Starlette, `src.serve`) ; `test_worker_runs_every_import_operation_without_the_http_modules` (aperçu,
  assemblage, contrôle, import exécutés dans un processus neuf, aucun module HTTP chargé) ;
  `test_http_facades_keep_the_previous_responses` ; suites L02 à L08 inchangées et vertes.
- Réserve : l'opération `fill` du worker charge le moteur de prévision (`src.serve.service`) à la demande.

## 6. Machine à états (L09-C, D69)

États, transitions, actions et diagramme : PARCOURS_IMPORT_GUIDE §2. Garanties testées
(`test_m03_l09_api.py`) : publication directe d'un import non contrôlé → 409 `invalid_state` ; second clic →
409 ; jeton forgé → 409 `plan_mismatch` ; espace modifié depuis l'aperçu → `plan_stale` puis nouvel aperçu ;
abandon et expiration laissent la version publiée intacte ; chaque transition journalisée (session + audit).

## 7. Routes (L09-D)

Tableau complet (méthode, étape, permission, codes) : PARCOURS_IMPORT_GUIDE §3. File d'imports L08 réutilisée
(`GET`/`DELETE /api/imports/queue`). Anciennes routes inchangées (façades jusqu'à la décision L10).

## 8. Parcours en dix étapes (L09-E, D70, D71)

| Étape | Écran | Preuve |
|---|---|---|
| 1 dépôt, aperçu | Vos fichiers | recette navigateur A, C |
| 2 détection des colonnes (niveaux en mots, pas de probabilité) | Vérification | recette A (« aucun pourcentage ni probabilité ») |
| 3 corrections incompatibles refusées | Vérification | `invalid_mapping` (tests API, recette L08) |
| 4 ambiguïtés jamais tranchées en silence | Vérification | `confirmation_required` (recette L08 « sans réponse à la question de date ») |
| 5 qualité sans score global | Vos réponses | recette F, `test_quality_decision_flow_and_rejection` |
| 6 décisions proposées par le serveur | Vos réponses / décision | recette F et H |
| 7 delta (premier, ajout, identique, correction, remplacement) | décision, récapitulatif | scénario H (API et navigateur) |
| 8 confirmation liée au contrôle | Récapitulatif | jeton `plan`, bouton inactif avant confirmation (recettes) |
| 9 rapport de publication | Validation | recettes A, C, F, H |
| 10 autorisation d'entraînement | Validation, tableau de bord | §9 |

## 9. Autorisation d'entraînement (D72)

| Exigence | Preuve |
|---|---|
| Vérifiée côté serveur | `POST /train` → 409 `training_consent_required` (API et recette A) ; l'interface masquée n'y change rien |
| Liée à la bonne version | autorisation d'une autre version → 409 `dataset_version_changed` ; la file épingle la version entraînée |
| Non contournable par une ancienne route | `test_consent_cannot_be_bypassed_by_old_routes_and_never_rewrites_past_trainings` : import par `/import` sur un espace « required » → nouvelle version non autorisée, entraînement refusé |
| Non transférée à une nouvelle version | `test_training_needs_explicit_consent_bound_to_the_active_version` |
| Sans rétroactivité | même test : entraînement passé intact (empreintes des fichiers), sans version inventée ; registre sans autorisation inventée |
| Espaces antérieurs | `test_legacy_space_keeps_training_without_invented_consent` : politique `legacy`, entraînement inchangé. **Remplacé en L10 (D75)** : autorisation désormais exigée avant le prochain entraînement ; test retiré, voir `test_m03_l10_consent.py` |

## 10. File d'attente vue par l'utilisateur (L09-F, D73)

État réel du ticket (en attente, position si connue, en cours), interrogation toutes les 2,5 s arrêtée dès la
réponse ou un changement d'écran, annulation d'une attente, reprise après rechargement, double clic bloqué.
**Validation partielle** : l'affichage de la position n'a pas été observé en recette navigateur (imports trop
rapides pour qu'une attente apparaisse) ; la file elle-même est couverte par les tests L08.

## 11. Interface (L09-G)

Sans bibliothèque ajoutée ; identité visuelle conservée ; focus placé sur le titre de chaque étape ; boutons
inactifs tant que la confirmation n'est pas cochée ; textes sans identifiant technique. CSP inchangée
(`script-src 'self'`) : aucun script ni gestionnaire en ligne ajouté ; aucune erreur console en recette.
**Non vérifié** : affichage mobile (les recettes tournent en 1366 × 900).

## 12. ING-26 et ING-29 (L09-H, D74)

- ING-26 : plan de promotions illisible → journal, audit (`future_plan_ignored`), note visible ; illisible et
  erreur interne distingués (2 tests).
- ING-29 : ancienne mémoire écrite sous verrou par espace, atomiquement ; interruption sans perte ; 24
  apprentissages concurrents sans perte (un mutant sans verrou échoue : écritures perdues ou `os.replace`
  refusé) ; fichier illisible jamais écrasé ; mémoire SQLite : rien appris par un aperçu, un abandon ou un
  refus ; isolation par organisation (5 tests).

## 13. Performance (L09-K) — ancien parcours et parcours guidé, mêmes données

Benchmark `benchmark_ingestion.py e2e --scenario guided csv --rows 10000 100000 500000 --repeat 3`, arbre figé
`e56baaa`, un seul traitement lourd sur la machine (journal 175, résultats
`tests/performance/results/final_l09_csv_guided.json`). Médianes de 3 exécutions.

| Lignes | Parcours | Total | Dépôt | Correspondance | Contrôle | Publication / import | Worker (RSS) | API (RSS) | Combiné | Temporaire |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 000 | ancien | 2,49 s | 0,98 s | — | — | 1,47 s | 106 Mio | 141 Mio | 256 Mio | 1,6 Mio |
| 10 000 | guidé | 4,31 s | 1,16 s | 0,03 s | 1,39 s | 1,66 s | 105 Mio | 141 Mio | 256 Mio | 1,6 Mio |
| 100 000 | ancien | 9,73 s | 1,98 s | — | — | 7,53 s | 182 Mio | 173 Mio | 347 Mio | 15,0 Mio |
| 100 000 | guidé | 10,26 s | 1,45 s | 0,03 s | 3,23 s | 5,49 s | 183 Mio | 173 Mio | 347 Mio | 15,1 Mio |
| 500 000 | ancien | 23,50 s | 2,34 s | — | — | 18,02 s | 463 Mio | 381 Mio | 689 Mio | 76,0 Mio |
| 500 000 | guidé | 36,08 s | 2,89 s | 0,03 s | 11,35 s | 21,14 s | 463 Mio | 380 Mio | 687 Mio | 76,0 Mio |

- **Attente dans la file** : 4 à 6 ms à chaque étape (machine sans autre import) ; traitement du ticket ≈ durée
  du worker.
- **Identité métier** : empreinte canonique de la version publiée **identique** entre les deux parcours à
  chaque volume (`eaef3c56…`, `57ec06ad…`, `c6e60275…`), stable sur les 3 répétitions ; totaux (lignes, séries,
  quantité) exacts partout (`totals_ok`).
- **Le contrôle ne publie rien** : vérifié à 100 000 et 500 000 lignes (aucune version active après le
  contrôle, journal 176) et par les tests (`dry_run`).
- **Coût du contrôle** : une normalisation complète de plus (+1,4 s à 10 000 lignes, +11,4 s à 500 000) ; pics
  mémoire inchangés (le contrôle et la publication ne s'exécutent jamais en même temps). À 100 000 lignes,
  l'écart est inférieur au bruit (l'ancien parcours a mesuré 5,75 s puis 9,73 s dans deux campagnes du même
  jour, au même code).
- **Non-régression des anciennes routes** par rapport à L08 (`41bbb55`) : 100 000 lignes 6,52 → 5,75 s (première
  campagne) ; 500 000 lignes 22,31 → 20,67 s ; pics worker 203 → 183 Mio et 482 → 463 Mio.
- **Non mesuré** : 1 million de lignes (non forcé sur la machine, consigne), XLSX, ZIP et incrémental par le
  parcours guidé.

## 14. Limites de taille et quotas (constat du benchmark)

Avant `e56baaa`, `POST /api/spaces/{space}/imports` recevait la limite JSON de 2 Mio : tout dépôt guidé de
plus de 2 Mio était refusé. Correction : cette seule route reçoit **la limite de `/upload`, inchangée** ; aucun
plafond relevé. `test_m03_l09_limits.py` (plafond **abaissé** à 3 Mio pour tester les bornes) :

| Cas | Résultat |
|---|---|
| dépôt < 2 Mio | 201 |
| dépôt > 2 Mio, sous le plafond | 201 |
| dépôt exactement au plafond | 201 |
| plafond + 1 octet | 413, import `rejected`, rien gardé |
| plusieurs fichiers (2,3 Mio) / au-delà du plafond (3,4 Mio) | 201 (assemblage, 2 tables) / 413 |
| quota d'organisation dépassé | 413 « Quota de stockage de l'organisation dépassé », rien gardé |
| JSON > 2 Mio sur `mapping`, `assembly`, `check`, `publish`, `rollback`, `training-consent` | 413, import inchangé (état, révision) |
| chemins voisins (`/imports/`, `/imports/{id}`, `/a/b/imports`, `/import`, `/assemble`…) | limite JSON |

## 15. pytest

| | Réussis | Échecs | Ignorés | xfail |
|---|---|---|---|---|
| Fin L08 (`dc70afd`) | 1 347 | 0 | 9 | 0 |
| Avant interface (journal 166) | 1 368 | 0 | 9 | 0 |
| Final L09 (journal 177, puis correction de la matrice) | 1 378 | 0 | 9 | 0 |

Tests L09 : `test_m03_l09_service.py` (13), `test_m03_l09_api.py` (10), `test_m03_l09_limits.py` (8). Aucun
skip ni xfail ajouté ; aucune assertion métier retirée.

## 16. Sécurité (L09-I)

Matrice rôle × route × organisation (PARCOURS_IMPORT_GUIDE §6) testée : lecteur 403 sur chaque écriture,
autre organisation et identifiant forgé 404 (sans fuite d'existence), anonyme 401, administrateur de plateforme
non membre 404, CSRF exigé (dépôt, étapes, abandon), droits revérifiés au démarrage d'un traitement en attente
(mécanisme L08 partagé par toutes les étapes ; pas de test dédié à l'étape `check`). Réponses sans chemin
interne (`workspaces`, `\\`, `_pending/` absents de l'historique). Protections L08 (formules de tableur en
quarantaine, caractères invisibles) inchangées.

## 17. Scénarios (L09-J)

| Scénario de la mission | Couverture |
|---|---|
| CSV, multi-fichiers, ambiguïté de mapping, confirmation nombre/date, quarantaine | recettes navigateur L08 et L09, tests API |
| XLSX | tests L02-L08 et recette HTTP (ancienne route) ; **pas de parcours guidé XLSX dédié** |
| incrémental, correction partielle, remplacement, réimport identique, versions, retour arrière | scénario H (API et navigateur), recette L08 |
| attente dans la file, annulation | tests L08 (file) ; affichage L09 non observé (§10) |
| expiration, échec de publication | `test_abandon_and_expiry_keep_the_published_state`, publication atomique L06 |
| autorisation, entraînement sur la version validée, modèle d'une version antérieure | §9 (aucun entraînement réel lancé : traitement lourd) |
| accès d'une autre organisation | tests API, recettes |
| entreprises A à CL | A, C, F, H par le parcours guidé ; les autres par les suites L02-L08 (anciennes routes) |

## 18. Recettes HTTP et navigateur (Edge headless, port 8017, dossier neuf)

| Recette | Résultat |
|---|---|
| HTTP (scénarios L03-L08) | 109/109 |
| Navigateur L08 (avec contrôle « récapitulatif confirmé ») | 60/60 |
| Navigateur L09 (A, C, F, H, reprise, abandon, rôles) | 45/45 |

Au code final `e20729e` (dossier neuf `recette-l09/run3`, journaux 178 à 180) : **HTTP 109/109, navigateur L08
60/60, navigateur L09 45/45**, aucune erreur JavaScript ni console, aucun profil Edge laissé. Captures « après » : `Horizon-QA/recette-l09/run2/edge-l09/preuves/` (15
captures, texte de chaque écran à côté). Une première exécution dans un dossier déjà utilisé par la recette L09
a donné 106/109 en HTTP : les 3 contrôles supposent une organisation sans mémoire de correspondances, alors que
la recette L09 venait de lui en apprendre (comportement attendu) ; en dossier neuf, 109/109. Les recettes
partagent l'organisation A : l'ordre HTTP puis navigateur est documenté.

## 19. Nettoyage (L09-K)

- 9 profils Edge `horizon-recette-edge-*` : appartenance démontrée (nom = horodatage exact d'un `edge.pid`
  écrit par une recette L04 à L09), aucun processus, aucun lien, preuves stockées ailleurs ; supprimés avec
  l'accord explicite de l'utilisateur : **399,2 Mio**. Les deux scripts de recette suppriment désormais leur
  profil.
- 34 dossiers `horizon-bench-l08-*` créés par le benchmark L09 (22:56 à 23:11, espaces `bench-*` seulement) :
  **200,8 Mio** ; cause corrigée (blobs en lecture seule rendus effaçables).
- **Conservés** (provenance non démontrée) : `horizon-m03-*` (4), `horizon-qa-11939e1617a4`,
  `Horizon-Module02-QA`. Aucune donnée, sauvegarde, organisation ni espace réel touchés.

## 20. GitHub et CI

- Suite complète au code `6e67767` (journal 177) : 1 377 réussis, **1 échec**, 9 ignorés : le test de traçabilité
  ne connaissait pas encore les fichiers de tests L09 cités par la matrice. Corrigé en `e20729e` (liste des
  fichiers complétée, aucune vérification retirée) ; le test passe (7/7) ; suite complète relancée au SHA final.
- CI : verte sur `2c3dbab`, `f51ca52`, `e56baaa`, `626f4c9` ; **rouge sur `6e67767`** (même test de traçabilité,
  run 50399785566), corrigée par `e20729e`. SHA final et résultat de sa CI dans le rapport de clôture.
- PR #19 mise à jour (titre et description L00 à L09), **non fusionnée** ; `main` inchangé.

## 21. Risques résiduels et validations partielles

- Double normalisation (contrôle puis publication) : +50 % de durée à 500 000 lignes ; acceptable aux volumes
  mesurés, à surveiller pour 1 million (non mesuré).
- Anciennes routes encore actives : un espace qui n'utilise que les anciennes routes reste en politique
  `legacy` (entraînement sans autorisation explicite) jusqu'à la décision L10.
- Affichage de la position dans la file, affichage mobile, parcours guidé XLSX / ZIP / incrémental à grande
  échelle : non observés.
- La recette HTTP n'appelle pas les nouvelles routes (couvertes par pytest et la recette navigateur).
- ING-16 partiel, SEC-06 et SEC-07 ouverts.

## 22. Plan de validation L10 (non commencé)

1. **Décision sur les anciennes routes** : mesurer leur usage, puis les retirer ou les rediriger vers le
   parcours guidé ; décider de la politique des espaces `legacy` (demande d'autorisation à la prochaine
   préparation, sans rétroactivité).
2. **Recette guidée élargie** : parcours guidé XLSX, ZIP, multi-fichiers volumineux, incrémental 100 000 et
   500 000 lignes ; 1 million seulement sur une machine disposant de la mémoire nécessaire.
3. **File d'attente** : recette avec deux imports simultanés (position affichée, annulation, droits retirés
   pendant l'attente à l'étape `check`).
4. **Accessibilité et mobile** : navigation clavier complète, lecteur d'écran, largeur 375 px.
5. **Réduire le coût du contrôle** si nécessaire (réutilisation sûre de la table normalisée, sous condition
   d'empreinte et de verrou), avec benchmark avant / après.
6. **Fermer ING-16, SEC-06, SEC-07** avec preuves (lecture XLSX par flux, etc.) ou les reporter explicitement.
7. Recettes complètes (HTTP incluant les routes guidées, navigateur), suite complète, CI, revue de sécurité.

## Verdict

Voir le rapport de clôture (24 points).
