# Parcours d'import guidé (M03-L09)

Ce document décrit l'architecture du parcours d'import livré en L09 : le service d'ingestion indépendant de
HTTP (ING-23), la machine à états des imports, les routes `/api/spaces/{space}/imports…`, le parcours
utilisateur en dix étapes, l'autorisation d'entraînement liée à une version, la file d'attente vue par
l'utilisateur et la matrice des permissions. Les décisions correspondantes sont D68 à D74
([DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md)).

## 1. Architecture

```mermaid
flowchart LR
  UI["Interface (data.js)"] -->|"/api/spaces/{space}/imports…"| R["Routes HTTP (src/serve/web.py)"]
  R -->|"session : états, révision, verrou par espace"| S["src/ingestion/imports.py"]
  R -->|"file d'imports (ticket)"| Q["src/workspace/import_queue.py"]
  Q --> W["Worker d'import (src/workspace/import_worker.py)"]
  W --> SV["Service d'ingestion (src/ingestion/service.py)"]
  R -. "façades compatibles : upload, assemble, import" .-> SV
  SV --> I["ingest() (src/workspace/ingest.py)"]
  I --> V["Versions publiées (src/workspace/versions.py)"]
  R --> TC["Autorisation d'entraînement (src/workspace/training_consent.py)"]
```

| Module | Rôle | Dépendances interdites |
|---|---|---|
| `src/ingestion/service.py` | lecture, dépôts, mémoire de correspondances, assemblage, contrôle complet et publication d'un dépôt ; erreurs `IngestionError(status_code, detail)` | FastAPI, Starlette, `src.serve` (test `test_service_module_imports_no_http_framework`) |
| `src/workspace/import_worker.py` | exécute une opération (`preview`, `assemble`, `reassemble`, `check`, `import`, `plan`, `fill`, `probe`) dans un processus séparé, sous les limites L08 | FastAPI, Starlette, `src.serve` pour toutes les opérations d'import (test `test_worker_runs_every_import_operation_without_the_http_modules`) ; seule l'opération `fill` (compléter un fichier avec les prévisions) importe `src.serve.service` à la demande — c'est le moteur de prévision, pas la couche HTTP (réserve documentée) |
| `src/ingestion/imports.py` | sessions d'import : états, transitions, révision, verrou par espace, expiration, historique, vues de reprise | FastAPI |
| `src/workspace/training_consent.py` | registre des autorisations d'entraînement par version | FastAPI |
| `src/serve/web.py` | transport : authentification, autorisation, CSRF (middleware), conversion `IngestionError` → `HTTPException`, file d'imports | — |

Les anciennes routes `POST /upload`, `/assemble`, `/import` restent des **façades compatibles** (mêmes
réponses, mêmes codes) jusqu'à la décision de L10 ; elles appellent le même service.

**Aperçu sans publication (`dry_run`).** `ingest(..., dry_run=True)` fait le même calcul que la publication,
sous le même verrou (lecture, normalisation, qualité, delta, choix du mode, application du delta, découpage
apprentissage/validation/test), puis s'arrête avant toute écriture : aucune version, aucun audit, aucun
apprentissage de correspondance, dépôt conservé. Il rend le jeton `plan` (empreinte de l'état vu) qui lie la
publication à cet aperçu.

## 2. Machine à états

```mermaid
stateDiagram-v2
  [*] --> received : dépôt
  received --> profiled : lecture faite
  received --> mapping_pending : information obligatoire absente / question bloquante
  received --> rejected : fichier refusé (format, taille, limites)
  profiled --> mapped : colonnes confirmées
  profiled --> mapping_pending : correspondance refusée
  mapping_pending --> mapped : précision donnée
  mapped --> proposals_ready : contrôles terminés (check)
  proposals_ready --> ready : rien à décider
  proposals_ready --> decisions_pending : mode / qualité / réglages à décider
  decisions_pending --> proposals_ready : décision prise (nouveau check)
  decisions_pending --> mapping_pending : précision de lecture demandée
  ready --> published : confirmation du récapitulatif (plan identique)
  ready --> unchanged : déjà importé, rien ne change
  ready --> mapped : espace modifié depuis l'aperçu (plan_stale)
  ready --> rejected : données refusées
  published --> superseded : import plus récent publié / retour arrière
  received --> abandoned
  profiled --> abandoned
  mapping_pending --> abandoned
  mapped --> abandoned
  proposals_ready --> abandoned
  decisions_pending --> abandoned
  ready --> abandoned : abandon ou expiration (24 h)
  unchanged --> [*]
  rejected --> [*]
  abandoned --> [*]
  superseded --> [*]
```

Règles (toutes vérifiées par le serveur, `src/ingestion/imports.py`) :

- **Transitions autorisées seulement** (`TRANSITIONS`) ; une action n'est possible que dans ses états
  (`ACTIONS`) : `publish` exige `ready`, `check` exige au moins `mapped`. Une étape sautée par un appel direct
  est refusée : 409 `invalid_state`.
- **Liée à l'organisation et à l'espace** : une session d'une autre organisation, ou d'un autre espace, est
  introuvable (404, jamais de fuite d'existence).
- **Double soumission** : chaque action réserve la session (`busy`, liée au ticket de la file) ; une seconde
  action concurrente reçoit 409 `import_busy`. Le client envoie la `revision` vue ; une révision dépassée
  reçoit 409 `import_changed`.
- **Traçabilité** : chaque transition est journalisée (acteur, date, action, code) dans la session et dans
  l'audit de l'espace (`datasets/audit.jsonl`, événement `import_state`).
- **Reprise** : une page rechargée relit `GET /imports` (import ouvert) et `GET /imports/{id}` (vues `upload`
  et `check`) et reprend à la même étape.
- **Erreur ou expiration** : la version publiée n'est jamais touchée ; une erreur temporaire laisse l'état
  inchangé (réessayable) ; après 24 h sans activité, la session passe à `abandoned` (code `expired`).
- Une réservation sans ticket actif expire après 120 s (processus interrompu) : la session redevient utilisable.

## 3. Routes

Toutes les routes exigent une session authentifiée ; les écritures exigent le jeton CSRF (middleware M02).

| Méthode et chemin | Étape | Permission | Codes d'erreur principaux |
|---|---|---|---|
| `POST /api/spaces/{space}/imports` | 1 dépôt et aperçu | écriture | 400, 401, 403, 404, 409 (file pleine), 413, 422 (`no_sales` → `mapping_pending`), 429, 503 |
| `GET /api/spaces/{space}/imports` | historique, import ouvert | lecture | 401, 403, 404 |
| `GET /api/spaces/{space}/imports/{id}` | état + vues de reprise | lecture | 401, 403, 404 |
| `POST …/imports/{id}/assembly` | 2-4 dépôt multi-fichiers : rôles, colonnes, réponses | écriture | 409 `invalid_state`/`import_busy`/`import_changed`/`not_an_assembly`, 422 |
| `POST …/imports/{id}/mapping` | 2-4 correspondance et réponses de lecture | écriture | 409, 422 `invalid_mapping` |
| `POST …/imports/{id}/check` | 5-7 qualité, delta, mode ; **rien n'est publié** | écriture, pas d'entraînement en cours | 409, 422 ; une décision à prendre rend 200 avec `check.status = "decisions_required"` |
| `POST …/imports/{id}/publish` | 8-9 confirmation et publication | écriture, pas d'entraînement en cours | 409 `plan_mismatch`, `plan_stale`, `invalid_state` ; 422 `confirmation_required` |
| `DELETE …/imports/{id}` | abandon | écriture | 404, 409 |
| `POST …/imports/{id}/rollback` | retour à la version d'avant cet import | écriture, pas d'entraînement en cours | 409 `rollback_not_current`, `no_previous_version` ; 422 `confirmation_required` |
| `GET /api/spaces/{space}/training-consent` | 10 statut de l'autorisation | lecture | 401, 403, 404 |
| `POST /api/spaces/{space}/training-consent` | 10 autoriser la version active | entraînement | 409 `dataset_version_changed`, `no_dataset_version`, `consent_unreadable` ; 422 |
| `GET /api/imports/queue` | file d'attente (tickets de mes espaces, compteurs anonymes) | authentifié | 401 |
| `DELETE /api/imports/queue/{ticket}` | annuler un traitement **en attente** | écriture sur l'espace du ticket | 404, 409 |

Les réponses ne contiennent ni chemin interne, ni donnée brute hors aperçu du dépôt, ni secret : les vues
publiques (`imports.public`) ne portent que l'état, son libellé, les actions permises **pour le rôle de
l'appelant** (reflet du serveur), les options choisies, le résultat et les 30 dernières transitions.

## 4. Parcours utilisateur (10 étapes)

| # | Étape | Écran | Ce que le serveur garantit |
|---|---|---|---|
| 1 | Dépôt et aperçu | « Vos fichiers » | limites L08 inchangées ; lecture dans le worker ; session créée |
| 2 | Détection des colonnes | « Vérification » | niveaux en mots (« Forte correspondance »…), jamais de probabilité |
| 3 | Corrections de correspondance | « Vérification » | colonne inexistante, doublon, information inconnue refusés (`invalid_mapping`) |
| 4 | Ambiguïtés (dates, décimales, rôles) | « Vérification » | jamais de réponse silencieuse : `confirmation_required` ramène à la question |
| 5 | Qualité | « Vos réponses » | rapport sans score global ; décisions limitées aux options proposées par le serveur |
| 6 | Décisions | « Vos réponses » / décision | ajout, correction, remplacement : choix explicite, conséquences affichées |
| 7 | Delta | décision / récapitulatif | premier import, nouvelle période, identique (aucune nouvelle version), chevauchement, correction, remplacement |
| 8 | Confirmation | « Récapitulatif » | jeton `plan` : un espace modifié depuis l'aperçu est refusé (`plan_stale`) et un nouvel aperçu est présenté |
| 9 | Rapport de publication | « Validation » | publication atomique ; échec → version précédente intacte |
| 10 | Autorisation d'entraînement | « Validation » / tableau de bord | liée à la version active ; refus serveur sans elle (`training_consent_required`) |

**File d'attente.** Pendant un contrôle ou une publication, l'écran d'attente interroge la file toutes les
2,5 s (arrêt dès que la réponse arrive ou que l'écran change) et affiche l'état réel du ticket : « en file
d'attente », position quand elle est connue, « traitement en cours ». Aucun pourcentage ni temps restant n'est
affiché (aucune mesure fiable). Un traitement en attente peut être annulé ; un traitement en cours ne l'est
pas (la publication reste atomique).

## 5. Autorisation d'entraînement (étape 10)

- Registre `<espace>/training_consent.json` : `{"policy": "required", "grants": [{dataset_version_id,
  organization_id, workspace, actor, at}]}`, écrit atomiquement sous verrou.
- La première publication par le parcours guidé active la politique `required` pour l'espace.
- `POST /train` vérifie l'autorisation **de la version qu'il va entraîner** (épinglée dans la file) ; un
  import publié entre-temps n'hérite pas de l'autorisation (`training_consent_required`).
- **Espaces antérieurs** (aucun registre) : politique `legacy`, l'entraînement reste possible comme avant ;
  aucune autorisation n'est inventée rétroactivement (`granted: null`), aucun réglage n'est réinitialisé. Les
  anciennes routes d'import ne créent pas de registre (compatibilité jusqu'à L10).
- Un registre illisible bloque l'entraînement (409 `consent_unreadable`) : jamais d'autorisation déduite.

## 6. Matrice des permissions

| Action | Admin plateforme non membre | Admin d'organisation | Analyste | Lecteur | Non authentifié | Autre organisation |
|---|---|---|---|---|---|---|
| Voir l'historique des imports | 404 | oui | oui | oui | 401 | 404 |
| Déposer, corriger, contrôler, publier, abandonner | 404 | oui | oui | 403 | 401 | 404 |
| Retour arrière d'un import | 404 | oui | oui | 403 | 401 | 404 |
| Autoriser l'entraînement | 404 | oui | oui | 403 | 401 | 404 |
| Annuler un ticket en attente | 404 | oui (son espace) | oui (son espace) | 403 | 401 | 404 |
| Identifiant d'import forgé ou d'un autre espace | 404 | 404 | 404 | 404 | 401 | 404 |

Tests : `tests/module03/test_m03_l09_api.py::test_role_matrix_isolation_and_csrf_for_every_import_route` et
`test_platform_admin_without_membership_sees_no_import` ; recette HTTP et navigateur (RAPPORT_L09 §10-11).
Un bouton masqué dans l'interface n'est jamais une protection : chaque refus ci-dessus est rendu par le
serveur.

## 7. Réserves connues

- Contrôle puis publication normalisent deux fois le dépôt (coût mesuré dans RAPPORT_L09 §13) : le résultat
  de l'aperçu n'est pas réutilisé tel quel, pour que la publication revérifie sous le verrou l'état réellement
  actif (D70).
- L'opération `fill` du worker charge le moteur de prévision (`src.serve.service`) à la demande.
- Les anciennes routes restent actives (façades) jusqu'à la décision de L10.
