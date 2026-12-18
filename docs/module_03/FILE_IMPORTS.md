# File d'imports (M03-L08-F, ING-17)

> Statut : livré en L08. Code : `src/workspace/import_queue.py` ; branchement HTTP : `src/serve/web.py`
> (`_admit`, `_admit_async`, `_ticket_scope`, routes `/api/imports/queue`). Tests :
> `tests/module03/test_m03_l08_queue.py`, `tests/module03/test_m03_l08_api.py`,
> `tests/integration/test_import_http_security.py::test_http_import_slot_serializes_concurrent_requests_and_keeps_api_live`.

## 1. Problème résolu (ING-17)

Jusqu'à L07, un verrou unique de l'hôte (`.horizon-import.lock`) protégeait la mémoire : **un** traitement
d'import à la fois. C'était correct pour une machine de 16 Go, mais une demande arrivant pendant un import
recevait immédiatement `409 « Un autre import utilise déjà le budget de ressources de l'hôte »`. Un gros
dépôt d'une organisation bloquait donc toutes les autres, qui devaient réessayer au hasard, sans ordre ni
garantie d'être servies.

L08 garde le **même budget de ressources** (par défaut un traitement lourd à la fois) mais remplace le refus
par une **file bornée, équitable et observable**.

## 2. Fonctionnement

| Élément | Règle |
|---|---|
| Stockage | SQLite (WAL) `.horizon-import-queue.sqlite` dans la racine des espaces ; aucun Redis/RabbitMQ |
| Capacité | `HORIZON_IMPORT_CONCURRENCY` traitements simultanés (défaut **1**, borné 1-4) ; chaque traitement détient un verrou du système d'exploitation par créneau (créneau 0 = verrou historique `.horizon-import.lock`) |
| Limite hôte | `HORIZON_IMPORT_QUEUE_MAX` tickets actifs (attente + en cours), défaut 20, **borné à 24** (chaque attente occupe une requête HTTP ouverte) |
| Budget d'envois en attente | `HORIZON_IMPORT_QUEUE_MAX_BYTES` (défaut 1 Gio, borné 1 Mio-64 Gio) : somme des tailles déclarées des envois en attente sur l'hôte |
| Limite organisation | `HORIZON_IMPORT_QUEUE_PER_ORG` tickets actifs (défaut 3) ; `HORIZON_IMPORT_RUNNING_PER_ORG` traitements simultanés (défaut 1, ≤ capacité) |
| Attente | bornée par `HORIZON_IMPORT_QUEUE_WAIT_SECONDS` (défaut 120 s) ; **asynchrone** pour les routes de dépôt (`upload`, `plan`, `fill`) : chaque vérification passe par le pool de fils le temps d'une transaction SQLite, puis la requête dort (`anyio.sleep`, 0,2 s) sans occuper de fil |
| Prise d'un ticket | atomique (`UPDATE … WHERE id=? AND state='queued'`, nombre de lignes vérifié) : deux processus API ne démarrent jamais le même ticket ni deux traitements au-delà de la capacité |
| États | `queued`, `running`, `succeeded`, `failed`, `cancelled`, `expired` |
| Mesures | `wait_seconds` (attente) et `run_seconds` (traitement) enregistrés séparément |

### Cycle d'une demande

1. **Admission** (avant de lire le corps quand c'est possible) : droits d'écriture sur l'espace vérifiés,
   longueur déclarée contrôlée, ticket créé. File pleine → **429** `import_queue_full`, rien n'est reçu ni
   écrit.
2. **Réception** : le dépôt est reçu pendant que le ticket attend ; un ticket ne devient éligible (`ready`)
   qu'une fois le dépôt reçu, de sorte qu'un envoi lent ne bloque personne.
3. **Tour** : parmi les tickets prêts dont l'organisation n'a pas atteint sa limite de traitements, la file
   sert **l'organisation servie le moins récemment**, puis l'ordre d'arrivée dans l'organisation.
   Une route `import` ou `reassemble` tient déjà le **verrou d'opération de l'espace** (`_require_training_idle`)
   pendant toute son attente : une seconde opération sur le **même espace** reçoit immédiatement **409**
   « Une opération utilise déjà cet espace » au lieu de faire la queue derrière elle-même, et aucune mutation
   par l'API ne peut changer l'espace pendant l'attente.
4. **Démarrage effectif** : les droits sont **revérifiés** (`_authorize_workspace_request(..., "write")`). Un
   utilisateur rétrogradé ou retiré pendant l'attente est refusé ; le ticket est clos `failed`, rien n'est
   traité. La version de départ et les décisions sont revérifiées par l'import lui-même sous le verrou de
   publication (jeton de plan, L07).
5. **Traitement** : le worker isolé habituel (2 Gio, 300 s, Job Object / RLIMIT), avec le créneau déjà
   détenu. Passer par la file ne contourne aucune limite.
6. **Clôture** : `succeeded` si une réponse a été produite (y compris un refus métier 4xx, qui est un
   résultat), `failed` pour une erreur serveur, `expired` si l'attente est dépassée (**503**), `cancelled` si
   l'utilisateur annule pendant l'attente (**409** `import_cancelled` pour la requête annulée).

### Pannes et redémarrage

Chaque ticket est tenu par un verrou de fichier propre au processus qui le porte
(`.horizon-import-tickets/<id>.lock`). Un ticket dont le verrou est libre appartient à un processus mort :
il est clos (`running` → `failed « interrompu »`, `queued` → `expired`) et **jamais relancé** (la requête
HTTP qui le portait n'existe plus). Aucune double exécution n'est donc possible après un redémarrage ; les
verrous orphelins et les répertoires temporaires du créneau sont nettoyés. Les répertoires temporaires sont
nommés par créneau (`worker-<créneau>-…`) : un créneau ne nettoie que les siens, jamais ceux d'un import
concurrent.

## 3. API

| Route | Rôle |
|---|---|
| `GET /api/imports/queue` | tickets des espaces accessibles à l'appelant (organisations dont il est membre) + compteurs **anonymes** de l'hôte (`queued`, `running`) et limites en vigueur |
| `DELETE /api/imports/queue/{id}` | annule un ticket **en attente** ; droit d'écriture sur son espace ; ticket d'une autre organisation → 404 (aucune fuite d'existence) ; ticket déjà en cours → 409 `import_not_cancellable` |

Les routes existantes (`upload`, `assemble`, `import`, `plan`, `fill`) gardent leurs contrats ; seul change le
comportement en cas de concurrence (attente au lieu de 409 immédiat). Un 409 « budget de l'hôte » ne peut plus
apparaître que pour un appel interne qui n'est pas passé par la file.

## 4. Équité et non-famine

Le tourniquet par organisation garantit qu'une organisation ayant N dépôts en attente ne passe qu'une fois
avant chaque autre organisation en attente. Test : `test_two_organizations_are_served_alternately_never_concurrently` (ordre servi
`a1, b1, a2, a3` alors que `a1, a2, a3` sont arrivés avant `b1`, pic de concurrence 1). Les limites par
organisation empêchent un monopole durable de la file elle-même.

## 5. Quotas temporaires

L'attente ne permet pas de dépasser les quotas :

- à l'admission, la **taille déclarée** de l'envoi (`Content-Length`, ou `MAX_UPLOAD` + 16 Mio sans longueur
  déclarée) est **réservée** sur le ticket ;
- la somme des réservations en attente de l'organisation, plus le nouvel envoi, passe par
  `enforce_storage_quota` : dépassement → **413** « Quota de stockage de l'organisation dépassé. », rien n'est
  reçu ;
- la somme des réservations de l'hôte est bornée par `HORIZON_IMPORT_QUEUE_MAX_BYTES` → **429** au-delà ;
- un dépôt reçu est écrit dans `upload/_pending` de son espace et compte ensuite dans le quota comme avant L08.
  La file ne crée aucune copie supplémentaire.

Test : `test_pending_uploads_count_against_the_organization_quota`, `test_pending_deposits_count_against_quota_and_host_budget`.

## 5 bis. Scénarios vérifiés

| Scénario | Résultat attendu | Test |
|---|---|---|
| Une organisation dépose plusieurs imports, puis une seconde | la seconde est servie avant l'arriéré de la première (`a0, b, a1, a2`) | `test_second_organization_is_served_before_the_backlog_of_the_first` |
| Saturation globale | 429 propre pour toute organisation, rien reçu | `test_global_saturation_is_a_clean_429_for_every_organization` |
| Saturation par organisation | 429 pour elle seule | `test_global_and_per_organization_limits_refuse_cleanly` |
| Annulation, expiration | ticket annulé : 409 ; attente dépassée : 503, rien traité | `test_cancel_only_affects_waiting_tickets`, `test_expired_wait_is_a_503_and_nothing_is_processed` |
| Redémarrage brutal pendant un import | ticket clos « interrompu », jamais rejoué | `test_tickets_of_a_dead_process_are_closed_never_rerun` |
| Droits retirés après la mise en file | refus au démarrage, créneau libéré | `test_rights_revoked_while_waiting_refuse_the_import` |
| Version de données changée pendant l'attente | `plan_stale`, rien publié | `test_data_version_changed_while_waiting_makes_the_plan_stale` |
| Deux processus réclament le même ticket | une seule prise ; jamais deux traitements | `test_two_api_processes_never_run_two_imports_at_once` |
| Nettoyage concurrent des fichiers temporaires | jamais le verrou d'un ticket vivant ; chaque créneau ses répertoires | `test_concurrent_orphan_cleanup_never_removes_a_live_ticket_lock`, `test_each_slot_cleans_only_its_own_orphan_directories` |
| Administrateur de la plateforme | ses organisations membres + compteurs anonymes de l'hôte | `test_platform_admin_sees_only_member_organizations_and_host_counters` |
| Ticket d'une autre organisation | 404, aucune fuite d'existence | `test_queue_visibility_and_cancellation_respect_roles_and_tenants` |
| Import et entraînement simultanés | l'entraînement est accepté pendant un import d'un autre espace | `test_training_submission_is_not_blocked_by_a_running_import` |
| Attente et fils de l'API | aucune attente ne garde un fil | `test_async_wait_does_not_hold_api_threads` |

## 6. Limites connues

- La file est **locale à l'hôte** (fichiers et verrous du volume des espaces) : plusieurs processus API sur
  le même volume la partagent ; plusieurs hôtes ne sont pas pris en charge (hors périmètre, comme la file
  d'entraînement).
- La position affichée (`position`) est l'ordre d'arrivée parmi les tickets en attente de l'hôte ; l'ordre de
  service réel suit le tourniquet par organisation.
- Un client HTTP qui abandonne pendant l'attente libère son ticket (`cancelled`) ; un client qui abandonne
  pendant le traitement ne l'interrompt pas (publication atomique).
