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
| Limite hôte | `HORIZON_IMPORT_QUEUE_MAX` tickets actifs (attente + en cours), défaut 20 |
| Limite organisation | `HORIZON_IMPORT_QUEUE_PER_ORG` tickets actifs (défaut 3) ; `HORIZON_IMPORT_RUNNING_PER_ORG` traitements simultanés (défaut 1, ≤ capacité) |
| Attente | bornée par `HORIZON_IMPORT_QUEUE_WAIT_SECONDS` (défaut 120 s) |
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

Un dépôt en attente est déjà reçu dans `upload/_pending` de son espace : il compte dans le quota de stockage
de l'organisation et dans les limites de taille comme avant L08. La file ne crée aucune copie supplémentaire.

## 6. Limites connues

- La file est **locale à l'hôte** (fichiers et verrous du volume des espaces) : plusieurs processus API sur
  le même volume la partagent ; plusieurs hôtes ne sont pas pris en charge (hors périmètre, comme la file
  d'entraînement).
- La position affichée (`position`) est l'ordre d'arrivée parmi les tickets en attente de l'hôte ; l'ordre de
  service réel suit le tourniquet par organisation.
- Un client HTTP qui abandonne pendant l'attente libère son ticket (`cancelled`) ; un client qui abandonne
  pendant le traitement ne l'interrompt pas (publication atomique).
