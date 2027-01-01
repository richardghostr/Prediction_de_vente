# Inventaire des écritures administratives M02 (M06-L09-SEC finalisation, 01/01/2027)

Périmètre : toutes les fonctions de `src/security/auth.py` qui modifient la base d'identité, et les routes qui les
appellent. Identité et journal d'audit sont dans **la même base SQLite** : la cohérence transactionnelle est donc
possible sans nouvelle architecture. Toutes les transactions d'écriture sont `BEGIN IMMEDIATE` (verrou d'écriture
dès l'ouverture) : deux écritures d'identité ne se chevauchent jamais.

Colonnes : **contrôle** = moment où le droit de l'auteur est vérifié ; **audit** = événement métier attendu ;
**échec d'audit** = comportement si l'événement ne peut pas être écrit ; **restauration** = ce que rétablit une
sauvegarde (voir `MIGRATION_IDENTITE_V2.md` §5).

| Écriture (fonction / route) | Donnée modifiée | Droit requis | Contrôle | Audit | Échec d'audit |
|---|---|---|---|---|---|
| `change_membership` rôle — `PATCH /api/security/organizations/{o}/members/{u}` | `memberships.role`, sessions du membre | administrateur de l'organisation ou de la plateforme | avant **et dans** la transaction (SEC-L09-D) ; dernier administrateur dans la transaction | `membership.role_change` (rôle atteint), même transaction | 503, rien appliqué |
| `change_membership` retrait — `DELETE …/members/{u}` | `memberships`, sessions du membre | idem | idem | `membership.revoke`, même transaction | 503, rien appliqué |
| `create_invitation` — `POST …/invitations` | `invitations` | idem | avant **et dans** la transaction | `membership.invitation_create` (rôle, identifiant public), même transaction | 503, aucune invitation |
| `revoke_invitation` — `POST …/invitations/{id}/revoke` | `invitation_revocations` | idem | avant et dans la transaction (SEC-C) | `membership.invitation_revoke`, même transaction | 503, rien appliqué |
| `accept_invitation` — `POST /api/auth/invitations/accept` | `users` (compte neuf), `memberships`, `invitations.accepted_*` | détenteur du lien valide (et compte invité connecté s'il existe) | dans la transaction (état, révocation, expiration, organisation) | `auth.invitation_accept` (auteur = compte accepté), même transaction | 503, aucun compte, invitation toujours utilisable |
| `assign_workspace` — `POST /api/security/workspaces/{s}/assign` | `workspace_bindings` | administrateur de plateforme | avant (route) ; état dans la transaction | `workspace.assign` (+ `transferred_out`), même transaction (SEC-A) | 503, rien appliqué |
| `create_workspace_binding` — `POST /api/spaces` | `workspace_bindings` | administrateur de l'organisation | avant (route) | `workspace.assign` état `created`, même transaction | 503 ; **le dossier d'espace déjà créé reste non rattaché** (invisible, voir limites) |
| `create_organization` — `POST /api/security/organizations` | `organizations` | administrateur de plateforme | avant (route) **et dans** la transaction | `organization.create`, même transaction | 503, aucune organisation |
| `disable_user` — `POST /api/security/users/{u}/disable` | `users.status`, sessions | administrateur de plateforme | avant (route) **et dans** la transaction | `user.disable`, même transaction | 503, compte actif |
| `change_password` — `POST /api/auth/change-password` | `users.password_hash`, sessions | le titulaire (session + mot de passe actuel) | dans la transaction (compte actif) | `auth.password_change` succès, même transaction ; refus audités après (aucune modification) | 503, ancien mot de passe valable, tentative non comptée |
| `reset_user_password` — console locale `src.security.cli` | `users.password_hash`, sessions | accès console au poste | hors HTTP | `auth.password_reset_console`, même transaction | erreur console, rien appliqué |
| `create_initial_platform_admin` — console | `users`, `platform_admins` | accès console, aucune plateforme configurée | dans la transaction | aucun (installation initiale) | — |
| `create_session` / `revoke_session` / `authenticate_session` | `auth_sessions` | identifiants valides / session | dans la transaction | `auth.login`, `auth.logout` **après** (hors transaction) | 500 journalisé ; la session est déjà ouverte ou fermée |
| `add_membership`, `revoke_user_sessions` | `memberships`, `auth_sessions` | appel interne (fixtures, console) | — | aucun | — |
| Trace de route du middleware (toute requête non sûre authentifiée) | `audit_events` | — | après la réponse | `METHOD /route` | journalisée (`Security audit write failed`), réponse inchangée |

## Garanties obtenues (testées, `tests/unit/test_m06_l09_sec_tx_authz.py`)

- Un droit retiré (rétrogradation, retrait, compte désactivé, organisation désactivée, perte du rôle de plateforme)
  entre le contrôle initial et l'écriture est **vu par l'écriture**, qui est refusée sans aucune modification ni
  événement (paramétré sur les 4 changements × les 2 fonctions).
- Rétrogradation et invitation simultanées : si l'invitation existe, elle a été validée avant la rétrogradation
  (ordre d'insertion du journal) ; sinon elle est refusée (`PermissionDenied`).
- Aucune donnée d'une autre organisation n'est atteinte ni journalisée.
- Chaque écriture du tableau marquée « même transaction » est annulée si son audit échoue (503 par HTTP, réponse
  `no-store`) ; exactement un événement métier par requête réussie, avec l'identifiant de requête.
- Journaux : jamais de mot de passe, de jeton, d'empreinte de jeton ni de lien d'invitation (l'identifiant public
  est dérivé à sens unique de l'empreinte).

## Limites du mécanisme transactionnel

- La garantie porte sur l'instant de la **validation** de la transaction. Une requête de lecture déjà servie avant
  le retrait d'un droit n'est pas rappelée (UX-32 : un onglet est purgé à sa requête suivante).
- Le contrôle « avant » subsiste pour répondre vite (404 / 403) ; seul le contrôle dans la transaction fait foi.
- SQLite sérialise les écritures d'un même fichier. Une future base répartie (plusieurs serveurs, autre moteur)
  demanderait un niveau d'isolation équivalent (sérialisable ou verrou de ligne) : à reprendre avec SEC-06.
- Connexion et déconnexion restent auditées après coup : ce sont des événements d'authentification, pas des
  modifications administratives ; les déplacer demanderait de revoir `create_session` (lot séparé proposé).
- Création d'espace : le dossier est créé avant le rattachement (comportement M02/M03 existant). Si le rattachement
  échoue (503 ou conflit), le dossier reste sans organisation, donc invisible de tous sauf d'un rattachement
  explicite par l'administrateur de plateforme. Lot séparé proposé : création et rattachement en deux phases avec
  nettoyage, qui touche `src/workspace` (hors périmètre).
- La trace de route du middleware reste « au mieux » (journalisée en cas d'échec) : elle double le journal métier
  sans le remplacer.
- Désactiver le dernier administrateur actif d'une organisation reste possible pour l'administrateur de plateforme
  (qui conserve la capacité d'administrer) : comportement M02 inchangé, documenté.
