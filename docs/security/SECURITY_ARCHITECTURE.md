# Architecture de sécurité Horizon

## Décision de stockage

Le module identité utilise SQLite local, dans le même modèle mono-hôte que le workspace et la file persistante. Cette décision évite une migration PostgreSQL disproportionnée et n’introduit pas de service externe. La base contient users, organizations, memberships, platform admins, workspace bindings, sessions, invitations, tentatives de connexion, événements d’audit et contextes de jobs. Contraintes FK, unicité d’email insensible à la casse, rôles contraints et transactions `BEGIN IMMEDIATE` protègent l’intégrité locale.

Cette décision n’apporte ni RLS multi-hôte ni isolation contre l’administrateur système. Ne pas déplacer les fichiers SQLite sur un partage réseau non qualifié, ni lancer plusieurs ordonnanceurs indépendants. Voir `adr/0001-sqlite-identity-store.md`.

## Identité et sessions

- Identifiant user UUID, email normalisé, nom d’affichage et statut active/disabled.
- Hachage de mot de passe Argon2id par `pwdlib` (time cost 2, memory cost 19 456 KiB, parallelism 1). Aucun mot de passe par défaut ni inscription publique.
- Sessions opaques issues de `secrets`, hashées SHA-256 en DB, cookie `horizon_session` HttpOnly; cookie CSRF lié à la session. Durée absolue 12 h, inactivité 30 min.
- Login et changement de mot de passe créent une nouvelle session; logout, désactivation, reset et changement de membership invalident les sessions concernées.
- Invitations aléatoires à usage unique, hashées en DB et expirant après 72 h. L’app affiche le bearer link une fois; la livraison sûre au destinataire reste manuelle.

## Autorisation

`auth.authorize_workspace(principal, slug, action)` est la politique centrale. Elle vérifie l’existence contrôlée du workspace, le binding à une organisation active, le statut utilisateur et un membership actif pour l’organisation. Les actions se distinguent : read, write, simulate, export, train, delete. Échec par défaut; réponse 404 pour objet non visible, 403 pour permission insuffisante.

Platform admin peut administrer les organisations via endpoints explicites et audités, mais n’hérite pas de la lecture des workspaces. La démo synthétique est uniquement lisible par ce rôle et non modifiable/exportable. Le rôle n’est jamais fourni par le navigateur.

## Exécution des entraînements

À l’admission, la requête vérifie le rôle train et lie job/user/organisation/workspace. Avant exécution et aux checkpoints, le worker relit l’état du compte, de l’organisation, du membership et du binding. `training_publication_lease` sérialise le dernier contrôle et la révocation avec la frontière de publication. Les verrous, leases, capacité et publication atomique du module 01 restent le mécanisme de concurrence; ils ne sont pas remplacés par un cookie de session dans le worker.

## API et interface

- Public : coquille `/`, assets statiques, favicon, `/health/live`, `/health/ready`, POST `/api/auth/login`, POST `/api/auth/invitations/accept`.
- Les autres chemins `/api/**` et les endpoints historiques `/health`, `/model-info`, `/metrics`, `/predict` nécessitent une session; ces endpoints globaux historiques requièrent en plus platform admin.
- Les mutations authentifiées vérifient CSRF et Origin lorsque fourni. Les réponses API sont `no-store`; body limit ASGI compte les chunks même sans Content-Length.
- L’interface ne persiste pas de jeton en localStorage; elle envoie le cookie et l’en-tête CSRF. Les contrôles côté interface sont UX seulement, le serveur reste l’autorité.

## Stockage et limites

La base SQLite d’identité suit `HORIZON_SECURITY_DB` (chemin absolu) ou, par défaut, `WORKSPACES_DIR/.horizon-security.sqlite`. Les permissions POSIX du fichier DB et des snapshots sont réduites; les permissions Windows/ACL doivent être validées sur l’hôte réel. Pas de chiffrement applicatif au repos. Les caches applicatifs sont adressés par slug workspace globalement unique; l’autorisation précède leur accès.

Les fichiers sont d’abord reçus en chunks disque; les membres ZIP sont extraits via `ZipFile.open()` vers un répertoire temporaire privé et plafonné. XLSX est validé par lecture réelle des entrées ZIP et `openpyxl` lit en mode `read_only`; CSV et feuilles Excel sont ensuite matérialisés en DataFrames (les lignes Excel sont temporairement collectées). Le pipeline n’est donc **pas** du streaming de bout en bout. Limites par dépôt : 256 Mio upload, 512 Mio décompressés, 10 000 entrées, profondeur ZIP maximale 2, ratio maximal 200, 64 feuilles, 1 000 000 lignes, 200 colonnes, 5 000 000 cellules et 16 384 caractères par cellule; extraction temporaire 768 Mio. Les limites d’entrée ne sont pas des mesures mémoire.

Assemblage/import, aperçu, plan et fill s’exécutent dans un sous-processus : 2 Gio par défaut (512 Mio–8 Gio configurable), timeout mural 300 s (10–3 600 s), slot non bloquant unique par volume `WORKSPACES_DIR`. Linux applique `RLIMIT_AS` et `RLIMIT_CPU`; le descripteur flock est transmis au worker pour garder le slot si son parent meurt. Windows applique le Job Object mémoire au processus suspendu avant de le reprendre, avec kill-on-close; le slot reste détenu par le parent et le Job Object termine le worker si le parent disparaît. Les répertoires temporaires sont supprimés après fin/erreur et les orphelins sont purgés à l’import suivant. Compose configure le conteneur API à 3 Gio/2 CPU et le worker d’entraînement à 4 Gio/2 CPU; runtime Compose/cgroups non vérifiés ici.

La CSP est maintenant appliquée par `Content-Security-Policy` : `default-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self'; worker-src 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'self'`. Elle bloque scripts inline, handlers, `eval`, blocs `<style>` inline et origines externes; `style-src-attr 'unsafe-inline'` autorise uniquement les attributs de style utilisés par les vues et les tooltips ECharts. Le test navigateur doit encore confirmer les parcours authentifiés et le blocage effectif d’une ressource non autorisée. SEC-06 et SEC-07 ne sont pas déclarés clos avant ces validations et la validation de l’exploitation réelle.
