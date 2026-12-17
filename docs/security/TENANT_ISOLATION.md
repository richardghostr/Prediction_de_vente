# Isolation multi-tenant

## Relations persistées

`users` et `organizations` sont reliés par `memberships(user_id, organization_id, role)`. Chaque workspace possède un binding explicite `workspace_bindings(workspace_slug, organization_id, assigned_by, assigned_at)`. Les noms et slugs ne sont jamais une preuve d’accès. Un user peut avoir plusieurs memberships; un workspace ne peut avoir qu’un binding unique. Les identifiants des artefacts restent dans le workspace historique afin de préserver runs et modèles.

## Contrôle par requête

1. Le middleware authentifie le cookie opaque et place un principal sur `request.state`.
2. La dépendance de la route sélectionne l’action (read/write/train/simulate/export/delete).
3. `authorize_workspace` valide slug sûr, dossier/marker, utilisateur actif, organisation active, membership et rôle.
4. Le handler ne résout le contexte data/service qu’après autorisation; les objets invisibles sont rendus 404.
5. Les identifiants enfants (upload, source, fill, job, config/run) doivent être recherchés sous ce workspace et valider leurs formats/provenances.

Les listes sont construites à partir des bindings visibles. La démo `demo` est une exception explicite : accessible en lecture uniquement par platform admin, non modifiable et non exportable. Elle n’est pas une porte d’accès aux workspaces privés.

## Cache, fichiers et workers

Les caches de service sont indexés par slug workspace globalement unique, invalidés après mutation/suppression; l’autorisation précède leur consultation. Les chemins workspace sont confinés sous `WORKSPACES_DIR` et les symlinks sont refusés aux points de contrôle concernés. Un contrôle de chemin applicatif ne protège pas contre un processus local privilégié ou une mutation directe du filesystem entre vérification et utilisation.

Un job stocke son identité demanderesse, son organisation et son workspace. L’API autorise avant admission; le worker revalide avant exécution et publication. L’accès à un statut/job est autorisé par le workspace, pas par la seule connaissance de `job_id`. Les cookies de session ne sont pas copiés dans le processus worker.

## Migration d’espaces existants

Les anciens workspaces sans binding sont invisibles par défaut, non supprimés et non attribués automatiquement. `src.security.migrate` produit un inventaire; seul un mapping explicite vers une organisation active peut être appliqué après sauvegarde et confirmation. Les conflits de réaffectation exigent l’API admin. Aucune migration réelle du propriétaire n’a été lancée.

## Limites

Isolation logique applicative uniquement : dossiers restent dans un volume partagé, SQLite est mono-hôte, les modèles pickle internes sont exécutés par l’application et l’opérateur système dispose d’un accès supérieur. Pas de RLS ni d’isolation physique par tenant. Déploiement multi-hôte, réseau partagé ou utilisateurs système non fiables requièrent une architecture distincte.

## Vérification de route — 15 décembre 2026

`test_known_cross_tenant_workspace_ids_are_hidden_on_all_resource_routes` crée un workspace B lié à une autre organisation, puis utilise son slug connu contre 26 routes GET/POST/PUT/DELETE de workspace : résumé, suppression, upload/assemblage/import, qualité, exclusions, périodes non fiables, entraînement/job/annulation, dashboard, prévisions/CSV, séries/simulation, performance/tracking, plan, templates et fill/download. Le test vérifie aussi que la liste A n’inclut pas B. Le principal est un platform admin avec membership dans A mais sans membership dans B : la création d’un workspace par ce rôle dans B est explicite et auditée, mais ne lui donne pas le droit de le lire.

`test_action_matrix_isolation_for_every_role_and_action` vérifie les six actions centrales sur un objet B avec platform admin sans membership, org-admin A, analyst A et viewer A; `test_same_tenant_permission_matrix_is_least_privilege` vérifie les permissions correspondantes dans un tenant autorisé. `test_multi_organization_membership_and_disabled_organization` vérifie un même analyst membre de deux organisations, la révocation d’une adhésion et l’organisation désactivée.

Cette preuve couvre les chemins HTTP de la table et la politique centrale, mais n’est pas une matrice indépendante par rôle sur chaque handler, ni un audit exhaustif de tout identifiant enfant interne/cache/fichier arbitraire. Les fichiers, données et modèles sont testés via leurs routes workspace et la frontière reste l’isolation logique décrite ci-dessus.
