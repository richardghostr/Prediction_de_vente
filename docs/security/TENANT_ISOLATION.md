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
