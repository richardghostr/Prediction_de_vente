# Matrice d’autorisations Horizon

Refus par défaut. Les rôles d’organisation proviennent uniquement d’un membership actif chargé depuis SQLite. Un platform admin n’est pas un membership implicite dans chaque organisation.

| Opération | Platform admin | Org admin | Analyst | Viewer |
|---|---|---|---|---|
| Créer une organisation | Oui | Non | Non | Non |
| Administrer membres/invitations | Oui, action explicite | Dans son organisation | Non | Non |
| Créer un workspace | Oui, via sélection explicite d’une organisation active; l’opération est auditée mais ne confère pas de droit de lecture sur le workspace | Son organisation | Non dans la route actuelle | Non |
| Lister/lire workspace, dashboards, prévisions, qualité, performance, tracking, jobs | Demo synthétique seulement par défaut; workspace privé uniquement avec membership | Workspaces visibles de son organisation | Workspaces visibles de son organisation | Workspaces visibles de son organisation |
| Importer/assembler/éditer données, exclusions, périodes non fiables, plans, fill | Pas implicite; membership/action requis | Oui, son organisation | Oui, son organisation | Non |
| Lancer / annuler entraînement | Pas implicite; membership/action train requis | Oui | Oui | Non |
| Simuler | Pas implicite; membership/action requis | Oui | Oui | Non |
| Exporter CSV / télécharger fill | Pas implicite; membership/action export requis | Oui | Oui | Non |
| Supprimer workspace | Pas implicite; membership org_admin requis | Oui, son organisation | Non | Non |
| Lire audit d’organisation | Oui, par endpoint d’administration explicite | Son organisation | Non | Non |
| Définir un rôle | Aucune attribution platform_admin par cette API | Viewer/analyst/org_admin, dans son organisation; ne peut supprimer le dernier org-admin actif | Non | Non |

## Routes

### Authentification

- `POST /api/auth/login` et `POST /api/auth/invitations/accept` sont les seules mutations publiques de l’identité.
- `GET /api/auth/me`, `POST /logout`, `POST /change-password` nécessitent une session; les mutations authentifiées vérifient CSRF.

### Administration

- `/api/security/organizations` (GET/POST), `/organizations/{id}/members`, `/invitations`, `/members/{user_id}`, `/audit` et `/workspaces/{slug}/assign` sont des opérations authentifiées avec contrôle de rôle/tenant dans `src/security/api.py`.
- Les rôles assignables sont `viewer`, `analyst`, `org_admin`. `platform_admin` est créé seulement par bootstrap console, jamais par invitation ou formulaire.

### Ressources workspace

Toutes les routes `/api/spaces/{space}/…` sont protégées par le middleware puis par une dépendance/action objet. Upload/assemble/import, exclusions, événements non fiables, train/cancel, dashboard/forecasts/series, simulate, performance/tracking, plan, fill et téléchargement sont documentés dans `src/serve/web.py`. Les endpoints globaux `/health`, `/model-info`, `/metrics`, `/predict` ne sont pas tenant-scopés : ils sont réservés au platform admin.

La table est un résumé du code présent, pas un contrat de permissions séparé; toute nouvelle route doit ajouter un test de refus, d’accès valide et d’isolation par identifiant secondaire.

## Vérification ciblée — 15 décembre 2026

Le platform admin peut créer un workspace dans une organisation active par une opération explicite qui fixe `organization_id` côté serveur et génère un événement d’audit. Cela ne lui attribue pas de membership : même l’ID du workspace qu’il vient de créer reste invisible à `authorize_workspace` tant qu’il n’a pas d’adhésion explicite. Les tests `test_known_cross_tenant_workspace_ids_are_hidden_on_all_resource_routes`, `test_action_matrix_isolation_for_every_role_and_action` et `test_same_tenant_permission_matrix_is_least_privilege` couvrent les refus inter-tenant par ID connu, les rôles et les six actions centrales; la matrice des routes applicatives et les parcours non énumérés par ces tests restent à maintenir lors de toute évolution.
