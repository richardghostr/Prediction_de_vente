# ADR 0001 — SQLite local pour identité et memberships

- **Statut :** accepté pour la version mono-hôte du module 02.
- **Date :** 15 décembre 2026.

## Contexte

Horizon conserve ses workspaces, modèles et file persistante sur un seul hôte avec SQLite et verrous du système de fichiers. Ajouter une base de service distante n’est pas nécessaire pour délivrer des identités durables et des relations FK à l’échelle actuelle.

## Décision

Stocker users, organizations, memberships, workspace bindings, sessions, invitations, tentatives, audit et training contexts dans une base SQLite dédiée. Base mono-hôte, transactions d’écriture courtes, FK activées, schema versionné, permissions POSIX du fichier 0600. La variable `HORIZON_SECURITY_DB` accepte un chemin absolu; sinon base sous `WORKSPACES_DIR`.

## Alternatives considérées

- **PostgreSQL :** relations et concurrence multi-hôte supérieures; non choisi car cela ajoute provisioning, migration, sauvegarde et configuration sans besoin multi-hôte validé. À réexaminer avant d’ajouter plusieurs API/worker hôtes.
- **Fichiers JSON/YAML :** rejetés pour les sessions, invitations et memberships nécessitant unicité, transactions, révocation et FK.
- **SQLite sans séparation identité :** rejeté pour isoler les sauvegardes et le cycle de vie de la DB métier/queue tout en gardant une exploitation locale.

## Conséquences

- La sécurité dépend aussi des permissions du dossier/volume et de la disponibilité de SQLite.
- Pas de RLS; l’autorisation est appliquée dans chaque route/service.
- Pas de support multi-hôte ou filesystem réseau garanti; sauvegardes/restaurations sont mono-hôte.
- Le choix ne vaut pas validation de production, de performances concurrentes ou de chiffrement au repos.

## Références

`docs/README_MODULE_02_SECURITE.md`, sections 4, 7 et 9; `src/security/auth.py`; SQLite transaction/backup APIs.
