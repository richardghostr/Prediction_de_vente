# Transmission du module 06 (interface) au module 07 (MLOps et industrialisation)

> **Mise à jour du 02/01/2027.** Le module 06 est dans `main` (`fc2ec51`). Plan M07 proposé, non autorisé :
> [PREPARATION_MODULE_07.md](../audit_transversal/PREPARATION_MODULE_07.md).

Date : 02/01/2027. **Le module 07 n'est pas commencé** et aucun de ses travaux n'est autorisé par ce document. Son
périmètre est celui écrit dans `README_REFONTE.md` §9 et §10 G (registre versionné, supervision, PostgreSQL et stockage
objet à évaluer, déploiement reproductible, environnements, secrets, observabilité, CI/CD, incidents). Ce document ne
l'étend pas ; il liste ce que M06 laisse et ce dont M07 dépend.

## 1. Ce que M06 livre

- Interface complète en JS natif (`src/web/`), sans étape de construction : quatre univers, mode simple et expert,
  thèmes clair et sombre, 320 à 1920 px (`ARCHITECTURE_FRONTEND_CIBLE.md`, `DESIGN_SYSTEM.md`).
- Routes de lecture et d'écriture ajoutées, toutes sous les protections M02 (`AUDIT_SECURITE_ET_COMPATIBILITE.md`).
- Schéma d'identité v2 (table `invitation_revocations`), migration au démarrage (`MIGRATION_IDENTITE_V2.md`).
- Procédure d'intégration répétée sur données synthétiques (`PROCEDURE_INTEGRATION_ET_RESTAURATION.md`).

## 2. Dépendances ouvertes pour M07

| Sujet | État laissé par M06 | Référence |
|---|---|---|
| Exposition publique | bloquée : SEC-06 (charge réelle, flux) et SEC-07 (HTTPS, domaine) ouverts | `docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md` |
| Réinitialisation du mot de passe | console locale seulement (PASSWORD-RESET, UX-26 partiel) | `NOTE_PASSWORD_RESET.md` |
| Migrations de schéma | une migration SQLite additive, sans outil de migration général ; retour arrière = restauration | `MIGRATION_IDENTITE_V2.md` |
| Supervision de l'interface | aucune collecte côté navigateur (erreurs, temps de page) ; mesures faites par des scripts CDP locaux | `BILAN_PERFORMANCES_MODULE_06.md` |
| Cache des lectures | caches mémoire par processus (analyses : 2 entrées ; référentiel ; inventaire) : à revoir si plusieurs processus ou hôtes | `ETUDE_UX59_L10_BIS.md`, `NOTE_OPTIMISATION_M03_UX59.md` |
| Moteurs de navigateur | un seul essayé (Chromium) | `REGISTRE_RISQUES.md` R-M06-3 |
| CI | job `ui-a11y` (audit d'accessibilité rapide) ajouté en M06-L04 ; inchangé depuis | `.github/workflows/ci.yml` |

## 3. Ce qui ne change pas

Verdicts scientifiques : M04 L11 NO GO (7/9), M05 transfert non démontré ; aucune recommandation globale, aucune
validation commerciale, aucun ordre de commande automatique. L'interface affiche ces limites ; M07 ne doit pas les
effacer en industrialisant.
