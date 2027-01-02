# CI/CD du projet Horizon

## Mise à jour du 2 janvier 2027

- Un job s'ajoute à `ci.yml` depuis M06-L04 : `ui-a11y` (audit automatique d'accessibilité). La CI compte six contrôles,
  tous verts sur `main` `fc2ec51` (run 53259429650).
- Les modules 01 à 06 sont dans `main`. Limites de la chaîne et protection de `main` proposée :
  [audit transversal](audit_transversal/PREPARATION_MODULE_07.md).

## État au 19 décembre 2026

- `ci.yml` (push et PR) : `test` (Linux, Python 3.11, suite complète et lint bloquant
  `flake8 --select=E9,F63,F7,F82`), `windows-training`, `windows-qa-script` (PowerShell 5.1 et 7),
  `windows-import-worker-versions` (3.11 et 3.14).
- `docker-qa.yml` (**nouveau**) : recette Docker isolée sur runner Linux (build au SHA courant, API et worker
  sains, UID 1000, écritures limitées, recette HTTP, limites cgroup, sauvegarde et restauration sur copie,
  redémarrage et persistance). Déclenchement : étiquette `qa-docker` sur une PR ou `workflow_dispatch` ;
  jamais sur chaque push, pour limiter le coût. Preuves : artefact `docker-qa-evidence` (sans identifiants).
- GitGuardian : contrôle de PR, toujours actif. Les 4 incidents historiques de la PR #16 restent distincts de
  toute nouvelle détection ; voir le rapport de consolidation.
- PR #16 (module 02) et #19 (module 03) sont fusionnées. Les sections ci-dessous sont historiques.

## Contrôles GitHub Actions

Le workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) reste actif et distinct du déploiement :

- les pushs sur `main`, `refonte` et `refactor/horizon-security` lancent le lint bloquant et la suite Linux;
- les pull requests vers `main` et `refactor/horizon-security` lancent les mêmes contrôles;
- le job `windows-training` exécute la recette native Windows;
- `workflow_dispatch` permet un lancement manuel des contrôles.

Le job Windows démarre volontairement avec `HORIZON_PERSISTENT_QUEUE=1`. Le script passe un environnement isolé au processus pytest enfant, force le mode historique pour les tests concernés, puis vérifie que l'environnement du processus PowerShell appelant reste inchangé.

## Politique de déploiement Vercel

Le fichier racine [`vercel.json`](../vercel.json) définit :

```json
{
  "git": {
    "deploymentEnabled": false
  }
}
```

Cette configuration versionnée, documentée par Vercel, désactive les déploiements automatiques Git pour toutes les branches. Les mises à jour de branches, y compris celles associées à une pull request, ne doivent donc pas créer de nouvelles Previews ni de déploiements Production. Le workflow GitHub Actions continue indépendamment.

Le lien Git Vercel n'a pas été supprimé : cette règle est limitée aux déploiements déclenchés par Git. Un déploiement manuel futur reste possible par une action explicite, par exemple `vercel --yes` pour une Preview ou `vercel --prod --yes` pour Production. Ne pas lancer ces commandes sans demande explicite.

La configuration ne supprime ni le projet, ni les anciens déploiements, ni les domaines, ni les variables d'environnement. Les anciens déploiements Preview en erreur visibles avant la modification restent dans l'historique.

Référence officielle : [Vercel — Git Configuration](https://vercel.com/docs/project-configuration/git-configuration), section `git.deploymentEnabled` (« Turning off all automatic deployments »).

## Vérification de cette livraison

- Révision de code testée : `aed3c9f40d545da0067f8cd53eeffb13d45cd431` sur `refactor/horizon-security` (PR #16).
- CI du push [49712447501](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49712447501) et CI de la PR [49712455519](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49712455519) terminées avec succès : lint/tests Linux, `windows-training` et imports Windows CPython 3.11/3.14 réussis dans les deux exécutions.
- Les logs portent un avertissement non bloquant : `actions/checkout@v4` et `actions/setup-python@v5` sont forcées sur Node 24 après la dépréciation Node 20; planifier leur mise à jour selon les versions d’actions disponibles.
- Le projet Vercel a été vérifié via son API : `gitProviderOptions.createDeployments` est `disabled` et `disableRepositoryDispatchEvents` est `true`. Aucun déploiement n’a été lancé par cette livraison.
- GitGuardian Security Checks reste en échec et séparé de GitHub Actions. L’API GitHub refuse la lecture des alertes (403); l’alerte exacte ne peut pas être confirmée ni classifiée ici. Aucune hypothèse de faux positif n’est retenue. Le propriétaire doit vérifier l’alerte dans le tableau de bord GitGuardian; le contrôle n’a été ni désactivé ni contourné.
- La PR #16 reste ouverte et non fusionnée. Aucun déploiement ni merge n'a été lancé.
