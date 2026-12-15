# CI/CD du projet Horizon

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

- Révision de code testée : `94b0ec1` sur `refactor/horizon-security` (PR #16).
- Les workflows GitHub Actions push [49662789248](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49662789248) et PR [49662800177](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49662800177) sont terminés avec succès : lint, tests Linux/Python 3.11 et `windows-training` réussis dans les deux exécutions.
- Les logs portent une annotation non bloquante : `actions/checkout@v4` et `actions/setup-python@v5` sont forcées sur Node 24 après la dépréciation Node 20; planifier leur mise à jour selon les versions d’actions disponibles.
- Le projet Vercel a été vérifié via son API : `gitProviderOptions.createDeployments` est `disabled` et `disableRepositoryDispatchEvents` est `true`. Après le push, `vercel ls prediction-de-vente` ne montrait que les anciens déploiements en erreur, âgés d’au moins 9 h; aucun déploiement n’a été créé par cette livraison.
- GitGuardian Security Checks reste en échec et séparé de GitHub Actions. L’API GitHub refuse la lecture des alertes (403); le test négatif du commit `6fcf41d` paraît utiliser uniquement des valeurs factices, mais l’alerte exacte ne peut pas être confirmée/classifiée ici. Le propriétaire doit vérifier l’alerte dans le tableau de bord GitGuardian; le contrôle n’a été ni désactivé ni contourné.
- La PR #16 est restée ouverte et non fusionnée. Les résultats antérieurs de `095d993`/`495621…` constituent l’historique de validation précédent.
