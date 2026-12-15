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

- Révision de code : `095d993` sur `refactor/horizon-security`.
- Les workflows GitHub Actions push [49562167754](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49562167754) et PR [49562182705](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49562182705) sont terminés avec succès : jobs Linux, Windows et lint réussis. La recette Windows rapporte 11 tests réussis, 2 avertissements en 50,09 s.
- Après chacun des pushs de code, `vercel list prediction-de-vente` n'affichait que les anciennes Previews en erreur; aucun nouveau déploiement n'a été créé. Les statuts Vercel de Preview n'apparaissent plus dans les contrôles de la PR.
- Le statut GitGuardian Security Checks de la PR reste en échec et est distinct de GitHub Actions; il était déjà en échec avant cette intervention. Il n'a été ni désactivé ni contourné.
- La PR #16 est restée ouverte et non fusionnée.
