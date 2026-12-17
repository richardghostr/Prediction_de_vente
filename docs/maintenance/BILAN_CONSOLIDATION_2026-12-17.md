# Bilan de consolidation du socle — 17/12/2026

Mise à jour de `main` avec les modules 01 et 02 stabilisés, avant toute reprise du module 03 (L02 non
autorisé).

## Références

| Élément | Valeur |
|---|---|
| `main` avant | `486b77c` (fusion de la PR #15) |
| `main` après | **`2c80365`** (fusion de la PR #16, commit de fusion, historique préservé) |
| PR #20 WIN-SUITE-01 | `662d10b`, fusionnée dans `refactor/horizon-security` (`8db1c14`) |
| PR #21 littéraux de test | `79d0b54`, fusionnée (`8c5673b`) |
| PR #22 ING-05 | `16d254a`, fusionnée (`58392ec`) |
| PR #16 | `refactor/horizon-security` → `main`, **fusionnée** (`2c80365`) |
| PR #19 (module 03) | brouillon, cible désormais `main`, **non fusionnée** |

## Tests

| Exécution | Résultat |
|---|---|
| Suite complète Windows, `3006a97` (avant) | 360 réussis, **4 échoués** (WIN-SUITE-01), 5 ignorés |
| Suite complète Windows, `58392ec` (= arbre de `main` `2c80365`) | **394 réussis, 0 échoué**, 5 ignorés (369 + 4 WIN + 26 ING-05) |
| GitHub Actions sur `58392ec` (push et PR) | `test` (Linux, Python 3.11), `windows-training`, `windows-import-worker-versions` (3.11, 3.14), `windows-qa-script` : **tous réussis** |

La suite complète couvre les tests de sécurité, d'import, de concurrence, de récupération SQLite et du
pipeline périodique. Les journaux sont dans `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\` (01 à 31).

## GitGuardian

- **PR #16** : le contrôle échoue toujours. Il signale **4 incidents historiques** (43273818, 43318411,
  43329858 et 43318410), qui pointent vers des commits anciens de `tests/unit/test_operator_access.py` et
  `tests/unit/test_security_authorization.py`.
- **Constat, preuves à l'appui** : ce sont des **valeurs de test synthétiques**. Il s'agit d'un littéral
  injecté par `monkeypatch.setenv` et de mots de passe générés par `secrets.token_urlsafe(24)` pour des
  utilisateurs `@example.invalid`. Aucune n'est utilisée hors de `tests/`, aucune révocation n'est
  nécessaire.
- **Traitement** : la PR #21 a retiré de l'arbre les derniers littéraux. L'historique n'est pas réécrit.
- **Non résolu** : les incidents restent à l'état « Triggered » dans GitGuardian. Leur classement (faux
  positif ou identifiant de test) revient au propriétaire, dans le tableau de bord GitGuardian.
- Le succès de GitGuardian sur les PR #19 à #22 signifie seulement que **leurs nouveaux commits** ne
  contiennent pas de secret. Il ne résout pas ces 4 incidents.

## Fusion de la PR #16 : conditions vérifiées

| Condition | Constat |
|---|---|
| Correctifs Windows validés | PR #20 : 0 échec en local, CI verte |
| ING-05 corrigé | PR #22 : 26 tests, dont des pannes à chaque renommage et des `os._exit` |
| Aucune régression inattendue | 394 / 0 / 5 ; les 369 tests de référence sont présents |
| Contrôles requis par GitHub | `main` n'a **aucune protection de branche**, et le ruleset « protection » est **désactivé** : aucun contrôle n'est requis. Tous les jobs CI sont verts |
| Sécurité bloquante | 4 alertes analysées : valeurs de test synthétiques, aucun secret réel, littéraux retirés |
| Aucun déploiement public | `vercel.json` (`git.deploymentEnabled: false`) est inclus dans `main`. Aucun déploiement n'a été créé depuis le 11/12, ni après la fusion |

## Docker

- Recette réelle **non exécutée**.
- Raison : la RAM libre de l'hôte était de 1,1 Gio sur 15,3, alors que `CLAUDE.md` fixe un seuil de 8 Gio.
- État constaté après le nettoyage du propriétaire : 0 image, 0 conteneur, 0 cache de build, 16 volumes
  (1,8 Go). Les volumes appartiennent à d'autres projets ou sont anonymes ; ils n'ont pas été touchés.
- Aucune image construite, aucun conteneur lancé. La consommation après l'intervention est inchangée.

## Risques ouverts

- Les 4 incidents GitGuardian sont à classer par le propriétaire.
- La recette Docker est à rejouer dès que 8 Gio sont libres. Elle doit utiliser une image runtime commune
  pour `app` et `training-worker`.
- ING-05, limites résiduelles (voir `RAPPORT_ING_05.md`) :
  - lecture d'affichage sans verrou pendant la bascule ;
  - étapes web postérieures à `ingest` ;
  - ING-06 sur un import réussi.
- Ouverts du module 02 : SEC-06, SEC-07, DOCKER-66E, TRAIN-2X, GG-04, MODEL-CONFIG, GAIN-NA,
  PASSWORD-RESET.
- `CLAUDE.md` de `main` ne contient pas encore les règles du 17/12 (visibilité GitHub, Docker). Elles
  arriveront avec la PR #19 du module 03.
