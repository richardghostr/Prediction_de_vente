# Audit de sécurité et de compatibilité — module 06 (M06-L11, §7 et §8)

Date : 02/01/2027. Base comparée : `main` `e77fe93` (M05 intégré). Branche `feature/m06-l10`. Environnement : serveur
QA isolé (127.0.0.1:8061), comptes et données **synthétiques**. Légende : [T] test automatisé exécuté, [O] observé
sur le serveur QA, [L] lecture du code, [D] documenté seulement. SEC-06 et SEC-07 **restent ouverts** : ils interdisent
toujours une exposition publique. Aucun défaut n'est déclaré résolu sans preuve.

## 1. Protections M02 : état

| Protection | État | Preuve |
|---|---|---|
| Authentification par session, cookie `HttpOnly` `SameSite=Lax` | inchangée | [L] `src/security/api.py` ; tests `test_security*` [T] |
| CSRF : jeton lié à la session, en-tête = cookie, requis pour toute méthode non sûre sous `/api/` | inchangée | [L] `middleware.py` ; `test_csrf_required_for_writes` [T] |
| Même origine exigée pour les écritures | inchangée | [L] `middleware.py` (`_origin_is_same_host`) |
| Limites de corps : 2 Mio JSON ; dépôts bornés en flux | inchangée ; dépôt du référentiel ajouté sous la **même** règle que l'inventaire (`a75a3b7`) | [L] `_GUIDED_DEPOSIT` ; `test_m06_l09_bis_catalog_api.py` [T] |
| CSP contraignante (scripts, styles injectés refusés) | inchangée | [O] styles injectés bloqués pendant les captures L11 |
| RBAC objet (`authorize_workspace`) : appartenance + rattachement de l'espace | inchangé | [L] `auth.py:689-711` |
| Révocation d'invitation (SEC-C), limitation du changement de mot de passe (SEC-B), rattachement audité (SEC-A), droits revérifiés dans la transaction (SEC-L09-D/E), dernier administrateur (SEC-E) | ajoutés en L09-SEC, **sans abaisser** l'existant | `RAPPORT_L09_SEC.md` ; 101 tests de sécurité rejoués en L11 [T] |

Rejeu L11 : 12 fichiers de tests de sécurité (`tests/unit/test_security*.py`, `test_m06_l09_sec*.py`,
`test_m06_l09_admin_api.py`) : **101 réussis, 0 échec** [T].

## 2. Rôle d'administrateur de plateforme (droits documentés)

Lecture du code [L] et contrôle HTTP [T] (`tests/e2e/recette_m06_l11_isolation.py`) :

- il **ne voit aucune donnée d'un espace** d'organisation dont il n'est pas membre (404 sur les stocks, refus d'écriture) ;
  il ne voit que l'espace de démonstration intégré (`demo`) en lecture ;
- il administre toute organisation active (membres, invitations, vue d'ensemble : `require_organization_admin`,
  `manageable_organizations`) ;
- l'échec J de `recette_m05_l09.py` (52/53, archivé) venait d'un compte qui cumulait ce rôle **et** l'administration
  de A : ce n'est pas une fuite entre organisations. La recette historique n'est pas modifiée.

## 3. Isolation des organisations et des rôles (§6.1)

`recette_m06_l11_isolation.py` (comptes ajoutés à la base QA synthétique : administrateur ordinaire de A, analyste de
A, lecteur de A existant, administrateur de B existant, plateforme sans appartenance) : **928/928** [T][O]. La commande
`release` rétrograde ensuite l'administrateur ajouté en lecteur : laissé actif, il faisait échouer les recettes L09
qui exigent un seul administrateur actif (B11, C8), constaté sur `8d9d308` et corrigé avant le rejeu sur `7888ae2`.

| Contrôle | Résultat |
|---|---|
| Aucun espace commun entre A et B ; chaque membre voit exactement les espaces de son organisation | OK |
| 6 lectures de stock, export, 5 écritures (réglages, calcul, saisie, retour d'expérience, simulation) sur **chaque** espace de l'autre organisation, dans les deux sens | 404 partout |
| Lecteur : lectures 200, export 403, 5 écritures 403 | OK |
| Analyste et administrateur : lectures 200, export autorisé | OK |
| Administration : l'autre organisation invisible ; analyste et lecteur refusés (403) sur la leur | OK |
| Plateforme sans appartenance : aucun espace listé, aucune donnée de stock, aucune écriture ; vue d'administration disponible | OK (droit documenté §2) |

Recette M05 historique : 52/53 et 42/43 archivées **inchangées** (`RAPPORT_L10_BIS.md` §12) ; preuve complémentaire de
l'autre défaut (stock inconnu non exerçable sur ce jeu) : `tests/integration/test_m06_l11_stock_cases.py` [T] (§6.2 du
rapport L11).

## 4. Sessions, cache arrière / avant (UX-101, §4)

| Situation | Preuve | Résultat |
|---|---|---|
| Expiration, rôle retiré, espace retiré, déconnexion dans un autre onglet, précédent / suivant après purge, retour sur l'onglet, réponse tardive, changement de personne, 403 du lecteur | `recette_m06_l03_session.mjs` rejouée sur le SHA L11 | **16/16** [T][O] |
| Session révoquée **côté serveur** alors que le navigateur garde son cookie | `recette_m06_l11_session.mjs` | aucune donnée à la navigation suivante ; lecture protégée 401 [T] |
| Ancien formulaire (jeton CSRF antérieur à la révocation) | idem | écriture refusée 401 [T] |
| Restauration réelle depuis le cache arrière / avant (Edge 159) | idem | page restaurée (`BackForwardCacheRestore`) ; après déconnexion, la page restaurée est purgée par `pageshow` : aucune donnée [T][O] |

Distinction demandée : un **document conservé** par le navigateur (page de connexion gardée par le cache, C3) n'est
ni un objet métier ni une donnée accessible ; aucune **fuite durable** ni **session obsolète utilisable** n'a été
observée. Le cache arrière / avant n'est pas désactivé. La réserve UX-101 (C3 tel qu'écrit, V-PERF-01c) est maintenue
sans changement de seuil.

## 5. Routes ajoutées depuis `e77fe93`

Toutes sous `/api/`, donc authentifiées ; les méthodes non sûres exigent CSRF et même origine (middleware). READ =
appartenance à l'organisation de l'espace (tout rôle) ; WRITE / EXPORT = analyste ou administrateur.

| Route | Méthode | Finalité | Nature | Rôle | Contrôle d'espace | Validations, limites | Tests |
|---|---|---|---|---|---|---|---|
| `/account`, `/account/permissions` | GET | profil et droits de la personne connectée | lecture | connecté | — (soi-même) | aucune donnée d'autrui | `test_m06_l09_admin_api.py` |
| `/admin/organizations/{id}/overview`, `/spaces`, `/invitations`, `/activity` | GET | vues d'administration | lecture | administrateur de l'organisation ou plateforme | `require_organization_admin` | `Cache-Control: no-store` ; aucun lien d'invitation | `test_m06_l09_admin_api.py`, isolation L11 |
| `/spaces/{s}/analytics/sales` | GET | analyses des ventes | lecture | READ | `_ws` + dépendance | paramètres bornés (listes ≤ `MAX_LIST`, 120 car., dimensions connues) | `test_m06_l06_*`, `test_m06_l11_revenue_unpriced.py` |
| `/spaces/{s}/analytics/sales/export.csv` | GET | export de la sélection | lecture | EXPORT | idem | mêmes bornes, `no-store` | `test_export_is_complete_and_equals_the_table` |
| `/spaces/{s}/analytics/views` (+ `/{id}`) | GET, POST, PUT, DELETE | vues enregistrées **personnelles** | écriture personnelle | READ (un lecteur enregistre ses propres vues) | espace + personne + organisation | validation du corps, limites de nombre | `test_saved_views_lifecycle_limits_and_validation` |
| `/spaces/{s}/catalog`, `/compare`, `/history`, `/lookup`, `/product`, `/template.csv` | GET | référentiel produits | lecture | READ | dépendance | pagination, bornes | `test_m06_l09_bis_catalog_api.py` |
| `/spaces/{s}/catalog/export.csv` | GET | export du référentiel | lecture | EXPORT | idem | formules neutralisées, `no-store` | idem |
| `/spaces/{s}/catalog/imports`, `/{uid}/preview`, `/{uid}/publish`, `/versions/{vid}/reactivate` | POST | import et versions du référentiel | écriture | WRITE | idem | dépôt ≤ 64 Mio en flux, jeton d'aperçu, version immuable | idem |
| `/spaces/{s}/data/overview`, `/compare`, `/imports` | GET | centre de données | lecture | READ | `_require_workspace_read` | lecture seule des versions | `test_m06_l08_data_api.py` |
| `/spaces/{s}/forecasts/overview`, `/card`, `/issued` | GET | présentation des prévisions | lecture | READ | idem | — | `test_m06_l07_forecast_api.py`, `test_m06_l07_forecast_view.py` |
| `/spaces/{s}/stores` | GET | recherche de magasins | lecture | READ | idem | bornée | `tests/integration/test_web_api.py`, recettes transversales L09 |

Routes modifiées : `inventory_api.py` (filtres descriptifs par classification, lecture), `service.py` (présentation),
`inventory/views.py` (état du jeu dans la liste et l'export, libellés, L11). Aucune route d'écriture M02 ou M05 n'a
changé de rôle requis.

## 6. Exports, formulaires, journaux, captures

- Exports CSV : neutralisation des formules (M05, référentiel), colonne « État du jeu » ajoutée en L11 (UX-129) sans
  déplacer les colonnes historiques [T].
- Formulaires : aucun champ de mot de passe réaffiché ; invitations : aucun lien publié dans l'interface ni les captures.
- Journaux et captures : comptes `@example.invalid`, mots de passe aléatoires hors dépôt (`creds*.json` du dossier QA) ;
  aucune base SQLite, aucun chemin personnel ni jeton dans la galerie L11 (contrôle au §9 du rapport).

## 7. Migration identité v1 → v2 (données synthétiques)

`tests/unit/test_m06_l09_sec_schema_v2.py` rejoué sur le SHA L11 (inclus dans les 101 tests ci-dessus) [T] :
installation neuve en v2 ; migration v1 → v2 d'une base peuplée sans perte (comptes, organisations, appartenances,
invitations, audit) ; redémarrage et migration répétée idempotents ; interruption pendant la migration → v1 intacte puis
succès ; restauration d'une sauvegarde v1 (les changements postérieurs sont perdus **explicitement**) ; ancienne
application face à une base v2 → refus de démarrer (`schema is newer than this application`). Procédure :
`MIGRATION_IDENTITE_V2.md` et `PROCEDURE_INTEGRATION_ET_RESTAURATION.md`.

## 8. Non-régression des modules précédents (§8)

Fichiers des modules précédents modifiés depuis `e77fe93`, avec justification :

| Fichier | Module | Commits | Justification | Effet sur les calculs |
|---|---|---|---|---|
| `src/security/api.py`, `auth.py` | M02 | L09-SEC (`f59883d`, `ee465b7`, `e61d8c1`, `ffb1173`, `4ef71b6`, `1e97f7f`) | corrections autorisées SEC-A à SEC-E, schéma v2 | aucune protection abaissée |
| `src/security/middleware.py` | M02 | `a75a3b7` | dépôt du référentiel sous la règle des dépôts | limite identique à l'inventaire |
| `src/ingestion/delta.py` | M03 | `b4afe56` (UX-60) | relecture **exacte** des mesures d'une version | quantités relues à l'identique (test `test_ux60_read_sales_exact`) ; aucune version modifiée |
| `src/workspace/display_labels.py` | M03 (nouveau, lecture seule) | `126b8b3` (L11) | libellés d'affichage lus dans `labels.json` | aucun |
| `src/inventory/views.py` | M05 (présentation) | L05, L06, L11 | vues, fraîcheur, état du jeu, libellés | aucun : niveaux A/B/C, quantités et motifs lus tels que publiés |
| `src/inventory/compute_job.py` | M05 | `7f58b87` (L10-K) | `status()` n'écrase plus un calcul terminé | aucun calcul modifié |
| `src/serve/service.py`, `inventory_api.py`, `web.py` | présentation | L02-L10 | lectures de présentation, filtres descriptifs | aucun modèle, seuil ni politique |
| `.github/workflows/ci.yml` | CI | `7b16107` (L04) | job `ui-a11y` **ajouté** (30 lignes), aucun job retiré | — ; non modifié en L11 |

Aucun fichier de `src/forecasting`, `src/models`, `src/features`, `src/evaluation`, `src/data`, `src/inference` ni
`src/pipeline.py` n'a changé depuis `e77fe93` [L] (`git diff --stat e77fe93..HEAD`).

Contrôles par module, exécutés en L11 sur `45c9356` (`PYTHONDONTWRITEBYTECODE=1`, `pytest -o addopts="" -q -rs`) [T] :

| Ensemble | Résultat |
|---|---|
| `tests/module03` (versions, précision des quantités, inconnus, publication atomique, identifiants) | 1 005 réussis |
| `tests/module04` | 551 réussis |
| `tests/module05` (niveaux, décisions, politiques, contraintes, délais, unités, devises, journal, recommandations) | premier passage 531 réussis, **2 échecs** (`test_m05_l11_bis_runner.py` : incident scientifique, campagne concurrente ; sous-processus sous charge) ; les deux seuls : réussis ; fichier : 17/17 ; second passage complet : **533 réussis**. Qualifiés intermittents, non corrigés (fichier et lanceur inchangés depuis `e77fe93`) |
| tests M06 (`tests/unit/test_m06*`, `tests/integration/test_m06*`, dont `test_m06_l11_stale_surfaces.py`, `test_m06_l11_stock_cases.py`) | 258 réussis |
| Recettes M03 (HTTP, navigateur), M04 (HTTP, navigateur), M05 (HTTP, navigateur, graine 60601) | 144/144, 60/60 ; 81/81, 35/35 ; 46/46, 86/86 |
| CI sur `45c9356` (Linux 3.11, Windows 3.11 / 3.14, `ui-a11y`) | 6/6 (run 53247373119) |

Verdicts scientifiques **conservés** : M04 L11 NO GO ; M05 transfert non démontré ; aucune recommandation globale ;
aucune validation commerciale ; aucun ordre automatique. Aucune validation scientifique relancée, aucune graine
consommée rejouée.
