# Horizon — Consolidation finale des modules 01, 02 et 03

Date : 19 décembre 2026. Branche `chore/consolidation-modules-01-03`, PR #26, issue de `main` à `2cdbdeb`
(fusion de la PR #25, après la fusion de la PR #19 en `96243ad`).

Ce document tient **l'état courant consolidé** de chaque réserve. Les rapports antérieurs restent l'historique de
leurs constats ; un bandeau daté renvoie ici. Vocabulaire des preuves : *documenté* (écrit), *implémenté* (code),
*testé* (test automatisé exécuté, commande et résultat cités), *observé* (mesure ou recette exécutée).

**Portée des changements de la consolidation** : tests, CI et documentation. **Aucun code applicatif modifié**,
aucune dépendance ajoutée, aucun Docker local, aucun déploiement, aucune donnée réelle lue ni modifiée.

## 1. Réserves du module 02 : avant / après

Catégories : **Résolue avec preuve**, **Mitigée**, **Non exécutée**, **Non applicable au runtime natif**,
**Reportée**, **Bloquante pour l'exposition publique**.

| Réserve | État au 17/12 | État au 19/12 | Preuve |
|---|---|---|---|
| AUTH-01, INV-01, IMP-UX-01 | corrigées | **Résolue avec preuve** | tests nominatifs de `test_security_authorization.py` ; journal 216 |
| DOCKER-ROOT-01 « pas de directive USER » | P2 ouvert | **Résolue avec preuve** (constat obsolète) | `Dockerfile` l. 52 `USER 1000:1000` ; Compose `user: "1000:1000"` ; contrôle DOCKER-UID en CI Linux (§4) |
| DOCKER-ID-01 identité de build | garde ajoutée, runtime à confirmer | **Résolue avec preuve** (Linux CI) | `HORIZON_BUILD_ID` obligatoire, étiquette OCI `revision` ; IMAGE-01/02 en CI Linux |
| DOCKER-66E Docker sur le dernier SHA | non exécuté | **Résolue avec preuve** sous Linux CI (31 PASS) ; **Non exécutée** sous Docker Desktop Windows | §4, run 50469284185 |
| MODEL-CONFIG `upgrade_config` écrase `models`/`selection` | ouvert | **Résolue avec preuve** (ING-06, L07) | `test_finding_1_upgrade_config_keeps_user_model_and_selection_choices`, `test_c_custom_model_settings_survive_upgrade` ; scénario de retour arrière (réglage 3007 conservé) |
| HOST-311 suite complète Python 3.11 | non prouvée | **Résolue avec preuve** | job CI `test` Linux 3.11 : 1 404 réussis, 13 ignorés sur `81defb9`, `a853c68`, `96243ad` |
| TRAIN-2X deux entraînements simultanés | à confirmer | **Résolue avec preuve** (local, 2 workers) | §5 |
| SEC-06 limites et charge | P1 ouvert | **Mitigée** ; **Bloquante pour l'exposition publique** | §2 |
| SEC-07 CSP, en-têtes, HTTPS | P1 ouvert | **Mitigée** (local) ; **Bloquante pour l'exposition publique** (proxy et domaine cibles absents) | §3 |
| GG-01 / GG-04 incidents GitGuardian | non qualifiés | **Mitigée** (fixtures synthétiques prouvées) ; classement par le propriétaire requis | §7 |
| TEST09 anciennes erreurs `disk I/O` | cause non identifiée | **Mitigée** : non reproduites (suites complètes 0 échec depuis la PR #20) ; cause non établie | — |
| SEC-13 « image exécutée en root » (doublon de DOCKER-ROOT-01) | P2 ouvert | **Résolue avec preuve** | idem DOCKER-ROOT-01 |
| SEC-10 audit non signé, SEC-11 invitations par lien, SEC-12 pas de MFA ni de récupération autonome | P2 acceptés par conception | **Reportées** (évolutions produit, sans correctif rapide) | `SECURITY_TEST_REPORT.md` |
| GAIN-NA | M04 | **Reportée** (module 04) | — |
| PASSWORD-RESET | reporté | **Reportée** | — |

## 2. SEC-06 — limites et charge

Aucun plafond n'a été relevé ; la campagne d'un million de lignes n'a pas été rejouée.

| Volet | Natif Windows (ce poste) | CI Linux | Docker |
|---|---|---|---|
| Tailles de corps, multipart, upload | testé (15 tests nominatifs) | suite complète 3.11 | plafond Compose 256 Mio (configuré) |
| Archives (taille décompressée, entrées, ratio) | testé (30) | idem | 512 Mio / 10 000 entrées (configuré) |
| Lignes, cellules, dépassements | testé (16) | idem | — |
| Quotas d'organisation et temporaire | testé (6 + 6) | idem | 20 Gio / 768 Mio (configuré) |
| Saturation de la file (429), délai du worker, annulation | testé (2, 3, 16) | idem | — |
| Mémoire bornée du worker (Job Object Windows / RLIMIT Linux) | testé (23) ; observé L08 : 1 M lignes, worker 847 Mio | idem (RLIMIT) | cgroup : §4 |
| Refus sans état partiel, nettoyage après échec | testé (34 + 17) | idem | — |
| **Charge HTTP bornée pendant un import** | **observé** (sonde, journal 214) | — | E2E-01 (§4) |

Sonde `tests/performance/http_load_probe.py` (nouvelle), serveur isolé sur 8017, données synthétiques, plafond
d'upload **abaissé** à 16 Mio pour le test de refus :

- import de 200 000 lignes : 200 en 11,49 s ; 6 clients × 30 requêtes GET pendant l'import, 180/180 en 200 ;
  latence médiane 31,2 ms, p95 75,2 ms, max 345,7 ms ;
- refus attendus : sans session 401, lecteur qui accorde une autorisation 403, autre organisation 404,
  fichier au-delà du plafond 413 ;
- aucune version publiée avant l'import, une version après (`no_partial_state` vrai).

Limite : une machine Windows chargée, un seul import. Ce n'est pas une qualification de charge réelle ni du
streaming de bout en bout (ING-16 partiel). **Reste bloquant pour une exposition publique.**

## 3. SEC-07 — CSP, en-têtes, cookies

Observé sur le serveur isolé (journal 215) :

- CSP **appliquée** (aucun en-tête `Report-Only`) : `default-src 'self'; script-src 'self'; style-src 'self';
  style-src-attr 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'self';
  worker-src 'none'; object-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'self'` ;
- `X-Frame-Options: SAMEORIGIN`, `X-Content-Type-Options: nosniff`, `Referrer-Policy:
  strict-origin-when-cross-origin`, `Permissions-Policy` restrictive ; `Cache-Control: no-store` sur l'API ;
- cookies : session `HttpOnly`, `SameSite=Lax`, durée 12 h ; jeton CSRF lisible par le client (double
  soumission) ; sans `Secure` en HTTP local (`HORIZON_COOKIE_SECURE=0`) ;
- mutation sans jeton CSRF : 403 ; déconnexion : 200 puis 401 (révocation de session).

Testé :

- `tests/unit/test_production_security_config.py` (nouveau, 5 réussis). En production (défaut), l'application
  refuse de démarrer sans cookies `Secure` ni hôtes explicites ; un hôte joker est refusé. En mode sécurisé, les
  cookies sont `Secure`, `HttpOnly` et `SameSite=Lax`.
- Recettes navigateur antérieures sans violation CSP : L08 60/60, L09 45/45, accessibilité 171/171. Elles couvrent
  l'authentification, l'administration, les organisations, l'assistant d'import, les graphiques, les formulaires,
  les fenêtres et les téléchargements.

Non exécuté :

- HSTS, COOP/CORP et cookies `Secure` derrière un proxy TLS réel. *Rectificatif (micro-consolidation)* : l'application émet bien
  HSTS (`max-age=63072000`) quand `HORIZON_ENV=production` ; la recette tournait en `development`. COOP et CORP
  `same-origin` sont désormais émis (§11).
- Aucun proxy ni domaine cible n'existe. Aucun proxy de test n'a été monté : ce serait une infrastructure nouvelle.

**Mitigée en local, bloquante pour l'exposition publique.**

## 4. Docker — durcissement et recette Linux CI

Durcissement vérifié dans les fichiers (documenté et implémenté) :

- image `python:3.11-slim`, `USER 1000:1000`, étiquette OCI `revision` ;
- Compose : `user: "1000:1000"`, `read_only`, `cap_drop: ALL`, `no-new-privileges`, tmpfs `/tmp` 1 Gio ;
- limites : app 2 CPU, 3 Gio et 32 PID ; worker 2 CPU, 4 Gio et 32 PID ;
- port publié sur `127.0.0.1` uniquement ; healthchecks `/health/ready` ; `init`.

Recette : workflow `.github/workflows/docker-qa.yml` (nouveau), runner Linux, volumes temporaires, sans secret.
Il réutilise `tests/validate-training-docker.sh`, étendu par ces contrôles :

- WRITE-01 : écritures refusées hors des montages ;
- E2E-01 : recette HTTP sur l'application conteneurisée ;
- LIMITS-* : limites cgroup v2 ;
- RESTORE-01 : sauvegarde, vérification et restauration sur copie ;
- PERSIST-01 : état conservé après redémarrage.

Résultats (artefact `docker-qa-evidence`, conservé localement dans les journaux 217 et 218) :

| Exécution | Commit testé | Bilan | Détail |
|---|---|---|---|
| 1 — run [50468704164](https://github.com/richardghostr/Prediction_de_vente/actions/runs/50468704164) | `4359013` (fusion de PR `dedf740`) | 28 PASS, 1 partiel, 2 échecs, 1 non exécuté | défaut **du script de recette**, pas de l'application : dossier QA sous `/home/runner`, non traversable par l'UID 1000 ; la recette HTTP n'a rien produit, d'où RESTORE-01 sans espace à sauvegarder et SQLITE-01 illisible. Corrigé en `87d2346` (dossier QA sous `/tmp`, relecture SQLite avec l'UID 1000) |
| 2 — run [50469284185](https://github.com/richardghostr/Prediction_de_vente/actions/runs/50469284185) | `87d2346` (fusion de PR `f1b983e`) | **31 PASS, 0 échec, 1 non exécuté** | voir ci-dessous |

Contrôles réussis à la seconde exécution :

- **Image** : build au SHA courant (IMAGE-01) ; étiquette OCI `revision` égale au SHA (IMAGE-02) ; une seule
  image pour l'API et le worker (COMPOSE-01).
- **Démarrage et santé** : API et worker `healthy` ; `/health/live` et `/health/ready` minimaux ; dispatcher
  prêt, file persistante (RUNTIME-01).
- **Utilisateur et écritures** : UID/GID effectifs 1000:1000 dans les deux conteneurs, politique de moindre
  privilège vérifiée. Écritures possibles sur les montages et `/tmp`, refusées sur `/app/src`, `/app/configs`,
  `/` et `/usr/local` (WRITE-01). SQLite en WAL sur les montages.
- **E2E-01 : recette HTTP 144/144** contre les conteneurs : import guidé, autorisation d'entraînement,
  entraînement réel léger, prévisions, multi-organisation, refus et isolation.
- **Limites cgroup v2** effectives :
  - recette QA réglée à 2 Gio de mémoire, 32 PID et 1 CPU par service, et non aux 3 et 4 Gio de Compose ;
  - pic mémoire observé : API 419 Mio, worker 185 Mio.
- **RESTORE-01** : sauvegarde de 13 espaces (649 fichiers, 25 Mio, 3 bases), vérification sans écart, puis
  restauration des 13 espaces dans un dossier neuf du conteneur.
- **Redémarrage et persistance** : redémarrage des deux services, de nouveau `healthy`. État identique avant et
  après (PERSIST-01 : 3 runs, 3 modèles, 18 versions, 13 espaces).
- **Arrêt et intégrité** : arrêt propre du seul projet QA. Intégrité SQLite `ok` sur les 4 bases (SQLITE-01).

Non exécuté : PYTEST-01, la suite complète sur l'hôte du runner (statut « DÉLÉGUÉ » depuis la micro-consolidation, §11). Elle est volontairement omise, car le job `test`
de `ci.yml` la joue sur le même SHA. La conclusion GitHub de la seconde exécution est « failure » (code de sortie 2, statut PARTIEL).
*Rectificatif (micro-consolidation, §11)* : ce PARTIEL avait **deux** causes. La première est PYTEST-01 non exécuté.
La seconde est un défaut de comptabilité du script : il attendait un identifiant générique `CONTAINER-02`, alors
que les contrôles de santé sont enregistrés par service (`CONTAINER-02-app` et `CONTAINER-02-training-worker`,
tous deux PASS). Aucun contrôle Docker n'avait échoué.

**Docker sous Linux (CI) : qualifié sur les points ci-dessus. Docker Desktop Windows : Non exécuté** (aucun Docker
local, conformément à la consigne). L'environnement public cible : inexistant, non qualifié.

Une réussite sous Linux CI **ne qualifie ni Docker Desktop Windows ni un futur environnement public**.

## 5. TRAIN-2X — concurrence réelle

Test `tests/integration/test_training_queue_e2e.py::test_api_to_registry_runs_real_ml_for_two_concurrent_companies` :

- 2 organisations distinctes, autorisation d'entraînement accordée dans chacune ;
- `HORIZON_MAX_WORKERS=2` (plafond par défaut, non relevé) ; soumission synchronisée par une barrière ;
- ML réel sur données synthétiques ;
- le test exige **2 exécutions simultanées du dispatcher et 2 PID de worker distincts en même temps** (pic = 2),
  puis 2 jobs terminés, chacun avec son run `production`, `model_production.pkl` et `metrics_test.json`.

Testé dans la suite complète Windows (1 408 réussis, journal 197), dans la CI Linux 3.11, et à nouveau dans le
journal 216. **Résolue avec preuve** pour le runtime natif et Linux.

## 6. SQLite, sauvegarde et restauration

Testé et observé (rapport d'intégration, journaux 205-212) :

- intégrité `PRAGMA integrity_check`, mode WAL et récupération ;
- contention et transactions de la file (tests M01 et L08) ;
- migration de la file du schéma 5 vers 6 avec conservation des jobs (`test_schema_1_database_is_upgraded_in_place` et
  suivants) ;
- sauvegarde cohérente à froid de l'installation réelle avant M03 : 1 144 fichiers, 2,75 Gio, intégrité vérifiée ;
  son manifeste privé n'est pas publié ;
- restauration dans un dossier neuf, avec conservation des identités, appartenances, espaces, modèles et
  rapports (`test_cold_backup_restore_keeps_synthetic_horizon_state_portable`, scénario de retour arrière
  synthétique).

**Un retour arrière vers M01/M02 exige une sauvegarde compatible**, pas seulement un changement de commit :
l'ancien code refuse la file en schéma 6. Procédure : `docs/module_03/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`.
La sauvegarde `avant-m03-20261219-083701` est préservée.

## 7. GitGuardian

Les 4 incidents historiques viennent de la PR #16. Ils sont toujours à l'état « Triggered » et sont **distincts**
de toute nouvelle détection. Le contrôle passe sur les PR #19, #25 et #26, ce qui signifie seulement que leurs
nouveaux commits ne contiennent pas de secret.

| Incident | Détecteur | Commit | Fichier (ligne) | Qualification |
|---|---|---|---|---|
| 43273818 | Authentication Tuple | `6fcf41d` | `tests/unit/test_operator_access.py` (23) | couple identifiant / mot de passe factice injecté par `monkeypatch.setenv` dans un test du portail opérateur |
| 43318411 | Generic Password | `6e7acdf` | `tests/unit/test_security_authorization.py` (30) | variable `password` issue de `secrets.token_urlsafe(24)` à l'exécution ; utilisateur `@example.invalid` |
| 43329858 | Generic Password | `94b0ec1` | idem (346) | idem |
| 43318410 | Generic Password | `aed3c9f` | idem (110) | idem |

Contrôles effectués sans afficher aucune valeur (script de comptage, valeurs masquées) :

- les littéraux de mot de passe des lignes signalées (valeur par défaut de la fonction d'aide, mot de passe du
  portail) n'apparaissent **nulle part hors de `tests/`**, ni dans `HEAD` ni dans l'historique de `src`,
  `configs`, `Dockerfile`, `docker-compose.yml`, `.github` et `scripts` ;
- ils n'existent plus dans l'arbre courant (retirés par la PR #21) ;
- les autres littéraux des lignes signalées sont un identifiant de rôle et des adresses IPv4 de test.

Conclusion : **fixtures de test synthétiques ; aucune révocation nécessaire**. L'historique n'est pas réécrit et
le contrôle n'est pas désactivé. Le classement dans le tableau de bord revient au propriétaire :

1. Ouvrir le tableau de bord GitGuardian, espace de travail du dépôt, puis chaque incident ci-dessus.
2. Vérifier que le commit et le fichier correspondent au tableau.
3. Clore l'incident avec le motif que GitGuardian propose pour un identifiant de test (« test credential »),
   ou « faux positif » pour les incidents qui pointent la variable générée. Commentaire suggéré : « Fixture de test synthétique, valeur
   absente hors de tests/, retirée de l'arbre par la PR #21, voir RAPPORT_CONSOLIDATION_MODULES_01_02_03.md §7 ».
4. Ne rien classer si le contenu affiché diffère du tableau : me le signaler.

## 8. Revue de sécurité ciblée des fonctionnalités M03

Tests existants exécutés avant toute décision : 457 réussis, 0 échec (journal 216, Windows, Python 3.14.1).
Ils couvrent :

- autorisation, intergiciel, migration et récupération de la sécurité, portail opérateur, sécurité de l'import
  HTTP ;
- les API L06 à L10 : historique, restauration, quarantaine, téléchargements, file d'import, autorisation
  d'entraînement, routes ;
- l'isolation entre entreprises ;
- la nouvelle configuration de production.

Revue des anciennes routes (`upload`, `assemble`, `import`), devenues des façades dépréciées :

- elles exigent l'autorisation `write` ;
- elles passent par le même CSRF global et le même contrôle du consentement à l'entraînement ;
- elles portent l'en-tête `Deprecation`.

Ces points sont testés nominativement : `test_old_routes_keep_the_same_role_rules`,
`test_consent_cannot_be_bypassed_by_old_routes_and_never_rewrites_past_trainings`,
`test_space_fed_only_by_the_old_routes_needs_consent_before_its_next_training`.

**Aucune correction nécessaire ; aucun code modifié.**

## 9. Résultats de validation

| Contrôle | Révision | Résultat | Source |
|---|---|---|---|
| Suite complète Windows, Python 3.14.1 | `63216ac` | **1 413 réussis, 0 échec, 9 ignorés** (13 min 27 s) ; 1 408 + 5 nouveaux tests | journal 219 |
| Tests ciblés sécurité, isolation, M03 L06-L10 | `4359013` (code identique) | 457 réussis, 0 échec | journal 216 |
| Nouveaux tests de configuration de production | — | 5 réussis | — |
| CI `ci.yml` : Linux 3.11 (suite complète et lint), Windows training, worker 3.11 et 3.14, PowerShell 5.1 et 7 | `63216ac` | tous réussis (run 50469935075) ; le job Linux tourne en `-qq`, sans décompte | GitHub |
| GitGuardian (PR #26) | `63216ac` | pass | GitHub |
| Recette Docker Linux CI | `87d2346` | 31 PASS, 1 non exécuté (§4) | run 50469284185 |

Le seul commit postérieur à `63216ac` complète ce rapport (§9 et §10), qu'aucun test ne lit.

Ressources : une seule tâche lourde à la fois ; 3,2 à 3,3 Go de RAM libres avant les campagnes. Le serveur de
sonde (port 8017) est arrêté et ses données synthétiques sont supprimées. Aucun Docker local n'a été lancé.
L'instance Horizon du propriétaire (port 8000) n'a pas été touchée.

## 10. Verdicts

| Verdict | Décision | Motif |
|---|---|---|
| Clôture du module 01 | **GO** | file, verrous, concurrence (TRAIN-2X prouvé avec 2 workers), Windows et Linux verts, Docker Linux CI qualifié |
| Clôture du module 02 pour le développement local | **GO** | autorisation, CSRF, CSP appliquée, cookies, isolation, quotas et limites testés ; image non root vérifiée en conteneur ; réserves restantes propres à l'exposition publique |
| Clôture du module 03 | **GO** (confirmé) | intégré dans `main` ; revue ciblée sans défaut ; ING-16 et ING-24 restent partiels (documentés) |
| Aptitude à l'exposition publique | **NO GO** | SEC-06 (charge réelle, streaming de bout en bout) ; SEC-07 (proxy HTTPS, HSTS et cookies `Secure` sur le domaine cible) ; hôte cible et Docker Desktop non qualifiés ; 4 incidents GitGuardian à classer par le propriétaire |

### Actions laissées au propriétaire

1. Classer les 4 incidents GitGuardian (procédure du §7).
2. Facultatif : recette graphique manuelle (non réalisée, non bloquante).
3. Avant toute exposition publique : choisir l'hôte et le proxy TLS cibles, puis y rejouer SEC-06 et SEC-07 et la
   recette Docker.

### Point de reprise du module 04

Partir de `main` après la fusion de cette PR. Lire `docs/module_03/TRANSMISSION_MODULE_04.md` et
`docs/PASSATION_HORIZON_MODULE_03.md` §7. Sujets ouverts pour M04 : GAIN-NA, avertissement LightGBM `eval_set`.
**Le module 04 n'est pas commencé et n'est pas autorisé.**

## 11. Micro-consolidation du module 02 (19/12/2026, après la PR #26)

- **Recette Docker, code de sortie 2.** Le script distingue désormais trois cas.
  - Un contrôle **délégué** à une autre CI du même SHA reçoit le statut « DÉLÉGUÉ ». Seul PYTEST-01 peut l'être,
    au profit du job `test` de `ci.yml`. Il n'est jamais affiché « VALIDÉ » ; il est listé dans `rapport.md` et
    `rapport.json` (`delegated`), et doit être vérifié dans les checks du même SHA.
  - Un contrôle **non exécuté** ou manquant garde le statut PARTIEL (code 2).
  - Une délégation non autorisée est requalifiée « NON EXÉCUTÉ ».

  - Les contrôles de santé attendus sont ceux de chaque service (`CONTAINER-02-app`,
    `CONTAINER-02-training-worker`), et non un identifiant générique jamais enregistré. Ce défaut de comptabilité
    rendait la recette PARTIELLE à tort (runs 50469284185 et 50495863062).

  Une recette dont tous les contrôles Docker réussissent se termine donc avec le code 0. Test :
  `tests/unit/test_docker_qa_report_status.py`.
- **En-têtes.** `Cross-Origin-Opener-Policy: same-origin` et `Cross-Origin-Resource-Policy: same-origin` sont
  ajoutés. HSTS n'est émis qu'en production ; c'est désormais testé
  (`test_security_headers_isolate_origin_and_hsts_only_in_production`).
- **Revue des P1 et P2.** Aucune autre anomalie ne se corrige simplement sans nouvelle infrastructure. SEC-10,
  SEC-11 et SEC-12 relèvent d'évolutions du produit.

## 12. Checklist avant une future mise en production

1. Choisir l'hôte cible, le domaine et le proxy TLS. Démarrer en `HORIZON_ENV=production` avec
   `HORIZON_COOKIE_SECURE=1` et `HORIZON_ALLOWED_HOSTS` explicite. L'application refuse sinon de démarrer.
2. Sur cet hôte, rejouer la recette Docker (`tests/validate-training-docker.sh`, volumes QA) et la recette HTTP.
   Vérifier derrière le proxy : HSTS, cookies `Secure`, CSP sans violation dans le navigateur.
3. SEC-06 : mesurer une charge réaliste et la mémoire sur l'hôte cible. Décider du streaming de bout en bout
   (ING-16) ou garder les plafonds actuels.
4. Classer les 4 incidents GitGuardian historiques (§7).
5. Sauvegarde : planifier les sauvegardes, puis tester une restauration sur l'hôte cible (procédure
   `docs/module_03/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`).
6. Décider des P2 acceptés (SEC-10 audit, SEC-11 invitations, SEC-12 MFA et récupération) et de la réinitialisation
   de mot de passe.
7. Garder `vercel.json` `deploymentEnabled: false` jusqu'à une décision explicite de déploiement.

## Addendum — module 05 (28/12/2026)

Le module 05 est clos sous conditions, en développement local. Ses réserves propres sont décrites dans
`docs/module_05/RAPPORT_CLOTURE_MODULE_05.md` et `docs/module_05/REGISTRE_RISQUES.md`. Aucune réserve M01 à M03 de
ce rapport n'est levée ni modifiée par M05. SEC-06 et SEC-07 restent bloquants pour toute exposition publique.
