# Horizon — Passation et reprise avant le module 03

> **État courant consolidé — 19 décembre 2026.** Ce document est conservé comme historique ; ses constats décrivent l'état à sa date. L'état courant de chaque réserve (module 02 compris : image Docker non root `USER 1000:1000`, MODEL-CONFIG résolu par ING-06, PR #16 et #19 fusionnées) est tenu dans [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

Date : 17 décembre 2026. Commit de référence : `3006a979aa54b950819ae0b1f3aaf74d056b75b3`
(`refactor/horizon-security`, PR #16 ouverte vers `main`, non fusionnée). Code applicatif identique à `66e5663`.

Ce document décrit **ce qui est observé dans le code et en exécution**, et non les objectifs. Les objectifs
restent dans [README_REFONTE.md](../README_REFONTE.md). Les détails sont dans `docs/module_03/`.

## 1. Le produit en une page

Horizon est une application de prévision des ventes multi-entreprises :

- **Back-end.** FastAPI (`src/serve/api.py`) et une SPA en JS natif sans build (`src/web/`). Moteur Python :
  pandas, LightGBM, statsmodels.
- **Stockage.**
  - un dossier par espace (`workspaces/<slug>/`) ;
  - une base SQLite d'identité et d'autorisation (`HORIZON_SECURITY_DB`) ;
  - une file SQLite d'entraînement (`workspaces/.training-queue.sqlite`).
- **Organisation et exécution.** Une organisation possède des espaces ; des rôles (`org_admin`, `analyst`,
  `viewer`, administrateur de plateforme) en restreignent l'accès. Les imports et les entraînements
  s'exécutent hors du processus HTTP, dans des processus enfants bornés.

## 2. Architecture réellement observée

```mermaid
flowchart TB
  subgraph Client
    UI["SPA src/web (index.html, assets/js/*, ECharts local)"]
  end
  subgraph API["Processus API — uvicorn src.serve.api:app"]
    MW["src/security/middleware.py — hôtes, CSP, en-têtes, limite de corps ASGI, CSRF / Origin, session"]
    SEC["src/security/api.py — /api/auth/* (login, logout, me, invitations)"]
    ADM["src/security/api.py — /api/security/* (organisations, membres, invitations)"]
    WEB["src/serve/web.py — /api/spaces/... (import, qualité, train, job, prévisions, plan, fill, export)"]
    LEG["src/serve/api.py — /health/live, /health/ready, /model-info, /metrics, /predict (restreints)"]
    SVC["src/serve/service.py — calculs de pages + cache par empreinte d'espace"]
    AUTH["src/security/auth.py — Argon2id, sessions opaques, RBAC objet, quotas, audit"]
  end
  subgraph IMP["Enfant d'import borné (par requête)"]
    IL["src/workspace/import_limits.py — slot hôte unique, Job Object / RLIMIT_AS, 2 Gio, 300 s"]
    IW["src/workspace/import_worker.py — preview / assemble / import / plan / fill"]
    ING["src/workspace/ingest.py · assemble.py · clean.py · colmatch.py"]
  end
  subgraph TRN["Entraînement"]
    Q["src/workspace/queue.py — file SQLite (schéma 5), FIFO, jetons, heartbeat, empreinte d'entrée"]
    DSP["src/workspace/queue_worker.py + dispatcher.py — capacité HORIZON_MAX_WORKERS"]
    JOB["src/workspace/jobs.py — verrou d'espace, sous-processus, annulation, publication"]
    PIPE["src/pipeline.py → data/load → features → models/train → evaluation/report → production"]
  end
  subgraph FS["Fichiers (un dossier par espace)"]
    WS[("workspaces/slug/ : workspace.json, upload/, data/original, data/sources + checksums.json, pipeline.yaml, quality.json, runs/, reports/, fills/, plans")]
    SDB[("SQLite identité")]
    QDB[("SQLite file")]
  end
  UI --> MW --> SEC & ADM & WEB & LEG
  WEB --> AUTH --> SDB
  WEB --> SVC --> WS
  WEB -->|run_import_worker| IL --> IW --> ING --> WS
  WEB -->|enqueue| Q --> QDB
  DSP --> Q
  DSP --> JOB --> PIPE --> WS
  SVC -->|inference/predict.py| WS
```

Points d'entrée :

| Commande | Rôle |
|---|---|
| `uvicorn src.serve.api:app` | API et application web |
| `python -m src.workspace.queue_worker` | worker d'entraînement (mode persistant `HORIZON_PERSISTENT_QUEUE=1`) |
| `python -m src.pipeline` | pipeline CLI sur la configuration globale |
| `python -m src.security.cli bootstrap-platform-admin` / `reset-password` | administration locale |
| `python -m src.workspace.migrate_paths` | migration des chemins (audit, puis application explicite) |

## 3. Acquis du module 01 (entraînement et concurrence)

Vérifiés dans le code ; tests verts dans la suite complète, sauf exceptions Windows (§6) :

- File SQLite persistante mono-hôte (`queue.py`) : états `queued`, `claimed`, `running`, `cancelling`, `done`,
  `failed`, `cancelled`, `interrupted`. Réservation atomique (`BEGIN IMMEDIATE`, WAL, délai d'attente 15 s),
  jeton de réservation, heartbeat, PID, protocole 3, schéma 5, identité de build.
- **Verrou d'espace** (`workspace_operation_lock`) tenu par le worker pendant **tout** le pipeline
  (`jobs.py` l. 777). Les mutations HTTP prennent le même verrou sans attendre, et refusent si un entraînement
  est actif (`web._require_training_idle`, l. 108-127).
- **Empreinte d'entrée** : hachage de `pipeline.yaml` + `data/sources/checksums.json` calculé à la mise en
  file, recomparé avant l'exécution (`jobs.py` l. 783-787). Un changement de données entre-temps fait échouer
  le job au lieu de mélanger les entrées.
- Capacité globale bornée (mutex Windows ou `flock` POSIX), annulation coopérative, publication protégée
  (« trop tard pour annuler » une fois la publication commencée), chemins portables relatifs à l'espace
  (`paths.py`).

**Contraintes pour les imports :**

1. aucun import ne peut modifier un espace pendant un entraînement actif ou en file (409) ;
2. un import qui change les sources invalide les jobs en file (empreinte) ;
3. il n'existe **pas de snapshot immuable des données** (limite reconnue par le document du module 01) :
   c'est le cœur du module 03.

## 4. Acquis du module 02 (sécurité, isolation)

Vérifiés dans le code et par tests (ciblés verts sur ce commit, §6) :

- Identité SQLite (utilisateurs, organisations, memberships, sessions, invitations, tentatives, audit), mots
  de passe Argon2id, sessions opaques avec rotation et expiration, CSRF, limitation des connexions.
- RBAC par action et par objet : chaque route d'espace passe par `auth.authorize_workspace`. Un espace non
  visible renvoie 404, une action interdite 403.
- Limites d'import :
  - corps ASGI et multipart ;
  - 256 Mio par dépôt ;
  - 512 Mio décompressés ;
  - ratio ZIP de 200 ;
  - 10 000 entrées ;
  - 1 M lignes, 200 colonnes, 5 M cellules ;
  - quota de 20 Gio par organisation ;
  - enfant borné à 2 Gio et 300 s.
- CSP appliquée (`script-src 'self'`), en-têtes de sécurité. Compose : `user 1000:1000`, `read_only`,
  `cap_drop: ALL`, `no-new-privileges`, limites CPU / RAM / PIDs.
- Clôture **conditionnelle** pour le développement local uniquement. Restent ouverts :
  - SEC-06 (mémoire et flux) ;
  - SEC-07 (CSP et proxy cibles) ;
  - DOCKER-66E (recette Docker du dernier commit) ;
  - TRAIN-2X ;
  - GG-04 (4 alertes GitGuardian non qualifiées, contrôle en échec sur la PR) ;
  - MODEL-CONFIG ;
  - GAIN-NA ;
  - PASSWORD-RESET.

Le registre complet est dans `docs/security/SECURITY_TEST_REPORT.md`, section « Clôture conditionnelle
locale ».

## 5. Correctif ML récent (`66e5663`)

Gain relatif indisponible lorsque la WAPE de référence est nulle : pas de division par epsilon. Le test
périodique (`test_periodic_cycle_pipeline_generates_report_and_forecast`) et `test_models_eval.py` passent sur
ce commit (Windows / 3.14). L'affichage explicite `n/a` est reporté au module 04.

## 6. État vérifié à la reprise

Voir [module_03/BILAN_TRANSITION_MODULE_02.md](module_03/BILAN_TRANSITION_MODULE_02.md).

- **Ensemble ciblé demandé** : 73 tests réussis, 3 ignorés (propres à Linux), 29 autotests PowerShell,
  diagnostic du worker Windows réussi.
- **Suite complète sous Windows / Python 3.14** : 360 réussis, **4 échoués**, 5 ignorés. Les échecs sont
  antérieurs, relèvent du module 01, et sont pour la plupart des défauts de portabilité des tests. Une
  divergence produit est mineure (outil de migration de chemins).
- **CI** du commit : réussie, y compris la suite complète Linux en Python 3.11.18. GitGuardian reste en échec.
- **Non exécuté** : recette Docker différentielle (mémoire insuffisante), suite hôte Windows en 3.11,
  double entraînement réel.

## 7. Risques résiduels et dépendances

| Risque | Module concerné | Source |
|---|---|---|
| Import non atomique, réimport destructif, cible dépendante du format | M03 (L04, L06, L07) | audit ING-05, 06, 07 |
| Lignée données → modèle insuffisante | M03 (L06), puis M07 | ING-15 |
| Mémoire et flux à l'import (SEC-06) | M03 (L08) contribue ; clôture M02 | ING-16, 17 |
| Définition de la cible (brute / nette), jours absents, statuts de jour | M03 fournit les statuts ; **M04** décide de leur usage | ING-07, 08 |
| Covariables anachroniques (prix catalogue, remplissage arrière) | M03 marque la provenance ; **M04** contrôle la fuite | ING-19 |
| Test « gelé » qui change à chaque import | **M04** (protocole) ; M03 fournit des versions de données | ING-06 |
| `upgrade_config` écrase `models` et `selection` | **M04** ; M03 sépare `settings.yaml` / `pipeline.yaml` | MODEL-CONFIG |
| Stock, commandes, lead time absents du contrat actuel | M03 (champs facultatifs) → **M05** | ING-18 |
| Parcours d'import en 10 étapes | M03 (L09, fonctionnel) → **M06** (refonte graphique) | axe 10 |
| Versions de données, rétention, retour arrière, multi-hôte | M03 (local) → **M07** (registre, PostgreSQL ou stockage objet) | architecture §10 |
| 4 échecs Windows de la suite complète | maintenance **M01** | WIN-SUITE-01 |
| Documentation obsolète (`docs/architecture.md`, DOCKER-ROOT-01) | maintenance documentaire | audit, section « Contradictions » |

## 8. Documents de référence

- Plan directeur : [README_REFONTE.md](../README_REFONTE.md) §5 (module 03)
- Module 01 : [REFONTE_MODULE_ENTRAINEMENT.md](REFONTE_MODULE_ENTRAINEMENT.md)
- Module 02 : [README_MODULE_02_SECURITE.md](README_MODULE_02_SECURITE.md),
  [security/SECURITY_TEST_REPORT.md](security/SECURITY_TEST_REPORT.md),
  [RAPPORT_VALIDATION_MODULE_02.md](RAPPORT_VALIDATION_MODULE_02.md)
- Module 03 :
  - [AUDIT_INGESTION_EXISTANTE.md](module_03/AUDIT_INGESTION_EXISTANTE.md)
  - [ARCHITECTURE_CIBLE.md](module_03/ARCHITECTURE_CIBLE.md)
  - [PLAN_IMPLEMENTATION.md](module_03/PLAN_IMPLEMENTATION.md)
  - [PLAN_VALIDATION.md](module_03/PLAN_VALIDATION.md)
  - [BILAN_TRANSITION_MODULE_02.md](module_03/BILAN_TRANSITION_MODULE_02.md)
- Utilisation : [README.md](../README.md), [run.md](run.md), [entreprise.md](entreprise.md)
