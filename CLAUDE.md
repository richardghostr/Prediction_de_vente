# CLAUDE.md — Horizon (Prediction_de_vente)

Guide de reprise pour les sessions Claude Code. Concis par construction : les détails sont dans les documents
cités. **Toujours revérifier sur le code courant** ; ce fichier peut être en retard. Il ne contient aucun
secret et ne doit jamais en contenir.

## Produit

Plateforme de prévision des ventes et d'aide à la décision multi-entreprises (organisations → espaces →
imports → modèles → prévisions → stocks). Utilisateurs non data scientists : chaque décision sur les données
doit être explicable. Plan directeur : `README_REFONTE.md`. Langue de travail : **français**.

## Architecture (vue courte)

- `src/serve/api.py` : application FastAPI ; `src/serve/web.py` : routes `/api/spaces/...` ;
  `src/serve/service.py` : calculs de pages et cache.
- `src/security/` : identité SQLite, Argon2id, sessions, CSRF, RBAC objet, middleware (CSP, limites de corps).
- `src/workspace/` :
  - ingestion : `ingest.py`, `assemble.py`, `clean.py`, `colmatch.py` ;
  - import borné : `import_limits.py`, `import_worker.py` ;
  - file d'entraînement : `queue.py`, `queue_worker.py`, `dispatcher.py`, `jobs.py` ;
  - chemins portables : `paths.py` ;
  - espaces : `store.py`.
- `src/data`, `src/features`, `src/models`, `src/evaluation`, `src/inference` : pipeline ML
  (`src/pipeline.py`).
- `src/forecasting/target.py` (M04-L01) : politique de cible (clé facultative `target` de `pipeline.yaml`),
  appliquée par `load_sales` ; colonne cible = valeur d'apprentissage, `_eval_target` = valeur d'évaluation
  (lue par `backtest`, jamais vue par un modèle) ; effectifs et empreinte dans `run.json` → `target`. JSON des
  runs strict (`src/utils/jsonsafe.py` : `null`, jamais `NaN`). Décisions D-M04-13 à 17. L02 : défaut
  `imputed: exclude`, runs relus avec LEUR politique (vérifiée : version, empreinte), D-M04-18 à 20.
- `src/forecasting/availability.py` (M04-L02) : scénario d'information unique du backtest ET de l'inférence
  (prix reporté ; promotions d'un plan connu à l'origine sinon 0 ; `oracle` = mesure seulement).
  `src/evaluation/protocol.py` : blocs de validation sélection / étalonnage, abstention, `run.json` →
  `protocol`. Métriques du test « sans plan » (`information_scenario`). Décisions D-M04-21 à 24.
- `src/forecasting/profile.py` (M04-L03) : profil de chaque série à l'origine (`statistique` / `qualite` /
  `metier`, classes multidimensionnelles, « indéterminé » + motif), publié par run dans `series_profiles.json`.
  Décrit seulement : aucune sélection de modèle (L07). Seuils conventionnels à requalifier en L07. L03 a aussi
  purgé l'étalonnage, écarté les séries inconnues à l'origine, fixé les versions de plan et refusé les
  variables observées dans `known_future` (D-M04-25 à 31).
- `src/features/contract.py` (M04-L04) : contrat versionné des caractéristiques du modèle global (v2 ; doc générée
  `docs/module_04/CONTRAT_CARACTERISTIQUES.md`). `global_gbm` : modèles sans `feature_version` = v1, recalcul
  identique (fixtures `tests/module04/fixtures`) ; caractéristiques bornées à l'origine pour h = 1 … 90, agrégats par
  série-jour observée, aucun epsilon ; clés composites ambiguës refusées (`src/data/keys.ambiguous_keys`). D-M04-32 à 38.
- `src/forecasting/fallback.py` (M04-L05) : repli explicable (série, même produit dans d'autres magasins, abstention ;
  jamais 0 silencieux ni part des ventes d'un magasin) ; chaque modèle publie `last_fallback` (méthode, source,
  motif). Backtest : abstentions comptées (`attrs["fallback"]`), sélection et test sur la population commune ;
  production : série en abstention retirée et signalée (`model_info`). Baselines k ≥ ⌈h/7⌉ ; ETS ≥ 56 jours
  observés, échecs tracés, processus bornés par la RAM (`src/utils/memory.py`) ; `src/models/lgb_compat.py`
  (`eval_X`) ; Croston/SBA/TSB (`src/models/intermittent.py`) évalués et rejetés, non enregistrés. Catalogue :
  `docs/module_04/CATALOGUE_MODELES.md`. D-M04-39 à 46.
- M04-L06 : réglages d'apprentissage de `global_gbm` (`scaling`, `promo_training`, `early_stopping_rounds`, calendrier)
  publiés dans `describe()["training"]` ; banc `tests/performance/experiment_m04_l06.py` (un processus par
  configuration, graines 42 et 7) ; totaux partiels (`predict.totals_scope`, alerte du tableau de bord). D-M04-47 à 52.
- M04-L07 : `src/forecasting/selection.py` (validité des scores, couverture, population commune des admissibles,
  départage explicable, routage par profil / série scellé, simulation imbriquée `nested`) ; `train.select_model`
  délègue au moteur ; aucune référence privilégiée par défaut. D-M04-53 à 58.
- M04-L08 : `predict.predict_path` (modèles directs en un appel ; modèles à décalages par blocs, prévisions
  réinjectées jamais lues comme observées, `observed_through`), origine commune, `src/forecasting/hierarchy.py`
  (agrégats bottom-up, partiels déclarés, prix inconnu = `null`), `src/evaluation/horizons.py` (tranches, semaines
  complètes, cumul, mois ; `run.json` → `horizons` mesurés), weekly_WAPE sur semaines de 7 jours. Contrat :
  `docs/module_04/CONTRAT_PREVISION.md`. D-M04-60 à 67.
- M04-L09 : `src/models/uncertainty.py` (intervalles centraux 50/80/95 %, bloc d'étalonnage dédié, agrégats étalonnés
  directement, jamais de fourchette tirée du test), `src/forecasting/units.py` (unités et devises tracées). D-M04-68 à 72.
- M04-L10 : `src/serve/explain.py` + `GET /api/spaces/{space}/explain` (fiche explicative lue dans les artefacts du run,
  lecture métier / experte, importance ≠ cause, modèle actif ≠ entraîné, alignement sur la version des données ;
  `docs/module_04/CONTRAT_EXPLICABILITE.md`) ; devise jamais supposée (`service.currency_code`, `ui.money`) ; runner
  de validation finale `tests/validation/runner_m04_l11.py` (préparé, **graines finales scellées**,
  `docs/module_04/PROTOCOLE_L11.md`) ; recettes `tests/e2e/recette_m04_l10.py` et `browser_recette_m04_l10.mjs`
  (API + worker persistant isolés). D-M04-73 à 78.
- `src/web/` : SPA en JS natif, sans étape de build.
- Parcours d'import guidé (M03-L09) : `src/ingestion/service.py` (logique d'import sans HTTP, `IngestionError`),
  `src/ingestion/imports.py` (sessions d'import à états, révision, verrou par espace), routes
  `/api/spaces/{space}/imports…` dans `web.py`, autorisation d'entraînement par version
  (`src/workspace/training_consent.py`, politique unique « required » depuis L10, D75) ; anciennes routes
  `upload`/`assemble`/`import` = façades dépréciées (en-tête `Deprecation`, D76), plus appelées par l'interface.
  Voir `docs/module_03/PARCOURS_IMPORT_GUIDE.md`.
- `src/ingestion/` (M03) : contrat canonique `horizon.sales` (`contract.py`), validation vectorisée
  (`validation.py`), document JSON et JSON Schema (`document.py`, instantané `schemas/`), empreintes (`ids.py`),
  adaptateur de l'existant en lecture seule (`legacy.py`). Lecteur unifié L02 : `reader.py` (dialecte,
  en-têtes, `SourceProfile`, `iter_batches`), `encoding.py` (décodage strict du fichier entier), `profiler.py`,
  `numbers.py` (conventions décimales, `Decimal`, non finis), `dates.py`, `diagnostics.py`. **Toute lecture de
  CSV et de nombres passe par lui** (`web._read_csv`, `assemble.read_csv_path/_num`, `ingest._to_number`,
  `clean.to_number` délèguent) ; retour arrière `HORIZON_INGESTION_READER=legacy`. Sans dépendance FastAPI.
  Références : `docs/module_03/CONTRAT_CANONIQUE.md`, `docs/module_03/LECTURE_ET_PROFILAGE.md`, décisions
  `docs/module_03/DECISIONS_ARCHITECTURE.md` (D19-D24 pour la lecture).
  Qualité L04 : `src/ingestion/quality/` (`report.py` QualityReport JSON strict sans score global, `policy.py`
  politique liée au fichier/mapping/conventions, `quarantine.py` export protégé contre les formules, `rules/`).
  `ingest.normalize` ne prend **aucune décision destructrice d'office** : sans option par défaut, il lève
  `QualityDecisionRequired` (API : 422 `quality_decisions_required`, décisions `quality_decisions` validées
  contre le rapport recalculé par le serveur). Jour absent = `unknown` par défaut ; magasin implicite
  `__single__` ; `day_status` et `price_source` publiés. Références : `docs/module_03/QUALITE_DONNEES.md`,
  `POLITIQUES_TRANSFORMATION.md`, `QUARANTAINE.md`, décisions D33-D38.
  Assemblage L05 : `src/ingestion/assembly/` (`conflicts.py` registre des décisions, `cardinality.py`
  rattachements `m:1` contrôlés, `links.py` rapprochements proposés, `conservation.py` bilan exact par unité et
  devise, `plan.py` AssemblyPlan). `assemble.assemble` ne choisit **jamais** une ligne d'office (recouvrement,
  référentiel en double, stock, prix, promotions → conflit, défaut neutre ou question bloquante), garde les codes
  tels qu'écrits et la provenance `_source`/`_record`. L'import passe par `web._assembly_checked` → `plan.verify`
  (legacy compris) ; publication de `assembly.json`, `assembly_set_aside.csv`, `labels.json` dans ING-05.
  Versionnement L06 : `src/workspace/versions.py` (blobs bruts `raw/<aa>/<sha256>` en lecture seule, versions
  immuables `datasets/<dsv>/`, pointeur unique `datasets/current.json`, audit, lignée, rétention en simulation),
  `dataset_ops.py` (retour arrière, initialisation historique au premier import), `settings.py`
  (`settings.yaml` : exclusions et périodes peu fiables), `backup.py`, `src/serve/stable_reads.py` (lectures
  HTTP cohérentes). Toute publication passe par `ImportTransaction`, qui tient le **verrou de publication par
  espace** (`publish.publication_lock`). La source de vérité est la version pointée ; `data/`, `upload/`,
  rapports et `workspace.json` sont des vues. Un entraînement est épinglé à `dataset_version_id` (file schéma 6,
  `run.json`) ; ne jamais attribuer une version à un run antérieur à L06. Références :
  `docs/module_03/VERSIONNEMENT_ET_LIGNEE.md`, `PUBLICATION_ATOMIQUE.md`, `RETENTION_ET_RESTAURATION.md`, D47-D54.
  Imports incrémentaux L07 : `src/ingestion/delta.py` (delta série × jour, empreintes série × mois), modes
  `auto`/`append`/`correction`/`replace` dans `ingest.ingest` (jamais de remplacement implicite ;
  correction/remplacement avec `confirm` et, par HTTP, le jeton `plan`), identité de version = contenu métier,
  `config_migrations.py` (révision de `pipeline.yaml`, réglages personnalisés capturés ; config illisible =
  409, jamais de défauts), réglages illisibles = 409. Références : `IMPORTS_INCREMENTAUX.md`,
  `IDEMPOTENCE_ET_CORRECTIONS.md`, D55-D63.
  Références : `docs/module_03/ASSEMBLAGE_MULTI_FICHIERS.md`, décisions D39-D46.
  Mapping L03 : `concepts.py` (concepts, vocabulaire FR/EN/ES/DE/PT), `mapping.py` (moteur explicable,
  `validate` côté serveur, `MappingSpec`), `memory.py` (mémoire SQLite par organisation, apprise après
  publication). **Toute correspondance de colonnes passe par lui** (`assemble.propose_columns`,
  `web._propose_for_upload`, `web._import_workspace`) ; niveaux en mots, jamais de probabilité ; une
  confirmation ne lève jamais une règle d'intégrité. Référence : `docs/module_03/MAPPING_ADAPTATIF.md`
  (D25-D31).
- Schéma d'architecture observé : `docs/PASSATION_HORIZON_MODULE_03.md` §2.
  `docs/architecture.md` est **partiellement obsolète** (pas de sécurité ni de file).

## Commandes

Runtime natif Windows, sans Docker : c'est le mode de lancement par défaut depuis la PR #24 (17/12/2026).
Détails dans `docs/DEMARRAGE_LOCAL_WINDOWS.md`.

```powershell
.\horizon-setup.bat                     # venv UNIQUE %LOCALAPPDATA%\Horizon\venv (lock + dev) ; ne réinstalle que si les requirements changent
.\horizon-start.bat [-Light] [-Port N]  # API + worker sur 127.0.0.1 ; -Light = sans le fil de préchauffage (HORIZON_WARMUP=0)
.\horizon-status.bat                    # PID, mémoire, santé, file
.\horizon-stop.bat [-Force]             # n'arrête que les processus Horizon dont la propriété est prouvée ; worker arrêté proprement
.\horizon-clean.bat                     # inventaire seul ; -Mode DryRun | Execute (voir docs/MAINTENANCE_PROJET.md)
$PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
& $PY -m src.security.cli bootstrap-platform-admin                      # premier admin (console locale)
# recette sur données synthétiques : .\horizon-start.bat -WorkspacesDir <dossier temporaire> (jamais workspaces/)
# tests (conftest.py isole WORKSPACES_DIR, HORIZON_SECURITY_DB, PIPELINE_CONFIG dans un dossier temporaire marqué .horizon-owner.json)
& $PY -X utf8 -m pytest -o addopts="" -q -rs tests/unit/test_assemble.py   # sans -o, pytest.ini ajoute -q → -qq sans décompte
& $PY -X utf8 -m pytest -o addopts="" -q -rs tests                         # suite complète (~5 min)
& $PY -X utf8 -m pytest -o addopts="" -q -rxX tests/module03              # socle M03 (~15 s) : XFAIL = défauts connus
& $PY tests/diagnose_windows_import_worker.py
powershell -File tests/validate-training-docker.ps1 -SelfTest                # sans Docker
& $PY -m flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics   # lint bloquant de la CI
```

Règles du runtime natif et de la maintenance (propriétaire, 17/12/2026) :

- **Environnements.** Un seul venv de travail, `%LOCALAPPDATA%\Horizon\venv`. Pas de nouveau venv
  durable : une recette qui exige un autre interpréteur crée un venv temporaire, puis le supprime une fois
  ses rapports archivés. Ne rien installer dans le Python global. Notebooks :
  `pip install -r requirements-notebooks.txt`, hors du dev.
- **Lancement.** Ne jamais lancer le runtime natif et Docker en même temps sur le même `workspaces/`. Ne
  pas rediriger la sortie de `horizon-start.bat` vers un pipe : les serveurs en héritent sous PowerShell
  5.1. Ne laisser aucun processus Horizon actif après une validation.
- **Nettoyage.** Uniquement avec `horizon-clean.bat`, qui exige une preuve d'appartenance : marqueur
  `.horizon-owner.json` hors du dépôt, et aucun fichier suivi par Git dans le dépôt. Ne jamais toucher
  `%TEMP%\pytest-of-<utilisateur>`, les caches globaux (pip, npm, Conda) sans autorisation explicite,
  `archive/`, la sauvegarde `horizon-backup-20261215-134604` ni `reports/20261215-235024/`. Aucune tâche
  planifiée.
- **Nouveaux artefacts temporaires** de QA hors du dépôt (`%TEMP%\horizon-qa-*`) : écrire à leur racine
  `{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}` dans `.horizon-owner.json`.
- **Worktrees.** Les retirer avec `git worktree remove`, puis `git worktree prune`. Jamais de suppression
  manuelle, jamais de `--force` sur des modifications.

Docker : `docker-compose.yml` (services `app`, `training-worker`, profil `training`). La recette isolée est
`tests/validate-training-docker.ps1` (projet Compose unique, volumes temporaires). **Ne la lancer que si au
moins 8 Go de RAM sont libres.**

Règles Docker (propriétaire, 17/12/2026) :

- Le propriétaire a fait un nettoyage Docker général : les anciens conteneurs, images et caches peuvent avoir
  disparu. Avant toute reconstruction, vérifier l'état réel (`docker compose ps`, `docker images`).
- **Préserver les volumes et les données persistantes.** Pas de `down -v`, de `volume rm` ni de `prune`.
- Ne reconstruire que les services Horizon strictement nécessaires. Ne jamais intervenir sur un autre projet
  Docker de la machine, et ne lancer aucun nettoyage Docker global.
- Ne pas laisser Docker tourner après une intervention si aucune recette manuelle n'est prévue : arrêter ses
  propres conteneurs Horizon avec `docker compose stop` ou `down`, sans `-v`.
- Usage raisonnable de la mémoire, du stockage et du cache : pas de `--no-cache` sans raison, pas d'images
  intermédiaires inutiles.
- Garder l'application facile à lancer et à tester : la section Commandes et `docs/run.md` doivent rester à
  jour.

## Environnement et contraintes Windows

- Windows 11, PowerShell 5.1 (pas de `&&`, pas de `?:`), Python 3.14 natif (venv unique `%LOCALAPPDATA%\Horizon\venv`) ; image Docker en 3.11 ; environ
  16 Go de RAM, souvent moins de 2 Go libres.
- **Ne jamais lancer deux jobs lourds en parallèle** (entraînements, suite complète, build Docker) : risque
  d'épuisement mémoire. Vérifier la RAM libre avant.
- **Économie de ressources (propriétaire, 24/12/2026, permanente).** Réutiliser le venv et les fixtures synthétiques ; aucune réinstallation ; pas de Docker local ; jeux réduits d'abord puis montée en charge ; tests ciblés en local, suite complète par la CI ; ne pas répéter une campagne identique ; décisions et résultats dans des documents versionnés ; réponses courtes. Jamais d'abaissement d'exigence scientifique, de protection ou d'assertion pour économiser.
- Console cp1252 : lancer les scripts Python qui affichent de l'Unicode avec `-X utf8` (`-I` ignore
  `PYTHONIOENCODING`).
- Suite complète sous Windows : **0 échec attendu** depuis la PR #20 (WIN-SUITE-01 corrigé, 17/12/2026 :
  400 réussis, 9 ignorés sur `main` après la PR #24 ; branche M03 après L02 : 751 réussis, 9 ignorés, 30 xfail ; après L03 : 978 réussis, 9 ignorés, 24 xfail ; après L04 : voir `docs/module_03/RAPPORT_L04.md`, 7 xfail ; après L05 : voir `docs/module_03/RAPPORT_L05.md`, 2 xfail ; après L06 : voir `docs/module_03/RAPPORT_L06.md`, 2 xfail ; après L07 : voir `docs/module_03/RAPPORT_L07.md`, 0 xfail ; après L09 : voir `docs/module_03/RAPPORT_L09.md` ; consolidation 19/12 : 1 413 réussis, 9 ignorés sur `63216ac`, +7 tests ensuite).
  Tout échec est une régression ; comparer les listes nominatives (`pytest --collect-only -q`).
- Benchmarks M03 : `tests/performance/benchmark_contract.py`, `tests/performance/benchmark_reader.py [--narrow]
  paliers…` (garde-fou RAM intégré, un palier par processus), `tests/performance/benchmark_mapping.py
  [--out f.json]` (qualité sur le jeu d'évaluation séparé + temps par nombre de colonnes),
  `tests/performance/benchmark_quality.py [paliers…] [--out f.json]` (moteur qualité L04, garde-fou RAM).
  `tests/performance/benchmark_assembly.py [paliers…] [--save]` (assemblage L05, un palier par processus).
  `tests/performance/benchmark_versioning.py [paliers…] [--save]` (versionnement L06, un palier par processus).
  `tests/performance/benchmark_incremental.py [paliers…] [--save]` (imports incrémentaux L07, idem).
  M04 : `tests/performance/benchmark_m04_reference.py [--quick] [--models …] [--companies long,court] [--save f.json]`,
  `tests/performance/benchmark_profile.py [séries…] [--save]` (profilage L03, un palier par processus),
  `tests/performance/benchmark_features.py [--label x] [--horizons 7,14] [séries…] [--save]` (caractéristiques L04),
  `tests/performance/probe_m04_l05_models.py [--horizon 7] [--models …] [--save f.json]` (candidats L05, bloc de
  sélection, par profil, population commune, un modèle par processus)
  (banc de référence du moteur, un modèle par processus, séquentiel, garde-fou RAM 1 Gio ; ~6 min complet).
  Générateur `tests/performance/m04_synth.py` : `DEV_SEED` libre, `FINAL_SEEDS` **scellées jusqu'à L11**
  (jamais citées dans un script de réglage ; contrôle `test_final_seeds_sealed`).
  Jeu de mapping figé : `tests/performance/mapping_holdout/` — **ne jamais réexécuter le jeu final** (un v2
  serait nécessaire). Recettes de bout en bout : `tests/e2e/` (HTTP et navigateur, serveur isolé).
- Ne pas lancer `horizon-start.bat` pour une recette si une instance de l'utilisateur tourne déjà : l'état
  d'exécution (`%LOCALAPPDATA%\Horizon\run`) est unique. Lancer alors un `uvicorn` isolé (autre port,
  `WORKSPACES_DIR` synthétique, mêmes variables que `HorizonCommon.ps1`) et l'arrêter par son PID.

## Règles de travail (non négociables)

- **Données.** Ne jamais lire, modifier, migrer ni supprimer `workspaces/`, `models/`, `reports/`, les bases
  SQLite ou les fichiers non suivis. Tests et sondes : données synthétiques dans un dossier temporaire ou QA
  (`%LOCALAPPDATA%\Horizon-QA\`), worktree isolé de préférence.
- **Ne jamais** fabriquer d'observations, supprimer ou imputer en silence, mélanger train / validation / test,
  ni améliorer artificiellement une métrique. Pas de division par epsilon pour un gain indéfini.
- **Sécurité.** Ne jamais abaisser une protection du module 02 (autorisation, CSRF, CSP, limites, quotas,
  worker borné, non-root Compose). Aucun secret dans Git, les logs ou les rapports. Ne pas lire les `.env`
  privés.
- **Déploiement.** Aucun. `vercel.json` garde `git.deploymentEnabled: false`. Aucune commande Vercel. Ne
  modifier aucune intégration, aucun webhook ni secret GitHub. Ne jamais désactiver GitGuardian.
- **Git.**
  - **Visibilité GitHub d'abord** (propriétaire, 17/12/2026). Branches, commits, diffs, PR, résultats de
    tests et documentation doivent être consultables sur GitHub. Aucune phase de développement ne doit
    rester uniquement dans un worktree local non publié.
  - **Commits et push réguliers autorisés et attendus sur les branches dédiées**
    (`feature/module-XX-…`, `docs/…`, `fix/…`) : au minimum un push à la fin de chaque lot, avec le rapport
    du lot.
  - Une PR **en brouillon** par branche de module, ciblant `main` (depuis la fusion de la PR #16), pour que la CI
    (Linux 3.11 + Windows) publie les résultats. Mettre à jour sa description à chaque lot (état, tests,
    rapports).
  - Jamais de merge (vers `main` ni vers `refactor/horizon-security`) sans demande explicite. Jamais de
    force-push, de `reset --hard`, de `clean` destructif, ni de suppression de branche.
  - Ne jamais pousser directement sur `main`. Depuis le 17/12/2026, `main` = modules 01-02 stabilisés (PR #16
    fusionnée, `2c80365`). Maintenances : branche `fix/…` issue de `main`, PR dédiée, fusion après CI verte.
  - Ne pas versionner `src/features/build.py` si son diff ne porte que sur les fins de ligne.
- **Recette graphique manuelle.** Elle est **facultative**. Elle n'est pas un prérequis pour poursuivre
  quand les validations techniques (tests, CI, lint, contrôles du lot) sont satisfaites. La signaler comme
  « non réalisée » dans les rapports, sans bloquer.
- **Preuves.** Distinguer documenté / implémenté / testé / observé. Ne jamais annoncer un test passé sans
  l'avoir exécuté, et citer la commande, le SHA et le résultat exact.

## Conventions de code

- Python 3.11 compatible (CI), typage léger, messages utilisateur en français courant, erreurs HTTP 422 / 409 /
  404 explicites, jamais de repli silencieux.
- Toute transformation de données est comptée et décrite (notes ou rapport). Module 03 : elle doit être
  *proposée* puis décidée.
- Lecture de fichiers (L02) : jamais `errors="replace"`/`"ignore"`, jamais de colonne décalée ni de ligne
  supprimée en silence, jamais de valeur brute dans un profil ou un diagnostic. Une valeur ambiguë devient une
  question (`SourceProfile.ambiguities`), contrôlée côté serveur (`reader.resolve_confirmations`) ; le client
  n'envoie jamais de profil. Un défaut corrigé passe dans `RESOLVED_DEFECTS` (`m03_defects.py`) et la matrice
  le marque « RÉSOLU ».
- Écritures de fichiers d'état : atomiques (temporaire + `os.replace`).
- Tests : `pytest`, données synthétiques avec graine fixe. Défaut connu = `known_defect("ING-XX", précision)`
  (`tests/module03/m03_defects.py` : xfail strict ciblé, registre cause / condition de retrait / lot). Un xfail
  générique fait échouer `test_m03_traceability` ; pas de `conftest.py` dans `tests/module03` (il masquerait
  `tests/conftest.py`) ; un XPASS fait échouer la suite → retirer le marqueur et mettre à jour
  `docs/module_03/MATRICE_TRACABILITE.md` dans le même commit.

## État des modules (02/01/2027)

Audit transversal des modules 01 à 06 : `docs/audit_transversal/BILAN_MODULES_01_06.md` (registre unique `TRV-xx`,
priorités et plan M07). Défauts confirmés et non corrigés : TRV-01 à TRV-04.

| Module | État |
|---|---|
| 01 Entraînement et concurrence | clôturé (file SQLite, verrous, empreinte d'entrée, publication) ; maintenance Windows faite (WIN-SUITE-01, PR #20) |
| 02 Sécurité et multi-tenant | **clôture conditionnelle, développement local uniquement** ; ouverts : SEC-06, SEC-07, DOCKER-66E, TRAIN-2X, GG-04, MODEL-CONFIG, GAIN-NA, PASSWORD-RESET |
| 03 Data Engineering et ingestion | **clôturé (développement local) et intégré dans `main`** le 19/12/2026 (PR #19, fusion `96243ad`) : lots L00 à L10 ; voir `docs/module_03/RAPPORT_CLOTURE_MODULE_03.md`, `RAPPORT_INTEGRATION_MAIN.md`, `REGISTRE_ING.md`. Réserves : ING-16 et ING-24 partiels ; SEC-06 et SEC-07 ouverts (aucune exposition publique). Retour arrière = restauration de sauvegarde (`PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`). Transmission : `docs/module_03/TRANSMISSION_MODULE_04.md` |
| Consolidation | PR #26 (19/12/2026) puis micro-consolidation M02 : état courant et checklist de mise en production dans `docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md` |
| 04 Data Science et ML | **clôturé en développement local, validation scientifique NO GO** (25/12/2026) : lots L00 à L11 ; L11 = ouverture unique du jeu scellé au SHA `e898445` (CI 6/6, run 51848245003), 7 critères gelés sur 9 satisfaits, C2 (`saison_tendance` « long », 1,053) et C5 (« court », intervalles en abstention) non satisfaits ; ML-01 à ML-44 résolus, **ML-45 (P1) et ML-46 (P2) ouverts** ; jeu final 91001-91005 **consommé, jamais rejoué** (D-M04-80). Branche `feature/module-04-data-science`, PR brouillon #28 **non fusionnée** (intégration = décision du propriétaire). Voir `docs/module_04/RAPPORT_L11.md`, `RAPPORT_CLOTURE_MODULE_04.md` (risques, transmission M05), `PROTOCOLE_L11.md`, critères gelés `PLAN_VALIDATION.md` §4. Défauts : `tests/module04/m04_defects.py`. **Consolidation finale (26/12/2026)** : L11-BIS, L12, L13, L14 terminés, L15 **préparée, non exécutée** ; Z1 adoptée (D-M04-83), journal des prévisions émises (D-M04-85), ML-47 à ML-52 résolus, ML-45 et ML-46 toujours ouverts ; voir `docs/module_04/RAPPORT_CONSOLIDATION_FINALE.md`, `PLAN_CONSOLIDATION_FINALE.md` (état de reprise), `REGISTRE_RISQUES.md`, `PROTOCOLE_L15.md` (n'exécuter qu'avec l'autorisation datée du propriétaire). **Mission du 26/12** : diagnostic ML-45 = valeurs discrètes, aucune variante (ML-45 ouvert) ; ML-53 corrigé (unités de la version portées par le modèle, `series_units`) ; `RAPPORT_MISSION_ML45_UNITES.md`. **Consolidation complémentaire (26/12, branche `feature/module-04-consolidation-complementaire`, PR brouillon #29, non fusionnée)** : K1 archivage vérifié du journal (D-M04-92) ; K2 seuil de biais qualifié par le bruit, ML-54 résolu (D-M04-93) ; K3 C5-D publié, H-K3 rejetée (ML-45 ouvert) ; K4 H-S1 rejetée (ML-46 ouvert) ; K5 Online Retail II et Iowa (publics, CC BY 4.0, brut hors dépôt dans `%LOCALAPPDATA%\Horizon-QA\datasets-publics`, parties finales **scellées**, `HORIZON_M04_REEL_FINAL_AUTORISE` jamais positionnée), **ML-55 ouvert** (fermeture hebdomadaire) ; `docs/module_04/RAPPORT_CONSOLIDATION_COMPLEMENTAIRE.md`. **Consolidation métier (26/12, même branche et PR #29)** : calendrier d'activité déclaré (`src/forecasting/calendar.py`, `settings.yaml` schéma 1.2, `GET/PUT /api/spaces/{space}/calendar`), **ML-55 résolu**, aucune fermeture déduite des données (D-M04-98, 99) ; commande `python -m src.evaluation.journal_cli archive` (simulation par défaut, D-M04-100) ; biais Iowa : H-B1 à H-B3 rejetées, Z1 = 56 % du biais (REEL-Z1, D-M04-101) ; statut « signal insuffisant » non adopté (C-b, candidat au SHA `ade7043`, D-M04-102) ; critères commerciaux pré-enregistrés (`PROTOCOLE_L15.md` §8, `PROTOCOLE_VALIDATION_REELLE.md`) ; `docs/module_04/RAPPORT_CONSOLIDATION_METIER.md`. Graines de vérification 33201 non consommées. **Clôture (26/12)** : arbitrage final de Z1 pré-enregistré (`PROTOCOLE_CONSOLIDATION_METIER.md` §8, `tests/performance/experiment_m04_z1_final.py`) : désactiver Z1 n'améliore pas Iowa (weekly_WAPE 0,912 → 0,934), donc **Z1 conservée** avec désactivation par espace et avertissement « une longue absence de vente ne prouve pas l'arrêt » (D-M04-105) ; la lecture « Z1 = 56 % du biais » est corrigée (rapport métier §11) ; suivi : seuil de biais H-K2b publié (`bias_threshold`) et mention « aucune alerte ne garantit pas la stabilité » (D-M04-106). **Intégré dans `main` pour le développement local** (D-M04-107) par fusion de #29 (qui contient #28), après la sauvegarde à froid vérifiée `avant-m04-20261226-091605` ; retour arrière = restauration ; voir `docs/module_04/RAPPORT_INTEGRATION_MAIN.md`. Verdict : clôture conditionnelle, sans validation scientifique intégrale (L11 7/9 NO GO maintenu) ni exposition publique ; réserves ML-45, ML-46, REEL-BIAIS, REEL-Z1 ; L15 et parties finales réelles scellées ; M05 non commencé. Journaux QA jusqu'à 334 |
| 05 Gestion des stocks | **Clôture conditionnelle et intégration dans `main` (28/12/2026, PR #31, fusion `e77fe93`), voir fin de ligne.** **L00 (audit et architecture) livré le 27/12/2026** sur la base `main` `64ca303` ; branche `feature/module-05-inventory-optimization`, PR brouillon. Voir `docs/module_05/RAPPORT_L00.md`, `REGISTRE_DEFAUTS_STOCK.md` (STK-01 à 12), `ARCHITECTURE_CIBLE.md` (contrat M04→M05, niveaux A/B/C), `PLAN_VALIDATION.md` (graines 50501-50599 dév., 52001-52020 sélection, 95001-95010 finales réservées). **L01 livré** : confinement STK-05/06/09/10 (`fe85fba`, défauts confinés, non résolus) ; contrat `horizon.inventory` (`src/inventory/` : `contract.py`, `temporal.py` « tel que connu à t », `mapping.py`, `store.py` lots immuables publiés par `ImportTransaction`, ancienne colonne de stock `non_qualifiee` par défaut) ; `CONTRAT_INVENTAIRE.md`, `RAPPORT_L01.md`. Routes HTTP d'inventaire reportées à L09. **L02 livré** : `src/inventory/position.py` (disponibilité, position, projection journalière tel que connu à t, ordre intrajournalier obligatoire, ventes perdues / commandes en attente, conservation contrôlée, motifs pour L03 ; aucune politique ni quantité à commander), `CONTRAT_PROJECTION.md`, `RAPPORT_L02.md`, D-M05-18 à 25. **L03 livré** : `src/inventory/protection.py` (durée de protection, étalonnage direct des totaux, stock de sécurité théorique) et `eligibility.py` (A/B/C, motifs, empreinte) ; seuils pré-enregistrés (`3204afd`), durcissement après mesure D-M05-28 ; développement : 0 A, 38 B, 232 C sur 270 séries ; `CONTRAT_PROTECTION.md`, `RAPPORT_L03.md`, D-M05-26 à 31. **L04 livré** : `src/inventory/policies/` (couverture, (s, Q), (s, S), (R, S) ; qualification L03 vérifiée, C sans quantité, position de la politique sur sa fenêtre, quantité théorique jamais la cible, inconnue jamais 0, risque avant réception), `CONTRAT_POLITIQUES.md`, `RAPPORT_L04.md`, D-M05-32 à 39 ; aucun seuil modifié. **L05 livré** : `src/inventory/constraints.py` (contraintes connues à t, inconnue ≠ absente déclarée, aucune conversion, voisins admissibles en fractions exactes, Q jamais modifié, conflit = C, surstock) et `economics.py` (EOQ refusée sans coûts déclarés, économie simulée seulement), `CONTRAT_CONTRAINTES_ET_COUTS.md`, `RAPPORT_L05.md`, D-M05-40 à 47. **L06 livré** (protocole pré-enregistré `PROTOCOLE_L06.md`, `e7ac934`) : L06-A capacité vérifiée sur la projection et statuts `feasibility` (conformité / faisabilité logistique / décision humaine, STK-13 corrigé) ; regroupements M1 (`grouping.py`) et M2 **rejetés**, référence L03 seule source de A ; R1 rejetée, **R1b adoptée** (`regime_change` → B `changement_de_regime_recent`) ; **G1 adoptée** (`control_mixture`, `protect(mixture_control=…)`) ; `scenarios.py` (minimum déclaré = B, Z1 reste C), `perishability.py` (préparatoire) ; graines L06 50560-50575 consommées ; `RAPPORT_L06.md`, D-M05-48 à 54. **L07 livré** (protocole `PROTOCOLE_L07.md`, addenda §11-§12) : simulateur chronologique `src/inventory/simulate.py` (environnement / information / décision / évaluateur, conservation journalière, tirages exogènes par jour de passation), `sim_metrics.py`, `sim_deciders.py` (repli indépendant, exécution A seule, `HorizonDecider`), entreprises `tests/performance/m05_sim_companies.py`, banc `experiment_m05_l07.py` ; campagne 50577 : conservation 0, **STK-14 (P1) biais de sélection de l'exécution** (e-commerce −6,7 pts), STK-15 à 18 ouverts ; **M2 rejetée** (D-M05-59) ; graines 50576-50582 consommées ; `CONTRAT_SIMULATION.md`, `RAPPORT_L07.md`, D-M05-55 à 61. **L08-A livré** (`PROTOCOLE_L08_A.md`, addendum §12 ; `RAPPORT_L08_A.md`) : mesure `attente_clients` (STK-14a), reprise / `inactivite_indeterminee` (STK-16), délais non ambigus et report calendaire (STK-17) résolus ; indicateur de couverture des besoins (`sim_metrics.order_needs`) ; vérification 50585 : secours F1 **rejeté** (F0 conservé), R15 **candidate L08-B**, P1 **rejetée** ; recette M04 → M05 `tests/e2e/recette_m05_l08a_m04.py` (50587) : 100 % C, **STK-19 (P1)** étalonnage impossible sur les artefacts M04, préalable à L08-B ; STK-14 partiel (14d : pas de commande non déclaré) ; graines 50583-50585, 50587 consommées ; D-M05-62 à 68 ; `PROPOSITIONS_PROTOCOLE_L08_B.md`. **L08-A-BIS livré** (`PROTOCOLE_L08_A_BIS.md` + addendum §11 ; `RAPPORT_L08_A_BIS.md`) : `src/forecasting/backcast.py` (prévisions historiques glissantes v2, candidats M04 sans état, provenance `historique_simule` ≠ `emise`, cache incrémental), `src/inventory/forecast_contract.py` (contrat M04 → M05 v1, `CONTRAT_M04_M05.md`), nature d'unité et règle d'exécutabilité unique (`constraints.executable`, STK-14), optimisation vérifiée à l'identique ; recette réelle M03 → M04 → M05 `tests/e2e/recette_m05_l08a_bis.py` (50592) : supermarché 20 commandes A positives exécutées, STK-19 et STK-20 résolus (modèles sans état) ; e-commerce D1 rejetée (problème au-delà des promotions), STK-21 cause = variabilité des délais (ouvert) ; E1/E3/P2 reportés ; graines 50586 (réserve) et 50593 non consommées, 50588-50592 consommées ; D-M05-69 à 74. **L08-B livré** (`PROTOCOLE_L08_B.md` gelé `24fe8a9` ; `RAPPORT_L08_B.md`) : modèles M04 à état reconstitués seulement sous cadence déclarée (`MATRICE_COMPATIBILITE_M04_M05.md`, STK-19 partiel) ; nettoyage QA par marqueur supprimé en dernier (`tests/performance/qa_owned.py`) ; graines de sélection **52001-52020 consommées** (moteur simplifié, 0 incident) : **R15 rejetée**, référence H_F0 conservée pour le supermarché seulement, e-commerce « données insuffisantes », réseau / fournisseur variable / périssables / pièces « aucune politique recommandable » (pièces : revue humaine), aucune recommandation globale ; STK-14, 15, 21 ouverts ; transfert M04 réel préparé (`recette_m05_l08a_bis.py --censure`), non démontré ; graine 50593 consommée ; D-M05-75 à 80. **L09 livré (27-28/12)** (`RAPPORT_L09.md`) : L09-A transfert H_F0 → vrai M04 « observé en développement » (`PROTOCOLE_TRANSFERT_L09.md`, 50594-50596 consommées) ; L09-B contrat 1.1 `item_setting`, `src/inventory/recommend.py` (sous-classe du décideur du simulateur), `views.py`, `decision_settings.py`, routes `src/serve/inventory_api.py` (`CONTRAT_API_INVENTAIRE.md`, `CONTRAT_RECOMMANDATIONS.md`) ; L09-C onglet Stocks (`src/web/assets/js/views/stocks.js`), recettes `tests/e2e/recette_m05_l09.py` (53/53) et `browser_recette_m05_l09.mjs` (43/43, graine 50597), banc `benchmark_inventory_l09.py` ; profils non qualifiés `MATRICE_PROFILS_L09.md` ; D-M05-81 à 88. **L10 livré (28/12)** (`RAPPORT_L10.md`) : schéma `recommendations/2` (aucun NaN, fraîcheur actuelle / historique / périmée), `stock_90` retiré des parcours (expert seulement), promotions contrat 1.2 (A touchée → B, jamais chiffrée), priorités du jour et mode simple sans code interne, journal des décisions STK-11 (`src/inventory/journal.py`, `followup.py`, `CONTRAT_SUIVI_DECISIONS.md`, archivage `python -m src.inventory.journal_cli archive`, simulation par défaut), calcul en tâche de fond (`compute_job.py`) ; décision au début du jour `t` conservée, information du jour signalée (D-M05-97) ; banc `benchmark_inventory_l10.py` : 1 000 réf. 86,8 s / 1 874 Mio, objectifs **non atteints** (STK-22/23) ; recettes `recette_m05_l10.py` 46/46 et `browser_recette_m05_l10.mjs` 52/52 (graine 50599 consommée ; 50586 libre) ; `REGISTRE_RISQUES.md` ; D-M05-89 à 100. **L10-BIS (28/12)** : STK-23 amélioré à équivalence complète (1 000 réf. 58,8 s / 1 101 Mio, 39,6 s / 852 Mio avec le cache `src/inventory/recon_cache.py`, `RAPPORT_PERFORMANCE_STK23.md`), STK-22 diagnostiqué sans changement de seuil (`DIAGNOSTIC_STK22.md`), STK-24 et L10-10/12 résolus, information du jour détaillée par table (UTC), runner `tests/validation/runner_m05_l11.py` + `test_m05_l11_runner.py` (scellement M05), essai 50586 (consommée) ; recettes 46/46 et 86/86 ; D-M05-101 à 107 ; `RAPPORT_L10_BIS.md`. **L11** non concluante (STK-25, 95001-95010 consommées) ; **L11-BIS** close à titre exceptionnel (D-M05-112, P-SIMPLIFIÉ publiée, analyse provisoire, STK-26, 96001-96010 consommées) ; **L11-TRANSFERT** exécutée au SHA gelé `192518c` : **transfert non démontré** (règle 4, graine 97004 ; règle 6 insuffisamment documentée ; 97001-97010 consommées ; D-M05-115). **Clôture conditionnelle en développement local (28/12, D-M05-117)** : messages produit alignés sur les verdicts (D-M05-116), matrice finale `MATRICE_CLOTURE_STK.md`, `SYNTHESE_VALIDATION.md` (politique hybride, ≈ 64 % des unités T2 par le secours ; `weekday_mean` seul modèle actif), `RAPPORT_CLOTURE_MODULE_05.md` (feuille de route §8, non implémentée), `PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md` (sauvegarde à froid `scripts/maintenance/cold_backup.py`, D-M05-118), `TRANSMISSION_MODULE_06.md` ; audit en lecture seule `tests/validation/audit_cloture_m05.py --check`. Aucune validation commerciale ni réelle ; M06 non commencé |
| 06 UX/UI | **Clôturé sous conditions et intégré dans `main`** le 02/01/2027, pour le développement local : fusion `fc2ec51` de la PR #32 (tête `499b115`, `main` avant `e77fe93` ; #33, #34 et #35 fusionnées avant dans la branche du module), CI de `main` 6/6 (run 53259429650) ; sauvegarde à froid vérifiée `avant-m06-20270102-071937` ; schéma d'identité v1 → v2 migré et vérifié sur l'installation du propriétaire ; retour arrière = restauration. Réserves : UX-59 reporté à M03, UX-101 et UX-117 acceptés, UX-26 partiel, aucun utilisateur réel, aucun lecteur d'écran, un seul moteur de navigateur, SEC-06 et SEC-07 ouverts. Historique des lots (branche `feature/module-06-ux-ui`) : L00 audit, L01 corrections P1 (`1777013`), **L02 livré (28/12)** : direction Horizon Pilotage (D-M06-01), coque `src/web/assets/shell.css`, navigation par univers `src/web/assets/js/nav.js` (module pur), vues `events`/`fill`, contexte `?store=` remis à zéro par espace, lectures annulées (`api.abortView/abortSpace`) ; recette `tests/e2e/recette_m06_l02.mjs` 102/102 ; `docs/module_06/RAPPORT_L02.md`. **L03 livré (29/12)**, validation esthétique du propriétaire attendue : jetons uniques dans `app.css` (`docs/module_06/DESIGN_SYSTEM.md`), Synthèse en six zones (`views/dashboard.js`, `components.js`), connexion (`boot.js`), session confirmée avant le cache (`session.js`, UX-32), ECharts à la demande (`charts.loadCharts`), fenêtres d'espace à la demande (`space_admin.js`), serveur en lecture seule : `summary.freshness` (`src/utils/clock.server_today`), `dashboard.total.by_unit`, `GET /api/spaces/{space}/stores` ; recettes `tests/e2e/recette_m06_l03*.mjs` (45/45, 16/16, 8/8), mesures `perf_m06_l03.mjs` ; D-M06-28 à 39 ; `docs/module_06/RAPPORT_L03.md`. L03 validé (`8a50989`). **L04 livré (29/12)**, validation attendue : audit automatique `tests/e2e/a11y_m06_l04.mjs` (règles `a11y_rules.mjs`, négatifs `fixtures/a11y_defauts.html`, lanceur autonome `run_ui_audit.py`, job CI `ui-a11y`), alternatives tabulaires des graphiques (`charts.chartAlt`), fenêtres nommées et focus (`ui.openLayer`), catégories d'alertes (`service.alerts` → `category`), espace insécable et chiffres tabulaires ciblés, orange `--fc` #e0621f ; UX-11/12/13/16/24 résolus, UX-45 ouvert ; `MATRICE_ACCESSIBILITE.md` (aucune conformité revendiquée, NVDA non essayé) ; D-M06-40 à 50 ; `docs/module_06/RAPPORT_L04.md`. L04 validé (`e2bbf90`). **L05 livré (29/12)**, validation attendue : espace Approvisionner refondu (Situation, file de travail + fiche unique, simulateur, décision par le journal M05, suivi, fournisseurs ; `views/stk/*.js`, `stock_queue.js`, `motifs.js`), extensions de présentation `src/inventory/views.py` (D-M06-57, contrat `docs/module_05/CONTRAT_API_INVENTAIRE.md` §8), cache des ventes récentes de la fiche (D-M06-59, `HORIZON_INVENTORY_PREFETCH=0` en test), UX-10/23/45 résolus, UX-46 à 52 ; recette `tests/e2e/recette_m06_l05.mjs` 75/75 (nature réel / fixture), démonstration `demo_m06_l05.mjs`, banc `tests/performance/perf_m06_l05.py` (+ `.mjs`) ; D-M06-51 à 59 ; `docs/module_06/RAPPORT_L05.md`, planche `captures/l05/PLANCHE.md`. L05 validé sous réserves. **L06 livré (31/12)** : rubrique Piloter → « Analyses des ventes » (`#/<espace>/sales`, `views/sales.js`, `sales_analysis.js` pur), moteur en lecture seule `src/analytics/sales.py` + vues enregistrées `saved_views.py` (routes `src/serve/analytics_api.py`, contrat `docs/module_06/CONTRAT_ANALYSES_COMMERCIALES.md` 1.0 : inconnu ≠ 0, aucune somme entre unités / devises, contributions en points, prix-volume strict, aucune catégorie publiée) ; vues chargées à la demande sauf la Synthèse (UX-21 : 76 Kio gzip) ; cache des tables d'inventaire (UX-52) ; « Reçu » exposé sur la fiche (UX-53) ; recettes `tests/e2e/setup_m06_l06.py` + `recette_m06_l06.mjs` 43/43, `recette_m06_l05.mjs` 77/77 (S-04 réel), bancs `tests/performance/perf_m06_l06.py`, `tests/e2e/perf_m06_l06.mjs` ; planche `captures/l06/PLANCHE.md` ; D-M06-60 à 69 ; réserves UX-59 (1re ouverture 4 s à 10 000 réf.), S-25 fixture ; `docs/module_06/RAPPORT_L06.md`. L06 validé sous réserves (`85e2719`). **L07 livré (31/12)**, validation esthétique attendue : contrat d'analyse 1.1 (FIN-01 : une absence d'observation n'est jamais une baisse ; `read_table`, UX-59 partiel) ; univers Prévoir en quatre destinations (Préparer = `models?tab=preparer`) ; lectures de présentation `src/serve/forecast_view.py` (`GET /forecasts/overview|card|issued`, contrat `docs/module_06/CONTRAT_INTERFACE_PREVISIONS.md`, aucune écriture) ; page Prévisions en six zones (`views/forecasts.js`, `fc_logic.js` pur, graphique `charts_fc.js`), horizons 7/14/28/56 lus dans le run (90 non servi), fiche en dix questions (`views/series.js`), Événements (capacités par modèle, UX-62), Fiabilité (horizons, émissions) ; UX-61 à 65 ; recettes `tests/e2e/setup_m06_l07.py` (graine 6407), `recette_m06_l07.py` 17/17, `captures_m06_l07.mjs`, `perf_m06_l07.mjs` ; D-M06-70 à 78 ; `docs/module_06/RAPPORT_L07.md`. L07 validé sous réserves (`d317d50`). **L08 livré (01/01/2027)**, validation attendue : consolidation L07 (unités et devises annoncées, horizons distingués, comparaisons partielles, D-M06-79 à 81) ; **UX-60 corrigé dans M03** (`src/ingestion/delta.py`, commit distinct `b4afe56`) ; centre de données en cinq accès (`data?tab=apercu|importer|qualite|historique`, `fill` ; `views/data_center.js`, `data_logic.js` pur), lectures `src/serve/data_view.py` (`GET /data/overview|imports|compare`, contrat `docs/module_06/CONTRAT_INTERFACE_DONNEES.md`, aucune écriture), formulaires d'inventaire métier (`inv_fields.js`), modèles de fichiers `src/web/assets/exemples/` (générateur `tests/e2e/make_examples_m06_l08.py`, graine 6408) ; catégories non implémentées (D-M06-90) ; recettes `tests/e2e/setup_m06_l08.py`, `recette_m06_l08.py` 42/42, `recette_transversale_m06_l08.py` 17/17 (entraînement réel borné), `recette_m06_l08_g.py` 8/8, `captures_m06_l08.mjs`, `perf_m06_l08.mjs`, `setup_m06_l08_mille.py` (1 000 réf.) ; scénarios E pré-enregistrés `SCENARIOS_L08_A_E.md` ; D-M06-79 à 91 ; `docs/module_06/RAPPORT_L08.md`. L08 validé sous réserves (`7af4187`). **L09 livré (01/01/2027)**, validation attendue : Mon compte (`views/account.js` : profil, préférences, mot de passe et session, droits) et Administration (`views/admin.js`, `admin_logic.js` pur : organisation, membres et accès, espaces, calendriers et paramètres, activité) ; lectures `src/serve/admin_view.py` (`GET /api/account`, `/api/account/permissions`, `/api/admin/organizations/{o}/overview|spaces|invitations|activity`, aucune écriture, contrat `docs/module_06/CONTRAT_INTERFACE_ADMINISTRATION.md`) ; matrice des droits unique `src/serve/permissions.py` testée contre les dépendances FastAPI et les réponses réelles ; `src/security` inchangé ; capacités absentes et défaut M02 `workspaces/assign` (500 sans audit, non corrigé) : `DECISION_CAPACITES_ABSENTES_L09.md` ; UX-74/75 (focus, défilement), UX-76 (`/api/spaces` 3,9 s à 1 110 espaces, réserve) ; recettes `tests/e2e/recette_m06_l09.mjs` 18/18, `recette_transversale_m06_l09.py` 17/17 + 9/9, `perf_m06_l09.mjs` (fixture `tests/performance/fixture_admin_l09.py`), `captures_m06_l09.mjs` ; D-M06-92 à 99 ; note `NOTE_L09_BIS.md` (non implémentée) ; `docs/module_06/RAPPORT_L09.md`. **L09-SEC livré (01/01/2027)**, branche `fix/m06-l09-sec` (PR brouillon vers la branche M06) : corrections ciblées M02 autorisées — SEC-A rattachement + audit dans une transaction (`auth._insert_audit`, 503 si audit impossible), SEC-B 5 échecs / 15 min par compte sur `change-password` (429), SEC-C révocation d'invitation (table additive `invitation_revocations`, **schéma d'identité v2**, `POST …/invitations/{id}/revoke`), SEC-D `accessible_spaces` sans requête par ligne (UX-76 résolu, 1 000 espaces 0,52 s), SEC-E périmètre affiché, invitations paginées ; D-M06-100 à 107 ; `docs/module_06/RAPPORT_L09_SEC.md`, `NOTE_PASSWORD_RESET.md`. **L09-BIS livré** (référentiel produits, `RAPPORT_L09_BIS.md`, PR #34 fusionnée dans la branche M06, `4a6f816`). **L10 livré (01/01/2027)**, branche `feature/m06-l10`, PR brouillon #35 : recette globale sur le candidat `2e3b575` (19 recettes M06 474/474, M03 et M04 rejouées sur comptes neufs, audit a11y 0 constat, CI 6/6), UX-92 à UX-113 corrigés, ouverts UX-59 (réserve), UX-101 (P2, tas JS, V-PERF-01c non tenu), UX-109, UX-114 ; V-NR-02 en réserve (graine 50599 interdite), pas de lecteur d'écran ni de vrais utilisateurs ; `docs/module_06/INDEX.md`, `RAPPORT_L10.md`, `MATRICE_RECETTE_GLOBALE.md`, galerie `revue_finale/`. **L10-BIS livré (02/01/2027)**, même branche et PR #35 : finitions (Synthèse, file d'approvisionnement, fiche de stock `decisionState`, Analyses, mobile, cohérence numérique `formatForecastQty`), UX-115 à UX-128 corrigés sauf UX-116/117 ; UX-101 réserve conservée (protocole gelé `c357321` : C1, C2, C4, C6 atteints, C3 non atteint tel qu'écrit, V-PERF-01c non atteint) ; UX-59 ouvert (lot M03 séparé proposé) ; graines de recette M06 60601-60610 (`GRAINES_RECETTE_M06.md`, 60601, 60603, 60604 consommées) ; galerie `revue_l10_bis/` ; `RAPPORT_L10_BIS.md`. L10-BIS validé conditionnellement (`652ab79`). **L11 livré (02/01/2027, dernier lot)**, même branche et PR #35, SHA applicatif final `45c9356` (CI 6/6, run 53247373119) : UX-129 à UX-139 (recommandations périmées jamais lues comme actuelles, identification commerciale, graphique de projection, filtres mobiles, CA inconnu jamais 0 UX-133) ; scénario chiffré graine 60605 + contrôle du CA `tests/e2e/controle_ca_m06_l11.py` 27/27 ; isolation `recette_m06_l11_isolation.py` 928/928 (commande `release` obligatoire ensuite : les recettes L09 B11/C8 exigent un seul administrateur actif) ; recette globale 474/474, M03 144/144 + 60/60, M04 81/81 + 35/35, M05 46/46 + 86/86 (60601, recette M05 lancée avec `HORIZON_PERSISTENT_QUEUE=0` pour elle seule), audit a11y 49/49 ; UX-101 et UX-117 acceptés sous réserve, UX-59 reporté à M03 ; `RAPPORT_L11.md`, `RAPPORT_CLOTURE_MODULE_06.md`, `MATRICE_VALIDATION_MODULE_06.md`, `PROCEDURE_INTEGRATION_ET_RESTAURATION.md`, galerie `revue_l11/`. M07 non commencé |
| C00 Consolidation pré-M07 | **livré sur la branche `fix/pre-m07-c00-integrite-transversale`, PR brouillon #37 non fusionnée (02/01/2027)** : TRV-01 empreinte de la configuration effective (`src/inventory/effective_config.py`), TRV-02 règle unique du modèle en service (`src/models/published.py`, modèle fixé par `Ctx`, `model_error` dans le résumé), TRV-03 cycle de vie des espaces (rattachement et audit en une transaction, identifiant jamais redonné, `python -m src.security.orphans` en lecture seule), TRV-04 sauvegarde `horizon.backup/1.1` ; recette `tests/e2e/recette_c00.py <rapport.json>` (autonome, 24/24) ; `docs/consolidation_c00/RAPPORT_C00.md`. Derniers correctifs non relus par Codex. C01 et M07 non commencés |
| 07 | non commencé ; plan proposé dans `docs/audit_transversal/PREPARATION_MODULE_07.md`, à autoriser |

## Dettes techniques principales

État consolidé de toutes les réserves M01-M03 : `docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md`
(19/12/2026). Les 8 constats P1 de l'audit d'ingestion sont traités par M03 (`REGISTRE_ING.md`) ;
MODEL-CONFIG est résolu (ING-06, L07) ; les 4 échecs Windows sont corrigés (PR #20) ; DOCKER-ROOT-01 est
obsolète (`USER 1000:1000`). Restent :
- SEC-06 (charge réelle, streaming de bout en bout) et SEC-07 (proxy HTTPS et domaine cibles) : bloquants
  pour une exposition publique ; ING-16 et ING-24 partiels ; GAIN-NA (M04) ; PASSWORD-RESET reporté.
- 4 incidents GitGuardian historiques (fixtures de test) à classer par le propriétaire.
- `docs/architecture.md` obsolète : lire `docs/audit_transversal/ARCHITECTURE_ACTUELLE.md`.
- Risques communs à plusieurs modules : `docs/audit_transversal/REGISTRE_RISQUES_TRANSVERSAL.md`.

## Documentation de référence

`README_REFONTE.md`, `docs/REFONTE_MODULE_ENTRAINEMENT.md`, `docs/README_MODULE_02_SECURITE.md`,
`docs/security/SECURITY_TEST_REPORT.md`, `docs/RAPPORT_VALIDATION_MODULE_02.md`,
`docs/PASSATION_HORIZON_MODULE_03.md`, `docs/module_03/*.md` (dont `DECISIONS_ARCHITECTURE.md`,
`CONTRAT_CANONIQUE.md`, `MATRICE_TRACABILITE.md`, `RAPPORT_L00.md`, `RAPPORT_L01.md`), `docs/run.md`, `docs/entreprise.md`.

## Reprise après changement de conversation

1. `git fetch origin` ; `git status -sb` ; `git log -5 --oneline` ; `git worktree list`. Comparer au dernier
   SHA cité ici et dans le dernier rapport de module.
   Vérifier que la branche du module est poussée (`git status -sb` sans `ahead`) et lire l'état de sa PR
   brouillon et de la CI (`gh pr view <n>`, `gh pr checks <n>`).
2. Lire ce fichier, puis le dernier addendum daté de `README_REFONTE.md` et du rapport du module en cours.
3. Vérifier la RAM libre, les processus Python et les ports (8000 = serveur du propriétaire, ne pas l'arrêter).
4. Rejouer l'ensemble ciblé du module en cours dans un venv isolé et comparer avec la référence nominative.
5. Ne reprendre un lot qu'après avoir relu sa section dans `docs/module_03/PLAN_IMPLEMENTATION.md` et ses
   critères dans `PLAN_VALIDATION.md`.
