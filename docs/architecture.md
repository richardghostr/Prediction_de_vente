# Architecture

> **Mise à jour du 02/01/2027.** Document historique, antérieur à la sécurité et à la file d'entraînement. Vue actuelle :
> [ARCHITECTURE_ACTUELLE.md](audit_transversal/ARCHITECTURE_ACTUELLE.md).

## Arborescence

```
configs/pipeline.yaml        seule source de paramètres
data/
  interim/                   ORIGINAUX train/validation/test.csv (jamais modifiés, non versionnés)
  raw/sales/                 copie de travail + checksums.json (seul fichier de données versionné)
src/
  config.py                  lecture et validation de pipeline.yaml → Config (dataclass figée)
  pipeline.py                orchestration : import → validation/sélection → test → production
  data/
    load.py                  import + empreintes, validation du schéma, calendrier, chargement par période
    quality.py               audit qualité (série corrompue / inactive) sur le train
    demand.py                profil de demande (Syntetos-Boylan) de chaque série, sur le train
    split.py                 origines du backtest glissant
  features/
    build.py                 FeatureSpec, encodeurs (appris sur le train), variables sans fuite
    calendar.py              fériés (France, Équateur, tout pays via holidays), événements
  models/
    base.py                  interface Forecaster : fit / refit / predict / describe
    baselines.py             naïf, naïf saisonnier, moyenne jour de semaine, ETS
    gbm.py                   ancien LightGBM / XGBoost lag ≥ 7 (lecture des anciens runs)
    global_gbm.py            LightGBM global à l'origine (candidat « lightgbm »)
    ensemble.py              moyenne weekday_mean + ets + lightgbm
    uncertainty.py           quantiles (rapport réel/prévu par niveau), étalonnés en validation
    registry.py              fabrique de modèles, runs versionnés, sauvegarde/chargement
    train.py                 backtest validation → sélection → réentraînement ; --production
  evaluation/
    metrics.py               WAPE, MAE, RMSE, biais, MASE, WAPE hebdo
    backtest.py              protocole commun à tous les modèles (masquage du futur)
    report.py                évaluation unique du test, analyse d'erreurs, figures, evaluation.md
    tracking.py              suivi : modèle en service rejoué sur les ventes arrivées après son entraînement
  inference/predict.py       chemin UNIQUE de prévision (CLI, API, UI)
  serve/api.py, schemas.py   API FastAPI de prévision (/health, /model-info, /metrics, /predict)
  serve/web.py               API de l'application (/api/...) + service de l'interface
  serve/service.py           calculs de l'application : tableau de bord, fourchettes, simulation
  web/                       application web (HTML/CSS/JS sans étape de build, ECharts embarqué)
  workspace/
    store.py                 espaces entreprise (un dossier isolé par entreprise)
    ingest.py                import guidé : correspondance, normalisation, découpage automatique, config
    plan.py                  plans futurs (promotions / prix à venir) : lecture, rattachement, sources
    jobs.py                  entraînement en tâche de fond (état, étapes, battement, journal)
  utils/logging.py           journalisation
notebooks/01_eda.ipynb       exploration (train seul)
notebooks/02_results.ipynb   lecture des artefacts (n'entraîne rien)
models/runs/<run_id>/        artefacts d'un run (non versionnés)
workspaces/<espace>/         données, config, runs et rapports d'une entreprise (non versionnés)
reports/<run_id>/            rapport d'évaluation (versionné, sauf test_predictions.csv)
tests/unit, tests/integration
```

## Flux

```
data/interim/*.csv ──import + SHA-256──▶ data/raw/sales/*.csv
                                              │ load_sales (empreintes, schéma, chronologie)
                       ┌──────────────────────┴──────────────────────┐
             train + validation                                     test (scellé)
                       │                                                │
   quality_report(train) → data_quality.json                            │
   pour chaque candidat : fit(train) → backtest(validation)             │
   select_model (règle fixée) → selection.json                          │
   refit(train+validation) → candidates/<nom>.pkl ───────────────▶ report : backtest(test)
                                                                         │ metrics_test.json, figures,
                                                                         │ evaluation.md, test_evaluated
                                          fit_production(train+val+test) ◀┘
                                                   │
                                         model_production.pkl
                                                   │
                         src.inference.predict.forecast ◀── CLI · API · UI
```

## Artefacts d'un run (`models/runs/<run_id>/`)

| Fichier | Contenu |
|---|---|
| `run.json` | étape (`validated` → `production`), modèle retenu, spécification des variables, périodes, origines, séries, empreintes des données, versions des bibliothèques, `test_evaluated` |
| `config.yaml` | copie exacte de la configuration utilisée |
| `data_quality.json` | audit qualité du train |
| `validation_metrics.json` | métriques globales, par horizon et par série, hyperparamètres retenus et importance des variables, pour chaque candidat |
| `validation_predictions.csv` | toutes les prévisions de validation (tous modèles) |
| `selection.json` | scores, règle, justification |
| `candidates/<nom>.pkl` | chaque candidat réentraîné sur train + validation |
| `model_production.pkl` | modèle retenu réentraîné sur toutes les données |
| `tracking.json` | suivi dans le temps (semaines prévues après la mise en service, statut), recalculé quand les données changent |

Un run n'est jamais écrasé : chaque entraînement crée un nouveau dossier. L'API et l'UI utilisent
le plus récent ; l'UI permet d'en choisir un autre.

## Choix de conception

- **Une seule interface `Forecaster`** pour les 6 modèles : le backtest, le réentraînement, la
  sauvegarde et l'inférence sont écrits une fois. C'est ce qui garantit l'égalité de traitement.
- **Pas de couche superflue** : pas de base de données, de registre externe ni d'orchestrateur.
  Des fichiers versionnés par run suffisent à cette échelle (15 séries, 11 000 lignes).
- **Pas de repli silencieux** : si le modèle manque ou si les données sont invalides, l'API répond
  503 ou 422 avec un message explicite. L'ancienne API renvoyait une prévision naïve sans le dire.

## Rapidité de l'application

Objectif : aucune page ne fait attendre l'utilisateur, même sur un historique de plusieurs
millions de lignes. Les accélérations ne changent aucun chiffre (vérifié à l'identique, voir
`tests/unit/test_fast_paths.py` et `tests/integration/test_fast_pages_flow.py`).

- **Calculs vectorisés.** La clé « magasin / produit » (`src/data/keys.py`), le calendrier
  continu (chemin rapide sans jour manquant), le cadre des jours à prévoir et les colonnes du
  tableau des prévisions sont calculés colonne par colonne et non ligne par ligne.
- **Configuration lue une fois** par version du fichier (`src/config.py`).
- **Cache des pages** (`src/serve/service.py`). Tableau de bord, prévisions, fiabilité, plan,
  qualité sont gardés en mémoire tant que l'*empreinte* de l'espace (`_state`) ne change pas :
  fichiers de données, plan, modèle en service et ses rapports, suivi, état de l'entraînement en
  cours, date du jour. Toute modification la change, donc rien de périmé n'est servi. Un même calcul
  demandé deux fois en parallèle n'est fait qu'une fois.
- **Horizons 7 et 14 jours** découpés dans la prévision à 28 jours quand elle est déjà calculée :
  la prévision avance par blocs de l'horizon évalué, les premiers jours sont donc identiques.
- **Préparation en arrière-plan.** Au démarrage du serveur, puis après chaque import, plan ou
  entraînement, toutes les pages de tous les espaces sont calculées avant qu'on les ouvre
  (désactivable : `HORIZON_WARMUP=0`).
- **Réponses** converties en JSON une seule fois par résultat, et compressées (GZip).
- **Interface.** La coquille (menu, nom de l'espace) s'affiche immédiatement, jamais d'écran
  vide ; une barre fine puis une fenêtre « Chargement en cours… » (avec le temps écoulé) indiquent
  toute attente de plus de 0,6 s ; les autres rubriques de l'espace sont préchargées discrètement et
  gardées une minute côté navigateur (le cache est vidé à chaque modification).

Limite : juste après le démarrage du serveur, tant que la préparation n'est pas finie, la première
ouverture d'un grand espace attend son calcul (une dizaine de secondes pour 2,4 millions de lignes).
