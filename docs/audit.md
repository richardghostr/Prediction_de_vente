# Audit et refonte — bilan

Point de départ : commit `36050be` (branche `refonte`), qui contient déjà les premières corrections
du tour précédent. Ce document récapitule les erreurs trouvées, leur correction, l'état avant et
après la refonte, chaque fichier touché, et les limites restantes.

## 1. Décisions validées avant la reconstruction

| # | Décision | Justification |
|---|---|---|
| 1 | Cible = **quantité** (unités), le CA se déduit | on commande des unités ; `value` = quantité × prix |
| 2 | Horizon **7 jours** | commandes hebdomadaires |
| 3 | **S001/P002 en quarantaine** (exclue de l'entraînement et des métriques) | croissance exponentielle jusqu'à 10¹⁴ : valeur réelle inconnaissable |
| 4 | Base = `train/validation/test.csv` ; `stock_entreprise` hors périmètre ; `generate_synthetic.py` supprimé | ce script ne produit pas les fichiers utilisés |
| 5 | Une seule application Streamlit | deux interfaces divergentes |
| 6 | ETS remplace Prophet | plus simple et stable ; Prophet donnait une MAE de 10¹³ |
| 7 | Commit de l'état initial sur `refonte` | point de retour |

## 2. Erreurs de l'ancien projet et corrections

### Corrigées au tour précédent (état d'origine `16a6d9f`)

| Gravité | Erreur | Correction (conservée dans la refonte) |
|---|---|---|
| Critique | `expm1` jamais appliqué à l'inférence (prévisions de 6,7 au lieu d'environ 966) | plus de transformation logarithmique : objectif Poisson, prévision directe en unités |
| Critique | Configuration cherchée sous un mauvais nom : encodeurs jamais chargés | les encodeurs font partie de l'objet modèle sérialisé |
| Critique | Variables du dernier jour observé utilisées pour J+1 (décalage d'un jour) | stratégie directe : variables ≤ t−H pour tout jour t |
| Critique | Moyennes glissantes en `shift(1)` pour un horizon de 14 jours : **R² de 0,97 artificiel** | décalage = horizon, test anti-fuite par mutation |
| Critique | `TimeSeriesSplit` sur des données triées par série | découpage par fichiers chronologiques + backtest à origine glissante |
| Critique | Correction de biais calculée sur le test puis utilisée en production | supprimée ; le test n'est lu qu'à l'évaluation finale |
| Critique | Interface qui additionnait toutes les colonnes par date | historique validé par schéma, une ligne par série et par jour |
| Critique | API en mode naïf par défaut, sans le signaler | aucun repli silencieux : erreur 503/422 explicite |
| Important | Encodage de la cible calculé sur toutes les dates | supprimé ; seuls des codes et un prix de référence appris sur le train |
| Important | Aberrants retirés par z-score global, `ffill` entre séries | les cibles ne sont jamais modifiées |
| Important | Ingestion qui fusionnait les identifiants et gardait `quantity` comme feature (fuite via value = qty × prix) | schéma explicite et liste positive de variables |
| Important | Entraînement qui effaçait les artefacts, 3 conteneurs entraînant en parallèle | runs versionnés, jamais écrasés ; un seul service `trainer` |

### Corrigées pendant la refonte (état `36050be`)

| Réf. | Problème | Correction |
|---|---|---|
| C1 | Découpage officiel ignoré (validation et test de 28 jours tirés du train) | les 3 fichiers sont le découpage ; le test est un trimestre entier |
| C2 | Modèle « Auto » choisi sur la MAE de test | règle fixée à l'avance, appliquée sur la validation ([train.py](../src/models/train.py) `select_model`) |
| C3 | Cibles de validation et de test plafonnées, imputées ou remplies | aucune modification des cibles ; jour manquant = cible vide |
| C4 | Série corrompue « réparée » par la médiane | quarantaine décidée dans la configuration, documentée dans chaque rapport |
| C5 | Une seule fenêtre de validation de 28 jours | 14 origines hebdomadaires sur le trimestre de validation |
| C6 | Cible = CA, prix futur supposé constant, promos futures ignorées | cible = quantité ; plan prix/promo en entrée, hypothèse par défaut signalée |
| I1 | R², MAPE et sMAPE comme métriques principales | WAPE (principale), WAPE hebdo, MAE, RMSE, biais, MASE ; R² et MAPE informatifs |
| I2 | Une seule référence ; Prophet cassé | 4 références (naïf, saisonnier, moyenne jour de semaine, ETS), même protocole |
| I3 | Horizon de 14 jours non justifié | 7 jours (besoin métier) |
| I4 | Paramètres dispersés (code, argparse, notebooks, YAML) | `configs/pipeline.yaml` unique, validé au chargement |
| I5 | Notebooks d'entraînement contradictoires | `01_eda` (train seul) et `02_results` (lecture seule), exécutés |
| I6 | Deux interfaces permettant des réglages incompatibles avec le modèle | `src/ui/app.py`, en lecture seule sur les artefacts |
| I7 | Ingestion heuristique (colonnes devinées, réparations silencieuses) | schéma explicite, erreurs bloquantes ; correspondance de colonnes explicite dans l'UI |
| I8 | Traçabilité : sources mêlées aux sorties, dépendances non figées, 3 versions de Python | sources copiées avec SHA-256 vérifié ; `requirements.lock` ; Python 3.11 en Docker et en CI |
| I9 | Aucune analyse d'erreur | rapport automatique : par horizon, série, jour, promo et mois, avec résidus et 5 figures |
| I10 | Règles empiriques non validées (« 28 jours sans vente → 0 », correction de biais) | supprimées ; les modèles apprennent les séries inactives (prévision ≈ 0) |
| M1–M8 | Dossiers vides, `print`, docs obsolètes, `.dockerignore` excluant le Dockerfile, encodages redondants, `/metrics` brut, dépréciations | tous traités (voir §5) |

## 3. Le test a été « consommé » une fois : transparence

1. **Run 1** (`20261211-203516`) : configuration sans variables d'événements. Modèle retenu sur la
   validation : LightGBM (WAPE val 10,2 %). Sur le test : **15,6 %**, contre 13,6 % pour l'ETS. La
   dégradation validation → test des GBM (+5,4 points) est bien plus forte que celle de l'ETS (+1,5).
2. **Diagnostic sur train + validation uniquement**, sans revenir au test. Les jours fortement
   atypiques sont des fériés français (1er mai : ratio 0,46 ; 25 décembre : 0,22 ; 1er janvier :
   0,37 ; 14 juillet : 0,43), le Black Friday (1,64) et la Fête de la musique (1,53). Le modèle ne
   pouvait pas les connaître.
3. **Run 2** (`20261211-204020`) : ajout du calendrier (`features.calendar_events: true`).
   Validation : LightGBM 10,2 → 9,9 %, XGBoost 9,8 → 9,6 %. Test : LightGBM 15,6 → **15,1 %**,
   XGBoost 15,0 → 14,5 %.

**Conséquence.** La modification était justifiée par le train seul, mais elle a été décidée
*après* avoir vu le test du run 1. Le score de test du run 2 est donc légèrement optimiste. Les
deux runs sont conservés tels quels. Seule une période réellement nouvelle (T1 2026) donnera une
mesure non biaisée. Pour la même raison, **le modèle retenu n'a pas été remplacé par l'ETS** bien
qu'il soit meilleur sur le test : ce serait une sélection sur le test.

## 4. Avant / après

| Aspect | Avant | Après |
|---|---|---|
| Cible | CA (`value`) | unités (`quantity`) ; CA = quantité × prix |
| Découpage | 28 + 28 jours tirés du train | fichiers officiels : 18 mois / 3 mois / 3 mois |
| Validation | 1 fenêtre | 14 origines hebdomadaires, même code pour tous les modèles |
| Sélection | sur le test | sur la validation, règle fixée à l'avance |
| Test | réutilisé (biais, choix du modèle) | évaluation unique, run marqué `test_evaluated` |
| Cibles | plafonnées, imputées, remplies | jamais modifiées |
| Série corrompue | imputée | quarantaine documentée |
| Références | 1 (+ Prophet cassé) | 4 références + 2 GBM |
| Métriques | R² (0,97 artificiel), MAPE | WAPE, WAPE hebdo, MAE, RMSE, biais, MASE |
| Résultat vérifiable | non (fuites) | WAPE test 15,1 % au jour (naïf saisonnier : 18,3 %), 10,6 % à la semaine |
| Paramètres | 4 endroits | `configs/pipeline.yaml` |
| Traçabilité | aucune | SHA-256 des sources, copie de la config, versions, runs versionnés |
| Inférence | 3 chemins (UI, API, notebooks) | 1 chemin (`src/inference/predict.py`) |
| Interfaces | 2 applications, 8 fichiers (4 544 lignes) | 1 application (210 lignes) |
| Tests | 6 fichiers, sur l'ancien code | 47 tests : anti-fuite (avec mutation), reproductibilité, API, UI ; Python 3.14 et 3.11 |
| Docker | 3 conteneurs entraînant en parallèle | `trainer` unique puis API + UI, versions verrouillées |

## 5. Fichiers créés, modifiés, supprimés

### Créés

| Fichier | Rôle |
|---|---|
| `configs/pipeline.yaml` | seule source de paramètres |
| `src/pipeline.py` | orchestration complète |
| `src/data/load.py` | import + SHA-256, schéma, calendrier, chargement par période |
| `src/data/quality.py` | détection des séries corrompues et inactives (train) |
| `src/data/split.py` | origines du backtest |
| `src/features/build.py` | variables sans fuite, encodeurs appris sur le train (remplace `src/data/features.py`) |
| `src/features/calendar.py` | fériés français, Pâques, Black Friday, événements |
| `src/models/base.py` | interface commune `Forecaster` |
| `src/models/baselines.py` | naïf, naïf saisonnier, moyenne par jour de semaine, ETS |
| `src/models/gbm.py` | LightGBM et XGBoost (Poisson, grille, arrêt anticipé) |
| `src/models/registry.py` | fabrique de modèles, runs versionnés |
| `src/evaluation/metrics.py`, `backtest.py`, `report.py` | métriques, protocole commun, évaluation finale (remplacent `src/models/evaluate.py`) |
| `src/inference/predict.py` | chemin unique de prévision (remplace `src/models/predict.py` et `predictor.py`) |
| `src/ui/app.py` | interface unique (remplace les 8 fichiers de `src/ui/`) |
| `src/{features,evaluation,inference}/__init__.py` | paquets |
| `notebooks/01_eda.ipynb`, `02_results.ipynb` | exploration du train ; lecture des résultats |
| `tests/conftest.py`, `tests/unit/test_config_data.py`, `test_features.py`, `test_models_eval.py`, `tests/integration/test_pipeline.py`, `test_api_ui.py` | 47 tests sur données synthétiques |
| `pytest.ini`, `requirements-dev.txt`, `requirements.lock` | configuration des tests, dépendances de développement, versions exactes validées |
| `docs/methodology.md`, `architecture.md`, `audit.md` | documentation |
| `data/raw/sales/*` (local) + `checksums.json` (versionné) | copie de travail des sources et empreintes |

### Modifiés

| Fichier | Changement |
|---|---|
| `src/config.py` | réécrit : charge et valide `pipeline.yaml` (lags ≥ horizon, modèles configurés) |
| `src/models/train.py` | réécrit : backtest de validation, sélection, réentraînement, production |
| `src/serve/api.py`, `schemas.py` | réécrits sur `forecast()` ; plan futur, `/model-info` et `/metrics` lus depuis le run ; plus de repli naïf |
| `src/utils/logging.py` | conservé (ligne vide finale retirée) |
| `requirements.txt` | retrait de prophet, optuna, seaborn, plotly ; ajout de statsmodels ; outils de dev séparés |
| `Dockerfile`, `.dockerignore`, `docker-compose.yml` | image minimale sur le lock ; `trainer` → `src.pipeline --if-missing` ; une seule UI |
| `.github/workflows/ci.yml` | Python 3.11, lock, flake8 bloquant, pytest |
| `.gitignore` | données jamais versionnées sauf `checksums.json` ; runs ignorés, rapports versionnés |
| `.devcontainer/devcontainer.json` | lance `src/ui/app.py` |
| `README.md`, `docs/run.md` | réécrits |

### Supprimés (après vérification des dépendances : chacun n'était utilisé que par d'autres fichiers supprimés)

| Fichier | Raison |
|---|---|
| `src/data/clean.py` | modifiait les cibles (C3) ; remplacé par `load.py` + `quality.py` |
| `src/data/features.py` | remplacé par `src/features/build.py` |
| `src/data/ingest.py`, `src/utils/mapping_optimized.py`, `configs/mapping_config.yml` | ingestion heuristique (I7) ; correspondance explicite dans l'UI |
| `src/models/evaluate.py` | ne faisait que classer des JSON (M4) |
| `src/models/predict.py`, `predictor.py` | remplacés par `src/inference/predict.py` |
| `src/ui/streamlit_app.py`, `dashboard.py`, `clean_ui.py`, `features_ui.py`, `ingest_ui.py`, `predict_ui.py`, `visualize_ui.py`, `forecast_helpers.py` | deux interfaces divergentes (I6) → `src/ui/app.py` |
| `src/scripts/generate_synthetic.py` | ne produit pas les données utilisées (décision 4) |
| `scripts/check_predict.py`, `check_model.ps1` | ciblaient l'ancien chemin d'inférence ; remplacés par les tests |
| `notebooks/00_eda`, `01_baselines_prophet`, `02_modeling_xgboost`, `03_modeling_lightgbm` | ancienne méthode avec fuites (I5) |
| `docs/design.md`, `chronological_tasks.md`, `scenarios/rush_du_lundi.md` | décrivaient l'ancienne architecture (le besoin métier est repris dans `methodology.md`) |
| `tests/` (6 anciens fichiers) | testaient les modules supprimés |
| `reports/demo_video_placeholder.txt`, dossiers vides `deploy/`, `infra/`, `services/`, `reports/figures/`, `docs/examples/` | sans contenu (M1) |

Tous ces fichiers restent récupérables dans l'historique git (`git show 36050be:<chemin>`).

### Archivés localement (non suivis par git : déplacés, pas supprimés)

`archive/legacy_20261211/` contient les anciens `models/artifacts`, `models/metrics`, `data/processed`,
les `*_clean.csv`, les caches de l'ancienne UI et `data/raw/*_ingest.csv`. Cela inclut
`uploaded_stock_entreprise_20260204_ingest.csv`, peut-être la seule copie de ces données d'entreprise.
Les originaux `data/interim/{train,validation,test}.csv` n'ont pas bougé.

## 6. Interprétation métier (run 2, test oct.–déc. 2025)

- **Au jour**, 15,1 % du volume est mal prévu, soit une erreur 17 % plus faible que la règle « comme
  la semaine dernière » (18,3 %). **À la semaine** (l'échelle de la commande), c'est 10,6 %, contre
  11,7 % pour cette règle.
- **Sous-prévision systématique : biais de −5,8 %.** Sans stock de sécurité, cela expose à des
  ruptures. Elle est concentrée sur :
  - **décembre** (WAPE 18,5 %, biais −10,8 %) ;
  - **les jours de promotion** (WAPE 17,3 %, biais −11,2 %) ;
  - **S003/P002** (WAPE 28,8 %, biais −17,4 %) et **S004/P003** (biais −13,3 %).
- **Les 4 séries inactives** sont prévues à environ 0 unité, ce qui est correct.
- **Recommandation d'usage :** utiliser la prévision hebdomadaire et ajouter une marge de sécurité
  pour décembre et les semaines de promotion, tant que ce biais n'est pas corrigé sur de nouvelles
  données.

## 7. Limites non résolues

1. **Test consommé** (§3) : le score du run 2 est légèrement optimiste ; seule une nouvelle période
   le confirmera.
2. **Les GBM se généralisent moins bien que l'ETS.** Ils perdent 5 points entre validation (T3) et
   test (T4) ; l'ETS n'en perd que 1,5.
   - *Hypothèse* : avec 18 mois de train, la saisonnalité annuelle (creux de T4, pic de décembre)
     n'est vue qu'une fois, et une validation d'un seul trimestre (T3) ne la représente pas.
   - *Pistes à décider **avant** de voir de nouvelles données* : une validation sur plusieurs
     trimestres, ou un ensemble GBM + ETS.
3. **Stratégie directe** : pour J+1, le modèle ignore les ventes de J−1 à J−6 (autocorrélation à
   1 jour : 0,68 sur la série S001/P001 du train). C'est un coût de précision assumé pour un modèle unique et sans fuite.
4. **Horizon et jour de semaine sont confondus** : les origines tombent toujours le même jour, donc
   « h = 1 » est toujours un mercredi.
5. **Veille de Noël non couverte** (ratio 1,6 dans le train). L'ajouter maintenant serait un nouveau
   réglage après lecture du test.
6. **Les données sont synthétiques**, avec des anomalies injectées. Les conclusions valent pour ce
   jeu de données.
7. **Au-delà de 7 jours**, la prévision est récursive et sa précision n'est pas mesurée (signalé à
   chaque appel).
8. **Pas d'intervalle de prévision** : seules des prévisions ponctuelles sont produites.
9. **Les modèles sont sérialisés en pickle** et sensibles aux versions des bibliothèques.
   - Les modèles actuels ont été entraînés sous Python 3.14 / LightGBM 4.6.0. Ils ont été rechargés
     dans l'image 3.11 / LightGBM 4.7.0 avec des prévisions identiques, et un avertissement est émis
     en cas d'écart de version.
   - Pour un déploiement, il vaut mieux réentraîner dans l'image : `docker compose run --rm trainer python -m src.pipeline`.
