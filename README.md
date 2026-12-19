# Prévision des ventes quotidiennes (magasin × produit)

Prévoit les **unités vendues** des **7 prochains jours** pour chaque couple magasin × produit,
afin d'ajuster les commandes hebdomadaires. Le chiffre d'affaires prévu est déduit (quantité × prix).

Le pipeline est chronologique, sans fuite et reproductible : 6 modèles (dont 4 références simples)
sont comparés dans des conditions identiques, sélectionnés sur la validation selon une règle fixée
à l'avance, puis évalués **une seule fois** sur un trimestre de test scellé.

## Résultats (run `20261211-204020`, test oct.–déc. 2025, vérifiés)

| Modèle | WAPE validation | WAPE test | WAPE test hebdo | Biais test | MASE test |
|---|---|---|---|---|---|
| naïf (dernière valeur) | 23.5 % | 26.4 % | 21.3 % | −20.3 % | 1.048 |
| naïf saisonnier (J−7) | 16.1 % | 18.3 % | 11.7 % | −0.1 % | 0.772 |
| moyenne par jour de semaine | 15.2 % | 15.9 % | 11.9 % | −1.4 % | 0.660 |
| ETS (Holt-Winters) | 12.1 % | 13.6 % | 9.2 % | +1.7 % | 0.550 |
| **LightGBM (retenu)** | 9.9 % | **15.1 %** | **10.6 %** | −5.8 % | 0.629 |
| XGBoost | 9.6 % | 14.5 % | 10.2 % | −4.6 % | 0.583 |

WAPE = somme des erreurs absolues / somme des ventes (« part du volume mal prévue »).

À lire avec ces réserves (détaillées dans [docs/audit.md](docs/audit.md)) :
- le modèle retenu l'a été **sur la validation** ; sur le test, l'ETS fait mieux. On ne change
  pas de modèle après coup, car ce serait sélectionner sur le test ;
- ce run est le second : ses variables calendaires ont été ajoutées après avoir vu le test du
  premier run (15.6 % → 15.1 %). Son score de test est donc **légèrement optimiste** ; seule une
  période nouvelle (T1 2026) pourra le confirmer ;
- la série S001/P002 (données corrompues, niveau ×10⁶) est exclue et n'est pas prévue de façon fiable.

## Avec les données d'une entreprise

Créez un **espace** dans l'application, déposez l'historique de ventes (CSV quotidien, idéalement 2 à
3 ans, avec stock si possible), validez la correspondance des colonnes et l'audit qualité, puis lancez
l'entraînement. Le pipeline complet est rejoué sur **ses** données, et les prévisions portent sur
**ses** produits. Guide : [docs/entreprise.md](docs/entreprise.md).

**Compléter un fichier de l'entreprise** (page Prévisions) : l'entreprise dépose sa propre liste
(CSV, Excel, ZIP ; produit, magasin facultatif, date ou période facultative, colonne de quantités
vide) et récupère le même fichier, même format et même mise en forme, avec la colonne remplie par
nos prévisions et une remarque pour chaque ligne laissée vide (`src/workspace/fill.py`).

## Démarrage rapide

```bash
pip install -r requirements.txt            # Python 3.11 (versions exactes : requirements.lock)
python -m src.data.load --import-sources   # copie data/interim/{train,validation,test}.csv + empreintes
python -m src.pipeline                     # validation → sélection → test → modèle de production (~4 min)
python -m src.security.cli bootstrap-platform-admin  # première identité, invite interactive
uvicorn src.serve.api:app --port 8000      # application web + API → http://localhost:8000
```

Sous Windows, sans Docker : `horizon-setup.bat` (une fois), puis `horizon-start.bat`, `horizon-status.bat`,
`horizon-stop.bat` — API et worker natifs sur http://127.0.0.1:8000, voir
[docs/DEMARRAGE_LOCAL_WINDOWS.md](docs/DEMARRAGE_LOCAL_WINDOWS.md).

Ou avec Docker : `docker compose build app` construit l'image commune; avant le premier démarrage,
créer le platform admin avec `docker compose run --rm app python -m src.security.cli bootstrap-platform-admin`.
Puis `docker compose up -d --force-recreate app training-worker` démarre l'application et sa file persistante
sur http://localhost:8000. L'exposition Compose par défaut reste liée à loopback. Vérifier `/health/ready`
avant de soumettre un entraînement. Pour lancer le trainer historique ponctuellement, utiliser
`docker compose --profile training run --rm trainer`.

### Sécurité et comptes

L’API exige une connexion; il n’existe ni compte par défaut ni inscription publique. Le premier
administrateur se crée depuis la console de confiance, puis crée une organisation et invite ses
membres depuis l’application. Les accès aux workspaces sont limités au membership et au rôle de
l’organisation. La configuration de développement ci-dessus n’est pas une configuration de production.
Voir [`docs/security/AUTHENTICATION.md`](docs/security/AUTHENTICATION.md) et
[`docs/security/MIGRATION_AND_RECOVERY.md`](docs/security/MIGRATION_AND_RECOVERY.md) avant tout déploiement.

L'application web (tableau de bord, prévisions par série avec fourchette 80 %, simulation prix /
promotion, import guidé, suivi des entraînements, comparaison des modèles) est décrite dans
[docs/application.md](docs/application.md).

Tests : `pip install -r requirements-dev.txt && pytest` (tests unitaires et d'intégration sur données synthétiques).

## Documentation

| Document | Contenu |
|---|---|
| [docs/methodology.md](docs/methodology.md) | Problème, découpage, backtest, variables, modèles, métriques, sélection |
| [docs/architecture.md](docs/architecture.md) | Arborescence, flux de données, artefacts d'un run |
| [docs/entreprise.md](docs/entreprise.md) | Utilisation avec les données d'une entreprise : import, ruptures, découpage automatique, volume nécessaire |
| [docs/run.md](docs/run.md) | Toutes les commandes (pipeline, prévision, API, UI, Docker, tests) |
| [docs/DEMARRAGE_LOCAL_WINDOWS.md](docs/DEMARRAGE_LOCAL_WINDOWS.md) | Démarrage natif Windows sans Docker (setup/start/stop/status) |
| [docs/MAINTENANCE_PROJET.md](docs/MAINTENANCE_PROJET.md) | Nettoyage des caches, environnements, dépendances, worktrees |
| [docs/security/SECURITY_AUDIT.md](docs/security/SECURITY_AUDIT.md) | Audit de sécurité, preuves et risques résiduels |
| [docs/security/PERMISSIONS_MATRIX.md](docs/security/PERMISSIONS_MATRIX.md) | Matrice rôles, actions et routes |
| [docs/security/SECURITY_TEST_REPORT.md](docs/security/SECURITY_TEST_REPORT.md) | Tests de sécurité, résultats et limites de validation |
| [docs/audit.md](docs/audit.md) | Audit, erreurs de l'ancien projet, corrections, avant/après, limites |
| [docs/module_03/RAPPORT_CLOTURE_MODULE_03.md](docs/module_03/RAPPORT_CLOTURE_MODULE_03.md) | Module 03 (ingestion adaptative) : livraison, validation, réserves, intégration (intégré dans `main` le 19/12/2026) |
| [docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md) | **État courant consolidé** des modules 01 à 03 : réserves, preuves, verdicts (19/12/2026) |
| [reports/20261211-204020/evaluation.md](reports/20261211-204020/evaluation.md) | Rapport d'évaluation finale (généré) |
| [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) · [02_results.ipynb](notebooks/02_results.ipynb) | Exploration (train seul) · lecture des résultats |

## Licence

Voir [LICENSE](LICENSE).
