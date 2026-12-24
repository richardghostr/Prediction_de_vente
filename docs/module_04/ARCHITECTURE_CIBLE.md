# Module 04 — Architecture cible

Principe : refondre par lots testés, sans casser les contrats M01-M03 (file, versions épinglées, consentement,
artefacts, isolation par espace). Aucune refonte du moteur de production en L00.

## 1. Flux cible

```
version de jeu (M03) ──► cible et statuts (L01) ──► découpage temporel + scénario d'information (L02)
        │                                                   │
        ▼                                                   ▼
profil de séries (L03) ──► caractéristiques (L04) ──► candidats : baselines, statistiques (L05), ML (L06)
                                                            │
                                                            ▼
                         sélection adaptative + replis (L07) ──► horizons et hiérarchies (L08)
                                                            │
                                                            ▼
                         incertitude calibrée (L09) ──► explications + intégration API/SPA (L10)
                                                            │
                                                            ▼
                                     validation finale sur jeu scellé (L11)
```

## 2. Composants

| Composant | Emplacement proposé | Responsabilité |
|---|---|---|
| Cible | `src/forecasting/target.py` | cible brute / nette / censurée, lecture de `day_status`, masque d'entraînement, comptes publiés |
| Scénario d'information | `src/forecasting/availability.py` | statut de chaque variable à l'origine ; production des vues « avec plan » / « sans plan » |
| Validation temporelle | `src/evaluation/protocol.py` | origines multiples, blocs sélection / calibration / test distincts, horizons 7-14-28-90 |
| Profilage | `src/forecasting/profile.py` | classes de séries (régulière, intermittente, faible volume, nouvelle, courte, nulle) à partir du train seul |
| Modèles | `src/models/` existant | ajout seulement sur preuve (D-M04-06) ; correction ML-04, ML-05, ML-07 |
| Sélection | `src/models/selection.py` | par profil, NaN exclus, replis déclarés, simulation de la décision sur plusieurs origines |
| Hiérarchie | `src/forecasting/hierarchy.py` | agrégats magasin / produit / total, réconciliation mesurée |
| Incertitude | `src/models/uncertainty.py` étendu | calibration sur bloc dédié, couverture publiée |
| Rapports | `run.json` + `model_report.json` | métriques par profil, horizon et niveau, « non mesuré » explicite |

## 3. Contrats conservés

- `dataset_version_id` épinglé ; consentement par version ; configuration révisée par `config_migrations.py`.
- Lecture des anciens runs maintenue (champs nouveaux optionnels).
- Aucune métrique indisponible remplacée par 0 ; aucun horizon publié sans mesure.
- Isolation par espace ; aucun apprentissage partagé entre organisations sans décision explicite.

## 4. Hors périmètre

Réapprovisionnement et politique de stock (M05) ; exposition publique (SEC-06, SEC-07 restent ouverts).
