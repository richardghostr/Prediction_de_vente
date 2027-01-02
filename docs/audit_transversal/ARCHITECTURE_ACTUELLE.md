# Architecture actuelle d'Horizon

Date : 02/01/2027. Lue dans le code de `main` `fc2ec51`. Remplace `docs/architecture.md` comme vue d'ensemble.

## 1. Vue générale

```mermaid
flowchart TB
  UI["Navigateur<br/>JavaScript natif, sans construction"]
  subgraph API["Processus API (FastAPI, un seul processus)"]
    MW["Sécurité : session, CSRF, CSP, limites"]
    RT["Routes : espaces, inventaire, analyses, référentiel, administration"]
    CA["Caches en mémoire"]
  end
  IW["Processus d'import<br/>mémoire et durée limitées"]
  WK["Worker d'entraînement<br/>processus séparé"]
  subgraph DB["Bases SQLite"]
    ID["identité v2"]
    QE["file d'entraînement"]
    QI["file d'imports"]
    MM["mémoire de correspondance"]
  end
  subgraph FS["Dossier de chaque espace"]
    DS["versions de données"]
    RN["runs et modèles"]
    IV["inventaire et recommandations"]
    CT["référentiel produits"]
  end
  UI --> MW --> RT
  RT --- CA
  RT --> ID
  RT --> QE
  RT --> IW --> DS
  QE --> WK
  WK --> RN
  DS --> WK
  RN --> RT
  DS --> RT
  RT --> IV
  RT --> CT
```

## 2. Composants

| Paquet | Rôle | Lignes Python |
|---|---|---|
| `src/workspace` | espaces, import, versions, publication, file, sauvegarde | 12 120 |
| `src/inventory` | stocks, recommandations, simulateur, journal des décisions | 9 663 |
| `src/ingestion` | lecture, correspondance, qualité, assemblage | 8 552 |
| `src/serve` | application HTTP et lectures pour l'interface | 6 723 |
| `src/forecasting` | cible, sélection, repli, unités, calendrier | 2 567 |
| `src/models` | modèles, registre de runs, incertitude | 2 472 |
| `src/security` | identité, sessions, droits | 2 127 |
| `src/evaluation` | tests temporels, suivi, journal des prévisions | 2 113 |
| `src/analytics`, `src/catalog` | analyses des ventes, référentiel | 1 226, 1 094 |
| `src/web` | interface | ≈ 12 000 (JavaScript) |

## 3. Où est l'état

| Donnée | Emplacement | Source de vérité |
|---|---|---|
| Comptes, droits, rattachements | base d'identité | la base |
| Tâches d'entraînement | base de file | la base |
| Ventes publiées | `datasets/<version>/` | le pointeur `datasets/current.json` |
| Modèles | `runs/<run>/` | **aucun pointeur** : dernier run publié, déduit à la lecture |
| Recommandations | `inventory/recommendations/` | un pointeur ; fichiers jamais réécrits |
| Réglages (exclusions, calendrier, Z1) | `settings.yaml` | le fichier |
| Vues enregistrées | dossier de préférences hors des espaces | le fichier |

Les données et les recommandations ont un pointeur explicite. Les modèles, non. C'est l'asymétrie la plus
importante de l'architecture, et le premier sujet de M07.

## 4. Un parcours complet

1. L'import est lu dans un processus limité, contrôlé, puis publié sous un verrou par espace.
2. L'entraînement est mis en file avec la version exacte des données.
3. Le worker entraîne, évalue, puis écrit `model_production.pkl`. Avant ce dernier fichier, le run est seulement « validé ».
4. Les prévisions sont calculées à la demande, mises en cache et inscrites dans un journal.
5. Les recommandations reconstituent l'historique des prévisions, projettent le stock et publient un jeu immuable.
6. L'utilisateur décide ; sa décision est journalisée. Rien n'est commandé automatiquement.
7. Les analyses lisent la version publiée des ventes, sans passer par les modèles.

## 5. Contrats entre modules

| Contrat | Document |
|---|---|
| Ventes `horizon.sales` | `docs/module_03/CONTRAT_CANONIQUE.md` |
| Caractéristiques du modèle | `docs/module_04/CONTRAT_CARACTERISTIQUES.md` |
| Prévision | `docs/module_04/CONTRAT_PREVISION.md` |
| Prévision vers stock | `docs/module_05/CONTRAT_M04_M05.md` |
| Inventaire, recommandations | `docs/module_05/CONTRAT_INVENTAIRE.md`, `CONTRAT_RECOMMANDATIONS.md` |
| Lectures de l'interface | `docs/module_06/CONTRAT_*.md` |

## 6. Dépendances entre paquets

Douze paires de paquets s'importent mutuellement : analytics–catalog, config–workspace, data–forecasting,
data–workspace, evaluation–forecasting, evaluation–models, forecasting–models, ingestion–workspace,
pipeline–workspace, security–serve, security–workspace, serve–workspace.

L'application démarre parce que beaucoup d'imports sont faits dans les fonctions. Le risque est réel lors d'un
déplacement de code, faible en usage courant. Règle proposée : aucun nouveau cycle, et pas de chantier dédié.

Modules de `src` sans usage en production : `inventory/grouping.py`, `inventory/sim_metrics.py`,
`models/intermittent.py`, `workspace/backup.py` (appelé par les tests et la recette, sans commande). Le simulateur,
lui, est utilisé : `recommend.py` hérite de son décideur.

## 7. Limites de conception

| Limite | Effet | Quand agir |
|---|---|---|
| Un seul processus API supposé | caches et verrous en mémoire non partagés | si un second processus devient nécessaire |
| SQLite et fichiers locaux | un seul hôte | si plusieurs hôtes deviennent nécessaires |
| Modèles enregistrés avec `joblib` | un fichier modifié exécuterait du code au chargement ; aucune empreinte vérifiée | M07-L01 |
| Aucune version dans les adresses d'API | tout client externe casserait au premier changement | avant le premier client externe |
| Heure locale pour les identifiants de run, UTC pour le jour de stock | ordre ambigu au changement d'heure | M07-L01 |
