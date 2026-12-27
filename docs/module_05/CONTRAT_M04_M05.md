# Contrat M04 → M05 (version 1, L08-A-BIS)

Ce contrat fixe comment la chaîne de stock (M05) consomme une prévision du moteur M04. Il est implémenté dans
`src/inventory/forecast_contract.py` (règles) et `src/forecasting/backcast.py` (prévisions historiques glissantes).
Il est testé par `tests/module05/test_m05_l08a_bis_contract.py` et `test_m05_l08a_bis_backcast.py`, et exercé de bout
en bout par `tests/e2e/recette_m05_l08a_bis.py`.

## 1. Deux provenances, jamais confondues

| Provenance | Produite par | Usage autorisé |
|---|---|---|
| `emise` | `backcast.emit` à l'origine t − 1, données ≤ t − 1 | prévision centrale d'une décision à t |
| `historique_simule` | `backcast.build`, une origine par semaine, données ≤ origine | étalonnage de la protection M05 seulement |

Une prévision `historique_simule` présentée comme centrale est refusée (C `prevision_historique_simulee`). Les
reconstitutions ne sont jamais écrites dans le journal des prévisions émises de M04.

## 2. Procédure glissante (version 2)

- Candidats : modèles M04 **sans état appris** (`fit` et `refit` non redéfinis, contrôlé par le code). Défaut :
  naive, seasonal_naive, weekday_mean. Un modèle avec état est refusé (`ModeleAvecEtat`). Une chaîne qui en
  dépendrait reçoit C `etalonnage_historique_indisponible`.
- Origines hebdomadaires. Horizon 42 jours. Chaque prévision passe par `evaluation.backtest` de M04 (replis, Z1,
  calendrier, séries inconnues à l'origine).
- Sélection à l'origine o : weekly_WAPE de M04 (`metrics.weekly_sums`, jours sans vérité absents des sommes) sur les
  semaines closes au plus tard à o, dans les 182 jours précédents. Avec moins de 8 origines, le premier candidat
  est retenu, avec la marque `selection_par_defaut`. Le gagnant actuel n'est jamais appliqué au passé.
- Cache incrémental. Il garde les prévisions, l'empreinte des données lues jusqu'à la dernière origine et
  l'empreinte de la procédure. Il est invalidé, motif publié, si la procédure (`procedure_modifiee`) ou une donnée
  antérieure (`donnees_anterieures_modifiees`) change. La vérité n'est jamais mise en cache : elle est relue dans la
  version courante.
- `known_through` : quand les derniers jours de la période connue n'ont aucune ligne, ils deviennent des lignes à
  cible inconnue, jamais 0.

## 3. Vérifications par série et par décision (`check`)

| Vérification | Écart | Niveau |
|---|---|---|
| organisation et espace | autre organisation ou autre espace | C `prevision_autre_organisation` |
| run actif | run différent | C `modele_non_aligne` |
| provenance | `historique_simule` | C `prevision_historique_simulee` |
| date d'émission | ≥ début du jour de décision | C `prevision_emise_apres_decision` |
| version de données | différente de la version active | B `version_donnees_differente` |
| calendrier | modifié depuis l'entraînement | B `calendrier_modifie_depuis_entrainement` |
| origine | antérieure à t − 1 | B `prevision_perimee` |
| horizon | durée de protection + jours écoulés > horizon **évalué** | B `horizon_non_evalue` |
| statut de l'horizon couvrant | différent de « évalué » | B `horizon_non_qualifie` |
| unité | absente (prévision ou série) | C `unite_prevision_inconnue` |
| unité | différente | C `unite_prevision_incompatible` |
| devise (calcul monétaire seulement) | absente | B `devise_inconnue` |
| méthode | abstention | C `prevision_indisponible` |
| méthode | repli M04 | B `prevision_repli_m04` |
| méthode | Z1 | information `z1_m04` (traitée par la chaîne) |
| intervalles M04 | présents / absents | information, **jamais consommés** |
| cible | ventes observées | information `cible_ventes_observees` |

L'horizon commercial (90 jours) n'est jamais une preuve. Seul compte le statut mesuré par le run. Dans la
recette : 7, 14 et 28 jours sont « évalué », 90 jours « non évalué ».

## 4. Incertitude

- Les intervalles M04, les quantiles cumulés M05 et le service observé sont trois objets distincts.
- Un quantile journalier n'est jamais sommé.
- Leur absence ne fabrique aucune incertitude : la protection M05 étalonnée sur les prévisions reconstituées reste
  la seule source.

## 5. Plafonnement

Le niveau d'une décision est le plus prudent de la chaîne M05 et du contrat. Un motif B ou C du contrat n'est jamais
transformé en A.

## 6. Unités de M03 à M05

- M03 détecte la colonne d'unité (`unite`, `unit`…) parmi les colonnes non associées et la publie par série
  (`labels.json`).
- Le run en porte une copie (`units.json`, ML-53).
- Le contrat la compare à l'unité de la série. Un run sans unité (ancien run, ou fichier sans colonne d'unité)
  donne C `unite_prevision_inconnue`, vérifié par la recette (cas « unité absente »).
