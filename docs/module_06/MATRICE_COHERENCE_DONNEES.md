# Matrice de cohérence des données M06-L10 (L10-G) — 01/01/2027

Revue de chaque graphique et de ses correspondances : graphique ↔ tableau (« Voir en tableau ») ↔ indicateur ↔ fiche ↔
export ↔ API. Aucun modèle, aucune prévision, aucun seuil, aucune recommandation, aucun niveau A/B/C n'a été modifié.

Étiquettes : [T] testé, [O] observé sur capture, [I] implémenté, [NV] non vérifié.

## 1. Interdits de la mission

| Interdit | Contrôle | État |
|---|---|---|
| Additionner des quantiles | Une sélection de produits (filtre de classification) ou un magasin + une sélection n'a **aucune fourchette** : motif affiché « les fourchettes de produits ne s'additionnent pas » ; `forecast_view._overview` (`band_source=None`) | [T] `test_m06_l10_forecast_class_filter.py`, recette L10 F3 |
| Inconnu affiché comme zéro | Fiche série : total de la période et total d'un scénario inconnus si un jour est inconnu (`fc_logic.sumKnown`, UX-102) ; comparaison des méthodes : aucune barre si la mesure manque (UX-103) ; prix inconnu = « Indisponible » (capture 10) | [T] `fc_logic.test.mjs` ; [O] |
| Simulation présentée comme une économie | Vocabulaire revu : simulateur de stock « aucune écriture », « simulée seulement » ; aucune « économie » affirmée | [O] captures 14-15 ; recette L05 (rejouée) |
| Niveau A assimilé à une validation commerciale | Fiche de stock : « Proposition calculée (niveau A) — À vérifier avant toute commande : ce n'est pas une garantie » ; synthèse : « Horizon ne passe aucune commande » | [O] capture 14 ; V-DATA-03 (recettes L05) |

## 2. Correspondances par surface

| Surface | Graphique ↔ tableau | Indicateur ↔ graphique | Export ↔ écran | API ↔ écran |
|---|---|---|---|---|
| Synthèse | même série (`chart-alt`) | ventes prévues par unité, jamais additionnées entre unités | CSV complet | [T] recettes L01-L03 |
| Prévisions (sans filtre) | idem | totaux par unité ; « Séries prévues » = lignes du tableau | CSV `forecasts.csv` | [T] L07 |
| Prévisions filtrées (L10-F) | graphique bottom-up des seules séries retenues ; pas de fourchette | « N séries sur M » = lignes filtrées ; l'indicateur « Erreur mesurée » reste celui de **toutes les séries**, et le dit (« toutes séries ») | CSV filtré, nom suffixé `_filtre` (recette L10 F4) | `classification {population, kept}` [T] |
| Fiche série | mêmes jours ; total inconnu si un jour manque | — | — | [T] |
| Analyses des ventes | évolution ↔ tableau ; contributions par classification sur le référentiel actif, appliqué aux deux périodes | chiffre d'affaires « Indisponible » sans prix | — | [T] L06 |
| Situation des stocks | niveaux A/B/C ↔ file | non filtrée par classification (agrégats calculés par le moteur M05, non modifié) | — | [T] L05 |
| Produits à suivre filtrés | — | « N références sur M » ; filtre appliqué à **toute** la file avant pagination | — | [T] `test_m06_l10_class_filters_http.py` |
| Projection de stock | courbe ↔ tableau jour par jour ; réceptions toujours numériques (contrat M05) | résumé ↔ courbe (« la courbe n'apporte ici aucune information de plus ») | — | [O] capture 15 |

## 3. Écarts relevés (non bloquants)

- Même quantité affichée avec deux précisions : 79,75 kg (Synthèse) et 79,8 kg (Prévisions). UX-109, ouvert (P3).
- Sous un filtre de classification, l'indicateur « Erreur mesurée » porte sur toutes les séries : c'est écrit
  (« toutes séries »), mais la carte côtoie des chiffres filtrés. Non modifié : recalculer une erreur par sélection
  demanderait une mesure scientifique nouvelle (hors périmètre M06).

## 4. Limites

- Revue sur les espaces synthétiques ; les cas multi-devises (C) et promotions (F) sont couverts par les recettes L07-L08
  rejouées, pas par une revue graphique dédiée en L10 [NV pour une revue visuelle exhaustive des 128 captures].
