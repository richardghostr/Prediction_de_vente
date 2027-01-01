# Protocole de performance du référentiel produits (M06-L09-BIS) — figé avant toute mesure (01/01/2027)

## Objectifs (proposés par le propriétaire, adoptés tels quels)

| Mesure | Objectif |
|---|---|
| Première page du référentiel à 10 000 références | < 2 s (à froid, serveur) |
| Recherche à chaud | p95 < 300 ms |
| Filtres à chaud | p95 < 300 ms |
| Fiche produit à chaud | p95 < 500 ms |
| JavaScript initial | < 150 Kio compressés (gzip) |
| Navigation répétée (50 navigations) | aucune croissance mémoire continue du navigateur |

Pas d'objectif chiffré imposé pour l'aperçu, la validation, la publication, la comparaison de périodes et l'export :
mesurés et publiés, jugés à la lecture (un parcours d'import long est acceptable s'il reste borné et annoncé).

## Volumes

100, 1 000, 10 000 et 50 000 références (50 000 seulement si la RAM libre le permet : ≥ 1,5 Gio au départ). Espace
synthétique : ventes générées de façon déterministe (graine de développement libre, jamais une graine réservée), une
version M03 publiée, référentiel à 6 niveaux, 5 % de références vendues non classées.

## Méthode

- Un processus par volume, séquentiel, garde-fou RAM ; banc `tests/performance/benchmark_catalog_l09_bis.py`.
- Serveur : temps dans le processus (fonctions) et par HTTP (`TestClient`), **à froid** (cache vidé) puis **à
  chaud** (20 répétitions, p50 / p95) ; mémoire : pic RSS du processus (`psutil` si présent, sinon
  `tracemalloc`).
- Réseau : local uniquement, non représentatif d'un déploiement (SEC-07) ; écart HTTP − fonction publié.
- Navigateur : `tests/e2e/perf_m06_l09_bis.mjs` (Edge sans interface, serveur QA isolé) : temps jusqu'à la première
  ligne affichée, recherche et filtre (saisie → tableau), JS transféré (Resource Timing, buffer relevé à 1 000),
  tas JS avant / après 50 navigations (`Performance.getMetrics`, après ramasse-miettes forcé).
- Avant toute optimisation : mesure publiée ; une optimisation n'est retenue que si le résultat est identique.
- UX-59 (analyses à 10 000 références) : mesuré avec et sans dimension de classification.
