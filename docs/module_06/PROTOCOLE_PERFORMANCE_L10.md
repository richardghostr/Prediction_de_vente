# M06-L10 — Protocole de performance (gelé avant toute optimisation)

Ce protocole est commité **avant** toute modification destinée à améliorer une mesure. Une mesure prise avant
son commit ne sert que de point de départ ; elle ne peut pas être présentée comme résultat de L10.

## 1. Seuils (repris, aucun n'est modifié)

| Réf. | Mesure | Seuil | Source |
|---|---|---|---|
| V-PERF-01a | Page prête | ≤ 400 ms | `PLAN_VALIDATION.md` §1 |
| V-PERF-01b | JS initial hors graphiques | ≤ 150 Ko compressés | idem |
| V-PERF-01c | Tas JS après 50 navigations | stable à ± 10 % | idem |
| UX-92 | Recherche dans le référentiel, à chaud | p95 < 300 ms | `PROTOCOLE_PERF_L09_BIS.md` |
| — | Filtre du référentiel, à chaud | p95 < 300 ms | idem |
| — | Première page du référentiel, première visite | < 2 000 ms | idem |
| UX-59 | Première ouverture des analyses | aucun seuil fixé : **décomposition** seulement | `REGISTRE_DEFAUTS_UX.md` |

Stabilité : la mesure de tas de V-PERF-01c est prise après 50 **et** après 100 navigations (extension L10,
sans nouveau seuil : le ± 10 % s'applique aux deux).

## 2. Règles de mesure

1. **Toute attente expirée invalide la mesure.** Les scripts remplacent `waitFor` (qui renvoie `false` sans
   lever) par une attente stricte qui lève ; une campagne avec une exception n'est pas publiée comme résultat.
2. **Chronomètre au geste.** Recherche : de la soumission du formulaire (Entrée ou bouton) à l'affichage du
   compteur et de la première ligne du nouveau résultat, squelette disparu. Ce n'est pas un temps humain : c'est
   un temps automatique sur un poste de développement.
3. **Équivalence exacte.** Avant et après optimisation, pour chaque requête du jeu : même compteur total, mêmes
   codes dans le même ordre sur la page affichée (comparaison de l'API et du DOM). Un écart invalide
   l'optimisation, quel que soit le gain.
4. Un seul traitement lourd à la fois ; RAM libre notée avant chaque palier ; serveur isolé (`uvicorn`, port
   QA, `WORKSPACES_DIR` synthétique), jamais le serveur du port 8000.
5. 20 itérations par mesure à chaud, première visite isolée ; p50, p95, max publiés ; p95 par rang
   (`ceil(0,95 n)`).
6. Même machine, même navigateur (Edge sans tête, profil temporaire), même jeu de requêtes que L09-BIS
   (`perf_m06_l09_bis.mjs`), pour permettre la comparaison avant / après.

## 3. Décompositions demandées

- **UX-92** : temps serveur de `GET …/catalog/items` (journal `Server-Timing` ou chronomètre Python du banc),
  transfert, traitement client (routeur, rendu du tableau, facettes) mesurés séparément par `performance.mark`
  dans la recette, **sans instrumentation laissée dans le code livré**.
- **UX-59** : lecture de la version, préparation, agrégation, rapprochement du référentiel, sérialisation JSON,
  transfert, rendu ; à 100, 1 000, 10 000 et 50 000 références.

## 4. Matrice de charge

Chaque palier précise : références du catalogue, références vendues, magasins, séries (référence × magasin),
lignes de ventes, ancienneté (jours). Paliers : 100, 1 000, 10 000, 50 000 références du catalogue. Les
espaces sont synthétiques (générateurs `tests/e2e/setup_m06_l09_bis.py` et existants) ; aucune graine réservée.

## 5. Import et publication à 50 000 références

Mesures : dépôt, aperçu, publication (banc `benchmark_catalog_l09_bis.py`). Contrôles d'interface : l'état
affiché pendant l'attente ne contient **aucun pourcentage inventé** ; le bouton est désactivé pendant
l'envoi (anti-double soumission) ; un second envoi forcé par HTTP est refusé ou idempotent.

## 6. Publication

Résultats dans `RESULTATS_PERFORMANCE_L10.md`, rattachés au SHA mesuré. Un objectif non atteint reste ouvert
au registre (aucun seuil déplacé).

## 7. Addendum de méthode (commité avant toute mesure L10)

Constat sur le script L09-BIS : `cdp.waitFor` sonde toutes les **100 ms** depuis Node. Le temps mesuré inclut
donc jusqu'à environ 100 ms de quantification plus un aller-retour CDP, indépendamment de l'application.

- **Mesure de verdict (UX-92)** : chronomètre **dans la page** (`tests/e2e/perf_m06_l10.mjs`) :
  `performance.now()` à la soumission → `MutationObserver` détecte le nouveau compteur sans squelette → image
  suivante (`requestAnimationFrame` + tâche). Décomposition par `PerformanceResourceTiming` de la requête
  `/catalog?` : départ de la requête, attente serveur (TTFB), transfert, travail client après réponse.
- **Mesure de continuité** : la méthode par sondage de L09-BIS est rejouée dans le même script et publiée à côté,
  avec son biais. Elle n'est pas retirée du rapport.
- Le seuil (p95 < 300 ms) n'est pas modifié. Les deux mesures sont prises **avant** toute optimisation (point de
  départ L10) puis après ; les deux sont publiées.
