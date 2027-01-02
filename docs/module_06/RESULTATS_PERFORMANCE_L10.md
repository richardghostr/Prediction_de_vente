# Résultats de performance M06-L10 — 01/01/2027

Protocole gelé avant toute optimisation : `PROTOCOLE_PERFORMANCE_L10.md` (`ac9f5a3`, addendum §7 `60d2f24`). Aucun
seuil n'a été modifié. Poste Windows 11, Python 3.14 (venv unique), Edge sans interface, serveur QA isolé (port
8061, `WORKSPACES_DIR` synthétique), RAM libre 1,3 à 2,9 Gio selon les mesures. Réseau local seulement : ces temps
ne représentent pas un déploiement (SEC-07). Ce sont des **temps automatiques** sur un poste de développement, pas
des temps humains.

Étiquettes : [M] mesuré, [I] implémenté, [T] testé, [NV] non vérifié.

## 1. Synthèse des seuils

| Réf. | Mesure | Seuil | Résultat | Verdict |
|---|---|---|---|---|
| V-PERF-01a | Page prête, à chaud, p95, pire page | ≤ 400 ms | 217 ms (supermarché) ; 331 ms (espace de 50 000 références, après UX-104) | **tenu** [M] |
| V-PERF-01b | JS initial hors bibliothèque de graphiques (gzip) | ≤ 150 Ko | 80,3 Kio (graphiques, publiés à part : 327,2 Kio) | **tenu** [M] |
| V-PERF-01c | Tas JS après 50 et 100 navigations | ± 10 % | +60,8 % et +68,7 % | **non tenu** (UX-101 ouvert) [M] |
| UX-92 | Recherche dans le référentiel à ≈ 50 000 références, p95 | < 300 ms | 183-191 ms (dans la page), 179-180 ms (sondage) | **tenu** après optimisation [M] |
| UX-59 | Première ouverture des analyses | pas de seuil : décomposition | voir §5 | décomposé [M] |
| Import 50 000 | État honnête, pas de pourcentage inventé, anti-double soumission | qualitatif | voir §6 | **tenu** [I][T] |

## 2. UX-92 — recherche dans le référentiel (espace de 49 994 références)

Méthode de verdict : chronomètre dans la page (soumission → compteur et première ligne du nouveau résultat, image
suivante). Méthode de continuité L09-BIS (sondage toutes les 100 ms) publiée à côté, avec son biais.

| Série | Méthode | p50 | p95 | Remarques |
|---|---|---|---|---|
| Avant (`1c18976`) | dans la page | 202 ms | 293 ms | une première série à 331 ms a été invalidée : attente expirée dans la partie sondée (deux requêtes au même compteur), script corrigé ; TTFB p95 221-253 ms ; travail client après réponse ≈ 60 ms |
| Avant | sondage 100 ms | — | 343 ms | biais de quantification ≈ 100 ms |
| Après (`8aa74cc`), série 1 | dans la page | 121 ms | 191 ms | TTFB p95 112-122 ms |
| Après, série 2 | dans la page | 123 ms | 183 ms | |
| Après | sondage 100 ms | — | 180 / 179 ms | |

Cause : le filtre de recherche était recalculé pour la liste puis pour chaque facette. Correction : masques calculés
une fois (`query._masks`, `_combine`). **Équivalence exacte** : test génératif (`test_m06_l10_catalog_search_equivalence.py`,
7 cas contre le calcul de référence) et 10 requêtes affichées identiques avant / après (compteurs et codes).

## 3. Page prête (V-PERF-01a), 20 mesures par page après une première visite

Condition de « page prête » durcie pendant L10 : l'ancien contenu est marqué et ne peut pas satisfaire la
condition ; titre présent, aucun squelette, aucune zone `aria-busy`, image suivante peinte. Une première exécution
(5 mesures, condition plus lâche) n'est **pas** retenue.

| Page | Supermarché p50 / p95 | 50 000 réf. p50 / p95 (après UX-104) | 50 000 réf. avant UX-104 p95 |
|---|---|---|---|
| Synthèse | 46 / 64 | 48 / 55 | 63 |
| Prévisions | 62 / 82 | 123 / 149 | 135 |
| Situation des stocks | 179 / 217 | 69 / 81 | 86 |
| Produits à suivre | 105 / 128 | 96 / 113 | **479** |
| Référentiel | 82 / 97 | 216 / 257 | 249 |
| Analyses des ventes | 122 / 152 | 293 / 331 | 383 |
| Vos données | 163 / 179 | 178 / 218 | 232 |
| Fiabilité | 131 / 146 | 144 / 161 | 173 |
| Événements | 19 / 39 | 19 / 39 | 42 |
| Mon compte | 46 / 57 | 48 / 71 | 70 |
| Membres | 124 / 141 | 133 / 151 | 141 |

Premières visites (module chargé à la demande, publiées à part) : au plus 287 ms (supermarché) ; 814 ms pour
Prévisions et 747 ms pour le Référentiel à 50 000 références (aucun seuil fixé pour la première visite d'une page ;
première page du référentiel < 2 s : tenu).

**UX-104 (introduit par L10-F, corrigé)** : à 50 000 références, « Produits à suivre » dépassait le seuil (p95 479 ms)
alors que la file était vide. Les facettes de classification reconstruisaient à chaque appel les correspondances
code → valeur (5 dimensions × 50 000 références) puis `Series.map(dict)`. Correspondances mises en cache par (espace,
version, empreinte) et accès direct au dictionnaire : `GET …/inventory/items?facets=1` 243 → 59 ms (p50), page prête
479 → 113 ms. Test : `test_cached_maps_follow_new_version_without_invalidation`.

Limite : dans l'espace de 50 000 références, la file des stocks est vide ; la page « Produits à suivre » avec une
longue file n'est pas mesurée à ce volume [NV].

## 4. Tas JS (V-PERF-01c) — UX-101, ouvert

Mesure : `Runtime.getHeapUsage` après ramasse-miettes forcé, toujours sur la synthèse, DOM identique à chaque point
(761 nœuds), référence après un tour des six vues.

| Point | Tas | Écart |
|---|---|---|
| Référence | 4,57 Mio | — |
| 10 navigations | 6,46 Mio | |
| 50 navigations | 7,35 Mio | +60,8 % |
| 90 navigations | 7,68 Mio | |
| 100 navigations | 7,71 Mio | +68,7 % |
| Diagnostic : 65 s plus tard (cache des lectures expiré) | 7,71 Mio | +68,7 % |

- Hypothèse « cache des lectures » **rejetée** : le tas ne baisse pas après expiration du cache (60 s).
- **Cause établie** par deux instantanés du tas (`heap_diag_m06_l10.mjs`, diagnostic seulement) : sur +2,33 Mio,
  +1,99 Mio de code machine de V8 (`InstructionStream`, `FeedbackVector`, `Code` : fonctions optimisées à chaud) ;
  objets, fermetures, tableaux et chaînes de l'application : ≈ +0,06 Mio. Outils CDP (données réseau de DevTools,
  `PerformanceResourceTiming`) : ≈ +0,05 Mio.
- Lecture : pas de fuite de données de l'application constatée ; la croissance ralentit (+0,03 Mio par 10
  navigations à la fin). Mais le critère porte sur le tas total : **V-PERF-01c reste non tenu**. Proposition
  soumise au propriétaire, **non appliquée** : mesurer la référence après préchauffage du moteur JS, ou exclure le
  code compilé.
- Défauts trouvés par cette mesure et corrigés : UX-99 (P1, vue chargée tard écrivant par-dessus la page affichée),
  UX-100 (cache des lectures non borné).

## 5. UX-59 — première ouverture des analyses

Moteur (`tests/performance/decompose_ux59.py`, un palier par processus) :

| Références | Lignes / jours | Lecture | Préparation | Agrégation froid / chaud | Par famille à froid | Rapprochement | JSON | Pic mémoire |
|---|---|---|---|---|---|---|---|---|
| 100 | 40 000 / 400 | 131 ms | 28 ms | 32 / 23 ms | 26 ms | 0,7 ms | 0,6 ms | 89 Mio |
| 1 000 | 400 000 / 400 | 840 ms | 284 ms | 55 / 30 ms | 41 ms | 0,8 ms | 0,7 ms | 256 Mio |
| 10 000 | 1 800 000 / 180 | 3 454 ms | 928 ms | 204 / 105 ms | 213 ms | 3,2 ms | 0,8 ms | 907 Mio |
| 50 000 | — | non mesuré | | | | | | RAM insuffisante (< 3 Gio libres) |

Navigateur, serveur redémarré (cache du moteur vide) :

| Espace | Total | Attente serveur | Transfert | Rendu après réponse | Corps |
|---|---|---|---|---|---|
| 50 000 références au référentiel (1 000 vendues) | 1 996 ms | 1 581 ms | 1 ms | ≤ 144 ms | 4,6 Kio |
| Supermarché | 666 ms | 107 ms | — | ≤ 122 ms | — |

Conclusion : le coût dominant est la **lecture de la version des ventes** (M03, hors périmètre M06) ; le rapprochement
avec le référentiel et la sérialisation sont négligeables. Aucun lecteur plus rapide disponible sans nouvelle
dépendance (pas de pyarrow). UX-59 reste en réserve.

## 6. Import du référentiel à 50 000 références (UX-106)

Temps serveur repris de L09-BIS (non remesurés) : aperçu 5,7 s, publication 6,2 s.

Constats L10 et corrections [I][T] :
- « Envoi : 100 % » restait affiché pendant la lecture par le serveur : le pourcentage est désormais réservé aux
  octets réellement envoyés ; la suite est annoncée par un texte sans pourcentage (« Fichier envoyé. Lecture par le
  serveur en cours… »), de même pour la vérification, le recalcul de l'aperçu et la publication.
- Un second dépôt pendant l'envoi lançait un second envoi : un seul envoi à la fois ; boutons désactivés pendant
  chaque étape serveur.
- Serveur : un même aperçu publié deux fois ne crée qu'une version (le second appel est refusé : dépôt consommé) ;
  test `test_same_preview_published_twice_creates_one_version`.
- Recette navigateur `recette_m06_l10.mjs` H1-H2 : trois déclenchements rapprochés (réseau ralenti) → **1 envoi** ;
  état affiché sans pourcentage inventé.

## 7. Matrice de charge

| Palier | Espace | Mesuré en L10 |
|---|---|---|
| ≈ 10 produits, 2 magasins | `recette-l10-supermarche-2` | page prête, JS initial, tas, UX-59 navigateur |
| 100 / 1 000 / 10 000 | bancs synthétiques en mémoire | UX-59 moteur |
| ≈ 50 000 au référentiel, 1 000 vendues | `recette-l08-mille-references` | page prête, UX-92, UX-104, UX-59 navigateur |
| 100 à 50 000 (référentiel) | banc L09-BIS | repris de `RESULTATS_PERF_L09_BIS.md`, non remesuré |

## 8. Limites

- Une machine, une série de mesures par configuration (deux pour UX-92 après), réseau local.
- La machine s'est éteinte pendant une campagne de parcours (hors mesure de performance) : la campagne a été
  relancée entièrement ; aucune mesure de ce document n'a été prise pendant l'interruption.
- Page prête à 10 000 références : non remesurée en L10 (L09-BIS : objectifs tenus).
- 50 000 références pour UX-59 côté moteur : non mesuré (mémoire).

Rapports bruts (hors dépôt, dossier QA) : `perf_l10/avant_50k.json`, `apres_50k_1.json`, `apres_50k_2.json`,
`ready_supermarche.json`, `ready_mille.json`, `ready_mille_avant.json`, `heap_apres_ux100.json`, `heap_diag_ttl.json`,
`heap_snapshots.json`, `ux59.json`, `sales_*.json`.
