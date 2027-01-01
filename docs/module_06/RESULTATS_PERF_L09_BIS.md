# Résultats de performance du référentiel produits (M06-L09-BIS) — 01/01/2027

Protocole figé avant toute mesure : `PROTOCOLE_PERF_L09_BIS.md`. Objectifs inchangés. Poste Windows 11, Python 3.14
(venv unique), Edge sans interface, serveur QA isolé (port 8061), RAM libre 1,3 à 2,2 Gio au départ. Données
synthétiques (graine 6409). Réseau local seulement : les temps HTTP ne représentent pas un déploiement (SEC-07).

## 1. Serveur (banc `tests/performance/benchmark_catalog_l09_bis.py`, un volume par processus)

| Références (vendues) | Aperçu | Publication | 1re page à froid | 1re page à chaud p95 | Recherche p95 | Filtre famille p95 | Filtre non classés p95 | Fiche p95 | Export CSV | Pic RSS |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 (100) | 211 ms | 100 ms | 31 ms | — | 7,7 ms | 7,3 ms | — | 5,4 ms | 2,8 ms | 80 Mio |
| 1 000 (1 000) | 303 ms | 230 ms | 46 ms | — | 9,4 ms | 9,7 ms | — | 5,9 ms | 16 ms | 87 Mio |
| 10 000 (10 000) | 1 513 ms | 1 301 ms | 130 ms | 33 ms | 21 ms | 13 ms | — | 30 ms | 207 ms | 199 Mio |
| 50 000 (10 000) | 5 722 ms | 6 228 ms | 654 ms | 144 ms | 78 ms | 50 ms | 35 ms | 15 ms | 849 ms | 199 Mio |

Analyses des ventes par classification (moteur `src/analytics/sales.py`, 56 jours, ventes préparées une fois) :

| Références | Préparation des ventes | Analyse par famille à froid | par famille à chaud p95 | filtrée p95 | par produit p95 |
|---|---|---|---|---|---|
| 100 | 13 ms | 28 ms | 23 ms | — | 26 ms |
| 1 000 | 55 ms | 39 ms | 37 ms | — | 62 ms |
| 10 000 | 644 ms | 247 ms | 111 ms | — | 315 ms |
| 50 000 | 485 ms | 347 ms | 293 ms | 285 ms | 498 ms |

## 2. Navigateur (`tests/e2e/perf_m06_l09_bis.mjs`, serveur QA, 50 navigations)

Mesures de référence : **exécution stricte**, après la correction de la fiche (UX-91). Toute attente expirée
invalide désormais la mesure. Une première exécution, antérieure à UX-91 et sans vérification des attentes, est
invalidée pour la fiche (la fiche ne s'affichait pas). Ses autres valeurs sont citées à titre indicatif seulement.

| Mesure | 10 000 références | 49 994 références | Objectif | Verdict |
|---|---|---|---|---|
| JS initial (gzip, hors bibliothèque de graphiques, convention V-PERF-01) | 79,9 Kio (17 fichiers) | 79,9 Kio | < 150 Kio | atteint |
| Bibliothèque de graphiques (publiée à part) | 327,2 Kio | 327,2 Kio | — | mesuré |
| Modules chargés à la demande | catalog.js ≈ 10 ; catalog_logic 2,1 ; catalog_label 1,2 Kio | idem | — | mesuré |
| Première visite (jusqu'à la 1re ligne) | 379 ms | 724 ms | < 2 s | atteint |
| Première page à chaud p95 | 208 ms | 406 ms | — | mesuré |
| Recherche p95 (saisie → tableau) | 164 ms | **396 ms** | < 300 ms | atteint à 10 000 ; **non atteint à 50 000** (UX-92 ; 280 ms dans l'exécution non stricte) |
| Filtre p95 | 181 ms | 244 ms | < 300 ms | atteint |
| Fiche p95 (clic → contenu affiché) | 153 ms | 140 ms | < 500 ms | atteint |
| Tas JS, 10e → 50e navigation | +0,03 Mio | +0,03 Mio | aucune croissance continue | atteint |
| Erreurs JavaScript | 0 | 0 | 0 | atteint |

Le navigateur ne reçoit jamais le référentiel entier : pages de 50 lignes (200 au plus), facettes calculées par le
serveur, fiche chargée à la demande, libellés des autres vues demandés par lots de 500 codes au plus. Rapports :
`captures/l09_bis/perf_navigateur_10k.json`, `perf_navigateur_50k.json`, `banc_serveur.json`.

## 3. Défauts trouvés par la mesure (corrigés avant d'optimiser quoi que ce soit)

- **UX-86** : le dépôt d'un fichier de plus de 2 Mio (≈ 11 000 lignes) était refusé en 413 par le middleware M02
  (limite JSON), alors que le contrat annonce 64 Mio. Le dépôt du référentiel suit désormais la limite des dépôts,
  comme l'inventaire ; la route garde son plafond de 64 Mio en flux ; aperçu, publication et réactivation gardent 2 Mio.
  Aucune protection abaissée. Test `test_deposit_follows_upload_limit_other_steps_keep_json_limit`.
- **UX-87** : la facette d'une dimension était calculée avec son propre filtre : une fois une famille choisie, on ne
  pouvait plus en choisir une autre. Corrigé dans `query.listing`, testé.
- Première mesure du JS initial à 407 Kio : elle incluait la bibliothèque de graphiques, exclue par la convention
  V-PERF-01. Ce n'était pas un défaut ; les deux chiffres sont publiés.

Aucune optimisation n'a été faite. À 10 000 références, tous les objectifs sont atteints. À 50 000 références, la
recherche dans le navigateur (p95 396 ms) dépasse l'objectif : réserve UX-92.

- **UX-91** : la fiche produit ne s'affichait jamais (le routeur refermait le tiroir). La première mesure « fiche »
  ne vérifiait pas l'affichage : elle est invalidée et refaite. Le script vérifie désormais chaque attente.

## 4. UX-59 (première ouverture des analyses à 10 000 références)

Ajouter les classifications coûte, à 10 000 références, 247 ms pour une analyse par famille à froid, une fois les
ventes préparées. Ce coût s'ajoute à la lecture de la version des ventes, qui n'est pas modifiée par ce lot (UX-59 :
4,8 s mesurées en L09). L'index des classifications est mis en cache par version de référentiel. **UX-59 reste
ouvert, en réserve** : le coût dominant est la lecture de la version des ventes (M03, hors périmètre).

## 5. Limites

- Une seule machine, une seule série de mesures par volume. Réseau local seulement.
- À 50 000 références, la recherche p95 dépasse l'objectif (396 ms, UX-92).
- L'aperçu et la publication dépassent 5 s à 50 000 références. Aucun objectif n'était fixé pour ces étapes.
  Seule la progression de l’envoi du fichier est affichée.
- À 50 000 références, la publication a été faite par les routes HTTP (script de préparation), pas par l'interface. Le banc l'a mesurée une fois par
  volume.
