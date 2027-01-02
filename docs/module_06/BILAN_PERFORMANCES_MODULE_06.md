# M06 — Bilan des performances de l'interface (clôture, 02/01/2027)

> **Mise à jour du 02/01/2027.** Le SHA applicatif final du module est `45c9356`, et non `8d9d308` comme écrit plus bas. Deux commits les
> séparent (UX-138, UX-139) ; les mesures de page n'ont pas été refaites sur `45c9356`.

Synthèse des mesures du module 06. Détail et méthodes : `PROTOCOLE_PERFORMANCE_L10.md` (gelé avant optimisation),
`RESULTATS_PERFORMANCE_L10.md`, `RESULTATS_PERF_L09_BIS.md`, `PROTOCOLE_MEMOIRE_L10_BIS.md`,
`RESULTATS_MEMOIRE_L10_BIS.json`, `ETUDE_UX59_L10_BIS.md`. **Aucun seuil n'a été modifié.**

Conditions : un poste Windows 11 (16 Go, souvent moins de 3 Go libres), Python 3.14, Edge sans interface, serveur QA
isolé sur 127.0.0.1, données synthétiques. Ce sont des temps automatiques d'un poste de développement, sans réseau
réel (SEC-07) : ils ne prédisent pas un déploiement. Étiquettes : [M] mesuré, [E] estimé, [NV] non vérifié.

## 1. Critères

| Réf. | Mesure | Seuil | Dernière mesure | SHA | Verdict |
|---|---|---|---|---|---|
| V-PERF-01a | Page prête à chaud, p95, pire page (supermarché, 11 pages × 20 mesures) | ≤ 400 ms | **161 ms** (Situation des stocks) [M] ; L10 : 217 ms | `1e26e41` | **tenu** |
| V-PERF-01a | Idem, espace de 50 000 références | ≤ 400 ms | 331 ms (Analyses) [M], non remesuré en L11 | `2e3b575` | **tenu** (L10) |
| V-PERF-01b | JS initial compressé, hors bibliothèque de graphiques | ≤ 150 Ko | **81,9 Kio** [M] (graphiques à part : 327,2 Kio) ; L10 : 80,3 Kio | `1e26e41` | **tenu** |
| V-PERF-01c | Tas JS après 50 et 100 navigations | ± 10 % | +61,7 % et +70,8 % [M] | L10-BIS | **non tenu** (UX-101, accepté sous réserve) |
| UX-92 | Recherche dans le référentiel à ≈ 50 000 références, p95 | < 300 ms | 183-191 ms [M] | `8aa74cc` | **tenu** |
| UX-59 | Première ouverture des analyses | pas de seuil | 1 045 ms à 1 000 réf., 2 167 ms à 5 000 [M] ; ≈ 4 s à 10 000 [E] | L10-BIS | **reporté** (lot M03) |

Le SHA applicatif final `8d9d308` ne diffère de `1e26e41` que par deux règles CSS de l'en-tête des fiches (UX-136,
`6c75320`) et un libellé de la fiche de stock (UX-137, `views/stk/item.js`, même nombre d'appels et de rendus) :
V-PERF-01a et 01b n'ont pas été remesurés sur `8d9d308` [NV].

## 2. Lecture

- **Page prête** : la pire page à chaud est la Situation des stocks (p95 161 ms) ; la première visite d'une page
  charge son module à la demande (au plus 188 ms sur le supermarché en L11 ; 814 ms pour Prévisions à 50 000
  références en L10). Aucun seuil n'est fixé pour une première visite.
- **JS initial** : les vues sont chargées à leur première ouverture (UX-21, D-M06-66) ; la
  bibliothèque de graphiques n'est chargée que par une page qui dessine.
- **Tas JS** (UX-101) : le critère porte sur le tas total. La croissance mesurée est du code compilé par le moteur
  (fonctions optimisées à chaud) ; objets, fermetures et chaînes de l'application : ≈ 0. En navigation longue
  (500 navigations, 3 exécutions) : +4,6 à +6,1 % ; nœuds (1 732) et écouteurs (53) constants. Le critère n'est pas
  réécrit : une mesure après préchauffage serait un nouveau protocole, à décider par le propriétaire.
- **Analyses à grand volume** (UX-59) : 77 à 80 % du temps est la relecture du CSV de la version ; la piste est un
  cache dérivé par version, côté M03 (`NOTE_OPTIMISATION_M03_UX59.md`). Aucun gain n'est annoncé.

## 3. Non mesuré

- Autre machine, autre navigateur que Chromium, réseau réel, plusieurs utilisateurs simultanés (SEC-06).
- Page prête à 10 000 et 50 000 références en L11 (dernières mesures : L09-BIS et L10).
- UX-59 à 10 000 références : palier refusé par le garde-fou mémoire, non contourné.
- « Produits à suivre » avec une longue file à 50 000 références (file vide dans l'espace de mesure).

Rapports bruts hors dépôt (dossier QA) : `l11/perf_ready.json` (L11), `perf_l10/*.json` (L10).
