# Performance et mémoire de l'ingestion (M03-L08)

Mesures reproductibles avant et après L08, sur la machine de développement (Windows 11, 16 Go, souvent
chargée), avec des données **exclusivement synthétiques** (entreprise E). Architecture décrite dans
[INGESTION_PROGRESSIVE.md](INGESTION_PROGRESSIVE.md).

## 1. Protocole (identique avant et après)

- **Script :** `tests/performance/benchmark_ingestion.py e2e`, campagne complète :

  ```
  benchmark_ingestion.py e2e --scenario csv --rows 1000 10000 100000 500000 1000000 --repeat 3
  benchmark_ingestion.py e2e --scenario incremental --rows 10000 100000 500000
  benchmark_ingestion.py e2e --scenario yearly zip --rows 100000 500000
  benchmark_ingestion.py e2e --scenario xlsx --rows 10000 100000
  benchmark_ingestion.py e2e --scenario many_short few_long --rows 100000 500000
  benchmark_ingestion.py e2e --scenario late_anomaly --rows 100000 500000
  benchmark_ingestion.py e2e --scenario over_limit --rows 1100000
  ```

- **Avant :** `8ddd3d8` (fin de L07), arbre de travail figé, résultats `results/baseline_l08_*.json` ; 1 million de
  lignes : `results/baseline_l08_csv_1m.json` (exécution séparée, même protocole, 3 répétitions).
- **Après :** `41bbb55` (code final L08 hors documentation), arbre de travail figé, résultats
  `results/final_l08_*.json` (journal de maintenance 154).
- **Un seul traitement lourd à la fois** sur la machine ; aucun test ni benchmark en parallèle ; aucune limite de
  sécurité relevée (worker 2 Gio / 300 s, 1 000 000 lignes, 5 000 000 cellules).
- Limites de comparaison : les scénarios autres que `csv` ont **1 répétition** ; l'écart entre deux exécutions du
  même code observé pendant L08 atteint ±20 % sur la durée (même code `f2b55c6` : 54,5 s puis 43,0 s à 1 million
  de lignes). Les gains de durée inférieurs à cet écart ne sont pas revendiqués.

### Ce que mesure chaque colonne

| Mesure | Définition | Ce n'est pas |
|---|---|---|
| Durée | temps mural du parcours complet par l'API (dépôt, aperçu, import, publication) ; médiane si 3 répétitions | le temps du seul traitement |
| Worker (RSS) | pic de mémoire physique du **processus enfant d'import** (`PeakWorkingSetSize` publié par le worker) | tracemalloc |
| Parent (RSS) | pic du processus qui héberge l'API **et** le benchmark (générateur, octets envoyés) ; majoré par rapport à une API seule | la mémoire de l'API en production |
| Combiné | somme parent + descendants **au même instant** (échantillons de 25 ms) | la somme des pics |
| Libre min. | mémoire physique libre la plus basse du système pendant le scénario | — |
| Attente / traitement | `wait_seconds` et `run_seconds` du ticket de la file (`GET /api/imports/queue`) | — |

**Contrôles métier à chaque scénario :** empreinte canonique de la version publiée identique avant et après ;
lignes, séries et quantité totale de la version active égales aux valeurs attendues calculées par le générateur
(`totals_ok`) ; résultats (`initial`, `append`, `correction`, `unchanged`) identiques ; taille stockée.

## 2. Résultats comparables (avant `8ddd3d8` → après `41bbb55`)

| Scénario | Lignes | Durée avant | Durée après | Δ durée | Worker avant | Worker après | Δ worker | Combiné avant → après |
|---|---|---|---|---|---|---|---|---|
| csv (×3) | 1 000 | 2,99 s | 2,42 s | −19 % | 122 Mio | 122 Mio | 0 % | 268 → 269 Mio |
| csv (×3) | 10 000 | 3,55 s | 2,78 s | −22 % | 127 Mio | 122 Mio | −4 % | 275 → 271 Mio |
| csv (×3) | 100 000 | 8,42 s | 6,52 s | −23 % | 272 Mio | 203 Mio | −25 % | 436 → 365 Mio |
| csv (×3) | 500 000 | 31,62 s | 22,31 s | **−29 %** | 912 Mio | 482 Mio | **−47 %** | 1 145 → 704 Mio |
| csv (×3) | 1 000 000 | 44,76 s | 43,88 s | −2 % (non significatif) | 1 461 Mio | 847 Mio | **−42 %** | 1 776 → 1 142 Mio |
| incrémental (4 étapes) | 10 000 | 15,03 s | 13,18 s | −12 % | 131 Mio | 123 Mio | −6 % | 281 → 273 Mio |
| incrémental | 100 000 | 34,65 s | 26,48 s | −24 % | 284 Mio | 190 Mio | −33 % | 463 → 391 Mio |
| incrémental | 500 000 | 123,88 s | 87,88 s | **−29 %** | 964 Mio | 475 Mio | **−51 %** | 1 244 → 783 Mio |
| annuel (assemblage) | 100 000 | 11,46 s | 8,50 s | −26 % | 290 Mio | 222 Mio | −23 % | 456 → 385 Mio |
| ZIP | 100 000 | 10,97 s | 8,42 s | −23 % | 290 Mio | 222 Mio | −23 % | 451 → 380 Mio |
| XLSX | 10 000 | 6,58 s | 5,51 s | −16 % | 131 Mio | 127 Mio | −3 % | 282 → 280 Mio |
| XLSX | 100 000 | 32,08 s | 25,03 s | −22 % | 290 Mio | 228 Mio | −22 % | 459 → 392 Mio |
| peu de séries longues | 100 000 | 8,21 s | 5,53 s | −33 % | 270 Mio | 202 Mio | −25 % | 434 → 367 Mio |
| peu de séries longues | 500 000 | 27,54 s | 18,42 s | −33 % | 916 Mio | 489 Mio | −47 % | 1 150 → 711 Mio |
| beaucoup de séries courtes | 100 000 | 34,85 s | 26,03 s | −25 % | 563 Mio | 332 Mio | −41 % | 728 → 491 Mio |
| anomalie tardive (refus 422) | 100 000 | 5,47 s | 4,09 s | −25 % | 204 Mio | 205 Mio | 0 % | 365 → 370 Mio |
| anomalie tardive (refus 422) | 500 000 | 15,13 s | 11,72 s | −23 % | 558 Mio | 490 Mio | −12 % | 788 → 718 Mio |
| au-delà de la limite (refus 422) | 1 100 000 | 6,54 s | 5,26 s | −20 % | 142 Mio | 142 Mio | 0 % | 476 → 479 Mio |

**Identité métier :** dans les 18 scénarios comparables, l'empreinte canonique de la version publiée est
**identique** avant et après, les résultats d'import aussi, et `totals_ok` est vrai partout où une version est
publiée. Les scénarios de refus (anomalie tardive, dépassement de limite) refusent avant et après, au même
endroit, sans rien publier.

**Stockage :** taille stockée identique, sauf annuel, ZIP et XLSX : −0,1 Mio, la table assemblée n'ayant plus de
`\r` en trop (ING-35).

## 3. Scénarios qui échouaient avant L08 et aboutissent après

Pas de pourcentage : il n'y a rien de comparable avant.

| Scénario | Avant (`8ddd3d8`) | Après (`41bbb55`) |
|---|---|---|
| annuel 500 000 | refus « trop de lignes » (ING-35 : fins de ligne doublées) | 33,58 s, worker 541 Mio, combiné 763 Mio, totaux exacts |
| ZIP 500 000 | idem | 34,10 s, worker 540 Mio, combiné 743 Mio, totaux exacts |
| beaucoup de séries courtes 500 000 (16 667 séries) | 500 « Import processing failed » | 119,22 s, worker 1 176 Mio, combiné 1 390 Mio, totaux exacts |
| csv 1 000 000 dans la campagne | échec du générateur (1 000 100 lignes, au-delà de la limite) ; mesuré à part, voir §2 | 43,88 s (×3) |

## 4. Où passe le temps (profil par étape, `stages`, 1 million de lignes, journal 149)

Pic RSS du processus 1 031 Mio (worker appelé dans le processus de mesure). Durée totale 39,2 s :

| Étape | Durée | Commentaire |
|---|---|---|
| normalisation | 9,37 s | identifiants exacts, nombres, dates, statuts ; +687 Mio (table normalisée) |
| préparation de la version (`_stage_version`) | 9,18 s | fichiers d'entraînement, manifeste, empreintes série × mois |
| empreinte canonique (2 appels) | 5,99 s | dépôt + version publiée |
| rapport de qualité | 4,48 s | |
| lecture par blocs | 3,20 s | |
| profilage (aperçu) | 3,00 s | |
| comparaison | 1,27 s | |
| application | 1,02 s | |

À 500 000 lignes, le pic du profil par étape passe de 921 à 581 Mio (CSV) et de 1 113 à 692 Mio (incrémental) ;
l'empreinte canonique de l'incrémental de 23,3 s à 12,05 s.

## 5. File d'imports : attente et traitement séparés

Sans concurrence (benchmark), l'attente dans la file est de 0,004 à 0,006 s par étape : la file ne coûte rien
quand elle est vide. Exemple, 1 million de lignes : dépôt 4,37 s (worker 4,02 s, attente 0,005 s), import 37,76 s
(worker 37,47 s, attente 0,005 s). Avec concurrence, voir la recette HTTP ([RAPPORT_L08.md](RAPPORT_L08.md) §11) : deux
organisations, traitements jamais simultanés, attente mesurée à part.

## 6. Réimport identique

Voir [INGESTION_PROGRESSIVE.md](INGESTION_PROGRESSIVE.md) §6 pour l'analyse et la décision. Mesure comparable
(même flux incrémental 500 000 lignes, étape `identical_reimport.import`) :

Protocole A/B : 3 exécutions **alternées** du même flux, `f2b55c6` (sans court-circuit) puis `41bbb55` (avec),
arbres de travail figés, rien d'autre en cours (journal 156, `results/reimport_ab_*.json`).

| Étape (médiane de 3) | `f2b55c6` | `41bbb55` | Écart |
|---|---|---|---|
| import initial (témoin, code inchangé) | 17,25 s | 17,33 s | +0,5 % (bruit) |
| réimport identique, durée HTTP | 16,60 s | **12,56 s** | **−24 %** (−4,0 s) |
| réimport identique, durée du worker | 16,27 s | 12,24 s | −25 % |
| rapport réimport / import initial | 0,96 | 0,72 | — |
| pic du worker pendant le réimport | 474 Mio | 475 Mio | inchangé |

Résultat `unchanged`, aucune nouvelle version, totaux exacts et empreinte canonique identique (`abcfbced…`)
dans les 6 exécutions. Le réimport reste plus coûteux que zéro, car lecture, normalisation et empreinte du
dépôt sont refaites par principe (D66).

Pour mémoire, dans les campagnes à une répétition : 18,26 s (`8ddd3d8`), 14,44 s (`f2b55c6`), 12,41 s
(`41bbb55`).

## 7. Espace disque (L08-H)

Mesure : `tests/performance/disk_usage_probe.py 100000` (`41bbb55`, journal 157), espace synthétique après le flux
incrémental (import initial, ajout, correction confirmée, réimport identique) ; 3 versions de données publiées.
Total : **14,9 Mio** pour un historique actif de ~100 000 lignes.

| Contenu | Taille | Part | Nature |
|---|---|---|---|
| `data/original` (train, validation, test en CSV) | 3,72 Mio | 24,9 % | vue d'entraînement active, nécessaire |
| `data/sources` | 3,72 Mio | 24,9 % | **copie** de `data/original` faite par `src/data/load.py` (empreintes du pipeline hérité) |
| `raw/` (sources brutes adressées par SHA-256) | 2,45 Mio | 16,4 % | octets exacts des dépôts publiés (L06), nécessaires à la lignée |
| `upload/` | 2,45 Mio | 16,4 % | **copie** du dernier fichier déposé de chaque nom, déjà présent dans `raw/` |
| `datasets/` (3 versions, gzip, manifestes, empreintes) | 2,42 Mio | 16,2 % | versions immuables restaurables (L06) |
| `quality.json`, `imports/`, réglages, audit | 0,17 Mio | 1,1 % | métadonnées |

**Constats :**

- environ **41 %** de l'espace est fait de copies (`data/sources`, `upload/`) ;
- une version supplémentaire coûte ~0,8 Mio pour 100 000 lignes (gzip) ;
- le journal d'audit (`datasets/audit.jsonl`) et les manifestes d'import (~15 Kio par import) croissent sans
  rotation ; à ce rythme, 1 000 imports ≈ 15 Mio par espace.

**Décision : rien n'est supprimé en L08.** Pas de purge, pas de rotation, pas de déduplication : supprimer
`data/sources` ou `upload/` touche le pipeline d'entraînement hérité et la vérification d'empreintes (module 02),
et toute suppression doit revérifier sous verrou les références (D62). La rétention reste une simulation (D53).
Pistes pour un lot ultérieur, à décider : `upload/` remplacé par une référence au blob `raw/` ; `data/sources`
supprimé quand le pipeline lira la version active ; rotation du journal d'audit avec archive compressée.

## 8. Ce qui n'est pas mesuré

- **Mémoire et limites sous Docker (cgroup)** : aucun Docker sur cette machine (interdit pour L08). Le
  plafond de 2 Gio est celui du Job Object Windows du worker, pas d'un conteneur.
- **Linux natif** : non mesuré en L08 (la CI exécute les tests, pas le benchmark).
- **Plusieurs imports lourds simultanés** (`HORIZON_IMPORT_CONCURRENCY` > 1) : non mesuré volontairement
  (machine de 16 Go ; la valeur par défaut reste 1).
- **Charge HTTP soutenue** (nombreux clients) : non mesurée ; seule la recette à deux organisations l'est.
- **Au-delà de 1 million de lignes** : refusé par conception (`MAX_IMPORT_ROWS`), mesuré comme refus.
