# Rapport M03-L08 — Ingestion à fort volume, mémoire maîtrisée, file d'imports

Lot réalisé le 18/12/2026 dans le worktree `module03-dev` (branche `feature/module-03-data-engineering`,
PR #19 en brouillon, non fusionnée). Données exclusivement synthétiques, répertoires QA isolés, serveur de
recette isolé sur le port 8017. Aucun Docker, aucun nouveau venv, aucune dépendance ajoutée, aucune limite de
sécurité relevée, aucune suppression. Le checkout principal (`main` = `0606f28`), les espaces réels et
l'instance du port 8000 n'ont pas été touchés. Aucun déploiement. L09 n'est pas commencé.

## 1. Résumé exécutif

- **Mémoire :** à volume égal, le pic du processus d'import baisse de 25 % à 51 % dès 100 000 lignes. À
  1 million de lignes : 847 Mio au lieu de 1 461 Mio (−42 %), pic combiné 1 142 Mio au lieu de 1 776 Mio.
- **Durée :** −16 % à −33 % de 10 000 à 500 000 lignes. À 1 million, aucun gain revendiqué (43,9 s contre 44,8 s,
  dans le bruit de la machine).
- **Même résultat métier partout :** empreinte canonique identique avant et après dans les 18 scénarios
  comparables, totaux de la version active vérifiés (lignes, séries, quantité).
- **Quatre scénarios qui échouaient aboutissent** : annuel et ZIP à 500 000 lignes (défaut ING-35), 16 667
  séries courtes à 500 000 lignes, 1 million de lignes dans la campagne.
- **File d'imports (ING-17) :** une organisation n'est plus refusée (409) pendant l'import d'une autre. Les
  demandes attendent leur tour, en alternance par organisation, un traitement lourd à la fois, sans occuper de
  fil de l'API, et dans les quotas.
- **Caractères invisibles (ING-34) :** un identifiant contenant un caractère nul ou de contrôle pouvait être
  confondu en silence avec un autre (ventes perdues ou additionnées). Il est désormais refusé avec un message
  explicite, dans tous les parcours.
- **Réimport identique :** 16,60 s → 12,56 s (−24 %, A/B alterné), sans retirer aucun contrôle.
- **Stockage :** CSV gzip conservé (mesures, D64). Parquet et DuckDB non mesurés (non installés).
- **Validation :** suite 1 347 réussis, 0 échec, 9 ignorés (L07 : 1 227) ; recettes HTTP 109/109 et Edge 59/59 ;
  CI verte sur le dernier commit de code.
- **SEC-06 reste P1 ouvert** (pas de mesure Docker/cgroup ni de charge soutenue).

## 2. SHA initial et final

- Initial : `8ddd3d8` (fin de L07 ; CI verte ; suite 1 227 / 0 / 9 / 0 xfail).
- Code mesuré par la campagne finale : `41bbb55`.
- Dernier commit de code et de tests : `1c1d5f3`, **CI verte (6/6)**. Différences de code depuis `41bbb55` :
  message du refus d'un octet nul en début de fichier (chemin d'erreur) et protocole des verrous de tickets sous
  POSIX (aucun effet sous Windows). Aucune n'est sur un chemin mesuré.
- Final : le commit de documentation qui complète ce rapport ; son SHA et sa CI sont dans la description de
  la PR #19.

## 3. Commits poussés

Poussés sans force au-dessus de `8ddd3d8` :

| SHA | Sous-lots | Contenu |
|---|---|---|
| `2ac76e2` | B, C, D | lecture par lots en colonnes, empreintes par codes entiers, delta par partitions, factorisation exacte |
| `1b7a592` | F, G | file d'imports bornée et équitable, limites de ressources explicables, fins de ligne (ING-35) |
| `f2b55c6` | A, E, I | benchmarks d'ingestion et de stockage, mesures de référence |
| `c4bea08` | C, D | caractères invisibles refusés (ING-34), court-circuit du réimport identique, matrice |
| `473ed7b` | F | attente asynchrone, réservations sur quota, prise atomique, scénarios multi-organisations |
| `41bbb55` | I | benchmark instrumenté (worker, file, totaux métier), mesures après L08 |
| `388c20b` | J | octet nul en début de fichier refusé avec sa ligne ; recette HTTP L08 |
| `bc0b724` | E, H, J | mesures finales, ADR D64-D67, file d'imports, disque, résultats reproductibles |
| `1c1d5f3` | F | verrous de tickets sûrs sous POSIX (constat de la CI Linux sur `41bbb55`) |

## 4. Audit des points chauds (L08-A)

Profil par étape sur le code d'avant (`8ddd3d8`, journal 141, 500 000 lignes, pic du processus 921 Mio en CSV,
1 113 Mio en incrémental) :

| Étape | CSV 500 000 | Incrémental 500 000 (4 dépôts) |
|---|---|---|
| préparation de la version (`_stage_version`) | 7,4 s, +324 Mio | 26,2 s (3 appels) |
| normalisation | 7,2 s, +341 Mio | 17,0 s (5 appels) |
| empreinte canonique | 5,6 s (2 appels) | **23,3 s (12 appels)**, +502 Mio |
| rapport de qualité | 3,2 s | 9,9 s |
| comparaison (delta) | 1,8 s, +190 Mio | 10,0 s |
| application (delta) | — | 10,4 s |
| lecture de la version active | — | 4,2 s (10 appels) |
| lecture du fichier / aperçu | 1,8 s / 1,8 s | 3,7 s (aperçus) |

Défauts découverts pendant l'audit et le benchmark :

- **ING-35** : un dépôt assemblé (annuel, ZIP, multi-fichiers) était écrit avec `\r\r\n` sous Windows, chaque
  ligne relue deux fois : refus « trop de lignes » dès 500 000 lignes ;
- **ING-34** : `pandas.factorize` et `groupby` coupent un texte au premier caractère nul, et `str.strip()`
  retire `\x1c`-`\x1f` en bord : deux codes distincts pouvaient fusionner sans message ;
- 16 667 séries courtes à 500 000 lignes : erreur 500 du worker sur le code d'avant (cause non isolée sur ce
  code ; aboutit après L08 avec 1 176 Mio) ;
- générateur du benchmark : 1 000 100 lignes au lieu de 1 000 000 (au-delà de la limite), corrigé.

## 5. Architecture de lecture progressive

Voir [INGESTION_PROGRESSIVE.md](INGESTION_PROGRESSIVE.md). En bref :

- le CSV est relu par lots de 50 000 lignes avec le profil de l'aperçu (aucune redétection ; fichier modifié
  depuis l'aperçu refusé) ;
- chaque lot est versé dans des colonnes à valeurs partagées (`ColumnBuilder`), sans liste de tables ni
  concaténation ;
- les limites de lignes et de cellules sont vérifiées pendant la lecture.

**Limites assumées :**

- la table normalisée reste entière dans le worker (bornée par 5 M cellules et 2 Gio) ;
- une feuille XLSX est encore collectée ligne à ligne.

ING-16 est donc **traité pour le CSV, partiel pour l'XLSX**.

## 6. Optimisation du profilage et de la qualité

Profil par étape, 500 000 lignes, avant → après :

| Étape | Avant | Après |
|---|---|---|
| normalisation | 7,2 s | 4,6 s |
| préparation de la version | 7,4 s | 4,4 s (empreintes série × mois du delta réutilisées) |
| empreinte canonique | 5,6 s | 2,9 s (codes entiers, tri `lexsort`, hachage par blocs ; mêmes octets hachés que la référence L07) |
| rapport de qualité | 3,2 s | 2,2 s |
| empreinte canonique, incrémental | 23,3 s | 12,05 s |
| pic du processus, CSV | 921 Mio | 581 Mio |
| pic du processus, incrémental | 1 113 Mio | 692 Mio |

Les contrôles de qualité sont inchangés : même détection d'anomalie dans le dernier lot que dans le premier
(test), même refus pour l'anomalie tardive à 100 000 et 500 000 lignes.

## 7. Optimisation du delta

- `delta.compare` compare d'abord les partitions série × mois par empreinte **recalculée depuis les tables**,
  puis ne joint en détail que les partitions qui diffèrent. Résultat identique à la comparaison complète L07
  (25 tests d'équivalence).
- Comparaison à 500 000 lignes : 1,8 s et +190 Mio avant, 0,6 s et +59 Mio après.
- **Réimport identique** (D66) :
  - la source n'est jamais reconnue à l'empreinte de son fichier, car la normalisation dépend de l'historique
    (D63) et une ancienne source doit être reconnue après une correction ;
  - court-circuit seulement si l'empreinte recalculée du dépôt égale l'empreinte enregistrée dans le manifeste
    vérifié de la version active ;
  - 16,60 s → 12,56 s (A/B alterné, 3 + 3 exécutions, import initial témoin inchangé).
- Non retenu : réutiliser la table active lue avant le verrou (gain < 0,5 s pour un raisonnement de concurrence
  supplémentaire).

## 8. Comparaison des formats de stockage

Mesures de `benchmark_storage.py`, 3 répétitions, `41bbb55` :

| Format | Table | Écriture | Taille | Lecture complète | Un mois | Une série |
|---|---|---|---|---|---|---|
| CSV gzip | 100 000 | 0,13 s | 0,29 Mio | 0,41 s | 0,05 s | 0,05 s |
| CSV gzip par mois | 100 000 | 0,14 s | 0,31 Mio | 0,38 s | 0,007 s | 0,08 s |
| CSV gzip | 500 000 | 0,63 s | 1,43 Mio | 1,81 s (+184 Mio) | 0,23 s | 0,20 s |
| CSV gzip par mois | 500 000 | 0,73 s | 1,52 Mio | 1,74 s (+183 Mio) | 0,02 s | 0,28 s |
| Parquet | — | **non mesuré** (PyArrow non installé) | | | | |
| DuckDB | — | **non mesuré** (non installé) | | | | |

Les deux formats mesurés restituent la table exactement (empreinte identique). Parquet et DuckDB sont
**étudiés** seulement (D64) : aucun chiffre n'est présenté pour eux.

## 9. Choix final et justification

**CSV gzip conservé** (D64) :

- la lecture complète d'une version (< 2 s, < 200 Mio à 500 000 lignes) pèse environ 8 % d'un import et
  n'est pas le goulot ;
- la taille est faible ;
- le découpage par mois n'accélère qu'une lecture mensuelle qu'aucun parcours n'utilise.

**Ce qui justifierait un changement :**

- lectures partielles fréquentes ;
- limite de lignes relevée ;
- PyArrow déjà requis par ailleurs ;
- besoin d'agrégations SQL.

Le contrat L01 ne dépend pas du format.

## 10. Fonctionnement de la file d'imports

Voir [FILE_IMPORTS.md](FILE_IMPORTS.md) et D65. En bref :

- **Stockage :** file SQLite locale.
- **Ordre de service :** tourniquet par organisation, puis ordre d'arrivée.
- **Capacité :** 1 traitement lourd par défaut.
- **Limites :** file de l'hôte ≤ 24 (défaut 20) ; 3 tickets par organisation ; attente bornée à 120 s.
- **Attente asynchrone :** une transaction courte par vérification, puis une pause qui n'occupe aucun fil.
- **Quotas :** la taille déclarée de chaque envoi en attente est réservée sur le quota de l'organisation et sur
  un budget d'hôte de 1 Gio.
- **Démarrage :** les droits sont revérifiés au démarrage.
- **Prise d'un ticket :** atomique, entre processus.
- **Redémarrage :** les tickets d'un processus mort sont clos et jamais rejoués.
- **Même espace :** une seconde opération sur le même espace reçoit 409 immédiatement (verrou d'espace).

## 11. Preuves d'équité entre organisations

- Test unitaire : trois demandes de A puis une de B sont servies dans l'ordre `a1, b1, a2, a3`, avec une
  concurrence maximale de 1. Par l'API : `a0, b, a1, a2`.
- **Recette HTTP sur un vrai serveur** (workers réels, journal 163) : A et B déposent au même moment. Aucune ne
  reçoit 409 et les traitements ne se chevauchent jamais.

  | Ticket | Attente | Traitement |
  |---|---|---|
  | dépôt de B | 0,006 s | 1,29 s |
  | dépôt de A | 1,28 s | 1,50 s |
  | import de B | 1,63 s | 2,68 s |
  | import de A | 2,85 s | 5,03 s |

  Chaque organisation ne voit que ses tickets ; les totaux publiés sont exacts pour les deux.
- Saturation globale : 429 pour toutes les organisations. Saturation d'une organisation : 429 pour elle seule.
  Dans les deux cas, rien n'est reçu.

## 12. Résolution d'ING-16 et d'ING-17

- **ING-17 : résolu.** Plus de refus 409 entre organisations ; la file est équitable, bornée et observable.
  Tests : `l08_queue` (18), `l08_api` (10), test de sécurité HTTP existant ; recette HTTP.
- **ING-16 : traité pour le CSV, partiel.**
  - Traité : lecture par lots en colonnes, limites pendant la lecture, empreintes et delta sans tables
    intermédiaires.
  - Reste : la table normalisée est entière dans le worker, et l'XLSX est collecté ligne à ligne. Les deux
    sont bornés par les limites existantes.
- **Découverts et résolus :** ING-34 (caractères invisibles) et ING-35 (fins de ligne), inscrits au registre et
  dans la matrice.

## 13. Durées avant / après

Voir [PERFORMANCE_ET_MEMOIRE.md](PERFORMANCE_ET_MEMOIRE.md) §2. Extraits, médianes pour le CSV (3 répétitions),
une répétition pour les autres :

| Scénario | Avant | Après | Écart |
|---|---|---|---|
| CSV 100 000 | 8,42 s | 6,52 s | −23 % |
| CSV 500 000 | 31,62 s | 22,31 s | −29 % |
| CSV 1 000 000 | 44,76 s | 43,88 s | non significatif |
| incrémental 500 000 | 123,88 s | 87,88 s | −29 % |
| XLSX 100 000 | 32,08 s | 25,03 s | −22 % |
| beaucoup de séries courtes 100 000 | 34,85 s | 26,03 s | −25 % |
| réimport identique (A/B) | 16,60 s | 12,56 s | −24 % |

Seuls les écarts supérieurs à la variabilité observée (±20 %) sont revendiqués.

## 14. Mémoire avant / après

Pic de mémoire physique (RSS) mesuré par l'OS ; jamais tracemalloc.

| Scénario | Worker avant → après | Combiné avant → après | Mémoire libre min. après |
|---|---|---|---|
| CSV 100 000 | 272 → 203 Mio | 436 → 365 Mio | 2,84 Gio |
| CSV 500 000 | 912 → 482 Mio | 1 145 → 704 Mio | 2,44 Gio |
| CSV 1 000 000 | 1 461 → 847 Mio | 1 776 → 1 142 Mio | 2,07 Gio (1,51 avant) |
| incrémental 500 000 | 964 → 475 Mio | 1 244 → 783 Mio | 2,41 Gio |
| peu de séries longues 500 000 | 916 → 489 Mio | 1 150 → 711 Mio | 2,55 Gio |
| beaucoup de séries courtes 100 000 | 563 → 332 Mio | 728 → 491 Mio | 2,72 Gio |

Le parent (API et benchmark dans le même processus) reste stable : 635 Mio à 1 million de lignes, avant comme
après. Ce n'est pas la mémoire d'une API seule.

## 15. Stockage avant / après

- Taille stockée identique pour tous les scénarios, sauf annuel, ZIP et XLSX : −0,1 Mio (table assemblée sans
  `\r` en trop).
- Octets temporaires au plus 154 Mio à 1 million de lignes, inchangés.
- Espace disque (L08-H, journal 157) : environ 41 % d'un espace est fait de copies (`data/sources`, `upload/`).
  **Rien n'est supprimé** ; les pistes sont documentées (PERFORMANCE_ET_MEMOIRE.md §7).

## 16. Résultats par format et volume

| Format | Volumes mesurés | Résultat |
|---|---|---|
| CSV | 1 k, 10 k, 100 k, 500 k, 1 M (×3) | tous publiés, totaux exacts |
| incrémental (initial, ajout, correction, réimport) | 10 k, 100 k, 500 k | résultats `initial, append, correction, unchanged` identiques avant/après |
| annuel (assemblage) | 100 k, 500 k | publiés (500 k : échouait avant) |
| ZIP | 100 k, 500 k | publiés (500 k : échouait avant) |
| XLSX | 10 k, 100 k | publiés |
| peu de séries longues | 100 k, 500 k | publiés |
| beaucoup de séries courtes | 100 k, 500 k | publiés (500 k : échouait avant ; 119 s, 1 176 Mio) |
| anomalie tardive | 100 k, 500 k | refusés (422) avant et après, rien publié |
| au-delà de la limite | 1,1 M | refusé à l'aperçu (422) avant et après |

**Non mesurés :**

- 2 M lignes : au-delà de la limite ;
- XLSX au-delà de 100 k ;
- toute mesure sous Docker ou sous Linux natif.

## 17. pytest avant / après

| Ensemble | Avant (`8ddd3d8`) | Après (`1c1d5f3`, journal 161) |
|---|---|---|
| Suite complète | 1 227 réussis, 0 échec, 9 ignorés, 0 xfail | **1 347 réussis, 0 échec, 9 ignorés, 0 xfail** |
| Nouveaux tests L08 | — | 120 (`l08_streaming` 25, `l08_delta` 25, `l08_invalid_chars` 19, `l08_queue` 18, `l08_api` 10, `l08_exact` 9, `l08_reimport` 7, `l08_resources` 7) |
| Lint CI (`flake8 --select=E9,F63,F7,F82`) | 0 | 0 |

- Aucun test retiré, aucun skip ni xfail ajouté, aucune assertion métier affaiblie.
- Deux assertions de tests L08 ont été corrigées parce qu'elles étaient mal posées :
  - une attente de refus pour un ZIP dont un seul membre contient un NUL : le comportement attendu est la mise
    de côté notée (règle L05) ;
  - le dictionnaire global des créneaux « vide », remplacé par « ce créneau libéré ».

## 18. Recettes HTTP et navigateur

**HTTP : 109/109** (journal 163, `recette-l08/http2`, code `1c1d5f3`, comptes neufs). 100 contrôles hérités de
L02 à L07, plus 9 contrôles L08 :

- deux organisations au même moment ;
- traitements jamais simultanés ;
- visibilité par organisation ;
- limites par défaut et absence de chemin interne ;
- totaux exacts ;
- réimport identique sans nouvelle version ;
- octet nul refusé avec sa ligne ;
- caractère de contrôle refusé, rien publié ;
- zéros initiaux exacts.

Une première exécution sur `41bbb55` (journal 159) donnait 108/109 : un octet nul dans les 4 096 premiers
octets était refusé sans numéro de ligne. Corrigé dans `388c20b`.

**Edge headless : 59/59** (journal 165, `recette-l08/edge/preuves`), 0 exception JavaScript, 0 erreur console
hors réseau. L08 ne change aucun écran ; cette recette vaut non-régression. Les messages de refus visibles
par l'utilisateur sont vérifiés par HTTP.

Recette visuelle manuelle : non faite (facultative).

## 19. Tests de sécurité et incidents simulés

Tests automatisés, tous verts :

| Incident | Comportement vérifié |
|---|---|
| redémarrage brutal pendant un import | ticket clos « interrompu », jamais rejoué |
| droits retirés pendant l'attente | refus au démarrage, créneau libéré |
| version de données changée pendant l'attente | `plan_stale`, rien publié |
| deux processus réclament le même ticket | une seule prise ; jamais deux imports simultanés (8 fils, 2 processus) |
| nettoyage concurrent des verrous et des fichiers temporaires | jamais le verrou d'un ticket vivant ; chaque créneau ses répertoires |
| administrateur de la plateforme | ses organisations membres et des compteurs anonymes seulement |
| ticket d'une autre organisation | 404 |
| file pleine | 429 avant réception |
| quota dépassé par des envois en attente | 413 |
| attente expirée | 503, rien traité |
| annulation | 409 pour la requête annulée |
| manifeste altéré, empreinte forgée | court-circuit refusé, comparaison complète |
| octet nul, caractères de contrôle | CSV, XLSX forgé, ZIP, multi-fichiers, import incrémental : refus ou mise de côté notée, version active intacte |

**Protections du module 02 :** CSRF, RBAC, isolation des organisations et absence de chemin interne dans les
réponses, toutes inchangées et vérifiées par la recette.

**Constat de la CI Linux sur `41bbb55` :** une course réelle, propre à POSIX, dans le nettoyage des verrous
de tickets. L'issue était sûre (ticket expiré, jamais exécuté deux fois), mais l'échec était inutile.
Corrigée et testée dans `1c1d5f3`.

## 20. GitHub et CI

- Branche `feature/module-03-data-engineering`, poussée sans force ; PR #19 en brouillon, **non fusionnée** ;
  description mise à jour (L00-L08).
- CI par commit :

  | Commit | CI |
  |---|---|
  | `2ac76e2`, `1b7a592` | non déclenchée séparément (poussés avec `f2b55c6`) |
  | `f2b55c6` | verte |
  | `c4bea08`, `473ed7b` | non déclenchée séparément (poussés avec `41bbb55`) |
  | `41bbb55` | **rouge** : job Linux, `test_concurrent_orphan_cleanup_never_removes_a_live_ticket_lock` et `test_each_slot_cleans_only_its_own_orphan_directories` (voir §19) ; jobs Windows verts |
  | `388c20b` | non déclenchée séparément (poussé avec `bc0b724`) |
  | `bc0b724` | rouge (même test de file sous Linux) |
  | `1c1d5f3` | **verte (6/6)** |
  | `e5f01e1` (documentation) | **rouge** : job Linux, `test_async_wait_does_not_hold_api_threads` (`assert 8 < 8`) ; 5 autres jobs verts |
  | commit suivant (test) | voir la description de la PR |

  **Échec de `e5f01e1` :** le code de la file n'a pas changé depuis `1c1d5f3` (vert). Les 8 attentes du test
  démarrent ensemble ; sur l'exécuteur Linux, leurs tours (transactions courtes dans le réservoir de fils)
  ont coïncidé sur un échantillon, d'où 8 jetons empruntés à cet instant. L'assertion `max < 8` testait cette
  coïncidence, pas la propriété. Elle est remplacée par une mesure d'occupation dans la durée : au plus un quart
  des échantillons à 8 jetons, médiane ≤ 2 (inchangée). Preuve que le test reste discriminant : une mutation
  où l'attente garde son fil pendant la pause est refusée (40 échantillons sur 40 à 8 jetons). Le test
  corrigé passe 15 fois sur 15 en local. Aucun skip, aucun xfail.
- Les traces d'erreur des fichiers `baseline_l08_{csv,multi,shapes}.json` contenaient des chemins locaux :
  retirés dans `bc0b724` (ils restent dans l'historique de `f2b55c6`, sans réécriture).

## 21. État de SEC-06

**P1, ouvert, partiellement traité.** Tableau critère par critère : `docs/security/SECURITY_TEST_REPORT.md`,
section L08.

| Statut | Critères |
|---|---|
| Mesuré | charge nominale jusqu'à 1 M lignes, RSS des processus, stockage temporaire, intégrité après rejet (Windows) |
| Testé | délais et annulation, API utilisable pendant un import, concurrence entre processus |
| Non mesuré | RSS cgroup sous Docker ; Linux natif ; charge HTTP soutenue |
| Documenté | la table normalisée reste en mémoire (pas de traitement de bout en bout hors mémoire) |

## 22. Limites et risques résiduels

- **Table en mémoire :** la table normalisée reste entière dans le worker. 847 Mio à 1 M lignes ; 1 176 Mio
  pour 16 667 séries courtes à 500 000 lignes, le cas le plus lourd mesuré (plafond 2 Gio).
- **XLSX :** collecté ligne à ligne (ING-16 partiel) ; 25 s et 228 Mio à 100 000 lignes.
- **Durée à 1 M lignes :** pas de gain démontré. La normalisation et la préparation de la version dominent
  (9,4 s chacune).
- **Copies sur disque :** environ 41 % de l'espace d'un espace synthétique ; journal d'audit sans rotation ;
  purge reportée (D62).
- **Mesures :** une seule répétition hors CSV ; variabilité de la machine jusqu'à ±20 %.
- **File d'imports :** locale à l'hôte (SEC-08) ; pas de file multi-hôte.
- **Non mesuré :** Docker/cgroup, Linux natif, plusieurs imports lourds simultanés (`HORIZON_IMPORT_CONCURRENCY`
  > 1), charge HTTP soutenue.
- **Docs antérieures :** des documents de lots précédents (`AUDIT_INGESTION_EXISTANTE.md`,
  `BILAN_TRANSITION_MODULE_02.md`) citent des chemins locaux de la machine ; hors périmètre L08.
- **Recette visuelle manuelle :** non faite.

## 23. Recommandations pour L09

1. Exposer l'état de la file dans le parcours d'import (position, attente, annulation) en réutilisant
   `GET/DELETE /api/imports/queue`, sans changer ses contrats ni ses limites.
2. Afficher dans l'assistant les nouveaux refus explicites : caractère invisible (colonne et exemple), octet nul
   (ligne), file pleine (429), quota (413).
3. Garder la règle « une opération par espace » (409 immédiat) et la revérification des droits au démarrage
   pour toute nouvelle route d'import.
4. Ne pas relever `MAX_IMPORT_ROWS` ni la capacité de la file sans une campagne de mesure dédiée ; sinon,
   traiter d'abord la lecture XLSX par lots et le traitement hors mémoire.
5. Avant toute exposition publique : mesure Docker/cgroup et Linux pour SEC-06, sur données synthétiques.
6. Plus tard, à décider : déduplication de `upload/` avec `raw/`, retrait de `data/sources` quand le pipeline
   lira la version active, rotation du journal d'audit.

## Verdict

**GO CONDITIONNEL pour M03-L09**, sous réserve de l'autorisation explicite de l'utilisateur. L09 n'est pas
commencé.

**Justification :**

- objectifs L08 démontrés sur le code final :
  - mémoire en forte baisse et mesurée jusqu'à 1 million de lignes ;
  - résultats métier identiques (empreintes et totaux) ;
  - file d'imports équitable, bornée et testée jusqu'aux incidents ;
  - ING-17 résolu ; ING-34 et ING-35 découverts et résolus ;
  - réimport identique accéléré sans contrôle retiré ;
  - format de stockage décidé sur mesures ;
- suite 1 347 / 0 / 9, recettes HTTP 109/109 et Edge 59/59, CI verte sur `1c1d5f3` ;
- aucune protection du module 02 affaiblie, aucune limite de sécurité relevée, aucune suppression.

**Conditions** (elles ne bloquent pas le développement local de L09, mais bloquent toute exposition publique
ou tout relèvement des limites) :

- SEC-06 reste P1 ouvert : mesure Docker/cgroup et Linux à faire ;
- ING-16 partiel (XLSX, table normalisée en mémoire) : ne pas relever les limites de volume sans le traiter ;
- la CI du commit final de documentation doit être verte (vérifiée dans la description de la PR).
