# Module 03 — Plan de validation

Objectif : rendre chaque lot de [PLAN_IMPLEMENTATION.md](PLAN_IMPLEMENTATION.md) vérifiable par des preuves
reproductibles, sans données réelles et sans dépasser les ressources de la machine locale (16 Go, souvent moins
de 2 Go libres).

## 1. Principes

- **Données synthétiques uniquement.** Générateurs déterministes (`numpy.random.default_rng(seed)`, graine
  fixée par entreprise), écrits dans un `tmp_path`. Jamais `workspaces/`, `models/` ni `reports/` réels.
- **Références indépendantes du code testé.** Les totaux et comptes attendus viennent du générateur (il sait
  ce qu'il a écrit), pas de la fonction testée.
- **Une preuve = commande + version + SHA + résultat exact.** Journal par lot dans le dossier QA.
- **Sondes inversées.** P01-P13 et C01-C08 de l'audit deviennent des tests : `xfail(strict=True)` tant que le
  défaut existe, tests normaux une fois corrigés.

## 2. Entreprises synthétiques

Paramètres communs : 2023-01-01 → 2024-12-31 (731 jours) sauf mention contraire. Chaque scénario garde une
taille par défaut de moins de 50 000 lignes, en restant paramétrable.

| | Structure | Difficultés | Comportement attendu | Références calculées par le générateur | Erreurs à détecter | Transformations autorisées | Contrôles de conservation | Critères d'acceptation |
|---|---|---|---|---|---|---|---|---|
| **A** Commerce FR | 1 CSV cp1252, `;`, décimales `,`, en-têtes accentués (`Date;Code article;Libellé;Qté vendue;Prix unitaire`), 3 magasins, 40 produits | encodage, accents, décimales, espace insécable de milliers | import du fichier seul sans erreur ; aperçu identique à l'import | Σ quantités, Σ CA, nombre de séries | aucune | agrégation au jour | Σ quantités et nombre de (magasin, produit) identiques | P03 conforme ; mapping complet sans question |
| **B** Excel anglais | XLSX : feuilles `Sales` (titre sur 2 lignes), `Products`, `Notes` (texte libre) ; dates en cellules date ; codes `SKU` numériques sur 5 chiffres | en-tête décalé, feuille non tabulaire, zéros initiaux, formules | `Sales` = ventes, `Products` = catalogue, `Notes` ignorée avec note | Σ quantités, libellés | perte des zéros initiaux si cellule numérique (question proposée) | rattachement du catalogue | Σ quantités ; 100 % des produits reliés après décision | C03, C04 conformes |
| **C** Multi-fichiers | `ventes.csv` (magasin, produit, date, qté), `produits.xlsx`, `magasins.csv`, `promotions.csv` (périodes), `stocks.csv` (hebdomadaire), `calendrier.csv` | clés en doublon dans les dimensions, lignes non appariées, promotions futures | jointures par cardinalité contrôlée, conflits rapportés, promotions futures → plan | Σ quantités, nombre de jours en promotion, taux de rattachement | catalogue n-n, magasin inconnu | rattachements, développement des périodes | Σ quantités et lignes de faits **égaux** avant et après chaque rattachement | C01, P09 conformes ; rapport de cardinalité complet |
| **D** Journalier agrégé | 1 CSV `date,total_ventes` (un seul total par jour, pas de produit) | aucune clé produit | **refus expliqué** (le contrat exige un produit) ou produit implicite **sur décision explicite** (À VALIDER) ; jamais de désagrégation | — | absence de produit | aucune sans décision | — | message de refus clair ; aucune série fabriquée |
| **E** Volume | 20 magasins × 3 000 produits, 730 j, ventes intermittentes (≈ 4 M de lignes au palier maximal, paramétrable) | mémoire, temps, limites M02 | accepté sous les limites, ou refusé proprement au-delà | Σ quantités, nombre de séries | dépassement des limites (lignes, cellules, temps) | agrégation | Σ quantités | pic RSS et temps conformes au §5 ; refus propre au-delà, données précédentes intactes |
| **F** Sales | CSV avec 3 % de dates invalides, 2 % de doublons exacts (avec n° de ligne), doublons partiels, quantités textuelles, cellules vides, une date en 1970, un paquet de ventes réelles isolé | qualité | rapport de qualité **avant** publication ; chaque anomalie classée et chiffrée ; refus si > 1 % de dates illisibles (comportement actuel conservé et expliqué) | comptes exacts de chaque anomalie injectée | toutes les anomalies injectées | celles décidées | Σ quantités des lignes valides = attendu | chaque anomalie injectée apparaît avec son compte exact ; P08 : décision requise |
| **G** Retours | lignes de ticket avec ventes, retours négatifs, annulations (`statut=annulé`), une journée à total négatif | sémantique de la cible | `quantity_returned` séparé ; cible = choix explicite ; annulations proposées à l'exclusion | Σ ventes brutes, Σ retours, Σ annulées | — | exclusion des annulations ; choix brute / nette | Σ brutes − Σ retours − Σ annulées = Σ nette | P06 : même cible quel que soit le nombre de lignes de retour |
| **H** Incrémental | 4 dépôts : janvier-juin, juillet-décembre, octobre-décembre corrigé (chevauchement), juillet-décembre renommé et réordonné | idempotence, chevauchements | dépôt 2 : ajout ; dépôt 3 : correction **proposée** avec delta ; dépôt 4 : « déjà importé » | empreinte canonique attendue de chaque état | conflits de valeurs sur la plage chevauchée | ajout, correction décidée | lignes hors plage corrigée identiques à l'octet ; versions antérieures restaurables | P11, P12 conformes ; 3 versions publiées, pas 4 |
| **I** Intermittent | 200 séries dont 70 % de jours sans vente, 10 % de jours fermés (`calendrier.csv`), ruptures (stock 0) | zéros, fermetures, ruptures | `day_status` distingue `observed` (0 réel), `closed`, `stockout`, `unknown` | nombre de jours par statut | — | statuts | nombre de jours par statut = généré | P07 conforme |
| **J** Identifiants piégés | codes `00123` / `123`, `A-1` / `A1` (produits **distincts**), dates `01/02/2024` à `12/12/2024` en MM/JJ, EAN de 13 chiffres en texte et en nombre | identité, dates ambiguës | aucune fusion sans décision ; question sur l'ordre jour/mois | nombre de produits distincts | fusion silencieuse, inversion de dates | groupes de codes **décidés** | nombre de séries = généré | P01, C05 conformes |

Chaque générateur produit aussi un fichier `expected.json` (totaux, comptes, statuts) qui sert d'oracle.

### 2.1 Entreprises K à X (mapping, L03)

Définies dans `tests/module03/m03_mapping_cases.py`, avec un mapping de référence écrit à la main ; vérifiées
par `tests/module03/test_m03_mapping_companies.py`. A à J sont réutilisées pour leurs en-têtes réels.

| | Situation | Attendu |
|---|---|---|
| **K** | abréviations FR (`Dt`, `Réf art`, `Lib art`, `Qté`, `PU HT`, `Mag`) | tout reconnu au niveau fort ; prix ← `Qté` demande confirmation |
| **L** | EN : `Units`, `Unit Price`, `Sales Amount`, `Revenue` | quantité = `Units` ; montants jamais pris pour la quantité ; relation q × p expliquée |
| **M** | ES : `Fecha`, `Código producto`, `Cantidad vendida`, `Importe` | mapping complet ; `Importe` gardé |
| **N** | DE : trois dates (commande, vente, livraison) | date = `Verkaufsdatum` ; les autres demandent confirmation en citant la date de vente |
| **O** | PT : vente au poids (`Peso (kg)`), `Código` + `Produto` | quantité au poids au niveau moyen ; le code identifie, le nom sert de libellé |
| **P** | en-têtes FR, EN, ES, DE mélangés | mapping complet |
| **Q** | chiffre d'affaires seul | aucune quantité déduite ; question bloquante ; import seulement après confirmation |
| **R** | ventes, stock de fin de journée, commandes fournisseur | stock et ventes distingués ; commandes → confirmation |
| **S** | prix HT et TTC, remise %, TVA, montant TTC | prix ambigu HT / TTC ; remise % = promotion ; TVA et % refusés comme quantité |
| **T** | réimport, puis « Mesure » qui devient décimale | mémoire réutilisée, puis ignorée et signalée |
| **U** | en-têtes japonais, identifiants Unicode (NFC / NFD) | rien au niveau fort ; valeurs et noms conservés tels quels ; abstention sur le produit |
| **V** | deux organisations, « Volume » = ventes chez l'une, stock chez l'autre | chaque organisation retrouve son sens ; une troisième ne reçoit rien |
| **W** | deux fichiers JJ/MM et MM/JJ, virgule et point décimal | chaque fichier lu avec sa convention (ING-33) |
| **X** | `Valeur`, `Nombre`, `Total` sans indice | abstention et question ; la colonne choisie par l'utilisateur est confirmée |

## 3. Matrice de tests par lot

| Lot | Unitaires | Intégration | Fonctionnels / API | Sécurité (M02) | Non-régression M01 |
|---|---|---|---|---|---|
| L00 | déterminisme des générateurs | sondes `xfail` strictes | — | — | — |
| L01 | contrat, JSON Schema, validation | sortie actuelle de `normalize` conforme au contrat | — | — | suite complète |
| L02 | matrice encodages × séparateurs × conventions numériques ; BOM — **fait** (`test_m03_reader.py`) | aperçu = import (A-J) — **fait** | dépôt d'un fichier seul cp1252 — **fait** (HTTP 24/24) | limites de lignes, cellules, colonnes, ZIP inchangées — **vérifié** | suite complète — **verte** |
| L03 | cas FR/EN/ES/DE/PT, ambiguïtés, montant / quantité — **fait** (`test_m03_mapping*.py`, K-X) | mémoire par organisation — **fait** | parcours de correction — **fait** (HTTP 37 contrôles) | **isolation de la mémoire A / B** — **vérifié** | suite complète — **verte** |
| L04 | chaque règle : proposition / application / refus | `legacy-v0` à l'identique | rapport de qualité avant publication | — | — |
| L05 | cardinalités, conflits, conservation exacte, plan — **fait** | C, AO à BB ; propriétés à graines 0-11 — **fait** | BC à BF par l'API ; HTTP (L05) et Edge headless (recouvrement décidé dans l'interface) — **fait** | plan d'un autre espace ou d'une autre organisation refusé, option forgée 422, lecteur 403 — **vérifié** | suite complète ; entraînement après assemblage ; benchmark 1k → 500k |
| L06 | manifestes, empreintes exactes (canonical-v2, BY) — **fait** (`test_m03_l06_versioning.py`) | **pannes injectées** aux étapes 1 à 12, arrêts brutaux (BN, BO), lecteur concurrent, BG à BY — **fait** | versions, retour arrière confirmé, rétention par l'API (`test_m03_l06_api.py`) ; HTTP et Edge headless — **fait** | lecteur 403, autre organisation 404, quota avant publication ; sauvegarde / restauration sur un autre chemin — **vérifié** | `test_training_queue*` (schéma 6), empreinte d'entrée v2 au claim, entraînement lié à une version — **vert** |
| L07 | delta, modes, migrations — **fait** (`test_m03_l07_*.py`) | H complet, BZ+ (CA, CC, CE), mensuel 2 ans, pannes, concurrence — **fait** | scénario H et correspondance par l'API ; HTTP et Edge (3 modes) — **fait** | plan d'une autre organisation / forgé `plan_stale`, lecteur 403, autre organisation 404 — **vérifié** | import pendant un entraînement : 409 ; entraînement après ajout, modèle antérieur signalé — **vert** |
| L08 | lecture par blocs = lecture entière (empreinte) — **fait** | E par paliers, file d'imports — **fait** | HTTP et Edge L08 (60 contrôles) — **fait** | limites du worker (Job Object / RLIMIT) — **vérifié** | suite complète — **verte** |
| L09 | parcours guidé (sessions, reprise) — **fait** | — | Edge headless A, C, F, H (45 contrôles), console sans erreur — **fait** | matrice rôle × route × organisation ; CSRF ; CSP — **vérifié** | parcours entraînement / annulation — **vert** |
| L10 | autorisation d'entraînement (24 cas), parité des anciennes routes — **fait** | file : révocation pendant `check`, double soumission — **fait** | HTTP 144 contrôles (dont pipeline ML réel en 14 étapes), Edge L08/L09, accessibilité 375/768/1366 px — **fait**, deux ordres d'exécution | CSRF/CSP/RBAC inchangés ; recette multi-organisation — **vérifié** | suite complète sur le SHA final — voir [RAPPORT_L10.md](RAPPORT_L10.md) |

## 4. Suite de non-régression (référence du commit `3006a97`)

Mesurée pendant l'audit, Windows 11, Python 3.14.1, venv isolé :

| Ensemble | Résultat de référence |
|---|---|
| Suite complète `pytest tests` | **360 réussis, 4 échoués, 5 ignorés**, 19 avertissements, 227 s |
| Échecs connus (antérieurs, hors ingestion) | `test_config_paths::test_ambiguous_and_external_paths_are_not_rewritten`, `test_config_paths::test_legacy_sqlite_queue_paths_rebase_after_workspace_move`, `test_job_concurrency::test_submission_applies_backpressure_before_spawning`, `test_job_concurrency::test_job_history_prunes_only_old_terminal_records` (analyse : [BILAN_TRANSITION_MODULE_02.md](BILAN_TRANSITION_MODULE_02.md) §4) |

**Règle.** Un lot ne peut ni ajouter d'échec ni retirer un test existant. Les 4 échecs connus sont suivis
séparément (dette du module 01) et ne masquent pas les nouveaux. La comparaison se fait sur la liste
nominative des tests, pas sur les seuls totaux.

### Référence L00 (ensemble ciblé ingestion + sécurité + pipeline périodique)

Même commande, avant et après chaque lot ([RAPPORT_L00.md](RAPPORT_L00.md) §4) :

| Ensemble | Base `a7fd387` | Après L00 |
|---|---|---|
| Tests existants ciblés (102) | 99 réussis, 3 ignorés (Linux uniquement) | identique |
| `tests/module03` | — | 124 réussis, 64 xfail stricts, 0 xpass |

> **Correctif.** Après L00, `tests/module03` compte 129 réussis, car il intègre le correctif `82d857d` et ses
> 3 tests de garde-fou ; ce total inclut `test_phase1_flow`, rétabli par ce même correctif.

### Référence L01

| Ensemble | Résultat |
|---|---|
| `tests/module03` + `test_phase1_flow` | 215 réussis (dont 86 pour le contrat), 64 xfail stricts, 0 xpass |
| Suite complète | **573 réussis, 4 échoués (WIN-SUITE-01), 5 ignorés, 64 xfail, 0 xpass** (avant consolidation) ; 369 identifiants de référence tous présents ([RAPPORT_L01.md](RAPPORT_L01.md) §4) |

### Référence après consolidation du 17/12/2026 (`main` = `2c80365`, fusionné dans la branche M03)

| Ensemble | Résultat |
|---|---|
| Socle `main` (suite complète Windows) | **394 réussis, 0 échoué, 5 ignorés**. WIN-SUITE-01 est corrigé ; ING-05 apporte 26 tests. Log : `maintenance/logs/20-consolidated-full-suite.log` |
| `tests/module03` + `test_phase1_flow` | **222 réussis, 57 xfail stricts, 0 xpass**. Les 7 xfail ING-05 sont devenus XPASS, puis ont été retirés |

Les 4 échecs WIN-SUITE-01 ne sont plus des « échecs connus » : **tout échec est désormais une régression**.

### Référence L02 (17/12/2026, branche M03 après `main` = `0606f28`)

| Ensemble | Base `1ee4de3` | Après L02 |
|---|---|---|
| `tests/module03` | 220 réussis, 57 xfail | **351 réussis, 30 xfail stricts, 0 xpass** |
| Suite complète | 620 réussis, 9 ignorés, 57 xfail | **751 réussis, 9 ignorés, 30 xfail, 0 échec** |
| Identifiants collectés | 686 | 790, aucun disparu (+103 `test_m03_reader`, +1 traçabilité) |
| Recette HTTP (instance isolée, mode léger) | — | 24 contrôles sur 24 ([RAPPORT_L02.md](RAPPORT_L02.md) §8) |
| Benchmark lecteur | — | 999 999 lignes : 11,8 s de profilage, 3,4 s de relecture, quantités exactes (§9) |

Script de recette HTTP : à refaire depuis `RAPPORT_L02.md` §8 (scénarios listés) ; non versionné, car il crée
des comptes synthétiques dans une base d'authentification.

**Règle ajoutée (L01).** Le point de contrôle de tout lot qui ajoute un fichier de configuration pytest
(conftest, plugin, `pytest.ini`) **inclut la suite complète**. L'ensemble ciblé n'a pas vu la régression
corrigée par `82d857d`.

**Règle ajoutée.** Un XFAIL qui devient XPASS fait échouer la suite. Il faut retirer le marqueur et mettre à
jour [MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md) dans le même commit.

## 5. Benchmark reproductible (L08, contribution à SEC-06)

- **Script.** `tests/performance/benchmark_ingestion.py`, qui étend `benchmark_imports.py`.
- **Paliers.** Entreprise E à 10 k, 100 k, 500 k, 1 M, puis 2 M lignes, en CSV, XLSX et ZIP. Le palier
  suivant n'est lancé que si :
  - le précédent passe ;
  - la RAM libre mesurée avant lancement dépasse 2 × le pic du palier précédent.
- **Mesures.**
  - Temps mur.
  - Pic RSS de l'**enfant** et du **parent** API (échantillonnage à 100 ms).
  - Octets temporaires.
  - Taille stockée.
  - Empreinte canonique de sortie (identique entre variantes).
- **Comparaisons.** Lecture actuelle contre lecture par blocs ; stockage CSV gzip contre Parquet (seulement si
  la décision d'ajouter PyArrow est envisagée, et dans un venv séparé).
- **Conditions.**
  - Aucun autre job lourd en parallèle.
  - Machine décrite : OS, CPU, RAM totale et libre, version de Python.
  - Résultats rattachés au SHA.
  - Trois répétitions, médiane rapportée.
- **Hors de portée locale.** Mesure cgroup Docker (`docker stats`, `memory.peak`) : seulement sur une machine
  disposant de ressources libres, via un projet Compose QA isolé.
- **Réalisé (L08).** Voir [PERFORMANCE_ET_MEMOIRE.md](PERFORMANCE_ET_MEMOIRE.md) : paliers 1 k à 1 M lignes en
  CSV, 100 k et 500 k en annuel et ZIP, 10 k et 100 k en XLSX, incrémental, formes extrêmes, anomalie tardive,
  dépassement de limite ; avant `8ddd3d8` et après `41bbb55`, empreintes et totaux vérifiés. Écarts au plan :
  - **2 M lignes non mesuré** : au-delà de `MAX_IMPORT_ROWS` (1 M) ; le refus contrôlé est mesuré à 1,1 M ;
  - **XLSX et ZIP non mesurés à 1 M** (XLSX limité à 100 k : 25 s déjà ; ZIP à 500 k) ;
  - **trois répétitions pour le seul scénario CSV** ; une répétition pour les autres (écart entre exécutions
    jusqu'à ±20 %, signalé) ;
  - échantillonnage du worker à 25 ms, et pic exact publié par le worker lui-même ;
  - Parquet et DuckDB **non mesurés** (non installés, D64) ;
  - mesures Docker / cgroup **non réalisées** (aucun Docker en L08).

## 6. Critères de clôture du module 03

1. Tous les constats ING de priorité P1 sont corrigés : sonde verte et test dédié.
2. Les 10 entreprises sont vertes de bout en bout (A, C, F et H aussi dans le navigateur).
3. Conservation prouvée sur chaque scénario (§2).
4. Suite complète : aucun nouvel échec par rapport au §4, sous Windows et Linux ; Python 3.11 exécuté au moins
   une fois (CI ou hôte).
5. Isolation M02 étendue aux nouvelles routes et verte.
6. Benchmark L08 publié ; SEC-06 mis à jour avec les mesures (pas forcément clos).
7. Documentation utilisateur et technique à jour ; contradictions de documentation résolues.
