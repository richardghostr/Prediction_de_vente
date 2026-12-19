# Module 03 — Architecture cible de l'ingestion adaptative

Statut : **proposition à valider**. Aucune ligne de code n'est écrite. Les décisions marquées « À VALIDER » sont
reprises dans le bilan final. Base : audit [AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md) du commit
`3006a97`.

## 1. Principes directeurs

1. **Rien n'est décidé en silence.** Toute transformation qui change une valeur, une clé ou la cible est une
   *règle versionnée*. Elle est *proposée* avec ses conséquences chiffrées, puis *appliquée* après décision ;
   une valeur par défaut explicite et journalisée est acceptée. Corrige ING-01, 07, 08, 10, 12.
2. **Le brut est immuable, le reste est dérivé et rejouable.** Données brutes adressées par leur contenu →
   version de données normalisée → features → modèles. Chaque niveau cite l'identifiant du précédent.
   Corrige ING-05, 14, 15.
3. **Publication atomique, lecture épinglée.** Une version de données est construite en *staging*, validée,
   puis publiée en remplaçant un pointeur. Un entraînement épingle une version, et un import ultérieur ne la
   modifie pas. Corrige ING-05 et préserve les acquis du module 01.
4. **Déterministe et local.** Heuristiques explicables, scores non présentés comme des probabilités, aucun
   service externe. Même entrée + mêmes décisions + même version de politique = même version de données
   (empreinte identique).
5. **Séparation transport / domaine.** Un paquet `src/ingestion/` sans dépendance FastAPI. Les routes et le
   worker borné l'appellent. Corrige ING-23.
6. **Ne pas abaisser le module 02.** Autorisation avant tout travail coûteux, limites d'import, worker borné,
   quotas, isolation par organisation : tout est conservé. Les nouvelles données sont rangées sous
   l'arborescence de l'espace, donc couvertes par les sauvegardes existantes.

## 2. Vue d'ensemble

```mermaid
flowchart LR
  subgraph HTTP["src/serve (transport)"]
    R1["POST /imports (dépôt)"] --> AUTHZ["autorisation + quotas + slot"]
    R2["GET /imports/{id} (profil, mapping, qualité, delta)"]
    R3["POST /imports/{id}/decisions"]
    R4["POST /imports/{id}/publish"]
  end
  subgraph W["Worker d'import borné (Job Object / RLIMIT)"]
    RD["reader : encodage strict, séparateur, conventions numériques, feuilles"]
    PF["profiler : profils de colonnes"]
    MP["mapping : candidats + preuves + ambiguïtés"]
    AS["relations : cardinalités, conservation"]
    NR["normalizer : règles versionnées (proposées / appliquées)"]
    QA["quality : rapport pré-publication"]
    DL["delta : comparaison avec la version courante"]
  end
  subgraph S["Stockage de l'espace (fichiers immuables)"]
    RAW[("raw/sha256/…")]
    IMP[("imports/import_id/ manifest.json, profile, mapping, decisions, quality")]
    DSV[("datasets/version_id/ data + manifest")]
    CUR["datasets/current.json (pointeur atomique)"]
    MEM[("mémoire de mapping de l'organisation (versionnée)")]
  end
  AUTHZ --> W
  RD --> PF --> MP --> AS --> NR --> QA --> DL
  RD --> RAW
  W --> IMP
  R4 -->|"verrou d'espace + os.replace"| CUR
  NR --> DSV
  CUR --> TR["Entraînement (module 01) : épingle dataset_version_id"]
  TR --> RUN[("runs/run_id/run.json → dataset_version_id")]
  MP <--> MEM
```

## 3. Contrat canonique `horizon.sales.v1`

> **Remplacé par la version implémentée (L01) :** [CONTRAT_CANONIQUE.md](CONTRAT_CANONIQUE.md)
> (`horizon.sales` 1.0.0). Les écarts avec la proposition ci-dessous sont listés à son §11. Exemples :
> `observation_status` remplace `day_status` ; mesures brute, retournée et nette séparées ; magasin implicite
> déclaré au niveau du jeu.

Un contrat **unique**, versionné, exporté en JSON Schema, inspiré du *Table Schema* de Frictionless Data
(champs, types, contraintes, clés). Il remplace `FIELDS`, `assemble.CONCEPTS` et le vocabulaire de
`colmatch`, qui devient la *connaissance de reconnaissance* et non le contrat.

### 3.1 Table de faits `sales_daily` (sortie normalisée)

| Champ | Type | Oblig. | Contraintes / unités | Remarques |
|---|---|---|---|---|
| `date` | date ISO 8601 (jour civil local de l'entité) | oui | pas d'heure ; fuseau implicite de l'entité | une vente horodatée est rattachée au jour **local** |
| `entity_id` | chaîne exacte | oui | non vide ; jamais modifiée sans décision | magasin, entrepôt ou canal. Si absent : `entity_id = "__single__"` avec `entity_implicit = true` (pas de nom fictif présenté comme un magasin) |
| `product_id` | chaîne exacte | oui | non vide ; zéros initiaux et casse conservés | identité stable ; libellé séparé |
| `quantity_sold` | décimal ≥ 0 | oui* | unité = `unit_of_measure` | *ou dérivable de `revenue / unit_price` **sur décision** |
| `quantity_returned` | décimal ≥ 0 | non | même unité | jamais soustrait implicitement |
| `day_status` | enum | oui | `observed`, `imputed_zero`, `unknown`, `closed`, `stockout`, `excluded` | distingue vente nulle et absence (ING-08) |
| `unit_price` | décimal > 0 | non | `currency` | `price_source` ∈ `observed`, `carried_forward`, `catalog`, `derived` |
| `revenue` | décimal | non | `currency` | jamais confondu avec une quantité (ING-02) |
| `currency` | ISO 4217 | si prix/CA | — | une seule devise par version, sinon refus |
| `unit_of_measure` | enum ou texte contrôlé | non (défaut `unit`) | — | mélange d'unités pour un même produit → refus |
| `on_promo` | 0/1 ou taux 0-100 | non | `promo_kind` | — |
| `stock_on_hand` | décimal | non | relevé de fin de jour | `stock_source` |
| `orders_open` | décimal ≥ 0 | non | — | réservé module 05 |
| `category` | chaîne | non | — | dimension, pas une clé |
| `provenance` | référence | oui | `import_id`, fichier, plage de lignes | lignée ligne → dépôt |

Clé primaire : `(entity_id, product_id, date)`. La granularité est **déclarée** dans le manifeste
(`daily` en v1). L'hebdomadaire reste refusé avec explication, et pourra être admis en v2 sous une granularité
explicite. Aucune désagrégation n'est fabriquée.

### 3.2 Tables de dimensions et d'événements (facultatives)

`products(product_id, label, category, unit_of_measure, pack_size)`, `entities(entity_id, label, kind)`,
`prices(product_id, entity_id?, valid_from, valid_to, unit_price, currency)`,
`promotions(product_id, entity_id?, start, end, kind, value)`, `stock_snapshots(date, entity_id, product_id, on_hand)`,
`calendar(date, entity_id?, event, closed)`.

Chaque relation déclare sa **cardinalité attendue**, contrôlée avant toute jointure : *n-1* pour les
dimensions, *n-1 par période* pour les prix.

### 3.3 Règles de compatibilité

- **Ajout de champ facultatif** : version mineure (`v1.1`), lecture des anciennes versions garantie.
- **Changement de type, de sémantique ou de clé** : version majeure, avec migration testée
  (`migrations/sales_v1_to_v2.py`) et rejouée sur les jeux synthétiques.
- La version du contrat figure dans chaque manifeste de données. L'entraînement refuse une version inconnue.

## 4. Composants

| Composant | Responsabilité | Interface (esquisse) | Remplace / réutilise |
|---|---|---|---|
| `ingestion/contract.py` | contrat, énumérations, export JSON Schema, validation de lot | `validate(batch) -> Violations` | `ingest.FIELDS` |
| `ingestion/reader.py` | détection **stricte** de l'encodage (BOM UTF-8/16/32, puis UTF-8 strict sur tout le fichier en flux, puis cp1252 strict, sinon refus), séparateur sur plusieurs lignes, conventions décimale / milliers, ligne d'en-tête, feuilles et blocs ; lecture **par blocs** | `open_source(path) -> SourceProfile` ; `iter_batches(source, columns) -> Iterator[DataFrame]` | `assemble._decode`, `read_csv_path`, `read_excel_path`, `web._read_csv` (fusionnés, ING-03, 04, 22, 24) |
| `ingestion/profiler.py` | profils de colonnes (types, motifs, cardinalité, distribution, part de décimales à 2 chiffres, convention numérique), calculés sur tout le fichier en flux pour les comptages et sur un échantillon déterministe pour les motifs | `profile(source) -> TableProfile` | `colmatch.profile` |
| `ingestion/mapping.py` | candidats colonne → champ avec **preuves** (nom, contenu, relations, mémoire), score heuristique 0-1 étiqueté « indice », détection d'ambiguïtés (deux candidats proches, montant contre quantité, date de commande contre date de vente), jamais d'affectation silencieuse sous un seuil | `propose(profile, memory) -> MappingProposal` ; `MappingSpec` (figé, haché) | `colmatch.match` (réutilisé comme moteur de scores) |
| `ingestion/relations.py` | rôles des tables, clés, contrôle de cardinalité, **assertions de conservation** (somme et nombre de lignes de faits avant/après chaque rattachement) | `plan_joins(tables, mapping) -> JoinPlan` ; `apply(plan) -> (facts, ConservationReport)` | `assemble.classify`, `_attach_*` |
| `ingestion/rules/` | politique de normalisation versionnée (`policy_version`) : agrégation au jour, retours, annulations, codes équivalents, dates isolées, quantités rondes, prix aberrants, jours absents. Chaque règle produit `Proposal{rule_id, rows_affected, examples, consequence}` puis `Applied{decision, actor, at}` | `evaluate(facts, policy) -> [Proposal]` ; `apply(facts, decisions) -> facts'` | `clean.py` (logique réutilisée, comportement **proposé** et non imposé) |
| `ingestion/quality.py` | rapport de qualité **avant publication** : gravité (`bloquant`, `à décider`, `information`), conséquence, action proposée, historique suffisant, fréquence, trous, cohérence prix × quantité ≈ CA | `assess(facts, profile) -> QualityReport` | `data/quality.py` (réutilisé) |
| `ingestion/delta.py` | comparaison avec la version courante : périodes ajoutées / chevauchées / corrigées, séries nouvelles / disparues, empreintes par (série, mois) | `diff(candidate, current) -> Delta` | nouveau |
| `ingestion/store.py` | stockage adressé par contenu, manifestes, **publication atomique**, rétention, retour arrière | `put_raw(path) -> sha256` ; `stage_version(...)` ; `publish(version_id)` ; `rollback(to)` | `ingest.ingest`, `load.import_sources` |
| `ingestion/memory.py` | mémoire de mapping **par organisation**, versionnée, avec contexte (rôle de table, profil) et invalidation | `remember(org, spec)` ; `suggest(org, profile)` | `web._memory`, `_learn` (ING-13) |
| `ingestion/service.py` | orchestration d'un import (machine à états), sans HTTP | voir §6 | `web._import_workspace`, `_run_assembly` |

## 5. Stockage et versionnement

```text
workspaces/<slug>/
  raw/<sha256[0:2]>/<sha256>            octets déposés, immuables (lecture seule après écriture)
  imports/<import_id>/
    manifest.json                       acteur, organisation, date, fichiers (nom affiché → sha256), état
    profile.json  mapping.json  proposals.json  decisions.json  quality.json  delta.json
  datasets/<dataset_version_id>/
    sales_daily.<csv.gz|parquet>        + dimensions éventuelles
    manifest.json                       contrat, policy_version, mapping_hash, decisions_hash,
                                        imports sources, code (HORIZON_BUILD_ID), empreintes des sorties,
                                        statistiques de conservation, granularité
  datasets/current.json                 {"version": "<id>", "previous": "<id>"}  ← os.replace atomique
  pipeline.yaml                         configuration GÉNÉRÉE (référence la version courante)
  settings.yaml                         décisions UTILISATEUR (exclusions, périodes, pays) — jamais régénérées
```

- `dataset_version_id` = SHA-256 du manifeste canonique (contenu + décisions + versions). Le même contenu
  donne la même version : c'est l'idempotence (AXE 06).
- **Publication.** Écriture complète dans `datasets/.staging-<uuid>/`, vérification des empreintes, renommage
  en `datasets/<id>/`, puis `os.replace` d'un `current.json` temporaire, sous `workspace_operation_lock`
  (module 01). Une panne laisse l'ancien `current.json` intact, et le staging orphelin est purgé au
  démarrage. `os.replace` est atomique sur un même système de fichiers d'après la documentation Python. Les
  verrous SQLite et OS du module 01 sont déjà qualifiés mono-hôte.
- **Compatibilité avec le pipeline existant.** Lot de transition : le pipeline continue de lire
  `data/original/*.csv` et `data/sources/` + `checksums.json`. Ces fichiers sont **régénérés** depuis la
  version publiée (vue de compatibilité). `run.json` reçoit en plus `dataset_version_id`. Aucune réécriture
  du pipeline ML (module 04).
- **Entraînement pendant un import.** L'empreinte d'entrée de la file (`queue.input_fingerprint`) inclut
  désormais `dataset_version_id`. Préparer un import (staging, profil, qualité) est **autorisé** pendant un
  entraînement : cela n'écrit pas dans la version utilisée. **Publier** reste refusé pendant un entraînement
  actif (comportement actuel conservé), jusqu'à ce que le module 04 lise une version épinglée.
- **Retour arrière.** `publish(previous)` remet `current.json` sur une version antérieure conservée. La
  rétention garde N versions (configurable), plus celles référencées par un run ou un modèle publié.
- **Format de stockage. À VALIDER.** v1 : CSV gzip partitionné, sans nouvelle dépendance. Parquet (PyArrow)
  seulement si le benchmark du lot L08 montre un gain mesuré sur la mémoire, le temps et l'espace aux
  volumes cibles.

## 6. Machine à états d'un import

```mermaid
stateDiagram-v2
  [*] --> received: dépôt autorisé, octets → raw/
  received --> profiled: lecture stricte + profils
  profiled --> mapping_pending: ambiguïtés ou indices faibles
  profiled --> mapped: mapping complet au-dessus des seuils et confirmé
  mapping_pending --> mapped: confirmation / correction humaine
  mapped --> proposals_ready: règles évaluées, qualité, delta
  proposals_ready --> decisions_pending: règle « à décider »
  decisions_pending --> ready: décisions enregistrées
  proposals_ready --> ready: aucune décision requise
  ready --> published: publication atomique (verrou d'espace, aucun entraînement actif)
  received --> rejected: format, limites, encodage, historique insuffisant
  profiled --> rejected
  ready --> abandoned: expiration (24 h) ou abandon
  published --> superseded: nouvelle version publiée
  published --> [*]
```

Chaque transition est journalisée (acteur, horodatage, organisation, espace) dans le manifeste de l'import et
dans le journal d'audit du module 02, sans aucune donnée brute.

## 7. Imports incrémentaux et idempotence

| Scénario | Détection | Comportement proposé |
|---|---|---|
| Réimport du même fichier | sha256 du brut identique | « déjà importé le … (import X) », rien à publier |
| Même contenu, autre nom | sha256 identique | idem, les deux noms sont tracés |
| Même contenu, ordre des lignes différent | empreinte canonique des faits (tri par clé) identique | aucune nouvelle version |
| Nouvelle période | `delta` : dates > fin courante, aucune clé en conflit | mode **ajout** : nouvelle version = courante ∪ nouvelles lignes |
| Chevauchement partiel | clés communes | identiques → ignorées. Différentes → mode **correction** proposé : le fichier remplace la plage, avec un récapitulatif chiffré, **décision requise** |
| Correction d'historique | mode correction explicite sur une plage | nouvelle version, ancienne conservée |
| Remplacement complet | choix explicite | nouvelle version qui ne contient que le dépôt |
| Doublon technique ou transactions réellement identiques | identifiant de ligne natif s'il existe (ticket, n° de ligne) ; sinon multiplicité dans le fichier | lignes identiques dans **un même fichier sans identifiant** : gardées (transactions légitimes), comptées et affichées ; identiques **entre deux fichiers** sur la même plage : traitées comme un recouvrement d'exports (règle de chevauchement), avec une décision si les quantités diffèrent |
| Import interrompu | staging orphelin | purgé ; aucune version publiée |
| Deux imports simultanés (même espace) | `workspace_operation_lock` à la publication ; préparation parallèle autorisée | le second à publier voit son `delta` recalculé sur la nouvelle version courante, sinon 409 « la version a changé » (verrou optimiste sur `current.version`) |
| Import pendant un entraînement | état de la file | préparation autorisée, publication refusée (409), comme aujourd'hui |

## 8. Mapping adaptatif

- **Moteur.** Les scores actuels de `colmatch` (nom × contenu) sont conservés, avec en plus :
  1. le concept `revenue` / `amount` et ses indices de contenu (part de décimales à 2 chiffres, corrélation
     avec quantité × prix) ;
  2. des contraintes relationnelles : quantité × prix ≈ CA si les trois existent ; stock ≠ ventes (le stock
     ne s'additionne pas sur le jour) ; date de commande ≠ date de vente si les deux existent (question) ;
     code ≠ catégorie (cardinalité et hiérarchie) ;
  3. une détection d'ambiguïté : écart de score < 0,15 entre deux candidats, ou concept sensible
     (quantité / CA) → question obligatoire.
- **Affichage.** « indice fort / moyen / faible », jamais un pourcentage de probabilité. Le détail des preuves
  est consultable : mots reconnus, profil de contenu, mémoire.
- **Mémoire.** Par organisation, clé = (nom normalisé, rôle de table, signature du profil). Elle propose mais
  ne contourne jamais le contrôle de contenu. Elle est apprise uniquement à la **publication**. Elle est
  invalidée si le profil n'est plus compatible, ou par l'utilisateur.
- **Sans IA externe.** Les alternatives sont écartées en §10.

## 9. Performance et mémoire

- Lecture **par blocs** (pandas `chunksize`, openpyxl `read_only` en itération de lignes), décodage strict en
  flux, agrégation partielle (série, jour) **associative** par bloc, puis réduction. Le pic mémoire devient
  proportionnel au nombre de (série, jour) distincts, et non au nombre de lignes brutes.
- Le profil se calcule en une passe (comptages exacts) avec un réservoir d'échantillonnage déterministe
  (graine fixe) pour les motifs.
- Un seul passage de lecture (aujourd'hui deux pour le CSV, ING-16). Les limites de cellules et de lignes du
  module 02 sont comptées pendant ce passage.
- Capacité d'import : **file par organisation avec capacité globale** (même modèle que l'entraînement), au lieu
  d'un slot unique pour l'hôte (ING-17). Décision À VALIDER : l'ordre d'arrivée suffit-il, ou faut-il une
  équité par organisation ?
- Le benchmark reproductible est décrit dans [PLAN_VALIDATION.md](PLAN_VALIDATION.md) §5. Il contribue à
  lever **SEC-06** (mesures de RSS du parent et de l'enfant, stockage temporaire, timeout).

## 10. Alternatives évaluées

| Sujet | Option | Avantages | Inconvénients | Décision proposée |
|---|---|---|---|---|
| Moteur de calcul | pandas (actuel) | déjà présent, maîtrisé, compatible avec le pipeline | mémoire, deux passes | **garder**, en lecture par blocs |
| | Polars | rapide, lazy, streaming | nouvelle dépendance, double API, compatibilité du pipeline | non en v1 ; à rebenchmarker |
| | DuckDB | SQL, out-of-core, lit CSV et Parquet, jointures robustes | nouvelle dépendance native, autre modèle mental | candidat **si** le benchmark L08 montre des jointures ou dédoublonnages hors mémoire nécessaires |
| Format stocké | CSV (actuel) | aucune dépendance, lisible | lent, sans types | **CSV gzip en v1** |
| | Parquet (PyArrow) | typé, colonnaire, compressé | dépendance d'environ 40 Mo | décision après L08 |
| Métadonnées | manifestes JSON immuables | simples, diffables, sauvegardés avec l'espace | requêtes inter-espaces pénibles | **v1** |
| | SQLite d'espace ou d'organisation | requêtes, transactions | migration de schéma, cohérence avec les fichiers | v2 si besoin d'historique interrogeable |
| | PostgreSQL | multi-hôte | infrastructure | module 07 |
| Reconnaissance de colonnes | règles + scores (actuel) | explicable, déterministe, local | vocabulaire à maintenir | **garder et enrichir** |
| | ML local entraîné sur les mappings confirmés | apprend les formats récurrents | peu d'exemples, explicabilité moindre, risque de fuite entre organisations si mutualisé | non avant d'avoir un corpus confirmé **par organisation** |
| | LLM / service externe | robuste aux noms exotiques | envoi des données clients à l'extérieur : **interdit** par la mission | exclu |
| Imports simultanés | slot global (actuel) | simple, borne la mémoire | famine entre organisations | file + capacité globale |

## 11. Mécanismes transversaux à poser dès le premier lot

1. **Identifiants et lignée** : `import_id`, `dataset_version_id`, `policy_version`, `mapping_hash`,
   `contract_version`. Ils apparaissent dès L01, même si le stockage complet arrive en L07.
2. **Isolation** : tous les chemins passent par le résolveur `src/workspace/paths.py` (confinement à l'espace),
   et la mémoire de mapping est indexée par organisation. Tests d'isolation de M02 étendus aux nouvelles
   routes.
3. **Limites** : tout nouveau lecteur compte lignes, cellules et octets avec le même budget qu'aujourd'hui, et
   tourne dans le worker borné.
4. **Journal** : chaque décision est enregistrée avec son acteur, sans donnée brute.
5. **Compatibilité** : la vue `data/original` + `data/sources` reste produite tant que le module 04 n'a pas
   basculé.

## 12. Références

Documentation officielle citée pour les comportements standard sur lesquels l'architecture s'appuie. Elle n'a
pas été relue intégralement dans cette session ; chaque comportement devra être vérifié par un test du lot
concerné.

- Python, `os.replace` (remplacement atomique sur un même système de fichiers) :
  <https://docs.python.org/3/library/os.html#os.replace>
- Python, gestionnaires d'erreurs de codecs (`strict` / `replace`) :
  <https://docs.python.org/3/library/codecs.html#error-handlers>
- pandas `read_csv` (`chunksize`, `encoding_errors`, `dtype`) :
  <https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html>
- openpyxl, mode lecture seule optimisé : <https://openpyxl.readthedocs.io/en/stable/optimized.html>
- Frictionless Data, Table Schema : <https://specs.frictionlessdata.io/table-schema/>
- W3C PROV, modèle de provenance : <https://www.w3.org/TR/prov-overview/>
- SQLite, commit atomique : <https://www.sqlite.org/atomiccommit.html>
- Apache Arrow, lecture CSV incrémentale : <https://arrow.apache.org/docs/python/csv.html>
- DuckDB : <https://duckdb.org/docs/> ; Polars : <https://docs.pola.rs/>
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (3e éd.), validation sur séries
  temporelles : <https://otexts.com/fpp3/>
- Conrad, S. A. (1976), « Sales data and the estimation of demand », *Operational Research Quarterly* 27(1) :
  la vente observée en rupture est une borne basse de la demande (demande censurée).

## 13. État livré à la clôture (L10) par rapport à cette cible

| Élément de la cible | État livré | Référence |
|---|---|---|
| Contrat canonique, lecteur unique, correspondance, qualité, assemblage | livré | L01-L05 |
| Stockage immuable, versions, lignée, publication atomique | livré | L06, `VERSIONNEMENT_ET_LIGNEE.md` |
| Imports incrémentaux et idempotence | livré | L07 |
| Lecture par blocs (§9) | CSV par blocs ; **XLSX lu en mémoire ; table normalisée entière dans le worker** (pas d'agrégation par bloc) | ING-16 partiel, `REGISTRE_ING.md` |
| File d'imports par organisation (§9, décision « à valider ») | tranchée : file équitable par organisation avec capacité globale | L08, `FILE_IMPORTS.md` |
| Parcours guidé et service sans HTTP | livré ; le contrôle refait une normalisation complète (D77) | L09, `PARCOURS_IMPORT_GUIDE.md` |
| Autorisation d'entraînement par version | politique unique « required », vérifiée à la demande et au démarrage (D75) | L10 |
| Anciennes routes | façades dépréciées, mêmes garanties (D76) | L10 |
| Compatibilité `data/original` (§11.5) | maintenue pour le module 04 | `TRANSMISSION_MODULE_04.md` |

