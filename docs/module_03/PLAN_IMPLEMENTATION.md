# Module 03 — Plan d'implémentation

Base : [AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md) (constats ING-xx) et
[ARCHITECTURE_CIBLE.md](ARCHITECTURE_CIBLE.md). Décisions : [DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md).

**Avancement (18/12/2026)** — branche `feature/module-03-data-engineering` (D09) :

| Lot | État | Rapport |
|---|---|---|
| L00 | terminé | [RAPPORT_L00.md](RAPPORT_L00.md) |
| L01 | terminé | [RAPPORT_L01.md](RAPPORT_L01.md), [CONTRAT_CANONIQUE.md](CONTRAT_CANONIQUE.md) |
| L02 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L02.md](RAPPORT_L02.md), [LECTURE_ET_PROFILAGE.md](LECTURE_ET_PROFILAGE.md) |
| L03 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L03.md](RAPPORT_L03.md), [MAPPING_ADAPTATIF.md](MAPPING_ADAPTATIF.md) |
| L04 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L04.md](RAPPORT_L04.md), [QUALITE_DONNEES.md](QUALITE_DONNEES.md), [POLITIQUES_TRANSFORMATION.md](POLITIQUES_TRANSFORMATION.md), [QUARANTAINE.md](QUARANTAINE.md) |
| L05 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L05.md](RAPPORT_L05.md), [ASSEMBLAGE_MULTI_FICHIERS.md](ASSEMBLAGE_MULTI_FICHIERS.md) |
| L06 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L06.md](RAPPORT_L06.md), [VERSIONNEMENT_ET_LIGNEE.md](VERSIONNEMENT_ET_LIGNEE.md), [PUBLICATION_ATOMIQUE.md](PUBLICATION_ATOMIQUE.md), [RETENTION_ET_RESTAURATION.md](RETENTION_ET_RESTAURATION.md) |
| L07 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L07.md](RAPPORT_L07.md), [IMPORTS_INCREMENTAUX.md](IMPORTS_INCREMENTAUX.md), [IDEMPOTENCE_ET_CORRECTIONS.md](IDEMPOTENCE_ET_CORRECTIONS.md) |
| L08 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L08.md](RAPPORT_L08.md), [INGESTION_PROGRESSIVE.md](INGESTION_PROGRESSIVE.md), [FILE_IMPORTS.md](FILE_IMPORTS.md), [PERFORMANCE_ET_MEMOIRE.md](PERFORMANCE_ET_MEMOIRE.md) |
| L09 | terminé (PR #19, intégré dans `main`) | [RAPPORT_L09.md](RAPPORT_L09.md), [PARCOURS_IMPORT_GUIDE.md](PARCOURS_IMPORT_GUIDE.md) |
| L10 | terminé, validé et intégré dans `main` (PR #19, fusion `96243ad`) | [RAPPORT_L10.md](RAPPORT_L10.md), [RAPPORT_CLOTURE_MODULE_03.md](RAPPORT_CLOTURE_MODULE_03.md), [REGISTRE_ING.md](REGISTRE_ING.md), [TRANSMISSION_MODULE_04.md](TRANSMISSION_MODULE_04.md) |

Chaque lot est **vérifiable indépendamment**, livré sur une
branche dérivée de `refactor/horizon-security` (ou de `main` après fusion de la PR #16, À VALIDER) et passe la
suite de non-régression du [PLAN_VALIDATION.md](PLAN_VALIDATION.md).

## 1. Découpage retenu et justification de l'ordre

| Lot | Titre | Constats traités | Dépend de |
|---|---|---|---|
| **L00** | Harnais : jeux synthétiques A-J et sondes en tests | — (préalable) | — |
| **L01** | Contrat canonique `horizon.sales.v1` et identifiants de lignée | ING-18, base de ING-15 | L00 |
| **L02** | Lecture et profilage unifiés, stricts | ING-03, 04, 09, 22, 24 (partiel) | L01 |
| **L03** | Mapping adaptatif, ambiguïtés, confirmation, mémoire d'organisation | ING-02, 13, 21 | L02 |
| **L04** | Règles de normalisation *proposées* et rapport de qualité pré-publication | ING-01, 07, 08, 10, 19, 25, 27 | L03 |
| **L05** | Assemblage multi-fichiers : relations, cardinalités, conservation | ING-11, 12, 20 | L04 |
| **L06** | Stockage versionné, lignée, publication atomique | ~~ING-05~~ (cœur corrigé par la PR #22), 14, 15 | L01 (peut démarrer après L01) |
| **L07** | Imports incrémentaux et idempotence | ING-06 | L06, L04 |
| **L08** | Performance, mémoire, lecture par blocs, file d'imports | ING-16, 17 ; contribue à SEC-06 | L02, L06 |
| **L09** | Intégration API et parcours utilisateur | ING-23, 26, 29 ; UX axe 10 | L03-L07 |
| **L10** | Validation globale, non-régression, documentation | — | tous |

**Écarts avec la proposition initiale :**

1. Ajout de **L00**. Les 21 sondes de l'audit et les 10 entreprises synthétiques deviennent des tests avant
   tout code (démarche « test d'abord »).
2. **Traçabilité et publication atomique (L06) avant les imports incrémentaux (L07).** L'incrémental a
   besoin d'une version courante identifiable et d'une publication atomique, sinon un ajout partiel reproduit
   ING-05. L06 ne dépend que de L01 : il peut être **mené en parallèle** de L02-L05 par un second flux de
   travail.
3. L08 est placé après L06, car le format de stockage (CSV gzip ou Parquet) se décide sur benchmark.

```mermaid
flowchart LR
  L00 --> L01 --> L02 --> L03 --> L04 --> L05
  L01 --> L06 --> L07
  L04 --> L07
  L02 --> L08
  L06 --> L08
  L05 --> L09
  L07 --> L09
  L08 --> L09 --> L10
```

## 2. Règles communes à tous les lots

- Aucune protection du module 02 abaissée : autorisation avant travail coûteux, worker borné, limites,
  quotas, CSP, CSRF.
- Aucune régression du module 01 : verrou d'espace, empreinte d'entrée, file, publication des modèles.
- Données synthétiques uniquement, graine fixe. Aucun accès à `workspaces/`, `models/` ou `reports/` réels.
- Pas de nouvelle dépendance sans benchmark et justification écrite (L08).
- Chaque lot livre : code, tests, mise à jour de [AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md)
  (constat → « corrigé par … »), journal de validation (commandes, versions, résultats exacts).
- **Retour arrière commun.** Chaque lot est un ensemble de commits réversibles par `git revert`. Les données
  produites par un lot sont **additives** (nouveaux dossiers ou champs) : l'ancien chemin de lecture reste
  fonctionnel jusqu'à L10.

## 3. Lots

### L00 — Harnais de tests

> **Réalisé** (voir RAPPORT_L00). Écarts avec le plan ci-dessous : fichiers réunis sous `tests/module03/`
> (`m03_synth.py` remplace `tests/fixtures/companies.py`) ; registre `m03_defects.py` et refus de collecte des
> xfail non conformes ; 3 nouveaux constats (ING-30, 31, 32) ; ING-05 reclassé P0.


- **Objectif.** Rendre mesurable chaque constat et chaque scénario d'entreprise avant de modifier le code.
- **Périmètre.**
  - `tests/fixtures/companies.py` : générateurs A-J, graine fixe, résultats de référence calculés
    indépendamment du code testé.
  - `tests/module03/test_probes.py` : sondes P01-P13, C01-C08 en `xfail(strict=True)` pour les défauts. Le
    passage au vert d'un défaut fait échouer le `xfail` et oblige à le retirer.
- **Fichiers.** Nouveaux fichiers de tests uniquement.
- **Risques.** Résultats de référence calculés avec le code testé, ce qui rendrait les tests circulaires.
  Parade : références écrites à la main ou calculées par un oracle minimal séparé.
- **Tests.** Les générateurs sont déterministes (même graine = mêmes octets, SHA-256 comparé).
- **Critères d'acceptation.** Les 10 jeux sont générés en moins de 30 s au total. Les sondes reproduisent
  exactement les observations de l'audit.
- **Définition de terminé.** CI verte (Linux + Windows ciblé), `xfail` stricts présents pour chaque ING
  ouvert.

### L01 — Contrat canonique et identifiants

> **Réalisé** (voir RAPPORT_L01). Écarts : modules `contract.py`, `validation.py`, `document.py`, `ids.py`,
> `legacy.py` ; contrat documenté dans `CONTRAT_CANONIQUE.md` (au lieu de `CONTRAT_SALES_V1.md`) ; dataclasses
> figées, pas de pydantic par ligne (D15-D17). **Non fait, reporté :** génération de `ingest.FIELDS` depuis
> le contrat (changerait le code d'import : L03, avec le mapping) ; validation de la sortie de `normalize`
> faite **via l'adaptateur** `legacy` (sans modifier `normalize`).


- **Objectif.** Un seul contrat versionné (§3 de l'architecture) et les identifiants de lignée.
- **Périmètre.**
  - `src/ingestion/contract.py` : dataclasses ou pydantic, énumérations `day_status` et `price_source`,
    export JSON Schema, `validate(batch)`.
  - `src/ingestion/ids.py` : `import_id`, empreintes canoniques.
  - Adaptateur : `ingest.FIELDS` est généré depuis le contrat (compatibilité).
- **Interfaces.** `Contract.version`, `Contract.fields`, `validate(df) -> list[Violation]`,
  `canonical_fingerprint(df) -> sha256`.
- **Décisions.**
  - Magasin absent : `entity_id="__single__"` + `entity_implicit` (À VALIDER).
  - Granularité v1 : quotidienne seulement.
- **Risques.** Divergence entre contrat et pipeline ML. Parade : test de compatibilité qui fait passer une
  sortie de `normalize` actuelle par `validate`.
- **Tests.**
  - Unitaires : types, contraintes, énumérations, schéma JSON stable (instantané).
  - Intégration : la sortie actuelle de `normalize` sur les jeux A-J est conforme (ou ses écarts sont listés).
- **Critères d'acceptation.** Contrat publié dans `docs/module_03/CONTRAT_SALES_V1.md` et JSON Schema
  versionné ; aucun changement de comportement observable.
- **Définition de terminé.** Suite complète verte, aucune modification de sortie sur les jeux de référence.

### L02 — Lecture et profilage

- **Objectif.** Une seule lecture, stricte et en flux, pour l'aperçu, l'assemblage et l'import.
- **Périmètre.**
  - `src/ingestion/reader.py` : BOM UTF-8/16/32, UTF-8 strict sur tout le fichier, repli cp1252 strict,
    sinon refus avec numéro de ligne. Séparateur sur N lignes. Conventions décimale / milliers détectées sur
    la colonne entière, avec ambiguïté signalée. En-tête décalé.
  - `src/ingestion/profiler.py`.
  - `web._read_csv`, `assemble._decode` et `read_csv_path` deviennent des appels au lecteur.
- **Constats.** ING-03, ING-04, ING-09 (détection + question), ING-22, ING-24 (parsing numérique unique).
- **Interfaces.** `SourceProfile{encoding, separator, decimal, thousands, header_row, sheets[]}` (persisté
  avec l'import) ; `iter_batches()`.
- **Risques.** Régression sur des fichiers aujourd'hui acceptés grâce au remplacement silencieux. Parade : ces
  fichiers sont désormais refusés avec un message ; mesure du taux de refus sur les jeux A-J.
- **Tests.**
  - Unitaires : matrice d'encodages × séparateurs × conventions numériques.
  - Intégration : aperçu = import (P03).
  - Fonctionnel : dépôt d'un fichier seul cp1252 par l'API (entreprise A).
- **Critères d'acceptation.**
  - P03, P04, C08 conformes.
  - P05 produit une question et non une valeur silencieuse.
  - Limites de cellules, lignes et colonnes inchangées (tests M02 verts).
- **Retour arrière.** Indicateur de configuration `HORIZON_INGESTION_READER=legacy|v1` pendant le lot, retiré
  en L10.
- **Définition de terminé.** Sondes concernées vertes, `test_import_limits.py` et
  `test_import_http_security.py` verts.
- **Réalisé (17/12/2026).**
  - Modules `diagnostics`, `encoding`, `reader`, `profiler`, `numbers` et `dates` dans `src/ingestion/`
    (décisions D19 à D24).
  - ING-03, 04, 09, 22, 30, 31 et 32 corrigés : XPASS stricts constatés, marqueurs retirés, non-régressions
    dans `tests/module03/test_m03_reader.py`.
  - ING-24 partiellement : une seule lecture des nombres, du décodage et du séparateur. Les deux `_norm` et
    `TRUE_WORDS` relèvent du mapping (L03).
  - Écarts au périmètre initial : l'interface `SourceProfile` est plus riche que prévu (dialecte, colonnes,
    anomalies, questions, confirmations) ; l'ordre jour/mois ambigu donne aussi lieu à une question à
    l'import d'un fichier seul (D23).

### L03 — Mapping adaptatif et confirmation humaine

- **Objectif.** Des suggestions explicables, des ambiguïtés posées en questions, une mémoire par organisation.
- **Périmètre.**
  - Concept `revenue` / `amount`.
  - Contraintes relationnelles (quantité × prix ≈ CA ; stock ≠ ventes ; date de commande ≠ date de vente ;
    code ≠ catégorie).
  - Détection d'ambiguïté.
  - `MappingSpec` figé et haché.
  - `src/ingestion/memory.py` : mémoire par organisation, apprise à la publication, invalidable.
  - Migration de `mapping_memory.json` (par espace) vers l'organisation **en lecture seule** : l'ancien
    fichier n'est ni supprimé ni modifié.
- **Constats.** ING-02, ING-13, ING-21 (question sur les dates ambiguës).
- **Décisions.**
  - Stockage de la mémoire : base SQLite dédiée par installation, clé organisation + espace (tranché : D28).
  - Seuils « fort / moyen / faible » : 0,80 / 0,60 / 0,40, marge 0,15 (D26).
  - Arbitrages métier du 17/12/2026 : D25.
- **Réalisé (17/12/2026).** ING-02, ING-13, ING-21 résolus ; ING-33 découvert et résolu ; entreprises K à X ;
  benchmark `tests/performance/benchmark_mapping.py`. Bilan : [RAPPORT_L03.md](RAPPORT_L03.md).
- **Risques.** Plus de questions pour l'utilisateur. Parade : mesurer le nombre moyen de questions par jeu A-J
  (objectif ≤ 2 pour un fichier « propre »).
- **Tests.**
  - Unitaires : tableaux de cas FR/EN/ES (`fecha`, `cantidad`, `transaction_date`, `units_sold`,
    `point_de_vente`…).
  - Propriétés : un même profil donne un même mapping.
  - Isolation : la mémoire de l'organisation A n'influence jamais B.
- **Critères d'acceptation.**
  - P02c et P02d posent une question.
  - P13 refuse une colonne de dates comme quantité.
  - C05 pose une question.
  - Isolation entre organisations prouvée par un test.
- **Définition de terminé.** Sondes vertes, matrice de mapping ≥ 95 % de colonnes correctement proposées sur
  les jeux A-J, **0 % de confusion quantité / montant**.

### L04 — Règles proposées et qualité pré-publication

> **Réalisé (18/12/2026).** Paquet `src/ingestion/quality/` (et non `src/ingestion/rules/` + `quality.py`) ;
> les deux décisions « À VALIDER » sont tranchées par D34 (jours absents inconnus par défaut) et D35 (cible
> brute par défaut, nette seulement sur décision, jamais bornée ni tronquée). Pas de politique `legacy-v0`
> distincte : un ancien espace garde sa configuration (`missing_days = zero`) et l'adaptateur `legacy` lit
> ses données sans les réécrire. Voir [RAPPORT_L04.md](RAPPORT_L04.md).

- **Objectif.** Toute transformation qui touche une clé, une valeur ou la cible est *proposée* avec ses
  conséquences, puis décidée.
- **Périmètre.**
  - `src/ingestion/rules/` : unification des codes en **groupes candidats**, retours (`quantity_returned`
    séparé), annulations, lignes de test, dates isolées, quantités rondes, prix aberrants, jours absents
    (`day_status`), prix (`price_source`, pas de remplissage arrière).
  - `src/ingestion/quality.py` : gravité, conséquence, action.
  - `policy_version`.
- **Constats.** ING-01, 07, 08, 10, 19, 25, 27.
- **Décisions.**
  - Cible par défaut (brute ou nette bornée), pour le module 04 (À VALIDER).
  - Défaut des jours absents : « inconnu » sauf preuve d'un export « ventes seulement » (À VALIDER).
- **Risques.**
  - Changement de la cible pour les espaces existants. Parade : la politique `legacy-v0` reproduit
    exactement l'ancien comportement et sert de base de comparaison ; aucun espace existant n'est
    renormalisé sans action de l'utilisateur.
- **Tests.**
  - Unitaires par règle : proposition, application, refus.
  - Intégration : P01, P06, P07, P08 conformes après décision.
  - Conservation : somme des ventes brutes = somme normalisée + écarts explicitement décidés.
- **Critères d'acceptation.**
  - Aucune règle modifiant une clé ou la cible sans décision ou défaut journalisé.
  - Le rapport de qualité est disponible **avant** publication.
- **Définition de terminé.** Sondes vertes ; `legacy-v0` reproduit à l'identique les sorties actuelles des
  jeux A-J.

### L05 — Assemblage multi-fichiers

- **Objectif.** Des jointures contrôlées par la cardinalité, et la conservation des agrégats prouvée.
- **Périmètre.**
  - `src/ingestion/relations.py` : plan de jointure, cardinalité attendue et observée, conflits de clés.
  - `ConservationReport` avant/après chaque rattachement.
  - Question systématique en cas de recouvrement avec des quantités différentes.
  - Normalisation des zéros initiaux **proposée** quand une dimension et les faits divergent seulement par le
    remplissage.
- **Constats.** ING-11, 12, 20.
- **Risques.** Coût mémoire des contrôles. Parade : contrôles sur clés distinctes et non sur lignes.
- **Tests.**
  - Entreprise C (ventes + produits + magasins).
  - Clés dupliquées dans chaque dimension.
  - Many-to-many accidentelle (doit être refusée).
  - C01 reste conforme ; P09, P10 et C04 conformes.
- **Critères d'acceptation.** Écart de conservation = 0 ou explicitement décidé ; toute cardinalité violée est
  rapportée.
- **Définition de terminé.** Jeu C vert ; aucune multiplication possible (test par propriété sur jointures
  aléatoires).
- **Réalisation (18/12/2026).** Livré dans `src/ingestion/assembly/` (et non `relations.py`) : registre de
  conflits, cardinalités, rapprochements proposés, bilan de conservation, `AssemblyPlan` vérifié à l'import.
  Entreprises AO à BF, propriétés à graines fixes, benchmark 1k → 500k. Voir [RAPPORT_L05.md](RAPPORT_L05.md).

### L06 — Stockage versionné, lignée et publication atomique

- **Objectif.** Brut immuable, versions de données, pointeur atomique, retour arrière, lien run → version.
- **Périmètre.**
  - `src/ingestion/store.py` (arborescence de l'architecture, §5) ;
  - vue de compatibilité `data/original` + `data/sources` régénérée depuis la version publiée ;
  - `run.json.dataset_version_id` ;
  - `queue.input_fingerprint` inclut la version ;
  - `settings.yaml` (décisions utilisateur) séparé de `pipeline.yaml` (généré) ;
  - purge du staging orphelin au démarrage ;
  - rétention.
- **Constats.** ING-05, 14, 15 ; préalable de ING-06.
- **Décisions.**
  - Format (CSV gzip en v1).
  - Rétention N = 5 versions + versions référencées (À VALIDER).
  - Pas de migration automatique des espaces existants. Un espace existant reçoit une version initiale
    **dérivée** de ses `data/original` à la première action, sans modifier ces fichiers (À VALIDER).
- **Risques.**
  - Espace disque. Parade : quota d'organisation M02 appliqué aux versions.
  - Cohérence avec la sauvegarde. Parade : le test de restauration du module 02 est étendu.
- **Tests.**
  - Injection de panne à chaque étape (extension de P12) : l'état visible est soit l'ancien, soit le nouveau.
  - Concurrence : deux publications, verrou optimiste.
  - Entraînement épinglé pendant une publication.
  - Restauration.
- **Critères d'acceptation.**
  - P12 conforme.
  - Un run cite `dataset_version_id`, et la version citée est restaurable à l'octet.
  - Tests M01 (`test_training_queue*`, `test_job_concurrency`) verts.
- **Définition de terminé.** Tests de panne verts sous Windows et Linux, suite complète verte.
- **Réalisé (L06).** Les chemins ci-dessus étaient une cible : l'implémentation est dans
  `src/workspace/versions.py` (et non `src/ingestion/store.py`), `src/workspace/dataset_ops.py`,
  `src/workspace/settings.py`, `src/workspace/backup.py`, `src/serve/stable_reads.py`. Rétention : 5 versions
  + versions référencées, **inventaire seulement** (aucune suppression en L06). Espaces existants : version
  `historical` créée au premier import, sans modifier les vues. Le staging orphelin est effacé à la première
  transaction ou au premier accès (`recover`). Détails et résultats : [RAPPORT_L06.md](RAPPORT_L06.md).

### L07 — Imports incrémentaux et idempotence

- **Objectif.** Ajout, correction de plage et remplacement complet explicites ; réimports reconnus.
- **Périmètre.** `src/ingestion/delta.py`, modes d'import, reconnaissance par SHA-256 du brut et par empreinte
  canonique des faits, gestion des chevauchements (§7 de l'architecture).
- **Constats.** ING-06.
- **Risques.** Doublons de transactions légitimes. Parade : la règle de multiplicité est documentée et testée
  sur l'entreprise H.
- **Tests.**
  - Entreprise H : importer, réimporter, renommer, réordonner, ajouter, chevaucher, corriger, interrompre.
  - Deux imports simultanés.
  - Import pendant un entraînement.
- **Critères d'acceptation.**
  - Réimport identique : aucune nouvelle version.
  - Ajout : lignes antérieures identiques à l'octet (empreinte par mois).
  - P11 conforme (décisions conservées).
- **Définition de terminé.** Scénario H vert de bout en bout par l'API.
- **Réalisé (L07).** Delta série × mois (`src/ingestion/delta.py`), modes `auto`/`append`/`correction`/`replace`,
  identité de contenu (D55), plan lié à l'état vu (D58), migrations de configuration (D59), réglages
  stricts et correspondances confirmées (D60), séries absentes inconnues (D61), normalisation
  incrémentale (D63), purge reportée (D62). ING-06 résolu ; scénario H vert par HTTP, recettes HTTP et Edge.

### L08 — Performance, mémoire et ingestion progressive

- **Objectif.** Lecture par blocs, une seule passe, agrégation associative, file d'imports par organisation,
  mesures qui contribuent à SEC-06.
- **Périmètre.**
  - `reader.iter_batches` utilisé de bout en bout.
  - Benchmark `tests/performance/benchmark_ingestion.py` (volumes progressifs, §5 du plan de validation).
  - Décision Parquet ou CSV gzip ; décision DuckDB.
  - File d'imports avec capacité globale (ING-17).
- **Risques.** Machine locale à 16 Go souvent saturée. Parade : volumes plafonnés par un paramètre et arrêt
  si la RAM libre est inférieure à un seuil avant de lancer.
- **Tests.** Mêmes sorties (empreinte canonique) entre lecture en bloc et lecture entière sur tous les jeux.
- **Critères d'acceptation.**
  - Pic RSS de l'enfant ≤ 2 Gio pour le palier nominal (À VALIDER : 1 M lignes).
  - Temps < 300 s.
  - Rapport de mesure rattaché au SHA.
- **Définition de terminé.** Rapport de benchmark versionné ; décision de format écrite (ADR).
- **Réalisé (L08, 18/12/2026).** Lecture par lots versée en colonnes, empreintes par codes entiers, delta par
  partitions série × mois, factorisation exacte ([INGESTION_PROGRESSIVE.md](INGESTION_PROGRESSIVE.md)) ;
  file d'imports équitable et bornée (D65, [FILE_IMPORTS.md](FILE_IMPORTS.md)) ; CSV gzip conservé (D64) ;
  court-circuit du réimport identique (D66) ; ING-17 résolu ; ING-16 traité pour le CSV (partiel : XLSX) ; ING-34 et ING-35 découverts et
  corrigés. Critères : pic du worker 847 Mio à 1 M lignes (≤ 2 Gio), 43,9 s (< 300 s), rapport rattaché au
  SHA ([PERFORMANCE_ET_MEMOIRE.md](PERFORMANCE_ET_MEMOIRE.md)). Le pic combiné reste à mesurer sous Docker
  (SEC-06 partiel).

### L09 — Intégration API et parcours utilisateur

- **Objectif.** Exposer la machine à états de l'import ; parcours en 10 étapes de l'axe 10 sans refonte
  graphique.
- **Périmètre.**
  - Routes `/api/spaces/{space}/imports…` (dépôt, profil, mapping, décisions, qualité, delta, publication,
    historique, retour arrière).
  - Anciennes routes `upload`, `assemble`, `import` conservées comme façades jusqu'à L10.
  - Extraction de la logique hors de `web.py` (ING-23) ; le worker n'importe plus `src.serve`.
  - Journalisation des exceptions ignorées (ING-26) ; écriture atomique de la mémoire (ING-29).
- **Interactions minimales de l'axe 10.**
  - Aperçu.
  - Colonnes détectées, avec leurs preuves.
  - Corrections.
  - Questions d'ambiguïté.
  - Anomalies classées.
  - Choix des corrections autorisées.
  - Aperçu des conséquences (lignes affectées, totaux avant / après).
  - Confirmation.
  - Rapport de qualité consultable.
  - Autorisation d'usage pour l'entraînement (case explicite liée à la version).
- **Tests.**
  - Matrice d'autorisation par rôle et organisation pour **chaque** nouvelle route (`viewer` refusé en
    écriture, isolation A/B).
  - CSRF.
  - Parcours Playwright sur jeux synthétiques.
- **Critères d'acceptation.** Tests d'isolation M02 étendus et verts ; aucune violation CSP ; parcours A, C, F
  et H complets dans le navigateur.
- **Définition de terminé.** Documentation utilisateur `docs/entreprise.md` mise à jour.

### L10 — Validation globale et non-régression

- **Objectif.** Clôture du module.
- **Périmètre.**
  - Suite complète Linux, Windows et Python 3.11 / 3.14.
  - Recette Docker isolée (si les ressources le permettent).
  - Benchmark final.
  - Retrait des indicateurs `legacy`, si décidé.
  - Rapport de clôture.
- **Critères d'acceptation.** Voir [PLAN_VALIDATION.md](PLAN_VALIDATION.md) §6.
- **Définition de terminé.**
  - Tous les ING P1 corrigés.
  - P2 corrigés ou explicitement acceptés et reportés.
  - Rapport de clôture avec commandes et résultats exacts.

## 4. Estimation indicative

Ordre de grandeur pour un développeur, hors attente de revue :

| Lot | L00 | L01 | L02 | L03 | L04 | L05 | L06 | L07 | L08 | L09 | L10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Taille | M | S | M | M | L | M | L | M | M | L | M |

## 5. Premier lot recommandé

> **Mise à jour L00 (D18).** ING-05 étant P0, l'ordre recommandé devient **L01 → L06 (publication atomique)
> en parallèle de L02**, ou un correctif de confinement séparé décidé explicitement.


**L00 + L01**, puis **L02**. L02 corrige les deux défauts les plus visibles pour une entreprise française
(ING-03, ING-04), à faible risque et sans toucher au pipeline ML. L06 peut démarrer juste après L01 si un
second flux de travail est disponible.
