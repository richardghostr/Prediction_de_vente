# Module 03 — Registre des décisions d'architecture

Format inspiré de `docs/security/adr/` : statut, contexte, décision, conséquences. Une décision n'est
modifiée que par une nouvelle entrée qui la remplace (« remplacée par DXX »), jamais réécrite en silence.

- **Source des arbitrages D01-D13 :** autorisation de démarrage M03-L00/L01 du 17 décembre 2026, qui accepte
  le verdict GO CONDITIONNEL de l'audit ([AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md)).
- **Décisions techniques D14 et suivantes :** prises pendant les lots, avec leur justification.

Statuts : **acceptée** (s'applique), **à confirmer** (orientation retenue, confirmation utilisateur requise
au moment de l'implémentation), **différée** (lot ultérieur nommé).

| ID | Sujet | Statut | Lots concernés | Traduction dans le contrat L01 |
|---|---|---|---|---|
| D01 | Absence de magasin | acceptée (sur confirmation explicite par import) | L01, L04, L09 | `entity_id = "__single__"` réservé, `entity_implicit` |
| D02 | Ventes et retours | acceptée | L01, L04 ; module 04 | mesures séparées, `target_measure` déclaré |
| D03 | Jours absents | acceptée | L01, L04 | `observation_status`, absence = `missing` |
| D04 | Stockage | acceptée ; CSV gzip conservé en L08 (D64) | L06, L08 | contrat indépendant du format physique |
| D05 | Mémoire des mappings | acceptée | L03 | hors contrat (métadonnée d'import) |
| D06 | Rétention | acceptée, aucune suppression automatique | L06 | `dataset_version_id` |
| D07 | Anciens espaces | acceptée, aucune migration pendant L00/L01 | L06, L10 | adaptateur `legacy` en lecture seule |
| D08 | Équité des imports | acceptée en L08 (D65) | L08 | — |
| D09 | Branche Git | acceptée | tous | — |
| D10 | Absence de produit | à confirmer par l'utilisateur | L01, L04, L09 | `granularity.product = "aggregate"` |
| D11 | Volumétrie | mesurée en L08 jusqu'à 1 million de lignes (PERFORMANCE_ET_MEMOIRE.md) | L08 | validation vectorisée |
| D12 | Python | acceptée | tous | code compatible 3.11 |
| D13 | WIN-SUITE-01 | acceptée | maintenance M01 | — |
| D14 | Défauts connus en tests (L00) | acceptée | L00 → L10 | — |
| D15 | Forme du contrat (L01) | acceptée | L01 | voir [CONTRAT_CANONIQUE.md](CONTRAT_CANONIQUE.md) |
| D16 | Validation vectorisée, sans objet par ligne (L01) | acceptée | L01, L08 | — |
| D17 | Pas de nouvelle dépendance (L01) | acceptée | L01 | — |
| D18 | Réévaluation ING-05 en P0 (L00) | acceptée | L06 (ordre des lots) | — |

---

## D01 — Entreprise sans colonne magasin

- **Contexte.** L'existant écrit `store_id = "MAGASIN"`, une valeur ordinaire qui peut entrer en collision avec
  un vrai magasin de ce nom (ING-25, test `test_b_implicit_store_cannot_collide_with_a_real_store`).
- **Décision.**
  - Une entreprise mono-magasin peut importer sans colonne magasin, **après confirmation explicite**.
  - L'identifiant technique est `__single__`. Il est réservé : le contrat refuse toute valeur fournie par
    l'entreprise qui commence par `__`.
  - Le caractère implicite est tracé au niveau du jeu de données (`entity_implicit = true`), pas sur chaque
    ligne.
  - Aucun nom commercial n'est inventé : le libellé affiché est « Magasin unique (implicite) ».
  - Pour évoluer vers plusieurs magasins, une version de données ultérieure remplace `__single__` par des
    identifiants réels. La ré-attribution est une décision explicite, jamais automatique.
  - L'hypothèse ne s'applique **jamais** automatiquement à un fichier qui contient plusieurs magasins.
- **Conséquences.**
  - Le contrat L01 porte la règle.
  - Le passage de « MAGASIN » à `__single__` dans l'import réel relève de L04/L09 (changement de
    comportement visible).
  - L'adaptateur `legacy` reconnaît « MAGASIN » comme magasin implicite *uniquement* si le manifeste
    historique le déclare. Sinon, il signale l'ambiguïté.

## D02 — Ventes, retours, annulations, chiffre d'affaires

- **Contexte.** ING-07 : la cible est brute ou nette selon un seuil de 5 % de lignes multiples.
- **Décision.**
  - Mesures séparées, toutes facultatives : `quantity_sold` (brut, ≥ 0), `quantity_returned` (≥ 0),
    `quantity_net` (dérivée ou fournie), `quantity_cancelled` (≥ 0), `revenue_gross`, `revenue_net`.
  - **Cible par défaut** des prévisions futures : `quantity_sold`, lorsqu'elle est identifiable. Le choix est
    déclaré dans les métadonnées du jeu de données (`target_measure`), configurable et tracé.
  - Le brut n'est jamais reconstruit à partir du net. Une quantité négative n'est pas automatiquement un
    retour : le contrat la refuse dans `quantity_sold`, et sa qualification relève d'une règle décidée (L04).
  - Le seuil de 5 % disparaîtra à L04 (règle remplacée par une qualification explicite).
- **Conséquences.**
  - `quantity_net = quantity_sold − quantity_returned` est vérifiée quand les trois sont présentes.
  - Le choix de la cible relève du module 04, mais le contrat la rend explicite.

## D03 — Observations absentes

- **Décision.**
  - Une observation absente est **inconnue par défaut**.
  - Statut d'observation par ligne (`observation_status`) :
    - `observed` : au moins une quantité non nulle observée ;
    - `explicit_zero` : quantités fournies par l'entreprise et toutes égales à 0 ;
    - `missing` : observation absente ;
    - `invalid` : valeur rejetée ;
    - `closed` : magasin fermé ;
    - `stockout` : rupture de stock ;
    - `censored` : demande potentiellement censurée ;
    - `imputed` : valeur imputée selon une politique nommée.
  - Les règles de cohérence entre statut et mesures sont dans [CONTRAT_CANONIQUE.md](CONTRAT_CANONIQUE.md) §6.
  - `imputed` n'est autorisé qu'avec une politique nommée dans les métadonnées (`imputation_policy`).
  - Aucune imputation silencieuse.
- **Conséquences.**
  - L'actuel `missing_days="zero"` par défaut devient non conforme. Il est caractérisé en L00
    (ancien `test_a_default_missing_days_policy_is_zero`, devenu `test_b_zero_policy_remains_available_when_chosen`) et appliqué en L04 (`test_b_absent_day_is_unknown_by_default`).

## D04 — Stockage

- **Décision.**
  - Les formats actuels (CSV des découpages, `checksums.json`) restent lisibles jusqu'à L10.
  - Parquet est un format cible *candidat* pour les données normalisées. Le benchmark de L08 mesure le temps
    de lecture et d'écriture, la taille, le pic mémoire, la conservation des types, la compatibilité Windows
    et Docker, et le coût de la dépendance.
  - Aucune dépendance lourde sans gain mesuré.
- **Conséquences.** Le contrat L01 est indépendant du format physique (JSON Schema + règles vectorisées sur
  DataFrame).

## D05 — Mémoire des correspondances

- **Décision.**
  - Une mémoire par **organisation**, avec surcharge possible par espace.
  - Isolation stricte et contrôle d'autorisation.
  - Mémoire versionnée, invalidation des correspondances obsolètes, détection des changements de schéma.
  - Confirmation humaine en cas d'ambiguïté.
- **Conséquences.** Lot L03 ; ING-13 reste en xfail jusque-là.

## D06 — Rétention

- **Décision.**
  - 5 versions récentes par défaut, configurable.
  - Les versions référencées par un modèle, une prévision, un rapport ou une opération active sont protégées.
  - **Aucune suppression automatique** dans les lots actuels.
- **Conséquences.** Lot L06 ; le contrat expose `dataset_version_id` pour rendre la référence possible.

## D07 — Espaces existants

- **Décision.**
  - Migration progressive, explicite, sauvegardée, réversible et idempotente.
  - Aucune migration réelle avant le lot dédié.
- **Conséquences.** L01 fournit seulement un adaptateur `legacy` **en lecture**, sans écriture.

## D08 — Équité des imports entre organisations

- **Décision.** Stratégie d'ordonnancement équitable à étudier, avec une limite de concurrence par
  organisation (ING-17).
- **Statut.** Différée au lot L08.

## D09 — Git

- **Décision.** Branche `feature/module-03-data-engineering`, issue de `a7fd387`, worktree isolé.
  ~~Commits locaux par lot. Aucun push, aucune PR, aucun merge.~~
- **Révision (17/12/2026, propriétaire).** La priorité est la visibilité sur GitHub.
  - Push régulier de la branche, au minimum à la fin de chaque lot.
  - PR en brouillon vers `refactor/horizon-security` : la CI y publie les résultats de tests.
  - Toujours aucun merge sans demande explicite, aucun force-push.
  - La recette graphique manuelle devient facultative.

## D10 — Historique sans produit

- **Décision.**
  - Ingestion agrégée autorisée **à terme**, sur confirmation de l'utilisateur.
  - Le niveau d'agrégation est représenté explicitement (`granularity.product = "aggregate"`, identifiant
    réservé `__all__`).
  - Aucune prévision par produit n'est prétendue, et aucune désagrégation n'est faite.
- **Conséquences.** Le contrat L01 accepte la représentation. L'import réel la refuse encore
  (`test_a_history_without_product_is_refused_with_explanation`).

## D11 — Volumétrie

- **Décision.** Objectif nominal initial de 1 million de lignes, **à démontrer par benchmark** par paliers
  compatibles avec la machine (vérification de la RAM libre).
- **Conséquences.** Validation L01 vectorisée, mesurée sur des paliers (voir [RAPPORT_L01.md](RAPPORT_L01.md)).
  Aucune capacité n'est déclarée acquise.

## D12 — Python

- **Décision.** Aucune modification du Python système. Venv QA en 3.14.1. Code compatible 3.11 (image
  Docker, CI). Venv 3.11 isolé à prévoir si nécessaire.

## D13 — WIN-SUITE-01

- **Décision.**
  - Les 4 échecs Windows restent dans un chantier de maintenance M01 distinct.
  - Aucun masquage, aucune assertion modifiée.
  - Ils sont rejoués et comparés par nom à chaque lot.

## D14 — Défauts connus exprimés en tests (L00)

- **Contexte.** L'audit a démontré ses défauts par des sondes hors dépôt.
- **Décision.**
  - Chaque défaut ouvert devient un test du comportement *attendu*, marqué
    `known_defect("ING-XX", précision)`. Ce marqueur est un `xfail(strict=True, raises=AssertionError)`.
  - Le registre `tests/module03/m03_defects.py` porte la sévérité, la cause, la condition de suppression et le
    lot responsable de chaque défaut.
  - ~~`tests/module03/conftest.py` refuse la collecte de tout xfail non conforme.~~ **Remplacé (correctif
    L00, voir RAPPORT_L00 §7)** : ce conftest masquait `tests/conftest.py`. Désormais, `test_m03_traceability.py`
    échoue sur tout `xfail`, `skip` ou `skipif` direct et sur tout identifiant hors registre ; les fixtures
    sont importées depuis `m03_fixtures.py`.
  - Un XPASS fait échouer la suite.
  - Les comportements actuels destinés à changer par décision sont caractérisés (`test_a_*`), et leur
    docstring nomme la décision et le lot.
- **Alternatives écartées.**
  - Assertions sur le comportement fautif : elles approuveraient un défaut.
  - Tests ignorés (`skip`) : ils masqueraient une correction involontaire.
  - xfail non strict : un succès inattendu passerait inaperçu.
- **Preuves.** `logs/10-guard-xpass.log` et `logs/13-guard-xpass-l01.log` (XPASS → rc 1) ;
  `logs/11-guard-generic.log` (ancien mécanisme, rc 4) et `logs/12-guard-generic-static.log` (mécanisme
  actuel : test en échec, rc 1).

## D15 — Forme du contrat canonique (L01)

- **Décision.**
  - Un module `src/ingestion/contract.py`, sans dépendance FastAPI ni stockage.
  - Il décrit des **définitions de champs déclaratives** (dataclasses figées, une par champ), trois niveaux de
    métadonnées (ligne, jeu de données, import), des statuts et des énumérations.
  - Il exporte un JSON Schema (draft 2020-12) et une sérialisation JSON stricte.
  - Le contrat s'appelle `horizon.sales`, en version `1.0.0` (SemVer : majeure = rupture, mineure = ajout
    facultatif).
- **Alternatives.**
  - Modèle pydantic par ligne (pydantic est déjà présent via FastAPI) : écarté pour les lignes, car un objet
    par ligne n'est pas viable à 1 M de lignes (D16).
  - pandera ou Great Expectations : nouvelle dépendance non justifiée (D17).
  - Frictionless Table Schema : forme reprise (champs, contraintes, clés), mais pas la bibliothèque.

## D16 — Validation vectorisée par lots (L01)

- **Décision.**
  - `validate_frame(df, metadata)` applique les règles colonne par colonne avec pandas et numpy.
  - Elle renvoie des violations **agrégées par règle et par champ** : code, gravité, nombre de lignes, au plus
    5 exemples d'index.
  - Elle ne renvoie jamais une liste d'objets par ligne. La séparation entre définition (contrat) et
    mécanisme (validateur) est explicite.
- **Conséquences.** Le coût est linéaire et mesuré (voir RAPPORT_L01) ; un dépassement mémoire reste borné par
  le worker du module 02.

## D17 — Pas de nouvelle dépendance pour L01

- **Décision.** Implémentation avec `pandas`, `numpy` et la bibliothèque standard. JSON Schema produit en
  dictionnaire Python et figé par un test d'instantané. Aucune validation externe (`jsonschema` absent de
  `requirements.lock`).
- **Tests génératifs.** `hypothesis` est absent : remplacé par des tests de propriétés à graine fixe
  (`numpy.random.default_rng`), sans ajout de dépendance.

## D18 — ING-05 reclassé P0 (L00)

- **Contexte.** Réévaluation demandée pour ING-01, 02, 05 et 06 (log `logs/00-reeval-p0.json`, tests
  `test_c_failure_at_any_step_keeps_previous_training_view`,
  `test_c_late_failure_does_not_publish_data_the_user_was_told_failed`).
- **Décision.**
  - ING-05 passe **P0** : une panne tardive (plafond mémoire ou délai du worker, qui existent précisément pour
    se déclencher) renvoie une erreur à l'utilisateur. Pourtant, l'entraînement suivant lirait les **nouvelles**
    données, sans les exclusions validées, alors que l'interface affiche toujours l'ancienne période.
  - ING-01, ING-02 et ING-06 restent **P1**. Leurs effets sont annoncés (note, correspondance visible,
    avertissement « il remplacera l'actuel »), même s'ils ne sont pas refusables.
  - La correction de ING-05 reste dans **L06** (publication atomique), aucun correctif applicatif n'étant
    autorisé dans cette mission.
- **Recommandation.** Démarrer L06 juste après L01, en parallèle de L02, comme le plan l'autorisait déjà.
  À défaut, décider explicitement d'un correctif de confinement séparé (voir [RAPPORT_L00.md](RAPPORT_L00.md)
  §3).

## D19 — Un seul lecteur pour l'aperçu, l'import et les archives (L02)

- **Contexte.** ING-03 : `web._read_csv` (UTF-8 + `replace`) et `assemble.read_csv_path` (cp1252 deviné sur
  64 Kio) lisaient différemment le même fichier. ING-24 : trois lectures des nombres, deux détections du
  séparateur.
- **Décision.**
  - Toute lecture CSV passe par `src/ingestion/reader.scan_csv` ; les anciens points d'entrée délèguent, avec
    des signatures inchangées.
  - L'aperçu calcule un `SourceProfile` complet (une passe sur tout le fichier) et l'enregistre **côté
    serveur**. L'import le relit, vérifie l'empreinte SHA-256 et la taille du fichier, puis relit par lots avec
    ce profil, sans aucune redétection.
  - Le client ne transmet que ses réponses aux questions, contrôlées contre le profil serveur.
- **Conséquences.**
  - Un fichier modifié entre l'aperçu et l'import est refusé.
  - L'aperçu coûte une passe complète : c'est voulu, pour montrer dès l'aperçu le nombre exact de lignes, les
    refus et les questions. Le coût est mesuré dans RAPPORT_L02 §11.

## D20 — Décodage strict du fichier entier, repli cp1252 contrôlé (L02)

- **Décision.**
  - BOM UTF-8/16/32 prioritaire ; sinon UTF-8 strict sur tout le fichier.
  - Repli Windows-1252 seulement si le fichier ne contient aucune séquence UTF-8 multi-octets et si cp1252
    décode strictement tout le fichier.
  - Le repli `latin-1` est supprimé : il ne refusait jamais rien.
  - UTF-16 sans BOM est accepté seulement sur une répartition nette des octets nuls (≥ 90 %).
- **Pourquoi.** Un fichier qui mélange les deux encodages ne peut pas être lu sans deviner. Le refuser, avec la
  ligne, l'octet et l'action proposée, vaut mieux qu'une valeur altérée (`CAF�`, ING-04).

## D21 — Lignes irrégulières refusées, jamais complétées ni décalées (L02)

- **Décision.**
  - Une ligne plus longue (champs non vides en trop) ou plus courte que l'en-tête rend le fichier illisible :
    le nombre de lignes et les premiers numéros sont donnés.
  - Seuls des champs **vides** en fin de ligne sont tolérés et comptés.
- **Pourquoi.** On ne peut pas savoir quel champ manque dans une ligne courte : la compléter décalerait des
  valeurs vers la mauvaise colonne (ING-31).
- **Alternative écartée.** Une mise en quarantaine des lignes irrégulières. Elle relève de la qualité
  pré-publication (L04) et d'une décision de l'utilisateur.

## D22 — Convention numérique par colonne, question si rien ne la prouve (L02)

- **Décision.**
  - Chaque valeur est lue sous les conventions `point` et `comma`.
  - La colonne retient la seule convention prouvée par ses propres valeurs, sur toute sa longueur (jamais par
    lot).
  - Si rien ne la prouve et que des valeurs donnent deux lectures différentes (`1.234`) : la valeur brute est
    conservée, la valeur numérique reste inconnue, et une question (`number:<colonne>`) est posée.
  - L'import refuse tant qu'une colonne **utilisée** reste sans réponse.
  - Aucune probabilité n'est affichée ni inventée. La convention d'une **autre** colonne n'est pas utilisée
    pour trancher : une source peut mélanger des exports.
- **Exactitude.** `Decimal` pour la lecture ; la perte du float64 au-delà de 2⁵³ est signalée.
- **Non finis.** `inf`, `Infinity`, `NaN`… sont rejetés et comptés (ING-30).

## D23 — Ordre jour/mois : question à l'import, parseur inchangé (L02)

- **Décision.**
  - Le profil décide l'ordre par format, sur toute la colonne.
  - Si les deux ordres sont valides partout, la question `date:<colonne>` est posée et la réponse est passée à
    `clean.parse_text_dates(order=…)`.
  - Sans ordre donné, le parseur garde son comportement historique (jour d'abord) : ING-21 reste ouvert pour
    les autres chemins (assemblage, plans, appels directs) jusqu'au lot L03.

## D24 — Retour arrière et dépendances (L02)

- **Décision.**
  - `HORIZON_INGESTION_READER=legacy|v1` (défaut `v1`) rétablit toutes les anciennes lectures. L'indicateur
    sera retiré en L10.
  - Aucune nouvelle dépendance : bibliothèque standard (`codecs`, `csv`, `decimal`, `hashlib`), pandas,
    numpy, openpyxl.
- **Empreinte L01.** `ids.canonical_fingerprint` hache les mesures en float64. Le lecteur n'en dépend pas : il
  lit du texte exact et son profil porte l'empreinte SHA-256 des **octets** de la source. La limite reste
  consignée comme prérequis du lot qui publiera des mesures au-delà de 2⁵³ (L06) ; elle n'est pas corrigée en
  L02.

## D25 — Arbitrages métier validés pour L03 (17/12/2026)

Validés par le propriétaire dans l'autorisation M03-L03 :

1. **Lignes irrégulières** : refus strict pendant L03 (D21 inchangée) ; la quarantaine est prévue en L04 ;
   aucune suppression silencieuse.
2. **Ambiguïtés multi-fichiers** : les confirmations numériques et temporelles sont anticipées dès L03, liées
   au fichier (organisation, espace, source, feuille, colonne, version du profil) et jamais appliquées en
   silence à un autre fichier ; l'assemblage avancé reste en L05.
3. **Limite métier** : 1 million d'enregistrements hors en-tête ; aucun plafond de sécurité relevé.
4. **Valeurs manquantes** : données brutes conservées ; `NA`, `NULL` et autres marqueurs interprétés selon le
   rôle de la colonne ; codes légitimes préservés (un produit nommé « NA » reste un produit).

## D26 — Moteur de mapping à règles explicables, sans modèle externe (L03)

- **Décision.** Vocabulaire multilingue (FR, EN, ES, DE, PT) + faits du profil L02 + relations entre
  colonnes. Score = 0,6 × nom + 0,4 × contenu ; niveaux fort ≥ 0,80, moyen ≥ 0,60, faible ≥ 0,40 ; marge
  d'ambiguïté 0,15 ; contenu seul plafonné à 0,45 et réservé aux noms muets.
- **Pourquoi.** Aucune donnée client ne sort de la machine ; aucune dépendance lourde ; chaque suggestion
  s'explique par ses raisons ; le comportement est déterministe et testable.
- **Affichage.** Niveau en mots, jamais de pourcentage ni de probabilité.
- **Calibrage.** Jeu `TUNING` distinct du jeu d'évaluation (`EVAL_HEADERS`, entreprises K à X).

## D27 — Le serveur valide toute correspondance ; une confirmation ne lève jamais une règle d'intégrité (L03)

- La proposition est calculée au dépôt et stockée côté serveur avec l'empreinte du fichier ; à l'import, le
  moteur est reconstruit sur le profil serveur. Rien de ce que renvoie le navigateur (score, profil,
  suggestion) n'est cru.
- Refus (`422 invalid_mapping`) : règle d'intégrité (contenu incompatible, colonne inconnue ou utilisée deux
  fois, champ obligatoire absent). Aucune confirmation ne le contourne.
- Doute (`422 confirmation_required`, questions `role:<champ>:c<n>`) : levé par une réponse explicite `yes`.

## D28 — Mémoire de mapping : base SQLite dédiée, par organisation, surcharge par espace (L03)

- **Stockage** (À VALIDER du plan, tranché) : base dédiée `.horizon-mapping-memory.sqlite` sous
  `WORKSPACES_DIR` (ou `HORIZON_MAPPING_MEMORY_DB`). La base d'identité n'est pas modifiée ; aucune migration
  de données existantes.
- **Apprentissage** uniquement après publication réussie ; un import refusé, annulé, interrompu ou non publié
  ne modifie pas la mémoire. Un échec d'écriture de la mémoire n'annule pas la publication : il est signalé.
- **Application** seulement si la signature du contenu est identique et qu'aucune règle d'intégrité ne s'y
  oppose (ING-13) ; sinon le souvenir est ignoré et consigné.
- **Isolation** stricte entre organisations ; le souvenir de l'espace prime sur celui de l'organisation ;
  oubli par l'API (`mapping-memory/forget`), portée organisation réservée à org_admin.
- **Ancienne mémoire** `mapping_memory.json` : lue en lecture seule (indice `legacy`), jamais modifiée ni
  supprimée.

## D29 — Ordre jour/mois par la succession des lignes (L03, ING-21) — **révisée par D32 (L04-A)**

- **Décision.** Quand aucune valeur ne dépasse 12, l'ordre est décidé par la succession des lignes s'il y a au
  moins 20 pas comparables, si l'ordre retenu recule sur au plus 1 % des pas et l'autre sur au moins 5 %.
  Sinon la question `date:<colonne>` reste posée.
- **Pourquoi.** Un export trié par date prouve son ordre ; un fichier mélangé ne prouve rien et l'utilisateur
  tranche. Le seuil de 5 % a été mesuré : un fichier trié lu dans le mauvais ordre recule sur environ 7,7 % des
  pas (un seuil de 10 % laissait passer l'erreur).
- **Portée.** Profil L02 (version 1.1, preuve `sequence`), `clean.parse_text_dates`, assemblage par fichier.
  Le comportement historique « jour d'abord » ne s'applique plus qu'en dernier recours, documenté.

## D30 — `MappingSpec` immuable et versionné (L03)

- Dataclass gelée, version `1.0`, liée au contrat `horizon.sales@1.0.0` et au moteur `1.0.0`. Empreinte
  fonctionnelle SHA-256 du JSON canonique (affectations, conventions, ordres, confirmations, source), audit
  séparé (date, utilisateur, espace, organisation, dépôt). JSON strict : aucune valeur non finie.
- Enregistrée dans les métadonnées de l'espace à chaque import.

## D31 — Chaque fichier d'un assemblage garde sa lecture (L03, ING-33)

- **Constat L03** (entreprise W) : les fichiers d'une même famille étaient lus ensemble ; un fichier JJ/MM et
  un fichier MM/JJ se contredisaient et **toutes** leurs lignes étaient écartées (« sans date lisible »).
- **Décision.** Dates et nombres sont lus fichier par fichier, avec la réponse propre à chaque fichier, même
  sans réponse. Corrigé dans le lot (preuve d'échec avant correction : journal 81).

## D32 — La succession des lignes n'est qu'un indice ; aucune lecture jour/mois d'office (L04-A, révise D29)

- **Constat.** D29 tranchait seule quand le fichier semblait trié. Or un fichier trié par produit, magasin, client
  ou facture, en ordre décroissant ou par groupes de dates, peut ressembler à un fichier trié dans l'autre ordre ;
  et le repli historique « jour d'abord » restait une lecture choisie d'office.
- **Décision.** Quand toutes les valeurs d'une colonne se lisent dans les deux ordres :
  1. la succession des lignes devient un **indice** (`order_hints` du profil, option `recommended` de la
     question) : elle ne fixe jamais l'ordre (`orders` reste `null`, `order_evidence` n'a plus de valeur
     `sequence`) ;
  2. `clean.parse_text_dates` laisse ces dates **inconnues** (NaT, format `?`) tant que l'ordre n'est pas
     confirmé ; l'import refuse un fichier qui en contient (`DataValidationError`) et l'assemblage pose une
     question bloquante **par famille de fichiers** (et non par fichier) ; la question liste les fichiers
     concernés et la réponse ne vaut que pour eux : un fichier dont les valeurs prouvent l'ordre garde
     sa lecture (D31 inchangée) ;
  3. une date sans ambiguïté (jour > 12, ou jour = mois) reste lue directement ;
  4. **plan à venir et feuille à compléter**, écrans sans question : une lecture n'est retenue que si elle est
     la seule à placer toutes les dates ambiguës dans les jours à venir (lendemain des ventes → + 90 jours),
     ou si une autre date du même fichier la prouve (« 31/03 »). Les deux lectures possibles : refus (422)
     avec la demande d'écrire les dates en AAAA-MM-JJ. Aucune des deux à venir : les lignes restent sans
     date (le message « Aucun jour à venir » s'applique, quelle que soit la lecture).
- **Pourquoi.** L'ordre du fichier n'est pas une convention explicite ; seule une valeur impossible dans une
  lecture (jour > 12, date hors de la période imposée) en est une. Consigne L04 : « Ne réintroduis aucune
  sélection arbitraire. »
- **Tests.** `test_date_order_is_always_asked_whatever_the_row_order` (8 tris : produit, magasin, client,
  facture, décroissant, groupes, aléatoire, chronologique), `test_ambiguous_plan_dates_are_read_only_when_the_calendar_decides`,
  sondes c05 et c06, `test_b_company_j_identifiers`, `test_joins` et `test_thousands_of_daily_files_in_a_zip`
  (une seule question pour 300 fichiers journaliers).
- **Conséquence.** Les entrées de tests qui reposaient sur la lecture « jour d'abord » d'office répondent
  désormais à la question ou utilisent l'ISO ; aucune assertion métier retirée.

## D33 — Moteur qualité : le serveur décrit, l'utilisateur décide, rien n'est publié avant (L04-B)

- **Décision.** Chaque import produit un `QualityReport` versionné (JSON strict, sans score global). Une anomalie
  n'a une option par défaut que si cette option ne détruit ni n'invente rien ; sinon `normalize` lève
  `QualityDecisionRequired` et l'API répond 422 `quality_decisions_required`. Les décisions sont des paires
  `identifiant d'anomalie → option`, validées contre le rapport **recalculé par le serveur** ; un BLOCKER n'a
  jamais d'option. Rapport, quarantaine et politique sont publiés dans la transaction ING-05.
- **Pourquoi.** Consignes L04 : « Ne fais pas confiance aux décisions arbitraires renvoyées par le frontend »,
  « Une erreur bloquante ne doit jamais pouvoir être contournée par une simple confirmation ».
- **Tests.** `test_m03_quality_api.py`, `test_m03_quality_companies.py`. Détail : [QUALITE_DONNEES.md](QUALITE_DONNEES.md).

## D34 — Jour absent = inconnu par défaut (L04-B, applique D03, ING-08)

- **Décision.** `missing_days` vaut `unknown` par défaut dans `normalize`, `ingest`, l'API (`None` = politique
  de l'espace, sinon `unknown`) et l'assistant (« Je ne sais pas » = inconnu). Chaque jour porte un
  `day_status`. Le zéro imputé reste disponible sur choix explicite (`imputed`). Un ancien espace configuré
  `zero` le reste (pas de modification rétroactive).

## D35 — Ventes brutes et retours séparés ; net seulement sur décision (L04-B, applique D02, ING-07)

- **Décision.** Plus de seuil de 5 %. Les lignes négatives parmi des ventes sont des retours
  (`quantity_returned`), la cible est la vente brute (`stats.target = quantity_sold`). Un fichier qui ne donne
  qu'une valeur nette par jour exige la décision `returns.net_only = net` (cible `quantity_net`) ; un jour net
  négatif est `invalid`, jamais ramené à zéro ; les ventes brutes ne sont jamais reconstruites.

## D36 — Quarantaine sans import partiel implicite (L04-B)

- **Décision.** Lignes localisées invalides mises de côté avec leurs valeurs d'origine et leurs motifs ;
  publication seulement après la décision `quarantine.rows = exclude`. Export protégé contre les formules,
  réservé au rôle export, quota de 50 000 lignes. Détail : [QUARANTAINE.md](QUARANTAINE.md).

## D37 — Prix : provenance, aucun prix venu du futur, aucune conversion (L04-B/C/D, ING-19)

- **Décision.** `price_source` ∈ {`observed`, `carried_forward`, `unknown`} ; report vers l'avant seulement.
  Le prix d'un catalogue (prix actuel) n'est plus recopié sur l'historique. Devises mêlées dans une série :
  prix inconnus ; unités mêlées dans une série : refus (BLOCKER) ; rien n'est converti sans taux daté et sourcé.

## D38 — Magasin implicite `__single__` de bout en bout (L04-B/C, applique D01, ING-25)

- **Décision.** `normalize` écrit `__single__` (et non « MAGASIN ») ; « MAGASIN » écrit dans un fichier est un
  vrai magasin ; `__single__` écrit dans un fichier part en quarantaine. L'assemblage ne verse plus les lignes
  sans magasin dans un « MAGASIN » inventé : elles vont en quarantaine à l'import. L'interface n'affiche
  jamais l'identifiant technique (`storeName`, `seriesLabel`) ; les clés de série et les exports gardent
  l'identifiant réel.
- **Conséquence.** La clé de série d'un espace mono-magasin importé après L04 est `__single__ / <produit>`
  (exclusions, exports) ; les espaces antérieurs gardent « MAGASIN » (lecture `legacy`, aucune réécriture).

## D39 — Arbitrages validés après L04 (18/12/2026)

- **Jours absents.** Défaut `unknown` confirmé (D34) ; aucun ancien espace n'est réécrit.
- **`__single__`.** Accepté pour un espace déclaré mono-magasin ; distinct de tout identifiant réel ; les
  anciennes séries (« MAGASIN ») gardent leur correspondance (D38).
- **Réimport.** Traitement complet en L07 (ING-06). D'ici là : risque détecté ; réglages conservés quand la
  correspondance est démontrée ; sinon refus avec diagnostic (409 `reimport_risk`) ; rien n'est réinitialisé
  en silence (D45).
- **Un million de lignes** : objectif L08, non bloquant pour L05. **Recette graphique** : Edge headless piloté
  depuis Node. **Ressources** : ni Docker, ni nouvel environnement virtuel, ni dépendance lourde.

## D40 — Assemblage = plan vérifié par le serveur (L05, constat 8)

- **Décision.** Chaque assemblage produit un `AssemblyPlan` (`src/ingestion/assembly/plan.py`) : sources
  (nom, empreinte SHA-256), tables et rôles, réponses, décisions, conflits, empreinte, nombre de lignes et
  colonnes de la sortie, `conservation_complete`, version des règles (`m03-l05.1`). L'import ne fait jamais
  confiance au navigateur : `plan.verify` relit le rapport écrit par le serveur et refuse
  `assembly_report_missing`, `assembly_report_invalid`, `assembly_stale` (sources ou sortie modifiées) ou
  `confirmation_required` (conflit bloquant sans réponse), **y compris en lecture legacy**. La correspondance
  des colonnes d'un assemblage est fixée par le serveur (`invalid_mapping` sinon).
- **Pourquoi.** Avant L05, un rapport absent ou corrompu rendait la liste des blocages vide (constat 8).

## D41 — Conflits explicites, défauts neutres, aucune ligne choisie d'office (L05, constats 1 à 5, 7)

- **Décision.** Tout désaccord entre fichiers devient un `Conflict` (`assembly/conflicts.py`) avec un
  identifiant stable (`type:sha256[:10]`), des options fermées et, s'il n'est pas bloquant, un défaut
  **neutre** affiché (« rien n'est choisi à votre place »). Une option non proposée est refusée (422).
  - `sales_overlap` (bloquant) : recouvrement jour × magasin × produit entre fichiers. Options : tout garder,
    mêmes ventes exportées plusieurs fois (si identiques), préférer un fichier, un fichier par magasin, refuser.
    Le fichier le plus récent n'est jamais l'autorité par défaut ; deux ventes identiques ne sont pas des
    doublons par défaut.
  - `store_attribution` : fichiers sans colonne magasin ; défaut « magasin inconnu » ; jamais de magasin créé
    d'après le nom du fichier sans réponse.
  - `reference_duplicate`, `stock_duplicate`, `price_conflict`, `promo_conflict` (bloquant si 0 et 1 se
    contredisent), `id_link` (défaut « garder séparés »).
- **Pourquoi.** Constat 1 : 930 → 785 unités perdues en silence (le plus récent gagnait).

## D42 — Cardinalités contrôlées avant toute jointure (L05)

- **Décision.** `assembly/cardinality.py` mesure les clés de chaque côté, estime les lignes produites et
  n'exécute que des rattachements `m:1` (`validate="m:1"`). Un référentiel à clés en double n'est jamais
  joint tel quel : il reste un référentiel (constats 2 et 3) et ouvre un conflit. Plafond 5 M de lignes.
  Un many-to-many accidentel est impossible (tests par propriétés, graines 0 à 11).

## D43 — Identifiants exacts ; libellés à part (L05, constats 5 et 9, ING-01, ING-20)

- **Décision.** Les codes sont gardés tels qu'écrits : « 00123 » ≠ « 123 », « ABC-001 » ≠ « ABC001 »,
  grands entiers (≥ 2^53) jamais arrondis. Seul un flottant Excel entier perd sa décimale. Les libellés
  d'un catalogue sont publiés à part (`labels.json`) et ne remplacent jamais l'identifiant. Les
  rapprochements par forme (zéros, tirets, casse, accents) sont **proposés** (`id_link`), jamais appliqués.

## D44 — Jointures temporelles prudentes (L05, ING-19)

- **Décision.** Un prix n'est rattaché qu'à une vente postérieure ou égale à sa date d'effet (jamais un prix
  futur) ; un catalogue sans date n'est pas appliqué à l'historique ; des périodes de prix superposées
  ouvrent `price_conflict` (défaut : inconnu). Un inventaire ponctuel n'est pas propagé en stock quotidien ;
  stocks contradictoires le même jour : inconnu par défaut.

## D45 — Conservation prouvée et mise de côté traçable (L05, constat 6)

- **Décision.** `ConservationReport` (`assembly/conservation.py`) : lignes et quantités à chaque étape
  (lecture, combinaison, rattachements, sortie), quantités **par unité**, montants **par devise**, sommes
  exactes (entiers mis à l'échelle) ou marquées approximatives ; jamais de somme d'unités hétérogènes. Toute
  ligne retirée l'est avec sa raison (registre `assembly_set_aside.csv`, provenance `_source`/`_record`).
  Bilan incomplet → `ConservationError`, rien n'est publié. Les lignes illisibles ne sont plus retirées par
  l'assemblage : elles vont au contrôle qualité L04 (quarantaine) avec leur provenance.
- **Réimport provisoire** (`settings_guard.carry_over`) : réglages repris si la clé est identique ou si la
  correspondance est démontrée (magasin unique → magasin unique, « libellé (code) » → code) ; sinon
  `ReimportRiskError` (409) avec la liste des réglages concernés.

## D46 — Publication de l'assemblage dans la transaction ING-05 (L05)

- **Décision.** `assembly.json` (schéma 1.0 : plan, sources, conflits et décisions, rattachements, bilan),
  `assembly_set_aside.csv` et `labels.json` sont publiés dans la même transaction que les données ; un import
  mono-fichier remplace ces documents (aucun rapport périmé ne survit). Lecture : `GET
  /spaces/{space}/assembly` (rôle lecteur, organisation vérifiée).

## D47 — Stockage versionné : CSV gzip et manifeste, sans dépendance lourde (L06, ING-14, ING-15)

- **Décision.** Chaque version est un répertoire immuable `datasets/<dsv-…>/` : table normalisée et
  découpages en CSV gzip (`mtime=0`, octets reproductibles), rapports et configuration générée, manifeste
  `horizon.dataset-version/1.0` avec l'empreinte de chaque fichier. Les octets reçus sont conservés dans
  `raw/` adressés par SHA-256, dédupliqués **par espace** uniquement. Parquet sera évalué en L08 sur
  benchmark ; aucune dépendance ajoutée.
- **Pourquoi.** Lisible sans outil, vérifiable fichier par fichier, compatible avec les lecteurs existants
  (les vues `data/original` et `data/sources` restent des CSV).

## D48 — Identité de version déterministe, audit à part (L06)

- **Décision.** `dataset_version_id` = SHA-256 d'un JSON canonique des seules entrées qui déterminent les
  données (sources brutes, mapping, plan d'assemblage, politique qualité, choix d'import, empreinte exacte
  canonical-v2, découpage, versions de contrat et de transformation). Date, auteur, organisation et
  identifiant d'import sont hors identité. Les mêmes octets avec les mêmes choix redonnent la même version.
- **Conséquence.** `canonical_fingerprint` passe en v2 (exacte au-delà de 2^53) ; la v1 reste lisible.

## D49 — Un pointeur unique, des vues reconstruites (L06)

- **Décision.** `datasets/current.json` est la seule source de vérité ; les fichiers historiques sont des
  vues publiées avec lui dans la même transaction. Un pointeur illisible n'est jamais remplacé par une
  version « devinée » : l'entraînement est refusé.

## D50 — Verrou de publication par espace, lectures par génération (L06, constat 1)

- **Décision.** Toute `ImportTransaction` tient un verrou de publication propre à l'espace ; aucun verrou
  global. Les lectures HTTP d'un espace sont encadrées par sa génération (journal, pointeur,
  métadonnées) : réponse refaite si une publication a eu lieu pendant la lecture, 503
  `publication_in_progress` si elle dure.
- **Rejeté.** Verrou de lecture partagé sur chaque requête (coût et risque d'interblocage avec les
  routes qui tiennent déjà le verrou d'opération).

## D51 — Lignée de l'entraînement vérifiée à la demande et à l'exécution (L06, constat 3)

- **Décision.** La version active est épinglée à la demande (file : colonne `dataset_version_id`,
  empreinte v2 ; sans file : variable transmise au worker), revérifiée au claim et dans le worker sous le
  verrou, enregistrée dans `run.json`, exigée pour l'évaluation sur le test, la production et la reprise.
  Une tâche ou un run antérieur à L06 n'en reçoit jamais : il reste « historique ».

## D52 — Préparation isolée possible pendant un entraînement, publication refusée (L06)

- **Décision.** `upload` et `assemble` n'exigent plus l'espace inactif (dépôt isolé dans
  `upload/_pending`, rien de publié) ; `import`, retour arrière, exclusions et plans restent refusés pendant
  un entraînement.

## D53 — Rétention en simulation seulement ; sauvegarde cohérente (L06)

- **Décision.** 5 versions récentes par défaut (`HORIZON_DATASET_RETENTION`), versions active, liées à un
  modèle, utilisées ou protégées jamais candidates ; aucune suppression automatique en L06 (inventaire et
  dry-run). Sauvegarde : SQLite par l'API de sauvegarde en ligne, espaces sous verrou, manifeste
  d'empreintes, restauration vérifiée dans un répertoire neuf.

## D54 — Espaces existants : initialisation historique au premier import, sans migration d'office (L06)

- **Décision.** Un espace antérieur à L06 reste lisible tel quel ; au premier import, ses données
  actuelles deviennent une version `historical` (empreintes vérifiées, note de lignée), idempotente.
  Aucune migration n'est lancée sur les espaces réels.

## D55 — Identité d'une version = contenu métier, pas octets déposés (L07, constat 2)

- **Décision.** L'identité d'une version (`identity_basis: content`) porte sur la table normalisée
  (empreinte canonique exacte, indépendante de l'ordre des lignes et des colonnes), le découpage, la
  granularité, le contrat et les choix d'import (`missing_days`, calendrier). Les octets déposés, le nom du
  fichier, son format (CSV/XLSX), la correspondance de colonnes et l'empreinte de qualité n'en font plus
  partie : ils restent tracés dans le manifeste d'import (événement) et le stockage brut. Quatre identités
  distinctes : fichier brut (SHA-256 du blob), faits métier canoniques (`deposit_facts_sha256`), version
  publiée (`dataset_version_id`), événement d'import (`import_id`).
- **Conséquence.** Même fichier, renommé, réordonné, ou CSV puis XLSX aux mêmes faits : aucune version. Une
  correspondance ou une politique différente qui change les faits est réévaluée (delta), jamais ignorée
  parce que les octets sont identiques.
- **Rejeté.** Garder les sources brutes dans l'identité (constat 2 : deux versions pour les mêmes ventes).

## D56 — Delta explicable série × mois avant toute publication (L07)

- **Décision.** `src/ingestion/delta.py` compare clé par clé (magasin, produit, jour ; identifiants en texte
  exact, 0 ≠ inconnu, prix seulement s'il est observé) la version active et le dépôt normalisé, et résume
  par mois (nouveau / identique / corrigé / chevauchant), par magasin × mois (quantités avant/après), séries
  nouvelles et absentes, références nouvelles, attributs modifiés, colonnes ajoutées/retirées. Empreintes
  SHA-256 série × mois écrites avec chaque version (`metadata/series_month_fingerprints.json.gz`) ; le
  manifeste d'import compte les séries-mois identiques, modifiées, nouvelles, retirées.
- **Rejeté.** Comparer des agrégats globaux (une correction compensée serait invisible).

## D57 — Trois modes explicites ; le mode automatique ne remplace jamais rien (L07, ING-06)

- **Décision.** `auto` : rien de nouveau → aucune version (`unchanged`) ; seulement des ajouts → `append` ;
  dépôt déjà vu, contredit depuis par une correction → `already_imported` (rien n'est annulé) ; ventes
  existantes différentes → décision demandée (`import_mode_required`) ; aucune série commune sur une
  période recouverte → décision (`series_unrelated` : nouvelles références ou codes renommés) ; politique
  des jours absents changée → seul un remplacement (`policy_changed`). `correction` et `replace` exigent
  `confirm` (et, par HTTP, le jeton du plan). Une correction a une portée explicite (période, magasins,
  `series_scope` = séries du fichier ou magasins entiers) ; le dépôt doit y tenir (`deposit_outside_scope`)
  et l'invariant « rien hors portée » est revérifié (`outside_scope_modified`). Le remplacement garde
  l'ancienne version restaurable.
- **Révise D07** (« un import remplace tout l'historique »).

## D58 — Plan d'import lié à l'état vu, revérifié sous le verrou (L07)

- **Décision.** Jeton = SHA-256 (organisation, espace, version et événement actifs, révision des réglages,
  faits du dépôt, correspondance, décisions de qualité, choix d'import). Calculé et comparé SOUS le verrou
  de publication : tout écart → `plan_stale` (409), rien n'est publié. Un jeton forgé ou d'une autre
  organisation est périmé par construction. Pas de verrou global : verrou d'opération + verrou de
  publication par espace (inchangés depuis L06).

## D59 — Réglages utilisateur séparés de la configuration générée ; migrations versionnées (L07, constat 1)

- **Décision.** `pipeline.yaml` porte `config_revision` (3). `config_migrations` capture les réglages
  personnalisés de `models`/`selection` (toute feuille dont la valeur n'est pas un défaut connu, historique
  compris), migre (révision 2 : report ; 3 : défauts actuels + réglages réappliqués) et ne réécrit que si
  quelque chose change (idempotente, minimale). `settings.yaml` (schéma 1.1) garde aussi
  `model_settings`. Configuration absente, illisible, invalide ou d'une révision inconnue →
  `ConfigUnreadable` (409), jamais de valeurs par défaut.

## D60 — Réglages illisibles = blocage ; magasin unique → magasin unique seulement proposé (L07, constats 3-4)

- **Décision.** `settings_guard._previous` ne rattrape plus d'erreur : un `settings.yaml` illisible ou d'un
  schéma inconnu bloque (`settings_unreadable`, 409) au lieu de valoir « aucun réglage ». Un changement de
  magasin unique vers un autre magasin unique n'est plus une preuve : la correspondance est PROPOSÉE
  (`problems[].proposal`, `from`) et appliquée seulement si l'utilisateur la confirme (`identity_links`) ;
  sinon `reimport_risk` (409), ou réglages gardés en attente sur demande (`keep_absent_settings`), jamais
  supprimés en silence.

## D61 — Séries absentes d'un ajout : jours inconnus, jamais zéro (L07)

- **Décision.** Lors d'un ajout ou d'une correction, une série de la version active absente du dépôt garde
  ses jours de la nouvelle période « inconnus » (quantité vide), même si `missing_days = zero` : l'absence
  d'une série entière dans un fichier ne prouve pas une vente nulle. Elle peut réapparaître ensuite.

## D62 — Purge : reportée (L07)

- **Décision.** Aucune purge n'est développée en L07 : la rétention reste une simulation (D53) qui garde ses
  raisons de protection. Raisons : une purge doit revérifier sous verrou les références (modèles, files,
  imports, sauvegardes, lignées de corrections) et se tester sur données synthétiques avec reprise après
  panne ; le volume par version (gzip, ~13 % de la table) ne la rend pas urgente. Aucune suppression
  automatique, aucune suppression dans les espaces réels.

## D63 — Normalisation d'un dépôt incrémental en connaissant l'historique actif (L07, constat du benchmark)

- **Constat.** Les règles « avant la première vente » et « série sans vente » s'appliquaient au dépôt seul :
  dans un ajout mensuel, les zéros écrits d'une série déjà vendue (début de mois, ou mois entier sans
  vente) étaient écartés puis comblés « imputés »/« inconnus », et le réimport de l'historique complet
  n'était plus reconnu identique (mesuré au palier 10 000 lignes).
- **Décision.** `normalize(..., series_first_sale=…)` reçoit la première vente de chaque série de la
  version active ; ces règles ne s'appliquent qu'avant cette date. La carte est lue avant le verrou et
  recalculée sous le verrou : si une première vente a changé entre-temps, `plan_stale` (rien n'est
  publié). Un remplacement ne l'utilise pas (le fichier devient l'historique). L'initialisation
  « historique » d'un espace antérieur à L06 (D54, idempotente) a lieu avant cette lecture.
- **Conséquence.** Deux imports concurrents du même ajout : l'un publie, l'autre voit « inchangé » (ou,
  si une première vente a changé entre-temps, est refusé comme périmé) ; jamais de doublon.


## D64 — Format de stockage des versions : CSV gzip conservé (L08-E)

- **Contexte.** D04 laissait Parquet « à l'étude » pour L08. Contraintes : machine de 16 Go, aucune
  dépendance lourde sans gain mesuré, PyArrow et DuckDB **non installés** (choix validé par l'utilisateur).
- **Mesuré** (`tests/performance/benchmark_storage.py --rows 100000 500000 --repeat 3`, `41bbb55`,
  `results/storage_l08.json` ; un processus neuf par opération, pic RSS ajouté par l'opération) :

  | Format | Table | Écriture | Taille | Lecture complète (+RSS) | Un mois (+RSS) | Une série (+RSS) |
  |---|---|---|---|---|---|---|
  | CSV gzip (actuel) | 100 000 | 0,13 s | 0,29 Mio | 0,41 s (+37 Mio) | 0,05 s (+18 Mio) | 0,05 s (+18 Mio) |
  | CSV gzip par mois (12 fichiers) | 100 000 | 0,14 s | 0,31 Mio | 0,38 s (+35 Mio) | 0,007 s (+14 Mio) | 0,08 s (+14 Mio) |
  | CSV gzip (actuel) | 500 000 | 0,63 s | 1,43 Mio | 1,81 s (+184 Mio) | 0,23 s (+96 Mio) | 0,20 s (+96 Mio) |
  | CSV gzip par mois (12 fichiers) | 500 000 | 0,73 s | 1,52 Mio | 1,74 s (+183 Mio) | 0,02 s (+71 Mio) | 0,28 s (+70 Mio) |

  Durées médianes sur 3 répétitions. Les deux formats restituent la table **exactement** (empreinte
  canonique identique : « 007 » reste « 007 », entiers exacts).
- **Étudié, non mesuré** (aucune mesure, aucune estimation chiffrée présentée comme résultat) :
  - *Parquet* (PyArrow, dépendance binaire volumineuse, taille non mesurée ici) : colonnes typées et compressées, lecture sélective de colonnes ;
    exige de fixer le type texte des identifiants (sinon « 007 » → 7) et ajoute une dépendance native au
    runtime, à l'image Docker et à la CI Windows et Linux.
  - *DuckDB* : requêtes SQL sur fichiers ; même coût de dépendance ; utile pour des agrégations ad hoc que
    Horizon ne fait pas aujourd'hui.
- **Non mesuré :** Parquet et DuckDB (bibliothèques absentes, non installées volontairement) ; tout format
  sous Docker ou Linux.
- **Décision.** Le format des versions **reste CSV gzip** (`sales_daily.csv.gz`). Raisons mesurées :
  - lire une version complète coûte moins de 2 s et moins de 200 Mio à 500 000 lignes, soit environ 8 % des
    22,3 s d'un import CSV de même taille (§2 de PERFORMANCE_ET_MEMOIRE.md) : ce n'est pas le goulot
    (normalisation, préparation de la version et empreintes dominent, §4) ;
  - la taille stockée (~1,5 Mio pour 500 000 lignes) n'est pas un problème ;
  - le partitionnement mensuel n'accélère que la lecture d'un mois (0,23 s → 0,02 s), opération qu'aucun
    parcours n'utilise aujourd'hui ; il ralentit la lecture d'une série et multiplie les fichiers.
- **Ce qui justifierait de revenir sur cette décision** (à mesurer avant tout changement) :
  - des lectures partielles fréquentes (un mois, une série) dans un parcours utilisateur ;
  - des tables au-delà de la limite actuelle (`MAX_IMPORT_ROWS` relevé par décision) où la lecture complète
    deviendrait le goulot ;
  - une dépendance PyArrow déjà requise par ailleurs (son coût d'installation disparaît) ;
  - un besoin d'agrégations SQL ad hoc (DuckDB).
  Le contrat canonique (L01) est indépendant du format : un changement futur n'affecte que l'écriture et la
  lecture des versions.

## D65 — File d'imports équitable, bornée, un traitement lourd par défaut (L08-F, ING-17, D08)

- **Décision.** Le refus immédiat (409 « budget de l'hôte ») est remplacé par une file SQLite locale :
  tourniquet par organisation, limites globale (≤ 24) et par organisation, attente bornée (120 s) et
  asynchrone, réservation de la taille déclarée sur le quota, droits revérifiés au démarrage, tickets d'un
  processus mort clos et jamais rejoués. **Capacité par défaut : 1 traitement lourd** (machine de 16 Go) ;
  `HORIZON_IMPORT_CONCURRENCY` ≤ 4, non relevée en L08. Détails : [FILE_IMPORTS.md](FILE_IMPORTS.md).
- **Non retenu.** Redis/RabbitMQ (dépendance et service supplémentaires) ; file multi-hôte (hors périmètre).

## D66 — Réimport : pas de raccourci sur l'empreinte du fichier source ; court-circuit sur empreinte vérifiée (L08)

- **Décision.** Un dépôt est toujours relu, normalisé et comparé : la normalisation dépend de l'historique
  actif (D63) et un ancien fichier doit être reconnu sans annuler une correction (D57). Seul court-circuit :
  si l'empreinte canonique **recalculée** du dépôt égale celle **enregistrée par Horizon** dans le manifeste
  vérifié de la version active (empreinte du manifeste attendue par le pointeur, identité recalculée =
  identifiant de version), les empreintes série × mois ne sont pas recalculées. Aucune empreinte fournie
  par le client. Voir [INGESTION_PROGRESSIVE.md](INGESTION_PROGRESSIVE.md) §6.

## D67 — Caractères invisibles interdits dans les identifiants (L08, ING-34)

- **Décision.** Un identifiant de magasin ou de produit contenant un caractère de contrôle (C0 hors
  tabulation, CR, LF ; DEL ; C1), y compris en bord de cellule, est **refusé** avec la colonne et un exemple.
  Un CSV contenant un octet nul est refusé avec sa ligne ; dans un ZIP ou un dépôt multi-fichiers, le fichier
  fautif est mis de côté avec une note (règle L05). Espaces, tabulations et fins de ligne de bord restent
  retirés comme avant (D01-D03 inchangées).
- **Raison.** pandas confond « M1\x00 » et « M1 » ; `str.strip()` transforme « M1\x1f » en « M1 » ; `\x1f`
  sépare les clés série × mois. Une fusion silencieuse de deux codes perd ou additionne des ventes (mesuré :
  `tests/performance/results/evidence_ing34.json`).

## D68 — Service d'ingestion sans transport HTTP ; anciennes routes en façades (L09-B, ING-23)

**Décision.** La logique d'import quitte `web.py` pour `src/ingestion/service.py` (fonctions déplacées telles
quelles, `HTTPException` remplacée par `IngestionError(status_code, detail)`). Le worker d'import n'importe
plus aucun module HTTP. `web.py` garde des façades (mêmes noms, `IngestionError` convertie en `HTTPException`)
et les anciennes routes `upload`, `assemble`, `import` gardent leurs réponses.
**Pourquoi.** Tester et faire évoluer l'import sans démarrer FastAPI ; le worker n'a pas à charger la couche
HTTP (mémoire, temps de démarrage, surface). Déplacer sans réécrire limite le risque de régression.
**Preuves.** `test_m03_l09_service.py::test_service_module_imports_no_http_framework`,
`::test_worker_runs_every_import_operation_without_the_http_modules`, `::test_http_facades_keep_the_previous_responses` ;
suites L02 à L08 inchangées.
**Réserve.** L'opération `fill` charge le moteur de prévision à la demande (pas HTTP).

## D69 — Imports = sessions serveur à états, liées à l'organisation, à l'espace et à une révision (L09-C)

**Décision.** Un import guidé est une session `<espace>/imports/<id>.json` (écriture atomique, verrou par
espace) avec états, transitions autorisées, actions par état, révision, réservation pendant une action (liée au
ticket de la file), expiration à 24 h et journal des transitions (session + audit de l'espace).
**Pourquoi.** Une étape bloquante ne doit pas pouvoir être contournée par un appel direct ; une double
soumission ne doit rien publier deux fois ; une page rechargée doit reprendre. Un fichier par session suffit
(pas de base supplémentaire) ; le verrou par espace évite tout verrou global.
**Rejeté.** Table SQLite dédiée (une base de plus à sauvegarder et migrer pour quelques documents par espace).

## D70 — Contrôle sans publication (`dry_run`) ; publication liée au jeton `plan` (L09-D/E)

**Décision.** `check` exécute `ingest(..., dry_run=True)` dans le worker : même calcul que la publication, sous
le même verrou, arrêt avant toute écriture. Le récapitulatif affiché est celui de ce calcul ; la publication
exige `confirm` et le même jeton `plan` ; si l'espace a changé entre-temps, le serveur refuse (`plan_stale`) et
l'interface montre un nouveau récapitulatif.
**Coût accepté.** Le dépôt est normalisé deux fois (contrôle, puis publication) ; mesuré au RAPPORT_L09 §13.
Réutiliser le résultat du contrôle obligerait à stocker une table intermédiaire non versionnée et à faire
confiance à un état calculé hors verrou.
**Également.** Le contrôle applique les mêmes refus que la publication (historique trop court) : un aperçu ne
promet rien d'impubliable (constat L09).

## D71 — Une décision demandée n'est pas une erreur (L09-E)

**Décision.** Quand le contrôle demande une décision (mode d'import, qualité, réglages devenus orphelins),
`check` répond 200 avec `check.status = "decisions_required"` et l'import passe à `decisions_pending`. Les
options viennent du serveur ; aucune n'est choisie d'office ; la décision est revérifiée au contrôle suivant.

## D72 — Autorisation d'entraînement liée à une version, sans rétroactivité (L09-E, étape 10)

**Décision.** Registre par espace (`training_consent.json`) ; la première publication guidée active la
politique `required` ; `POST /train` exige une autorisation pour la version qu'il entraîne ; une nouvelle
version exige une nouvelle autorisation. Les espaces antérieurs (sans registre) restent `legacy` :
entraînement possible comme avant, aucune autorisation inventée, aucun réglage réinitialisé.
**Pourquoi.** L'utilisateur décide explicitement que ses nouvelles données servent à entraîner ; une autorisation
donnée pour d'autres données ne doit pas être transférée en silence.

## D73 — File d'attente montrée telle qu'elle est (L09-F)

**Décision.** L'écran d'attente affiche l'état du ticket (en attente, position si connue, en cours) en
interrogeant `GET /api/imports/queue` toutes les 2,5 s, et s'arrête dès la réponse ou un changement d'écran.
Aucun pourcentage ni temps restant (aucune mesure fiable). Annulation possible seulement en attente.

## D74 — Mémoire de correspondances : écriture atomique et verrouillée de l'ancien fichier (L09-H, ING-29)

**Décision.** L'ancien apprentissage (`mapping_memory.json`, chemin `HORIZON_INGESTION_READER=legacy`) se fait
sous un verrou de fichier par espace, en écriture atomique (temporaire + `os.replace`) ; un fichier illisible
n'est jamais remplacé ; un verrou indisponible n'apprend rien (journalisé). La mémoire M03-L03 (SQLite,
transaction `BEGIN IMMEDIATE`) n'apprend qu'après publication ; un aperçu, un abandon ou un refus n'apprennent
rien. ING-26 : un plan de promotions illisible n'est plus ignoré en silence (journal, audit, note visible).

## D75 — Autorisation d'entraînement : politique unique « required », transition des espaces antérieurs (L10-C)

**Contexte.** En L09, l'absence du registre `training_consent.json` signifiait « espace antérieur » et laissait
entraîner sans autorisation ; supprimer le fichier (ou restaurer une sauvegarde sans lui) réactivait donc ce
comportement permissif. L'affichage et le contrôle n'utilisaient pas exactement la même règle (l'espace était
vérifié par l'un et pas par l'autre) et l'autorisation n'était pas revérifiée au démarrage d'une tâche en file.

**Décision.**
- La politique est fixée par le code : toute nouvelle demande d'entraînement exige l'autorisation explicite de la
  version active (organisation, espace, version). L'absence du registre = aucune autorisation.
- Registre illisible, schéma inconnu ou structure invalide : refus (`consent_unreadable`). Une nouvelle
  autorisation explicite le remplace ; la copie illisible est conservée (`training_consent.unreadable-*.json`) et
  l'événement est tracé dans l'audit des versions.
- Une seule fonction de correspondance pour l'affichage et le contrôle ; une entrée mal formée ne vaut rien.
- Contrôle à la demande, avant toute mise à jour de configuration (un refus ne modifie rien), et au démarrage
  effectif par le worker (`queue_worker._assert_training_consent`), avec l'organisation enregistrée à la demande.
- Espace sans version (antérieur à L06) : la demande d'autorisation, et elle seule, crée une version historique
  (`dataset_ops.initialize_historical`, L06) qui décrit les données actuelles sans les modifier ; l'audit garde
  `historical_initialization` puis `training_consent_granted`.
- Restaurer une version déjà autorisée retrouve son autorisation (mêmes données, même identifiant).
- Tâches mises en file avant cette version sans autorisation : refusées au démarrage (relancer après autorisation).

**Conséquences.** Les espaces anciens gardent modèles, rapports, prévisions et réglages ; aucun entraînement passé
n'est réécrit ; une autorisation est demandée avant le prochain entraînement. Trois tests d'intégration des
modules 01-02 donnent désormais l'autorisation avant d'entraîner (changement de règle voulu, pas de
contournement). Preuves : `tests/module03/test_m03_l10_consent.py` (24 cas).

## D76 — Anciennes routes d'import : façades dépréciées sans contournement (L10-B)

**Décision.** `/upload`, `/assemble` et `/import` restent disponibles pour les clients API, scripts, benchmarks et
tests ; l'interface ne les appelle plus. Elles passent par le même service (`src/ingestion/service.py`), le même
worker, la même file, les mêmes droits (écriture ; espace inactif pour `/import`), le même CSRF, les mêmes limites
et la même publication atomique ; les décisions (chevauchement, correction confirmée sur aperçu, qualité) y sont
exigées comme dans le parcours guidé. Elles répondent `Deprecation: true` et
`Link: </api/spaces/{space}/imports>; rel="successor-version"` ; leur usage est journalisé
(`horizon.deprecated`, nom de la route seulement).

**Retrait futur, à ces conditions :** plus aucun appelant interne (tests, recette HTTP, benchmarks migrés vers
`/imports`), au moins une version publiée avec les en-têtes de dépréciation, et un relevé d'usage réel tiré de ce
journal. Aucune mesure d'usage réel n'existe aujourd'hui (pas de télémétrie) : aucune n'est revendiquée.

**Indicateurs « legacy » maintenus :** mémoire de correspondances `mapping_memory.json` (lecture seule, D74) ;
version « historique » des espaces antérieurs à L06 ; tâches d'entraînement sans empreinte (refusées, L06).
La politique d'autorisation « legacy » est supprimée (D75).

## D77 — Double normalisation du parcours guidé conservée (L10-H)

**Constat.** À 500 000 lignes : ancien parcours 23,5 s, parcours guidé 36,1 s dont 11,4 s de contrôle préalable.

**Analyse.** Réutiliser la table normalisée du contrôle à la publication exigerait de lier un artefact
intermédiaire (dizaines à centaines de Mio) à l'organisation, l'espace, la version de départ, les fichiers et
leurs empreintes, les conventions, la correspondance, les décisions de qualité, les réglages, la révision du
plan, une durée de validité et un quota de stockage temporaire, puis de tout revérifier à la publication, avec
les cas d'artefact altéré, incomplet ou réutilisé entre organisations. Le jeton `plan` actuel garantit déjà que
la publication porte exactement sur ce qui a été contrôlé, en recalculant tout depuis les blobs immuables.

**Décision.** Conserver la double normalisation en L10 ; l'optimisation est reportée (module ultérieur) et
devra apporter les preuves listées ci-dessus. Les pics mémoire sont identiques à l'ancien parcours (le contrôle
et la publication ne s'exécutent jamais ensemble) et les durées restent acceptables aux volumes autorisés.
