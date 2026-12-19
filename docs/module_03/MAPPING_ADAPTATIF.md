# Mapping adaptatif, multilingue et explicable (M03-L03)

Référence technique du moteur de correspondance entre les colonnes d'un fichier client et les informations
qu'Horizon sait utiliser. Code : `src/ingestion/concepts.py`, `src/ingestion/mapping.py`,
`src/ingestion/memory.py`. Décisions : D25 à D31 dans [DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md).
Bilan du lot : [RAPPORT_L03.md](RAPPORT_L03.md).

## 1. Principes

- **Explicable, jamais probabiliste.** Chaque suggestion porte un niveau (fort, moyen, faible, ambigu,
  incompatible) et ses raisons, favorables et contraires. Le score interne est un indice heuristique ; il
  n'est ni affiché ni présenté comme une probabilité.
- **Le contenu prime sur le nom.** Une incompatibilité de contenu démontrée (dates prises pour une quantité,
  montants en devise ou pourcentages pris pour des unités) écarte le candidat, quels que soient son nom ou la
  mémoire.
- **Abstention plutôt qu'erreur.** Sous le seuil faible, ou quand deux colonnes se valent pour un champ
  requis, le moteur ne choisit pas : il pose une question bloquante.
- **Aucune donnée créée.** Les relations (quantité × prix ≈ montant) servent d'indices ; aucune quantité
  n'est déduite d'un chiffre d'affaires, aucune valeur n'est complétée.
- **Le serveur fait autorité.** Le navigateur n'envoie que des noms de colonnes et des réponses ; profils,
  scores et contrôles sont recalculés côté serveur à partir du profil L02 du fichier déposé.
- **Aucun service externe.** Aucun LLM, aucun modèle d'embeddings, aucune dépendance nouvelle : vocabulaire,
  règles et profil de contenu.

## 2. Étapes du moteur

| Étape | Fonction | Entrée → sortie |
|---|---|---|
| 1. En-têtes | `concepts.read_headers` | nom original → `HeaderName` : identifiant stable `c<n>`, clé normalisée, mots, unité ou devise, classes de vocabulaire, langues ; collisions signalées, jamais fusionnées |
| 2. Faits | `ColumnFacts.from_profile` | colonne du `SourceProfile` L02 → parts (nombres, dates, entiers, deux décimales, devises, pourcentages, négatifs, codes, libellés…) ; **le fichier n'est pas relu** |
| 3. Candidats | `Engine.candidates` | concepts désignés par le nom (`name_evidence`) ; contenu seul pour un nom muet ; mémoire |
| 4. Score | `content_fit`, `Candidate.score` | 0,6 × nom + 0,4 × contenu ; repli × 0,85 ; mémoire ≥ 0,95 ; relation + 0,10 |
| 5. Relations | `Engine._relations` | quantité × prix ≈ montant sur 80 % des lignes de l'aperçu (ou facteur constant 0,5-1,5 : TVA, remise) |
| 6. Affectation | `Engine.propose` | glouton du plus sûr au moins sûr ; une colonne = un champ (sauf nom du produit servant d'identifiant) ; abstention ; questions |
| 7. Contrôle | `Engine.check_pair`, `validate` | couple (champ, colonne) → `ok`, `confirm` (question) ou `refused` (règle d'intégrité) |
| 8. Spécification | `build_spec` → `MappingSpec` | correspondance validée, figée, JSON strict, empreinte fonctionnelle + audit séparé |

### 2.1 Lecture des en-têtes

- Normalisation : NFKC, casse, accents retirés pour la comparaison (le nom original est conservé), CamelCase et
  `snake_case` découpés, affixes techniques retirés (`fld_`, `_txt`…), unité ou devise extraite des
  parenthèses, crochets ou suffixes (`Prix (€)`, `Poids [kg]`, `Montant_EUR`).
- Les écritures non latines sont conservées dans la clé (`memory_key`) : deux en-têtes japonais différents ne
  se confondent jamais.
- Deux colonnes dont les clés normalisées coïncident (`Qté` et `QTE`) restent deux colonnes ; la collision est
  signalée et aucune n'est apprise en mémoire.

### 2.2 Dictionnaire de concepts

`concepts.CONCEPTS` : 46 concepts (dont 18 reconnus sans champ d'import) répartis en dimensions, mesures et métadonnées. Chaque concept indique la
famille, la nature de contenu attendue et le champ d'import qu'il alimente :

- **direct** : `sale_date` → date, `quantity_sold` → quantité, `unit_price` → prix… ;
- **repli** : la date de commande alimente la date si aucune date de vente n'existe, la catégorie alimente
  le produit (prévision agrégée) ;
- **repli à confirmer** : date de livraison, quantité commandée, stock initial ;
- **reconnu seulement** (`usable=False`) : chiffre d'affaires, montant, marge, taxe, coût, retours,
  livraisons, marque, région, canal, devise, client, ticket…

Un concept reconnu sans champ sert à expliquer et aux relations ; il ne devient **jamais** une variable
d'entraînement. Aucun champ n'a été ajouté au contrat `horizon.sales`.

### 2.3 Langues

`VOCABULARY[langue][classe]` pour le français, l'anglais, l'espagnol, l'allemand et le portugais ;
`PHRASES[langue]` pour les en-têtes connus tels quels, y compris les ambigus (`Sales`, `Ventes`, `CA`). Ajouter
une langue = ajouter une entrée à ces deux dictionnaires, sans toucher au moteur. Les mots qui collisionnent
d'une langue à l'autre (« nombre » : nombre en français, nom en espagnol ; « de », « to », « bis ») sont
retirés des classes ou traités comme ambigus.

### 2.4 Niveaux et seuils

| Niveau | Condition | Affiché |
|---|---|---|
| fort | score ≥ 0,80 | « Forte correspondance » |
| moyen | 0,60 ≤ score < 0,80 | « Correspondance probable » |
| faible | 0,40 ≤ score < 0,60, ou contenu seul (plafond 0,45) | « Vérification nécessaire » |
| ambigu | un rival direct à moins de 0,15 et ≥ 0,60 (champs requis et prix) | « Plusieurs possibilités » |
| incompatible | règle de contenu violée | « Incompatible » (jamais proposé) |

Seuils réglés sur `m03_mapping_cases.TUNING`, jeu **distinct** du jeu d'évaluation (`EVAL_HEADERS`,
entreprises K à X).

### 2.5 Contrôle d'un couple (champ, colonne)

`check_pair` renvoie :

- **refused** (aucune confirmation ne le contourne) : colonne vide, dates pour un non-date, valeurs non
  numériques pour une mesure, pourcentages pour une quantité ou un prix, montants en devise (≥ 20 % des
  valeurs) pour une quantité ou un stock ;
- **confirm** (question `role:<champ>:c<n>`) :
  - le nom désigne un montant, un stock, des retours, des commandes, autre chose que le champ ;
  - « Sales » ou « Ventes » seul, ambigu entre unités et montant ;
  - les valeurs ont deux décimales comme des montants ;
  - les valeurs valent quantité × prix ;
  - repli à confirmer (date de livraison, quantité commandée) ;
  - plusieurs dates sans date de vente, ou une date de vente présente ailleurs ;
  - choix ambigu ;
  - quantité brute et nette présentes ensemble ;
- **ok** sinon, ou si la mémoire de l'organisation a déjà confirmé ce couple **avec le même contenu**.

## 3. Parcours et API

### 3.1 Fichier unique

1. `POST /api/spaces/{space}/upload` : lecture L02, profil, puis proposition (`web._propose_for_upload`)
   écrite atomiquement dans `<upload_id>.mapping.json` avec l'empreinte SHA-256 du fichier et la mémoire
   figée au moment du dépôt. La réponse contient `mapping_proposal` : niveaux, raisons, alternatives,
   questions, relations, notes ; **jamais de score chiffré ni de valeur de cellule**.
2. Étape « Vérification » de l'assistant (`src/web/assets/js/views/data.js`) : tableau information / colonne /
   niveau / pourquoi ; questions de rôle avec les questions de lecture L02 ; correction manuelle inchangée.
3. `POST /api/spaces/{space}/import` : le serveur relit sa proposition (refus si l'empreinte du fichier
   diffère), reconstruit le moteur sur le profil serveur et valide la correspondance reçue :
   - refus → `422 {code: "invalid_mapping", problems: [...]}` ;
   - confirmation manquante → `422 {code: "confirmation_required", questions: [...]}` (même forme que les
     questions de lecture L02 ; réponse `role:<champ>:c<n> = yes` dans `conventions`) ;
   - sinon `MappingSpec` construit, import, puis apprentissage.

### 3.2 Plusieurs fichiers (assemblage)

- Questions par **famille** de fichiers aux en-têtes identiques : `<famille>:role:<champ>` (choisir la
  colonne) et `<famille>:role:<champ>:c<n>` (confirmer).
- Questions de lecture par **fichier** : `<fichier>:number:<colonne>`, `<fichier>:date:<colonne>`. Une
  réponse ne vaut que pour son fichier ; chaque fichier est lu avec sa propre convention (ING-33).
- Réponses via `POST /assemble` (`overrides.confirm`) ; l'import refuse tant qu'une question bloquante
  reste ouverte (`confirmation_required`).

### 3.3 Mémoire

- `GET /api/spaces/{space}/mapping-memory` (lecture : tous les rôles) : souvenirs de l'espace et de
  l'organisation.
- `POST /api/spaces/{space}/mapping-memory/forget` (écriture : analyst, org_admin) : oublie un souvenir ou
  tous ceux d'une portée ; la portée organisation est réservée à org_admin.

## 4. MappingSpec

Dataclass gelée, version `1.0`, contrat `horizon.sales@1.0.0`, moteur `1.0.0`.

- **Partie fonctionnelle** (hachée, SHA-256 du JSON canonique) : affectations (champ d'import, identifiant de
  colonne, nom original, origine, niveau), conventions numériques et ordres de dates retenus, réponses de
  confirmation, source (empreinte du fichier, versions du profil et du lecteur).
- **Audit** (hors empreinte) : date de validation, utilisateur, espace, organisation, dépôt.
- `schema_fingerprint` : empreinte des seuls noms de colonnes, pour reconnaître un réimport du même schéma.
- `to_dict` refuse toute valeur non finie (`allow_nan=False`) ; `from_dict` vérifie l'empreinte.
- Écrite dans les métadonnées de l'espace (`ingest(..., mapping_spec=…)`).

## 5. Mémoire par organisation

- Base SQLite dédiée : `HORIZON_MAPPING_MEMORY_DB` (chemin absolu), sinon
  `WORKSPACES_DIR/.horizon-mapping-memory.sqlite`. Ni la base d'identité ni les données des espaces ne sont
  modifiées.
- Clé `(organisation, portée, clé d'en-tête, champ)` ; portée `''` = organisation, sinon l'espace.
  Signature de contenu (nature, devise, pourcentage, décimales, convention), version du contrat et du
  moteur, nombre de confirmations, dates, empreinte de la spécification.
- **Apprise seulement après publication réussie.** Un import refusé, annulé, interrompu ou non publié ne
  modifie rien. Pour un assemblage, seules les colonnes des fichiers retenus (rôle connu, sans problème)
  sont apprises, avec la signature relevée à l'assemblage, et seulement après la publication.
- **Isolée** : jamais lue pour une autre organisation ; identifiants validés par expression régulière.
- **Surcharge** : le souvenir de l'espace prime sur celui de l'organisation ; deux sens contradictoires au
  niveau de l'organisation se neutralisent (aucune suggestion) ; dans un même espace, une nouvelle
  confirmation remplace l'ancien sens.
- **Invalidation** : un souvenir n'est appliqué que si la signature du contenu est identique et qu'aucune
  règle d'intégrité ne s'y oppose. Sinon il est ignoré et consigné (`memory.ignored`) : ING-13.
- **Versionnée** : un souvenir d'un autre contrat ou d'une autre version majeure du moteur est ignoré.
- **Transactions** : `BEGIN IMMEDIATE` pour écrire, `busy_timeout` 15 s ; plafond de 5 000 entrées par
  organisation.
- **Ancienne mémoire** `mapping_memory.json` (par espace) : lue en lecture seule comme indice de priorité
  plus faible (`legacy`), jamais modifiée ni supprimée.

## 6. Retour arrière

`HORIZON_INGESTION_READER=legacy` rétablit la lecture **et** le mapping d'avant M03 (`colmatch`, apprentissage
JSON par espace). Retrait prévu en L10.

## 7. Limites connues

- Vocabulaire fermé : un en-tête hors vocabulaire et sans contenu typé n'est pas reconnu (abstention).
  C'est le cas des identifiants en écriture non latine (entreprise U) : la date et la quantité sont
  proposées d'après le contenu, au niveau faible, et le produit reste à choisir.
- Concepts voisins confondus sans conséquence sur le champ : « Remise » (montant) lu comme taux, « Réf
  produit » lu comme SKU, « Enseigne » lu comme magasin.
- Les relations sont calculées sur l'aperçu (200 lignes) ; une relation qui ne vaut que sur une partie du
  fichier n'est pas vue.
- Le temps est dominé par le profil L02 (≈ 9 s pour 200 colonnes × 2 000 lignes) ; le moteur lui-même reste
  sous la seconde.
