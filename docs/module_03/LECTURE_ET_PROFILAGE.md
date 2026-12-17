# Module 03 — Lecture unifiée et profilage adaptatif (lot L02)

Ce document décrit le lecteur introduit par le lot L02 : ce qu'il fait, dans quel ordre, ce qu'il refuse, et
comment l'aperçu et l'import partagent la même lecture. Les choix sont justifiés dans
[DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md) (D19 à D24) et mesurés dans
[RAPPORT_L02.md](RAPPORT_L02.md).

## 1. Modules

| Module | Rôle |
|---|---|
| `src/ingestion/diagnostics.py` | `Diagnostic` (code, gravité, message français, ligne, octet, colonne, cause, action), `ReadError` (sous-classe de `DataValidationError`) |
| `src/ingestion/encoding.py` | encodage décidé et vérifié sur tout le fichier, par blocs de 1 Mio |
| `src/ingestion/reader.py` | dialecte CSV, en-têtes, lecture brute par lots, `SourceProfile`, `scan_csv`, `iter_batches`, `read_with_profile`, confirmations |
| `src/ingestion/profiler.py` | profil par colonne, cumulé lot par lot |
| `src/ingestion/numbers.py` | conventions décimales, valeurs exactes (`Decimal`), valeurs non finies |
| `src/ingestion/dates.py` | formats, ordre jour/mois, heures, fuseaux, granularité (diagnostic seulement) |

Les anciens points d'entrée restent et délèguent au lecteur :

- `assemble._decode` et `assemble._csv_separator` ;
- `assemble.read_csv_path` et `assemble.read_excel_path` ;
- `web._read_csv` et `web._count_csv_data_rows` ;
- `ingest._to_number`, `clean.to_number` et `assemble._num`.

Les signatures sont inchangées.

## 2. Étapes, dans l'ordre

1. **Format.** CSV et texte : `reader.scan_csv`. Excel et ZIP : `assemble.read_tables`, qui conserve toutes les
   protections du module 02 (chemins, liens, chiffrement, ratio et volume de décompression, nombre d'entrées,
   stockage temporaire, nombre de feuilles, cellules). Chaque membre CSV d'une archive passe ensuite par le
   même lecteur.
2. **Encodage** (`encoding.detect`) :
   - un BOM déclare l'encodage : UTF-32 BE/LE, UTF-8, UTF-16 BE/LE, dans cet ordre ;
   - sans BOM, des octets nuls placés nettement une position sur deux (≥ 90 %) signalent un UTF-16 sans BOM ;
     tout autre octet nul entraîne un refus (fichier binaire) ;
   - sinon : UTF-8 strict sur **tout** le fichier ;
   - repli Windows-1252 seulement si UTF-8 échoue, si le fichier ne contient aucune séquence UTF-8
     multi-octets (sinon : refus pour mélange d'encodages) **et** si le décodage cp1252 strict réussit ;
   - jamais `errors="ignore"` ni `errors="replace"` ;
   - un refus indique l'encodage tenté, la ligne, l'octet, la cause et l'action proposée.
3. **Dialecte** (`reader.sniff`) :
   - séparateurs essayés : `;`, `,`, tabulation, `|`, sur jusqu'à 200 enregistrements ;
   - le séparateur retenu donne la largeur la plus régulière, en-tête compris ;
   - en cas d'égalité, un diagnostic `dialect.ambiguous` est émis ;
   - guillemets `"` doublés, champs multilignes ;
   - fins de ligne LF, CRLF ou mélangées (diagnostic).
4. **En-têtes** :
   - lignes vides et lignes de titre initiales sautées et comptées (au plus 20) ;
   - en-tête vide → `colonne_N` ;
   - doublon → `_2`, `_3`…, avec un diagnostic `header.duplicate` qui donne le nom d'origine (jamais en
     silence) ;
   - la règle est la même pour les feuilles Excel.
5. **Lecture brute** :
   - texte exact ; une cellule vide est absente (`NaN`) ;
   - `NA`, `NULL`, `N/A` et `None` restent du **texte** ;
   - index continu (`RangeIndex`), jamais d'index implicite ;
   - une ligne plus longue (champs non vides en trop) ou plus courte que l'en-tête est **refusée**, avec son
     nombre et ses cinq premiers numéros de ligne ;
   - seuls des champs **vides** en fin de ligne sont tolérés et comptés (`row.trailing_empty_fields`) ;
   - un guillemet non fermé ou un caractère nul est refusé (`csv.malformed`) ;
   - une ligne vide au milieu des données est comptée (`row.blank`) ;
   - les limites du module 02 s'appliquent à chaque enregistrement (`assemble._count_cells`), avant toute
     accumulation.
6. **Profilage** (`profiler.TableProfiler.update`, par lot) : décrit au §4.
7. **Diagnostics** : rassemblés dans `SourceProfile.anomalies`, comptés par code et par colonne.

## 3. `SourceProfile` (version 1.0, lecteur 1.0.0)

| Champ | Contenu |
|---|---|
| `profile_version`, `reader_version` | versions du format de profil et du lecteur |
| `format` | `csv` (Excel : fiche par feuille dans le rapport d'assemblage) |
| `source` | `sha256`, `size`, `name` (nom affiché du fichier) |
| `encoding` | `name`, `label`, `bom`, `attempts` (encodages tentés et résultat) |
| `dialect` | `delimiter`, `label`, `quotechar`, `doublequote`, `line_terminator`, `alternatives` |
| `header` | `index`, `line` (ligne physique), `skipped`, `names`, `original` |
| `columns` | par colonne : `kind` (`date`, `number`, `text`, `empty`), comptes, marqueurs d'absence, zéros initiaux, profil `number` ou `date` |
| `rows`, `records` | lignes de données, enregistrements lus |
| `anomalies` | diagnostics (`Diagnostic.to_dict`) |
| `ambiguities` | questions : `id` (`number:<colonne>` ou `date:<colonne>`), `question`, `options`, `count` |
| `confirmations` | réponses retenues à l'import |

**Ce que le profil ne contient jamais : une valeur de cellule.**

- Il ne garde que des comptes, des formes (`9.999`), les bornes de dates et les noms de colonnes.
- Les exemples des questions sont synthétiques : ils sont construits à partir de la forme (`9.999` → `1.234`),
  jamais à partir d'une valeur du fichier.
- Le profil se sérialise en JSON strict (`allow_nan=False`) et est déterministe, quelle que soit la taille des
  lots.

## 4. Profil des colonnes

- **Nombres** (`numbers.read`). Chaque valeur est lue sous les deux conventions : `point` (décimale `.`) et
  `comma` (décimale `,`). Les séparateurs de milliers admis sont l'espace, l'espace insécable fine ou non,
  l'apostrophe, et l'autre ponctuation par groupes de 3. On distingue :
  - une seule lecture possible → **preuve** pour la convention ;
  - même valeur sous les deux (`1234`, `1 200`) → aucune information ;
  - deux valeurs différentes (`1.234`, `1,234`) → **ambiguë**.
- **Convention de la colonne**, décidée sur toutes ses valeurs :
  - une seule convention prouvée → retenue (`1.234` dans une colonne qui contient aussi `2,5` se lit 1234) ;
  - les deux prouvées → `mixed` (diagnostic, chaque valeur lue selon sa propre forme, les ambiguës restent
    inconnues) ;
  - aucune preuve et des valeurs ambiguës → **question**.
- **Valeurs exactes.**
  - Les valeurs sont des `Decimal` : `12345678901234567890` est exact.
  - La conversion en float64 du pipeline est signalée (`number.precision`) quand elle perd un entier
    au-delà de 2⁵³.
- **Signes et marques reconnus** :
  - parenthèses comptables `(1 234,56)` et signe moins Unicode `−` ;
  - devises en tête ou en fin (`€`, `$`, `£`, `CHF`, `EUR`, `XAF`, `FCFA`…), comptées ;
  - `%`, retiré seulement là où l'ancien code le retirait (`clean.to_number`, `assemble._num`).
- **Valeurs non finies** :
  - `inf`, `Infinity`, `NaN`, `∞`… ne sont jamais des nombres ;
  - elles sont comptées à part, si bien que l'absent, le non numérique, le non fini et le zéro restent
    distincts ;
  - `normalize` et l'assemblage le signalent dans leurs notes.
- **Dates** (`dates.ColumnDates`) :
  - formats ISO (avec heure et décalage éventuels), `JJ/MM/AAAA`, `JJ.MM.AAAA`, `JJ-MM-AA`, dates Excel
    natives ;
  - l'ordre jour/mois est décidé **par format** sur toute la colonne : prouvé si une seule lecture donne des
    dates valides partout (29/02 compris), ambigu si les deux sont valides ;
  - un décalage horaire est compté ; le jour écrit est retenu, sans conversion de fuseau ;
  - granularité (`jour`, `semaine`, `mois`, `irrégulière`) : inconnue tant que l'ordre jour/mois est ambigu.
- **Type de colonne** : `date` ou `number` si au moins 90 % des valeurs renseignées (hors marqueurs
  d'absence) le sont, sinon `text`.

## 5. Aperçu = import

```
dépôt (POST /upload)
  └─ worker « preview » : web._preview_csv → scan_csv (passe complète, limites M02)
       ├─ profil enregistré côté serveur : upload/_pending/<id>.profile.json
       └─ réponse : colonnes, 8 lignes, correspondances, reading = profil résumé (constats + questions)
import (POST /import {upload_id, mapping, conventions})
  └─ worker « import » : web._read_for_import
       ├─ profil SERVEUR relu ; empreinte SHA-256 + taille du fichier vérifiées (sinon 422 « a changé »)
       ├─ relecture par iter_batches avec ce profil (aucune redétection) ; nombre de lignes = profil
       ├─ reader.resolve_confirmations : réponses contrôlées contre les questions du profil serveur ;
       │    question sans réponse sur une colonne utilisée → 422 {code: confirmation_required, questions}
       └─ ingest(..., number_conventions, date_orders, reading=profil) : profil publié dans workspace.json
            dans la même transaction que les données (ING-05)
```

- Le client ne transmet **jamais** de profil, seulement ses réponses (`conventions`). Une réponse à une
  question inexistante, ou une option inconnue, est refusée.
- Une question qui porte sur une colonne non utilisée par la correspondance ne bloque pas l'import.
- La table assemblée (`__assemblage.csv`) est écrite par Horizon au point décimal : elle est relue par le
  lecteur, sans question.
- Les profils sont rangés dans le dossier de l'espace, déjà isolé par organisation. Ils sont supprimés avec
  le dépôt (import réussi, échec de lecture, purge à 24 h).

## 6. Excel et archives

- `read_excel_path` établit une fiche par feuille, **retenue ou écartée**, avec la raison : feuille vide, ou
  moins de deux lignes ou deux colonnes remplies. Les feuilles écartées sont citées dans les notes du dépôt.
- Fiche d'une feuille retenue :
  - rang de l'en-tête et dimensions ;
  - renommages d'en-têtes ;
  - **zéros d'affichage** : cellule numérique 42 au format `00000`, affichée `00042`. Le constat est fait,
    mais la valeur stockée n'est jamais réécrite ; le rapprochement avec un CSV `00042` reste ING-20, lot L05.
- Formules : `openpyxl` en `data_only=True`, aucune formule ni macro exécutée. Une formule sans valeur en
  cache est lue comme absente.
- Les cellules fusionnées ne sont pas détectables en lecture seule (`read_only=True`) : seule la cellule
  d'origine porte la valeur. C'est une limite connue (RAPPORT_L02 §15).
- ZIP : chaque membre CSV reçoit son propre profil (`Table.reading`, repris dans le rapport d'assemblage).

## 7. Retour arrière

`HORIZON_INGESTION_READER=legacy` rétablit les anciennes lectures : encodage, séparateur, `pandas.read_csv`,
anciens parseurs de nombres. La valeur par défaut est `v1` ; toute autre valeur fait échouer le démarrage de la
lecture (`RuntimeError`). L'indicateur sera retiré en L10.

## 8. Ce que L02 ne fait pas

- Le mapping des colonnes (L03) : `colmatch` garde sa propre lecture des contenus, et ING-02 et ING-13 restent
  ouverts.
- ING-21 : le parseur `clean.parse_text_dates` garde son choix jour/mois par défaut quand on ne lui donne pas
  d'ordre. En revanche, le parcours HTTP d'un fichier seul pose la question dès que la colonne de dates est
  ambiguë, et applique la réponse.
- Les questions de l'assemblage multi-fichiers : les valeurs ambiguës y restent inconnues et sont signalées dans
  les notes de la table. La réponse passe par `overrides.numbers` de `POST /assemble` ; l'interface viendra en
  L05.
- La publication versionnée (L06) et la qualité (L04).
