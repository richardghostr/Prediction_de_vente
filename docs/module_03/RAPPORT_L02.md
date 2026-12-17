# Module 03 — Rapport du lot L02 (lecture unifiée et profilage adaptatif)

- **Branche :** `feature/module-03-data-engineering`, PR #19 (brouillon, non fusionnée).
- **Base :** `1ee4de3`.
- **Date :** 17/12/2026.
- **Description technique :** [LECTURE_ET_PROFILAGE.md](LECTURE_ET_PROFILAGE.md).
- **Décisions :** D19 à D24 dans [DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md).
- **Journaux :** `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\7x-*` (hors dépôt).

## 1. Résumé

Une seule lecture sert désormais à l'aperçu, à l'import, à l'assemblage et aux archives. Ses propriétés :

- elle est stricte (aucun remplacement de caractère) ;
- elle procède par lots ;
- elle est profilée : `SourceProfile` versionné, avec l'empreinte SHA-256 de la source ;
- l'import rejoue le profil de l'aperçu, conservé côté serveur, et refuse un fichier modifié entre-temps ;
- les valeurs ambiguës (`1.234`, `01/02/2024` sur une colonne sans jour > 12) donnent lieu à une question,
  jamais à une valeur devinée.

Sept défauts sont corrigés et démontrés : ING-03, 04, 09, 22, 30, 31 et 32. Les 27 xfail correspondants sont
passés en XPASS strict, leurs marqueurs ont été retirés, et 104 tests de non-régression ont été ajoutés.

Résultats :

- la suite complète : 0 échec, 0 test perdu ;
- la recette HTTP sur une instance locale isolée : 24 contrôles sur 24 ;
- le benchmark jusqu'à 999 999 lignes : quantités exactes.

## 2. Livrables

| Fichier | Contenu |
|---|---|
| `src/ingestion/diagnostics.py` | diagnostics structurés, `ReadError` |
| `src/ingestion/encoding.py` | encodage strict du fichier entier |
| `src/ingestion/reader.py` | dialecte, en-têtes, lecture par lots, `SourceProfile`, `iter_batches`, `read_with_profile`, confirmations |
| `src/ingestion/profiler.py` | profil par colonne en une passe |
| `src/ingestion/numbers.py` | conventions numériques, `Decimal`, non finis, raccourci vérifié |
| `src/ingestion/dates.py` | diagnostic des dates |
| `src/serve/web.py`, `src/workspace/import_worker.py` | aperçu profilé et enregistré, import rejoué, champ `conventions`, 422 `confirmation_required` |
| `src/workspace/assemble.py` | `_decode`, `_csv_separator`, `read_csv_path`, `read_excel_path` (fiche par feuille), `_num`, notes de lecture |
| `src/workspace/ingest.py`, `src/workspace/clean.py` | parseur numérique unique, `number_conventions`, `date_orders`, profil publié dans `workspace.json` |
| `src/web/assets/js/views/data.js` | constats et questions de lecture à l'étape « Vérification » |
| `tests/module03/test_m03_reader.py` | 103 tests |
| `tests/performance/benchmark_reader.py` | benchmark par paliers |

## 3. Commits

| SHA | Objet |
|---|---|
| `20a9eda` | modules du lecteur et du profileur |
| `4d4cf21` | raccordement aperçu / import / assemblage, retrait des 27 marqueurs, non-régressions, matrice |
| `55f97eb` | raccourci numérique (équivalence prouvée par test), benchmark |
| (ce commit) | documentation L02 |

## 4. Défauts : avant / après

| Défaut | Avant | Après | Preuve |
|---|---|---|---|
| ING-03 aperçu ≠ import (cp1252) | XFAIL ×3 | **corrigé** : même lecteur, même profil | `reader::test_preview_and_import_share_one_profile*`, HTTP « A » |
| ING-04 remplacement silencieux après 64 Kio | XFAIL | **corrigé** : décodage strict du fichier entier, refus d'un mélange avec la ligne et l'octet | `reader::test_late_invalid_byte*` |
| ING-09 séparateurs de milliers | XFAIL ×7 | **corrigé** : convention par colonne, `1.234` seul = question | `reader::test_number_formats*`, `reader::test_ambiguous_numbers*`, HTTP |
| ING-22 UTF-16 | XFAIL ×4 | **corrigé** : BOM UTF-8/16/32, UTF-16 sans BOM sous condition stricte | `reader::test_unicode_encodings*`, HTTP |
| ING-24 doublons de lecture | non suivi | **partiel** : une lecture des nombres (au lieu de 3), du séparateur (au lieu de 2) et du décodage ; les doublons `_norm` et `TRUE_WORDS` restent pour L03 | `reader::test_number_formats_single_parser_for_all_paths` |
| ING-30 valeurs non finies | XFAIL ×10 | **corrigé** : rejetées, comptées, signalées par `normalize` | `reader::test_non_finite*` |
| ING-31 colonnes décalées | XFAIL | **corrigé** : ligne irrégulière refusée avec ses numéros | `reader::test_irregular_rows*`, HTTP |
| ING-32 fichier vide | XFAIL | **corrigé** : `DataValidationError` en français | `reader::test_empty_files*`, HTTP |

## 5. Xfail : avant / après

- **Avant :** 57 xfail stricts.
- **Après :** 30 xfail stricts. Les 27 retirés sont : ING-03 ×3, ING-04 ×1, ING-09 ×7, ING-22 ×4, ING-30 ×10,
  ING-31 ×1, ING-32 ×1.
- Chaque retrait a suivi le même ordre : XPASS strict constaté sur la suite (27 sur 27), puis marqueur retiré.
- Les défauts corrigés passent du registre actif à `RESOLVED_DEFECTS`. Un nouveau test de traçabilité vérifie
  la mention « RÉSOLU » dans la matrice et l'absence de marqueur résiduel.
- Les 30 xfail restants (ING-01, 02, 06, 07, 08, 10, 11, 12, 13, 20, 21, 25) relèvent des lots L03 à L07 et sont
  inchangés.

## 6. Tests

| Ensemble | Base `1ee4de3` | Après L02 |
|---|---|---|
| `tests/module03` | 220 réussis, 57 xfail | **351 réussis, 30 xfail, 0 xpass** |
| Suite complète | 620 réussis, 9 ignorés, 57 xfail | **751 réussis, 9 ignorés, 30 xfail, 0 échec, 0 xpass** (`70-l02-full-suite-*.log`) |
| Identifiants collectés | 686 | 790 : aucun disparu ; +103 `test_m03_reader`, +1 traçabilité (`73-ids-*.txt`) |

**Explication des écarts :**

- réussis : +131 (27 anciens xfail + 104 nouveaux tests) ;
- xfail : −27 ;
- ignorés : inchangés (les 9 mêmes : 5 de référence, 4 liés au poste) ;
- aucune assertion affaiblie, aucun nouveau `skip` ni `xfail`.

**Trois attentes de mes propres nouveaux tests ont été corrigées avant le premier commit**, parce qu'elles
contredisaient la règle documentée et non le code :

- `["1.234", "2,5"]` donne `comma`, puisque `2,5` prouve la virgule ;
- des dates mensuelles toujours au 1er (`01/02/2024`…) sont ambiguës, donc la granularité attend l'ordre ;
- l'exemple synthétique `« 1.234 »` d'une question coïncidait avec la valeur de test choisie : le test emploie
  maintenant `7.385`, et la vérification « aucune valeur brute dans le profil » est intacte.

## 7. Entreprises synthétiques A à J

`reader::test_companies_are_read_exactly_by_the_reader` (10 cas) vérifie, pour chaque entreprise A à J :

- tous les fichiers sont lus ;
- aucune note « illisible » ;
- aucun caractère de remplacement ;
- index continu ;
- profil présent sur chaque table.

L'entreprise A (CSV cp1252 seul), qui échouait (ING-03), s'importe désormais :

- en test : `companies::test_c_company_a_single_file_import` et
  `reader::test_preview_and_import_share_one_profile_end_to_end_with_conservation` ;
- en HTTP ;
- la somme des quantités est égale à l'oracle du générateur.

**Taux de refus sur A-J : 0 fichier refusé.**

## 8. Recette HTTP (instance locale isolée, données synthétiques)

L'instance de l'utilisateur tournait déjà (port 8000, espaces réels). Elle n'a pas été touchée. La recette a
utilisé un processus `uvicorn` distinct :

- port 8017 ;
- `WORKSPACES_DIR` synthétique dans le dossier temporaire de la session ;
- réglages du lanceur natif : mode `development`, hôtes locaux, 1 worker, 1 fil numérique, `HORIZON_WARMUP=0`
  (mode léger) ;
- pas de Docker ;
- processus arrêté par son PID à la fin ; il n'en reste aucun.

`horizon-start.bat` n'a pas été employé, parce que son état d'exécution unique
(`%LOCALAPPDATA%\Horizon\run`) aurait désigné l'instance de l'utilisateur.

**24 contrôles sur 24 :**

- création d'espace ;
- entreprise A (cp1252) :
  - aperçu sans caractère `�`, import, lignes lues égales aux lignes du profil ;
  - quantités conservées ;
  - profil publié dans `workspace.json` ;
- ambiguïté numérique :
  - question dans l'aperçu ;
  - 422 `confirmation_required` sans réponse ;
  - données intactes ;
  - réponse inconnue refusée ;
  - import avec la réponse, quantités 1 250 et 2 500 exactes ;
- refus explicites :
  - ligne trop longue (numéro de ligne) ;
  - fichier vide (en français) ;
  - encodages mélangés (ligne 3) ;
  - cellule > 16 384 caractères (limite M02) ;
  - données précédentes intactes après ces refus ;
- fichier modifié entre l'aperçu et l'import : refusé, données intactes ;
- UTF-16 : vrais en-têtes ;
- ZIP multi-sources : un profil par table ;
- isolation :
  - l'organisation B ne peut ni importer le dépôt de A, ni déposer dans son espace (403/404) ;
  - les profils restent dans le dossier de l'espace.

## 9. Benchmarks (`72-l02-benchmark-final.jsonl`)

Conditions :

- fichier cp1252, `;`, décimales `,`, dates `JJ/MM/AAAA`, codes à zéros initiaux ;
- écrit par un processus distinct, puis lu par un processus de mesure ;
- RAM libre vérifiée avant chaque palier.

`scan` = encodage vérifié + dialecte + profil complet + tableau complet ; `replay` = empreinte vérifiée +
relecture par lots de 50 000.

| Lignes | Col. | Fichier | scan | Débit scan | replay | Lots | Lignes relues | Quantités | Pic privé / RSS (base 407 / 71 Mio) |
|---|---|---|---|---|---|---|---|---|---|
| 1 000 | 6 | 0,05 Mio | 0,045 s | 22 000 l/s | 0,005 s | 1 | 1 000 | exactes | 409 / 74 Mio |
| 10 000 | 6 | 0,45 Mio | 0,17 s | 60 000 l/s | 0,04 s | 1 | 10 000 | exactes | 414 / 79 Mio |
| 100 000 | 6 | 4,5 Mio | 1,19 s | 84 000 l/s | 0,35 s | 2 | 100 000 | exactes | 459 / 123 Mio |
| 500 000 | 6 | 22,6 Mio | 5,98 s | 84 000 l/s | 2,09 s | 10 | 500 000 | exactes | 635 / 298 Mio |
| 1 000 000 | 6 | — | refus attendu | — | — | — | — | — | limite M02 : 6·10⁶ cellules > 5·10⁶ |
| 999 999 | 4 | 28,9 Mio | 11,8 s | 85 000 l/s | 3,4 s | 20 | 999 999 | exactes | 676 / 340 Mio |

- **10⁶ lignes de données** dépassent la limite M02 de 1 000 000 lignes, car l'en-tête compte comme une ligne.
  Ce comportement est antérieur et inchangé, d'où le palier à 999 999.
- **Optimisation.** Un profilage `cProfile` a montré que 75 % du temps passait dans la lecture des valeurs
  numériques distinctes. Un raccourci pour les formes courantes (entier, décimal simple, milliers à l'espace),
  dont un test prouve l'égalité exacte avec le cas général, a fait passer le débit de 44 000 à 84 000 lignes/s.

## 10. Mémoire

- La croissance est linéaire : environ 0,27 Kio de RSS par ligne au pic, essentiellement le tableau objet
  complet.
- L'**aperçu** ne garde que 200 lignes (`collect=False`) : sa mémoire est bornée par le lot de 50 000 lignes
  et par les accumulateurs du profil.
- L'**import** conserve le tableau entier, comme avant (`pandas.read_csv`). Le passage complet en flux
  jusqu'à `normalize` relève du lot L08.
- Les plafonds du worker d'import M02 (2 Gio, 300 s) laissent une marge large : 999 999 lignes demandent
  moins de 0,7 Gio de mémoire privée et environ 12 s.

## 11. Cas ambigus traités

| Cas | Traitement |
|---|---|
| `1.234` / `1,234` sans autre preuve dans la colonne | valeur brute gardée, valeur numérique inconnue, question `number:<col>` ; l'import attend la réponse si la colonne est utilisée |
| `1.234` avec `2.5` (ou `2,5`) dans la colonne | convention prouvée : lecture 1,234 (ou 1234), sans question |
| point **et** virgule prouvés dans la même colonne | `mixed` : diagnostic, chaque valeur lue selon sa forme, les ambiguës restent inconnues |
| colonne de dates sans jour > 12 | question `date:<col>` ; la réponse est appliquée par `parse_text_dates(order=…)` |
| séparateurs aussi réguliers l'un que l'autre | diagnostic `dialect.ambiguous` ; le plus large l'emporte, puis l'ordre `;` `,` tabulation `|` |
| `NA`, `NULL`, `N/A`, `None` | gardés comme texte et comptés ; aucune interprétation sans règle explicite (L03) |

## 12. Compatibilité

- Signatures publiques inchangées. Les anciens appelants (`fill.py`, `plan.py`, tests existants) passent tous.
- Le nom d'encodage historique est conservé : `utf-8-sig` pour tout UTF-8.
- `HORIZON_INGESTION_READER=legacy` rétablit toutes les anciennes lectures (testé).
- Les imports déjà publiés ne sont pas relus. `workspace.json` gagne une clé `reading` au prochain import.
- **Changements de comportement voulus :**
  - fichiers à encodages mélangés et lignes irrégulières refusés ;
  - `1.234` seul ne vaut plus 1,234 ;
  - `inf` n'est plus un nombre ;
  - le repli `latin-1` est supprimé ;
  - en-tête vide nommé `colonne_N` au lieu de « Unnamed: N » ;
  - en-tête en double suffixé `_2` au lieu de `.1`.
- Avec `pandas` : l'oracle `pd.read_csv(dtype=str)` reste identique sur un fichier régulier
  (`files::test_b_identical_frames_from_reader_and_pandas_oracle`).

## 13. Risques et limites

1. **Refus de fichiers jusqu'ici acceptés.** Lignes irrégulières et mélanges d'encodages : chaque refus donne
   la ligne et l'action. Le taux est nul sur A-J, mais à observer sur de vrais exports (exports Excel aux
   séparateurs finaux omis).
2. **L'aperçu lit tout le fichier :** 12 s pour 10⁶ lignes. C'est le prix de « aperçu = import ».
3. **Assemblage multi-fichiers.** Les nombres ambigus y restent inconnus et signalés dans les notes. La réponse
   passe par `overrides.numbers` de `POST /assemble`, mais l'interface n'est pas encore faite (L05).
4. **Cellules fusionnées Excel** non détectables en lecture seule. **Formules sans valeur en cache** lues comme
   absentes (jamais exécutées).
5. **ING-21 hors du parcours d'un fichier seul.** L'assemblage et les plans gardent l'ordre jour/mois par
   défaut (L03).
6. **Empreinte L01 en float64 au-delà de 2⁵³.** Le lecteur n'en dépend pas (D24). La limite reste un prérequis
   de L06.
7. **Recette HTTP hors lanceur `.bat`.** Elle est équivalente en réglages, mais ne passe pas par
   `horizon-start.bat` (voir §8).

## 14. Conséquences pour L03

- Le profil fournit déjà ce dont le mapping a besoin : type de colonne, convention, marqueurs d'absence, zéros
  initiaux, bornes de dates et granularité. `colmatch` peut s'appuyer dessus au lieu de relire les contenus.
- Il reste à faire en L03 :
  - ING-02 et ING-13 ;
  - les doublons `_norm` et `TRUE_WORDS` (fin d'ING-24) ;
  - la règle explicite pour `NA`, `NULL` et `None` ;
  - ING-21 dans `parse_text_dates` ;
  - les questions de lecture dans l'assemblage.
- Les questions de lecture et celles du mapping devraient partager un même mécanisme de confirmation (même
  forme `id` / `options`, contrôle serveur).

## 15. Décisions métier attendues

1. **Lignes irrégulières.** Garder le refus (choix L02), ou proposer en L04 une quarantaine des lignes fautives
   avec l'accord de l'utilisateur ?
2. **Questions numériques en multi-fichiers.** Interface en L05 comme prévu, ou plus tôt ?
3. **Limite de 1 000 000 lignes.** Compter l'en-tête (comportement M02 actuel) ou seulement les lignes de
   données ?
4. **Marqueurs `NA`, `NULL`…** Quelle règle par défaut proposer au mapping (L03) ?
