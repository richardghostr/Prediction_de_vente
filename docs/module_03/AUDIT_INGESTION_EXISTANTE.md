# Module 03 — Audit de l'ingestion existante

| | |
|---|---|
| Commit audité | `3006a979aa54b950819ae0b1f3aaf74d056b75b3` (branche `refactor/horizon-security`, identique à `origin`) |
| Code applicatif audité | inchangé depuis `66e5663406e1c2ec47846801e0b6b23931fb7128` (le commit `3006a97` ne modifie que deux documents) |
| Date | 17 décembre 2026 |
| Environnement des preuves | Windows 11, Python 3.14.1 (venv isolé installé depuis `requirements.lock`), données 100 % synthétiques |
| Sondes reproductibles | `experiments/probe_ingestion.py` et `experiments/probe_ingestion_2.py` du dossier QA (voir §7) |

Légende des niveaux de preuve utilisés dans tout le document :

- **[EXÉCUTÉ]** : comportement observé en exécutant le code du commit audité (sonde ou test).
- **[CODE]** : déduit de la lecture du code, cité avec fichier et lignes, non exécuté.
- **[DOC]** : affirmé par la documentation, non revérifié ici.

## 1. Synthèse

L'ingestion actuelle est **riche et prudente sur la forme** : lecture CSV/XLSX/ZIP bornée et isolée dans un
processus enfant, détection de rôles multi-fichiers, reconnaissance de colonnes FR/EN/ES par le nom *et* le
contenu, nettoyage explicable, rattachements qui ne multiplient pas les ventes. Elle n'a **pas encore les
propriétés de données** qu'exige le module 03 :

1. **Aucun contrat canonique versionné** : le schéma est un dictionnaire Python (`FIELDS`) doublé de deux
   autres tables de synonymes. Le chiffre d'affaires, la devise, l'unité, les retours et les commandes
   n'existent pas.
2. **Chaque import remplace tout** : pas d'incrément, pas d'idempotence, configuration réécrite, écritures non
   atomiques.
3. **Pas de lignée** : un modèle se rattache aux empreintes des fichiers découpés, pas à l'import, au mapping
   ni aux règles de nettoyage qui les ont produits.
4. **Plusieurs transformations modifient la cible sans contrôle humain** : fusion de codes, retours, jours
   absents, paquets de dates écartés. Elles sont annoncées dans les notes mais ne sont ni réversibles ni
   refusables.

Aucun constat **P0** n'a été démontré : pas de contamination entre organisations, et les fichiers d'origine
sont conservés. **8 constats P1**, **15 P2** et **6 P3** sont documentés au §5. Les P1 sont démontrés par
exécution, sauf ING-05 dont le scénario de panne est simulé.

### Mise à jour du lot L00 (17 décembre 2026)

- **ING-05 reclassé P0.** Une panne tardive renvoie une erreur à l'utilisateur, mais l'entraînement suivant
  lirait les nouvelles données, sans les exclusions validées, alors que l'interface affiche l'ancienne période.
  Voir [RAPPORT_L00.md](RAPPORT_L00.md) §3 et [DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md) D18.
- **ING-01 aggravé.** Tout code sans caractère ASCII (chinois, cyrillique, grec) a une clé vide : tous ces
  produits sont réunis en un seul. Le constat reste P1, car il est visible dans les notes et les statistiques.
- **Nouveaux constats :**

  | ID | Sév. | Constat | Lot |
  |---|---|---|---|
  | ING-30 | P2 | Valeurs non finies (`inf`, `Infinity`) acceptées comme quantités jusqu'aux découpages | L02 |
  | ING-31 | P2 | Ligne CSV plus longue que l'en-tête : colonnes décalées en silence (champs pris comme index par pandas) | L02 |
  | ING-32 | P3 | Fichier vide : `EmptyDataError` anglaise au lieu d'une erreur française | L02 |

- **ING-25 démontré.** Le magasin implicite « MAGASIN » est indiscernable d'un vrai magasin de ce nom.
- **Suivi.** Chaque défaut ouvert a désormais un test xfail strict. Correspondance complète :
  [MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md).

## 2. Périmètre et méthode

Fichiers lus intégralement : `src/workspace/ingest.py`, `assemble.py`, `clean.py`, `colmatch.py`,
`import_worker.py`, routes d'import de `src/serve/web.py` (l. 1-850). Parcourus ciblés :
`import_limits.py`, `store.py`, `jobs.py`, `queue.py`, `src/data/load.py`, `src/models/train.py`,
`src/serve/schemas.py`, `src/web/assets/js/views/data.js`.

Méthode :

1. reconstitution du parcours des données ;
2. pour chaque hypothèse de défaut, une sonde minimale sur données synthétiques, avec la valeur observée et la
   valeur attendue si le code était correct ;
3. une contre-sonde sur les capacités revendiquées, pour ne pas sous-estimer l'existant.

Les tests du dépôt n'ont pas été modifiés.

## 3. Parcours réel d'un fichier jusqu'à l'export

| # | Étape | Fichier · fonction | Entrées → sorties | Validations / transformations | Effets de bord | Tests existants | Limites observées |
|---|---|---|---|---|---|---|---|
| 1 | Réception HTTP | `web.py` `upload` l. 522-531, `_receive_upload` l. 426-519 | multipart → `upload/_pending/<uid>__nom` (fichier seul) ou `<uid>/originaux/*` + `sources.json` | autorisation `write` + verrou d'espace (`_require_training_idle` l. 108-127) ; `Content-Length` ≤ 256 Mio + 16 ; quota organisation ; slot d'import global pris **avant** le parsing | purge des dépôts > 24 h (`_purge_pending`) | `test_import_http_security.py`, `test_import_limits.py` | un seul import à la fois pour tout l'hôte (`import_slot`, `import_limits.py` l. 60-91) |
| 2 | Corps et taille | `src/security/middleware.py` (limite ASGI), `web.py` l. 387-411 | flux → refus 413 | taille cumulée, nombre de parts et de champs | — | idem | multipart matérialisé sur disque puis relu |
| 3 | Lecture isolée | `import_limits.run_import_worker` l. 783-843 → `import_worker.dispatch` | requête JSON → résultat JSON ≤ 16 Mio | enfant sous Job Object (Windows) ou `RLIMIT_AS` (POSIX), 2 Gio, 300 s | dossier temporaire `.horizon-import-temp/worker-*` nettoyé | `test_windows_import_worker.py` | l'enfant **importe `src.serve.web`** (couplage worker → transport, `import_worker.py` l. 33) |
| 4 | Aperçu fichier seul | `import_worker` « preview » l. 49-63 → `web._read_csv` l. 211-217 | 200 lignes → colonnes, aperçu, mapping suggéré | séparateur deviné sur la 1re ligne | — | `test_web_api.py` | **décodage UTF-8 forcé avec remplacement** : voir ING-03 |
| 5 | Lecture multi-fichiers | `assemble.read_tables` l. 456-500, `expand_files`, `_unzip`, `read_csv_path` l. 212-227, `read_excel_path` l. 251-277 | fichiers → `Table` (DataFrame **str**) | ZIP : chemins, liens, chiffrement, ratio 200, taille, entrées, imbrication ≤ 2 ; Excel : ≤ 64 feuilles ; ≤ 1 M lignes, 200 colonnes, 5 M cellules, 16 384 caractères/cellule | membres ZIP extraits en temporaire | `test_assemble.py`, `test_import_limits.py` | lecture CSV **en deux passes** (comptage puis pandas) ; feuille Excel matérialisée en liste Python ; **une table par feuille** |
| 6 | Interprétation du schéma | `colmatch.match` l. 292-349, `assemble.guess_columns_scored` l. 581-591 | DataFrame (échantillon ≤ 20 000) → {information → colonne}, score 0-1 | score = 0,6 × nom + 0,4 × contenu, affectation gloutonne, mémoire d'espace | — | `test_colmatch.py` | pas de concept « montant / CA » (ING-02) ; mémoire sans contrôle de contenu (ING-13) |
| 7 | Rôle des tables | `assemble.classify` l. 605-632 | table + mapping → ventes / stock / prix / promotions / catalogue / magasins / autre | indices du nom de fichier | — | `test_assemble.py` | calendrier client jamais utilisé |
| 8 | Nettoyage des lignes | `clean.clean_lines` l. 147-206 | lignes brutes → lignes gardées + notes | doublons exacts si identifiant de ligne ; annulations ; lignes « TEST » ; **unification des codes** ; magasin retrouvé | — | `test_clean.py` | fusion de codes distincts (ING-01) |
| 9 | Assemblage | `assemble.assemble` l. 679-793, `_combine_sales` l. 837-904, `_attach_*` l. 922-1069 | tables standardisées → table de ventes canonique (str) + rapport | une source par (jour, magasin, produit) ; jointures par réindexation ou `merge_asof` | `<uid>__assemblage.csv`, `report.json` | `test_assemble.py` | doublons de catalogue tranchés en silence (ING-11) ; recouvrement faible dédoublonné sans question (ING-12) |
| 10 | Normalisation | `ingest.normalize` l. 122-270 | table + mapping → historique quotidien canonique | dates multi-formats ; quantités/prix numériques ; `clean_values` (dates isolées, retours, quantités rondes, prix aberrants) ; agrégation au jour ; négatifs → inconnus ; début de série à la 1re vente ; refus hebdo/mensuel ; jours absents | — | `test_workspace_ingest.py`, `test_clean.py` | sémantique des retours (ING-07) ; jours absents → 0 sans marqueur (ING-08) |
| 11 | Découpage et config | `ingest.plan_splits` l. 283-297, `build_config` l. 306-326 | période → train / validation / test, `pipeline.yaml` | ≥ 140 jours ; profils 2 ans / 1 an / court | **réécrit `pipeline.yaml` entier** | `test_workspace_ingest.py` | exclusions et périodes non fiables perdues (ING-06) |
| 12 | Persistance | `ingest.ingest` l. 329-369, `src/data/load.import_sources` l. 50-68 | DataFrame → `data/original/{train,validation,test}.csv`, copie `data/sources/` + `checksums.json`, `quality.json`, `workspace.json` | SHA-256 des copies | dépôt copié dans `upload/<nom>` ; multi-fichiers déplacés dans `upload/sources/<horodatage>` (`web.py` l. 583-585) | `test_workspace_flow.py` | **non atomique** (ING-05) ; brut écrasable (ING-14) |
| 13 | Qualité | `src/data/quality.quality_report` | train → `quality.json` (séries corrompues, inactives, périodes effondrées) | — | — | `test_config_data.py` | calculée **après** l'écriture des données, pas avant confirmation |
| 14 | Features | `src/features/build.py`, `src/data/load.load_sales` l. 248-300 | sources vérifiées → panel | empreintes vérifiées, schéma, doublons (série, date) bloquants, ruptures → cible inconnue, calendrier complété (cible NaN) | — | `test_features.py` | variables connues à l'avance limitées à `price`, `on_promo` |
| 15 | Entraînement | `jobs.py` l. 770-800, `src/pipeline.py`, `models/train.py` | config + sources → run | verrou d'espace pendant tout le pipeline ; empreinte (config + `checksums.json`) comparée à celle de la mise en file (`queue.py` l. 268-284) | `runs/<id>/` | `test_training_queue*.py`, `test_job_concurrency.py` | lignée limitée aux empreintes des fichiers découpés (ING-15) |
| 16 | Évaluation / publication | `evaluation/report.py`, `models/train.py --production` | run → rapport, `model_production.pkl` | test scellé, gain relatif indéfini géré (66e5663) | — | `test_models_eval.py`, `test_pipeline.py` | hors périmètre M03 |
| 17 | Prévision → tableau de bord → export | `inference/predict.py`, `serve/service.py`, routes `forecasts.csv`, `fill` | modèle + historique → prévisions, CSV | autorisation `export` | cache invalidé par empreinte d'espace | `test_fast_pages_flow.py`, `test_api_ui.py` | hors périmètre M03 |

## 4. Capacités existantes vérifiées

| Capacité | Preuve | Statut |
|---|---|---|
| Conservation des lignes et quantités lors des rattachements stock / prix / promotions, avec clés dupliquées | sonde C01 : 360 → 360 lignes, 1 443 → 1 443 unités | **[EXÉCUTÉ] opérationnel** |
| Format large « une colonne par jour » remis à plat | sonde C02 | **[EXÉCUTÉ] opérationnel** |
| Classeur multi-feuilles, lignes de titre au-dessus des en-têtes, catalogue relié | sonde C03 | **[EXÉCUTÉ] opérationnel** |
| Dates ISO et JJ/MM/AAAA mêlées dans une colonne | sonde C06 | **[EXÉCUTÉ] opérationnel** |
| CSV `;`, décimales `,`, milliers en espace insécable | sonde C07 | **[EXÉCUTÉ] opérationnel** |
| « Sales » et « Quantity » présentes ensemble : la quantité est bien choisie | sondes P02a, P02b | **[EXÉCUTÉ] opérationnel** |
| Rejet des archives piégées, limites de lignes / cellules / colonnes, nettoyage après échec | 18 + 14 + 6 tests passés (§7) | **[EXÉCUTÉ] tests verts** |
| Censure des ruptures (stock ≤ 0 → cible inconnue) | `load.py` l. 141-153 | [CODE] |
| Empreinte d'entrée de l'entraînement, refus si les sources changent après mise en file | `jobs.py` l. 783-787 | [CODE], couvert par les tests de file |
| Isolation par organisation des routes d'import | tests d'autorisation et d'isolation du module 02 | [DOC] et tests verts de la suite complète |

## 5. Constats

Chaque constat a été vérifié sur le commit audité. Les identifiants `P01`… et `C01`… renvoient aux sondes.

### P1 — Majeurs

#### ING-01 · P1 · Fusion automatique de codes produits ou magasins distincts

- **Description.** `clean._code_key` (l. 108-111) retire toute ponctuation et les zéros initiaux. `unify_codes`
  (l. 114-133) réunit alors les codes de même clé sous l'écriture la plus fréquente. L'opération s'applique à
  tout import (`clean_lines` l. 192-200).
- **Preuve [EXÉCUTÉ] P01.** 6 codes distincts en entrée (`00123`, `123`, `1-2`, `12`, `AB-1`, `AB1`), 3 en
  sortie. Leurs ventes sont additionnées. Une note énumère au plus 4 exemples.
- **Impact technique.** Séries fusionnées de façon irréversible dans les données normalisées. Le fichier
  d'origine, lui, est conservé.
- **Impact métier.** Prévisions et réapprovisionnement faux pour des articles réellement distincts : codes
  EAN ou codes internes à zéros significatifs, variantes « 1-2 » / « 12 ».
- **Conditions d'apparition.** Deux codes distincts qui ne diffèrent que par la casse, la ponctuation, les
  espaces ou les zéros initiaux.
- **Recommandation.** Ne jamais fusionner sans décision. Proposer des *groupes candidats* (même clé
  normalisée), validés par l'utilisateur, et mémorisés par organisation. Par défaut, garder les identifiants
  tels quels (seuls les espaces de bord sont retirés).
- **Complexité.** M.
- **Dépendances.** Contrat canonique (identifiant = chaîne exacte), UX de confirmation.
- **Test de correction.** P01 doit produire 6 produits sans confirmation, et 3 seulement après acceptation
  explicite des groupes.

#### ING-02 · P1 · Un montant en devise peut devenir la « quantité vendue »

- **Description.** Le vocabulaire n'a aucun concept de chiffre d'affaires (`colmatch.py` l. 46-73). Le mot
  « vente / sales » oriente vers `quantity` avec un score de nom de 0,7 (l. 202-204). L'en-tête exact « sales »
  vaut `quantity` avec un score de 1,0 (l. 81). `FIELDS["quantity"]` accepte « sales », « ventes » et
  « volume » (`ingest.py` l. 42-43).
- **Preuve [EXÉCUTÉ] P02c.** Un fichier sans colonne de quantité : « Sales » (montants décimaux 10-900) est
  retenu comme quantité, confiance 0,88.
- **Preuve [EXÉCUTÉ] P02d.** « Ventes (€) » est retenu comme quantité.
- **Impact.** Modèles entraînés sur des euros présentés comme des unités, stocks recommandés faux. C'est la
  confusion que le plan directeur interdit explicitement.
- **Conditions d'apparition.** Exports e-commerce ou comptables qui n'ont qu'un montant.
- **Recommandation.** Ajouter les concepts `revenue` / `amount`, avec indices de nom (« montant », « CA »,
  « total », « € », « $ », « amount », « revenue », « turnover »). Ajouter un indice de contenu : part de
  valeurs décimales à deux chiffres, rapport à un prix s'il existe. Si seul un montant est présent, ne
  proposer la quantité qu'avec un prix pour la dériver, et l'afficher comme *dérivée*. Sinon, refuser avec
  explication. Retirer « sales » des synonymes exacts de quantité.
- **Complexité.** M.
- **Dépendances.** ING-18 (contrat).
- **Test de correction.** P02c et P02d doivent rendre `quantity = None` avec une question explicite.

#### ING-03 · P1 · CSV Windows-1252 à en-têtes accentués : aperçu et import divergent, import refusé

- **Description.** L'aperçu d'un fichier seul lit le CSV en `utf-8-sig` avec `encoding_errors="replace"`
  (`web.py` l. 211-217). L'import le relit avec l'encodage détecté, `cp1252` (`assemble.read_csv_path`
  l. 212-227). Le mapping proposé, puis renvoyé par l'interface, porte donc des noms de colonnes différents de
  ceux du fichier relu.
- **Preuve [EXÉCUTÉ] P03.** Aperçu `Quantit� vendue`, import `Quantité vendue`, résultat
  `DataValidationError: Colonne 'Quantit� vendue' absente du fichier`.
- **Impact.** Le cas « Entreprise A » (CSV français issu d'Excel Windows) échoue sur le parcours le plus
  courant, le dépôt d'un seul fichier. Contournement : déposer deux fichiers pour passer par l'assemblage.
- **Recommandation.** Une seule fonction de lecture (encodage, séparateur, en-tête) partagée par l'aperçu et
  l'import. Stocker l'encodage et le séparateur détectés dans le *profil du dépôt* et les réutiliser.
- **Complexité.** S.
- **Test de correction.** P03 doit importer, et l'aperçu doit rendre les mêmes colonnes que l'import.

#### ING-04 · P1 · Encodage décidé sur les 64 premiers Kio, remplacement silencieux ensuite

- **Description.** L'encodage est choisi sur un échantillon de 64 Kio (`read_csv_path` l. 213-216). La lecture
  complète se fait ensuite avec `encoding_errors="replace"` (l. 225-226).
- **Preuve [EXÉCUTÉ] P04.** En-tête ASCII de 84 617 octets, puis une ligne en cp1252 : `CAFÉ` devient
  `CAF�`, sans erreur ni note.
- **Impact.** Altération silencieuse des identifiants. Deux libellés distincts (« CAFÉ » / « CAFÈ ») peuvent
  devenir la même chaîne et donc la même série.
- **Recommandation.** Décodage strict sur tout le fichier en flux. En cas d'échec, retenter avec l'encodage
  candidat suivant ou refuser en indiquant la ligne. Jamais `errors="replace"` sur des données métier.
- **Complexité.** S.
- **Test de correction.** P04 doit produire `CAFÉ` ou un refus explicite.

#### ING-05 · ~~P1~~ **P0 (reclassé en L00, D18)** · Import non atomique : un échec laisse un espace incohérent

> **RÉSOLU le 17/12/2026.** Correctif PR #22 (`16d254a`), fusionné dans `main` (`2c80365`) : préparation isolée,
> journal, bascule et reprise. Voir `docs/maintenance/RAPPORT_ING_05.md`. Restent dans L06 les étapes web
> postérieures à `ingest` et le stockage versionné ; restent dans L07 la conservation des décisions sur un
> import **réussi** (ING-06).

- **Description.** `ingest.ingest` (l. 340-368) écrit successivement, en place : la copie du dépôt,
  `pipeline.yaml`, les trois découpages, la copie des sources et leurs empreintes, `quality.json`, puis
  `workspace.json`. Le processus enfant peut être tué à tout moment (300 s, plafond mémoire :
  `import_limits.py` l. 37-38).
- **Preuve [EXÉCUTÉ] P12.** Panne simulée dans `import_sources` :
  - `train.csv` est réécrit ;
  - `pipeline.yaml` porte le nouveau découpage ;
  - `data/sources` et `workspace.json` restent anciens (`meta_start = 2024-01-01`).
- **Impact.** Configuration, données d'origine et métadonnées désaccordées. Un entraînement ultérieur
  combinerait les dates de découpage nouvelles et des sources anciennes. Le message 504 « les fichiers sources
  sont conservés » (`web.py` l. 380) est trompeur.
- **Recommandation.** Préparer une *version de données* complète dans un dossier de staging, la valider, puis
  la publier en une opération : remplacement atomique d'un pointeur (`current`) ou renommage de dossier. Le
  modèle de publication du module 01 pour les modèles s'applique aux données.
- **Complexité.** M.
- **Test de correction.** Injecter une panne à chaque étape : l'état visible est soit entièrement l'ancien,
  soit entièrement le nouveau.

#### ING-06 · P1 · Chaque import remplace tout l'historique et réinitialise la configuration

- **Description.** `ingest` réécrit `pipeline.yaml` depuis les valeurs par défaut (`build_config`
  l. 306-326, écrit l. 348-349). Les découpages sont régénérés depuis le seul fichier déposé. Il n'existe ni
  mode incrémental, ni détection de réimport, ni gestion du chevauchement entre deux imports.
- **Preuve [EXÉCUTÉ] P11.** Une exclusion validée par l'utilisateur (`S2 / P1`) disparaît après réimport du
  même fichier. Les périodes non fiables subissent le même sort [CODE].
- **Impact.** Décisions utilisateur perdues sans avertissement. Une entreprise qui envoie le dernier mois perd
  tout son historique. Le test « gelé » change à chaque import.
- **Lien avec la dette connue.** Cette dette est plus large que MODEL-CONFIG (`upgrade_config`, l. 372-389) :
  toutes les sections de configuration sont concernées.
- **Recommandation.** Séparer la *configuration utilisateur* (exclusions, périodes, pays, mapping) de la
  *configuration générée*. Proposer explicitement trois modes : *ajout* (nouvelle période), *correction*
  (remplacement d'une plage) et *remplacement complet*, avec un aperçu du delta.
- **Complexité.** L.
- **Dépendances.** ING-05, ING-14.
- **Test de correction.** P11 doit conserver l'exclusion. Un import d'ajout doit conserver les lignes
  antérieures à l'identique (empreinte).

#### ING-07 · P1 · Définition de la demande (ventes brutes ou nettes des retours) dépendante du fichier

- **Description.**
  - Si plus de 5 % des lignes partagent (magasin, produit, jour), le fichier est jugé « ligne à ligne »
    (`ingest.py` l. 182). Ses lignes négatives sont alors **supprimées** (`clean.py` l. 300-304) : la cible
    devient la vente brute.
  - Sinon, les négatifs sont **additionnés** au jour (`ingest.py` l. 187-203) : la cible devient la vente
    nette.
  - Un jour à total négatif devient inconnu (l. 206-209).
- **Preuve [EXÉCUTÉ] P06.** Même journée (vente 10, retour −4) : cible 6 avec une ligne de retour, 10 avec
  vingt lignes de retour.
- **Impact.** Cible incohérente entre entreprises, et pour une même entreprise d'un import à l'autre. Les
  comparaisons de modèles et les stocks sont faussés.
- **Recommandation.** Le contrat porte `quantity_sold` (≥ 0), `quantity_returned` (≥ 0) et un drapeau
  d'annulation. La cible (brute, ou nette bornée à 0) est un **choix explicite** enregistré dans la version
  des données. Aucune suppression implicite.
- **Complexité.** M.
- **Dépendances.** Module 04 (définition de la cible).
- **Test de correction.** P06 doit donner la même cible quelle que soit la part de lignes multiples.

#### ING-08 · P1 · Jours absents mis à zéro par défaut, sans marqueur de provenance

- **Description.** `missing_days="zero"` est la valeur par défaut. L'option « Je ne sais pas » de l'interface
  y retombe aussi (`data.js` l. 668-670). Les jours ajoutés valent 0 et la colonne `_orig` est supprimée
  (`ingest.py` l. 234-257). Rien ne distingue ensuite une vente nulle observée d'une absence d'observation,
  d'une fermeture ou d'une rupture sans stock connu.
- **Preuve [EXÉCUTÉ] P07.** 67 lignes observées donnent 199 lignes, dont 66 % de zéros, sans colonne
  indiquant l'origine.
- **Impact.** Le profil de demande devient artificiellement intermittent et la demande est sous-estimée si
  le fichier était incomplet. Le module 04 ne peut ni pondérer ni censurer ces jours.
- **Recommandation.** Conserver un statut par jour et par série : `observed`, `imputed_zero`, `unknown`,
  `closed`, `stockout`. Le défaut « inconnu » doit être proposé quand rien ne prouve un export « ventes
  seulement ».
- **Complexité.** M.
- **Dépendances.** Module 04 (consommation du statut).
- **Test de correction.** P07 doit restituer le statut de chaque jour. La part de jours imputés figure dans le
  rapport de qualité.

### P2 — Importants

| ID | Constat | Preuve | Fichiers / lignes | Impact | Recommandation | Cx | Test de correction |
|---|---|---|---|---|---|---|---|
| ING-09 | « 1.234 » lu 1,234 (séparateur de milliers « . ») sans signalement | [EXÉCUTÉ] P05 : `[1.234, 2.5, 12, 3]` | `ingest.py` 79-83, `assemble.py` 655-659, `clean.py` 47-52 | quantités ou prix divisés par 1 000, ambiguïté non signalée | profiler la colonne entière ; si des motifs `\d{1,3}(\.\d{3})+` coexistent avec des `,` décimaux ou des entiers, **demander** la convention | S | P05 doit produire une question ou 1 234 selon la convention confirmée |
| ING-10 | Paquet de ventes réelles isolé (> 60 j, < 2 % des lignes) écarté comme « date impossible » | [EXÉCUTÉ] P08 : 5 jours de 2023-01 supprimés | `clean.py` 272-283 ; `assemble.py` 759-764 | historique tronqué (ouverture, saisonnalité) | proposer l'exclusion, ne pas l'appliquer d'office ; seuil configurable | S | P08 : décision explicite enregistrée |
| ING-11 | Clé dupliquée dans un catalogue : dernière ligne gardée sans avertissement | [EXÉCUTÉ] P09 | `assemble.py` 930 | libellé (donc identité affichée) arbitraire | contrôle de cardinalité 1-1 ; rapport des conflits | S | P09 : avertissement listant `P1` |
| ING-12 | Deux fichiers sans magasin, recouvrement ≤ 20 % : lignes communes dédoublonnées sans question | [EXÉCUTÉ] P10 : 2 400 → 2 250 unités, aucune question, simple note « info » | `assemble.py` 846-893 | perte de ventes si ce sont deux magasins | question posée dès qu'un recouvrement existe avec quantités différentes | S | P10 : question ou total conservé |
| ING-13 | Mémoire des colonnes par espace (pas par organisation), prioritaire **sans contrôle du contenu**, jamais invalidée, apprise dès la ré-association avant confirmation | [EXÉCUTÉ] P13 ; [CODE] `web.py` 284-301, 552-553 ; `colmatch.py` 302-306 | — | une erreur de mapping se propage ; les corrections ne servent pas aux autres espaces de l'organisation | mémoire versionnée par organisation, contenu toujours vérifié, apprentissage à la confirmation de l'import, invalidation | M | P13 : colonne de dates refusée comme quantité |
| ING-14 | Données brutes non immuables ni identifiées | [CODE] `ingest.py` 340-346 (copie écrasée si même nom) ; `web.py` 583-585 (dossier horodaté à la seconde) ; `workspace.json` ne garde que le dernier dépôt | — | impossible de rejouer ou de prouver quelles données ont servi | stockage adressé par contenu (SHA-256), identifiant d'import, manifeste | M | réimport : deux imports listés, bruts intacts |
| ING-15 | Lignée modèle ↔ import absente | [CODE] `train.py` 193 : `data_checksums` des seuls découpages | — | aucun lien vers l'import, le mapping ou la version des règles de nettoyage | enregistrer `dataset_version_id` (manifeste complet) dans `run.json` | M | un run cite l'import et le mapping utilisés |
| ING-16 | Lecture intégralement en mémoire, CSV lu deux fois, feuille Excel matérialisée en liste | [CODE] `assemble.py` 212-227, 251-277 ; benchmark [DOC] SEC-06 | — | pic mémoire et durée proportionnels au fichier, limite de 300 s | lecture en flux avec profil sur échantillon puis conversion par blocs vers Parquet (voir architecture cible) | L | benchmark progressif |
| ING-17 | Un seul import à la fois pour tout l'hôte | [CODE] `import_limits.py` 60-91 | — | un gros import d'une organisation bloque toutes les autres (409) | file d'imports par organisation avec capacité globale, comme pour l'entraînement | M | deux organisations : deux imports, pas de famine |
| ING-18 | Pas de contrat canonique versionné ; trois tables de synonymes divergentes ; pas de CA, devise, unité, retours, commandes, catégorie | [CODE] `ingest.py` 37-51, `assemble.py` 85-109, `colmatch.py` 46-83 | — | évolution risquée, champs utiles perdus | contrat `horizon.sales.v1` unique (voir architecture cible) | M | test de contrat |
| ING-19 | Prix catalogue (actuel) appliqué à tout l'historique ; prix complétés en avant **et en arrière** | [CODE] `assemble.py` 935-937 ; `ingest.py` 247 | — | covariable anachronique, risque de fuite pour le module 04 | marquer la provenance du prix (`observed`, `carried`, `catalog`) ; pas de remplissage arrière | S | provenance présente |
| ING-20 | Zéros initiaux perdus par Excel : liaison catalogue impossible (signalée) | [EXÉCUTÉ] C04 : `42` contre `00042`, catalogue non relié | `assemble.py` 648-652 | identifiants incohérents entre fichiers | proposer une normalisation de longueur fixe confirmée par l'utilisateur | S | C04 relié après confirmation |
| ING-21 | Dates MM/JJ lues JJ/MM quand aucun jour ne dépasse 12 | [EXÉCUTÉ] C05 : `01/02/2024` lu `2024-02-01`, format annoncé `JJ/MM/AAAA` | `clean.py` 84-86 | dates fausses (signalées seulement par le format affiché) | ambiguïté détectée et **question** ; mémoire par organisation | S | C05 : question posée |
| ING-22 | UTF-16 (export Excel « Texte Unicode ») non reconnu | [EXÉCUTÉ] C08 : décodé cp1252, colonnes `ÿþD` | `assemble.py` 154-160 | dépôt illisible (échec visible) | détection BOM UTF-16/32 | S | C08 importé |
| ING-23 | Responsabilités mêlées : `web.py` (1 117 l.) porte transport, logique d'import, mémoire ; le worker importe le module HTTP | [CODE] `web.py` 211-640 ; `import_worker.py` 33 | — | tests et évolutions coûteux | service d'ingestion sans dépendance FastAPI | M | worker importable sans `src.serve` — **RÉSOLU en L09** (D68) |

### P3 — Améliorations

| ID | Constat | Preuve | Recommandation |
|---|---|---|---|
| ING-24 | Duplications : deux `_norm`, deux jeux `TRUE_WORDS`, `_to_number` / `clean.to_number` (comportements différents sur `%`), deux détections de séparateur | [CODE] `ingest.py` 54-60, 79-83 ; `clean.py` 35-52 ; `assemble.py` 121-123, 163-167 ; `web.py` 211-217 | un module de parsing unique |
| ING-25 | Seuils métier codés en dur : 5 % lignes multiples, ×20 et multiple de 100, prix ×20, 60 j / 2 %, recouvrement 20 %, catalogue 30 %, `MIN_DAYS = 140`, magasin implicite « MAGASIN » | [CODE] `clean.py`, `ingest.py` 52-53, `assemble.py` 848, 899-903, 925 | politique d'ingestion versionnée et paramétrable, magasin implicite marqué comme tel |
| ING-26 | Exception large silencieuse : un plan de promotions illisible est ignoré sans trace | [CODE] `web.py` 635 | journaliser la cause et l'afficher en note — **RÉSOLU en L09** |
| ING-27 | Lignes contenant « TEST » dans **n'importe quelle** colonne non associée : supprimées | [CODE] `clean.py` 178-190 | limiter aux colonnes de statut / référence, ou demander |
| ING-28 | `FutureWarning` pandas (affectation de type incompatible) | [EXÉCUTÉ] avertissement de `test_assemble.py` ; `assemble.py` 868 | caster explicitement avant pandas 3 |
| ING-29 | Écriture non atomique de `mapping_memory.json` | [CODE] `web.py` 299-301 | écriture atomique (temporaire + `os.replace`) — **RÉSOLU en L09** (D74) |

### Contradictions documentation ↔ code

| Document | Affirmation | Code / état réel |
|---|---|---|
| `docs/architecture.md` | « pas de base de données », `jobs.py` décrit comme entraînement en tâche de fond | identité SQLite (`src/security/auth.py`), file SQLite (`src/workspace/queue.py`), worker séparé |
| `docs/security/SECURITY_TEST_REPORT.md` §B (16/12), DOCKER-ROOT-01 | « l'image utilise l'utilisateur root » | `docker-compose.yml` impose `user: "1000:1000"`, `read_only`, `cap_drop: ALL` ; le `Dockerfile` seul n'a toujours pas de `USER` (un `docker run` direct reste root) |
| `src/workspace/ingest.py` docstring, l. 14-15 | « fichier déposé conservé tel quel » | vrai pour l'octet déposé, mais copie écrasée si le nom est identique (ING-14) |
| `web.py` l. 380 | « les fichiers sources sont conservés » (timeout) | les données d'origine peuvent avoir été partiellement réécrites (ING-05) |
| `upgrade_config` docstring | « choix de l'utilisateur inchangés » | vrai pour `upgrade_config`, faux pour un réimport (ING-06) ; `models` / `selection` écrasés (MODEL-CONFIG) |

## 6. Hypothèses imposées par le pipeline ML (pour le module 04)

| Hypothèse | Où | Conséquence pour l'ingestion |
|---|---|---|
| Colonnes `date`, `store_id`, `product_id`, `quantity`, + `price`, `on_promo`, `stock` | `ingest.py` l. 259 ; `build_config` | la sortie normalisée doit respecter ces noms ou être adaptée par une vue |
| Identifiants lus comme chaînes | `load.read_split` l. 103 | préserve les zéros initiaux **après** l'ingestion |
| Fréquence quotidienne, un enregistrement par (série, jour) | `ingest.py` l. 227-232 ; `validate_frame` l. 124-126 | agrégation obligatoire ; hebdomadaire et mensuel refusés |
| Historique ≥ 140 jours, découpage par profil | `ingest.py` l. 53, 274-297 | le test glisse à chaque import (test non gelé) |
| Cible ≥ 0, NaN = inconnu | `load.py` l. 132-138 | négatifs et retours à résoudre en amont (ING-07) |
| Ruptures : stock ≤ 0 → cible inconnue | `load.py` l. 141-153 | la censure dépend de la présence du stock |
| Variables connues à l'avance : `price`, `on_promo` ; prix « reporté » | `build_config` l. 315-319 | tout nouvel exogène exige sa disponibilité *ex ante* documentée |
| Jours manquants dans les sources : cible NaN (pas de fabrication) | `load.complete_calendar` l. 188-216 | contredit par l'imputation 0 faite **avant** (ING-08) |

Risques de fuite identifiés côté ingestion :

- remplissage arrière du prix (ING-19) ;
- prix catalogue actuel appliqué au passé (ING-19) ;
- statistiques de nettoyage calculées sur **tout** l'historique, test compris : p99 par produit et médiane de
  prix (`clean.py` l. 307-321). L'effet est faible car elles ne servent qu'à exclure des valeurs, mais il
  existe.

## 7. Tests et sondes exécutés pour cet audit

Logs complets : `C:\Users\richa\AppData\Local\Horizon-QA\module03-audit-3006a97\logs\`. Voir aussi
[BILAN_TRANSITION_MODULE_02.md](BILAN_TRANSITION_MODULE_02.md).

| Commande | Résultat |
|---|---|
| `pytest tests/unit/test_assemble.py` | 18 réussis, 1 avertissement |
| `pytest tests/unit/test_import_limits.py` | 14 réussis, 3 ignorés (Linux uniquement) |
| `pytest tests/integration/test_import_http_security.py` | 6 réussis |
| `python -I -X utf8 experiments/probe_ingestion.py <worktree>` | 16 sondes : 2 conformes, 14 défauts ou ambiguïtés confirmés |
| `python -I -X utf8 experiments/probe_ingestion_2.py <worktree>` | 8 sondes : 5 capacités conformes, 3 cas limites en défaut |

Les sondes P01-P13 et C01-C08 peuvent devenir, telles quelles, les **tests de non-régression inversés** du
module 03 : elles doivent passer de « défaut confirmé » à « conforme ».
