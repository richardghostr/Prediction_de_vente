# Registre final des défauts ING (module 03, clôture L10)

Un défaut n'est déclaré résolu que s'il existe un test qui le reproduisait (xfail strict jusqu'à la correction,
`tests/module03/m03_defects.py`) ou, pour les défauts de structure, un test qui démontre la garantie. L'absence
de xfail ne suffit pas. Noms de tests : `fichier::test` dans `tests/module03/test_m03_<fichier>.py`.
Détail des causes : [AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md) ; correspondance complète :
[MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md).

| ING | Prio. | Cause initiale | Correction (lot) | Reproduction → non-régression | Statut | Réserve |
|---|---|---|---|---|---|---|
| 01 | P1 | clé de code normalisée (casse, accents, ponctuation) : codes distincts fusionnés | identifiant = chaîne exacte, fusion seulement sur décision (L04) | sonde xfail L00 → `business`, `quality_companies` | RÉSOLU | — |
| 02 | P1 | « ventes »/montant proposé comme quantité | concepts séparés, montant jamais quantité sans question (L03) | xfail → `contract::test_amount_without_quantity_is_refused`, `mapping_companies` | RÉSOLU | — |
| 03 | P1 | aperçu et import lisaient différemment | un seul lecteur (L02) | xfail → `reader`, `parsing` | RÉSOLU | — |
| 04 | P1 | encodage décidé sur un échantillon, relu avec remplacement | décodage strict du fichier entier (L02) | xfail → `reader`, `files` | RÉSOLU | — |
| 05 | **P0** | échec en cours d'import : état mélangé | publication atomique, lecture stable (L06) | `l06_versioning::test_finding_1_*`, `test_BP_concurrent_reader_never_returns_a_mixed_state` ; L10 : `l10_consent::test_interrupted_publication_*` | RÉSOLU | garanties de durabilité disque non testées au-delà de `os.replace` |
| 06 | P1 | mise à jour de configuration réécrivait les réglages | réglages utilisateur séparés et préservés (L07) | xfail → `l07_*` ; L10 : sélection conservée (recette HTTP) | RÉSOLU | — |
| 07 | P1 | cible changée selon la part de lignes multiples | mesures brutes et retours séparés (L04, D02) | xfail → `contract::test_explicit_returns_are_a_separate_measure` | RÉSOLU | — |
| 08 | P1 | jours absents comptés 0 par défaut, origine perdue | statut par jour, décision explicite (L04, D03) | xfail → `contract::test_absent_quantity_is_missing_not_zero` | RÉSOLU | — |
| 09 | P2 | « 1.234 » lu 1,234 | convention numérique profilée sur la colonne (L02) | xfail → `parsing` | RÉSOLU | — |
| 10 | P2 | ventes réelles isolées supprimées comme dates impossibles | exclusion proposée, appliquée après décision (L04) | xfail → `quality_companies` | RÉSOLU | — |
| 11 | P2 | doublon de catalogue : dernière ligne gardée | cardinalité contrôlée, conflit rapporté (L05) | xfail → `assembly_companies` | RÉSOLU | — |
| 12 | P2 | recouvrement de fichiers dédoublonné sans question | question posée, total conservé (L05) | xfail → `assembly_companies`, recette navigateur L05 | RÉSOLU | — |
| 13 | P2 | mémoire prioritaire sur le contenu | le contenu prime ; mémoire par organisation (L03) | xfail → `mapping_companies` | RÉSOLU | — |
| 14 | P1 | données brutes écrasées, non identifiées | blobs immuables par contenu (L06) | `l06_versioning::test_finding_2_*`, `test_BG_*` | RÉSOLU | — |
| 15 | P1 | modèle sans lien avec l'import | `run.json` lié à la version (L06) | `l06_versioning::test_training_is_bound_to_its_version_*` ; L10 : recette ML | RÉSOLU | modèles antérieurs sans version : `unknown`, jamais réattribués |
| 16 | P1 | lecture intégralement en mémoire | CSV par blocs, empreintes et delta par partitions (L08) | `l08_streaming`, `l08_delta` | **PARTIEL** | XLSX encore lu ligne à ligne en mémoire ; table normalisée en mémoire ; voir § ING-16 |
| 17 | P1 | un seul import pour tout l'hôte (409) | file équitable par organisation (L08) | `l08_queue`, `l08_api` ; L10 : `l10_queue` | RÉSOLU | une seule machine (pas de file distribuée) |
| 18 | P1 | pas de contrat versionné | contrat `horizon.sales` 1.0.0 (L01) | `contract` (72), `contract_legacy` (14) | RÉSOLU | — |
| 19 | P2 | prix catalogue appliqué au passé, complété en arrière | provenance du prix, report vers l'avant seulement (L04-L05) | `assembly_companies::test_ax_*`, unit `test_catalog_price_is_not_copied_onto_history` | RÉSOLU | — |
| 20 | P2 | `42` contre `00042` : liaison impossible | liaison proposée et confirmée (L05) | xfail → `assembly_companies` | RÉSOLU | — |
| 21 | P2 | dates MM/JJ lues JJ/MM | ambiguïté détectée, question posée (L03) | xfail → `mapping_companies`, recette navigateur | RÉSOLU | — |
| 22 | P2 | UTF-16 non reconnu | BOM UTF-16/32 (L02) | xfail → `reader` | RÉSOLU | — |
| 23 | P2 | logique d'import dans le module HTTP | service sans HTTP (L09) | `l09_service::test_service_module_imports_no_http_framework`, `test_worker_runs_every_import_operation_without_the_http_modules` | RÉSOLU | `fill` charge le moteur de prévision |
| 24 | P2 | lectures dupliquées aux comportements différents | lecture unique des nombres, séparateurs, décodage (L02-L05) | `reader::test_number_formats_single_parser_for_all_paths`, `parsing::test_b_single_yes_no_*`, `assembly_companies::test_ing24_*` | **PARTIEL** | une seule lecture des nombres, du séparateur, du décodage et des oui/non ; trois fonctions `_norm` de normalisation des en-têtes restent distinctes (`ingest.py`, `plan.py`, `fill.py`) |
| 25 | P3 | magasin implicite « MAGASIN » pouvait entrer en collision | identifiant réservé `__single__` (L04, D01) | xfail → `contract::test_reserved_single_store_*` | RÉSOLU | seuils métier documentés, non paramétrables par l'utilisateur |
| 26 | P2 | plan de promotions illisible ignoré en silence | journal, audit, note (L09) | `l09_service::test_unreadable_future_plan_is_reported_*` | RÉSOLU | — |
| 27 | P2 | « TEST » n'importe où supprimait la ligne | seulement dans une colonne de statut ou de référence (L04) | `business::test_b_test_marker_only_drops_lines_*` | RÉSOLU | — |
| 28 | P3 | `FutureWarning` pandas (affectation de type, `assemble.py`) | types explicites lors des refontes L02-L05 | sonde L10 : 1 025 tests du module 03 et `test_assemble.py` avec `FutureWarning` en erreur et filtres de pytest désactivés (journal 192) : aucune `FutureWarning` pandas | RÉSOLU (constat L10) | la seule levée vient de LightGBM (`eval_set` déprécié, module ML) : transmise au module 04 |
| 29 | P2 | écriture non atomique de la mémoire | verrou + écriture atomique (L09) | `l09_service::test_legacy_memory_*` | RÉSOLU | — |
| 30 | P2 | « inf » accepté | valeurs non finies rejetées (L01-L02) | xfail → `contract::test_non_finite_values_are_refused` | RÉSOLU | — |
| 31 | P2 | ligne CSV mal formée décalée | refus ou signalement (L02) | xfail → `reader` | RÉSOLU | — |
| 32 | P3 | erreur pandas brute | message français (L02) | xfail → `reader` | RÉSOLU | — |
| 33 | P1 | fichiers sans réponse lus avec une convention commune | convention par fichier (L03) | xfail → `mapping_companies::test_w_*` | RÉSOLU | — |
| 34 | P1 | caractère nul ou invisible fusionnait deux codes | refus explicite partout (L08) | xfail → `l08_invalid_chars` | RÉSOLU | — |
| 35 | P1 | table assemblée écrite `\r\r\n` sous Windows | écriture en octets (L08) | xfail → `l08_*` | RÉSOLU | — |

Défauts découverts et corrigés en L10 (hors numérotation ING, sécurité et produit) : politique d'autorisation
réactivable par suppression du registre, affichage et contrôle d'autorisation divergents, autorisation non
revérifiée au démarrage (D75) ; piège du focus absent dans les fenêtres, libellé manquant, contraste des
numéros d'étapes (L10-G).

## ING-16 — lecture en mémoire (PARTIEL, maintenu)

- **Formats concernés.** CSV : lecture par blocs de 50 000 lignes, limites vérifiées pendant la lecture. XLSX :
  feuille lue ligne à ligne en mémoire (openpyxl en lecture seule), bornée par les plafonds de taille et de
  cellules ; ZIP : chaque membre suit la règle de son format. Dans tous les cas, la table normalisée est
  ensuite entièrement en mémoire dans le worker.
- **Limites actuelles.** Plafonds de dépôt, de cellules et de mémoire du worker inchangés depuis L08 ; aucun
  relèvement en L10. 1 million de lignes CSV mesuré en L08 (847 Mio worker) ; non rejoué en L10.
- **Plan de résolution.** (1) lecture XLSX par flux avec écriture progressive de colonnes ; (2) normalisation par
  partitions série × mois sur disque ; (3) benchmark 1 M et 5 M lignes sur une machine dédiée, sous Docker et
  Linux. **Aucun plafond ne doit être relevé sans ces nouvelles preuves.**
