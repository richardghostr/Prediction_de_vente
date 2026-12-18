# Module 03 — Matrice de traçabilité des défauts et des règles (L00)

- **Mesure :** branche `feature/module-03-data-engineering`, code applicatif identique à `3006a97`.
- **Fichiers de test :** `tests/module03/`, notés `probes`, `parsing`, `files`, `business`, `integrity` et
  `companies` pour `test_m03_<nom>.py`.

**Catégories de tests :**

- **A** : caractérisation d'un comportement actuel destiné à changer par décision ;
- **B** : non-régression d'un comportement correct ;
- **C** : comportement attendu d'un défaut connu (`known_defect` = xfail strict).

**Résultat actuel :**

- **XFAIL** : défaut toujours présent ;
- **OK** : test réussi.

Un XPASS fait échouer la suite. Il faut alors retirer le marqueur et passer la ligne à « corrigé par … ».
`tests/module03/test_m03_traceability.py` vérifie que chaque identifiant du registre et chaque test cité ici
existent.

## 1. Défauts connus (catégorie C)

| Défaut | Sév. | Règle métier attendue | Scénario | Test(s) | Attendu | Actuel | Lot |
|---|---|---|---|---|---|---|---|
| ING-01 | P1 | Un identifiant est une chaîne exacte : aucune fusion sans décision | `00123`/`123`, `1-2`/`12`, `AB-1`/`AB1`, casse, espaces internes, accents, écritures non latines | `probes::test_p01_distinct_codes_stay_distinct`, `parsing::test_b_distinct_identifiers_are_not_merged` (6 cas), `parsing::test_b_non_latin_identifiers_are_not_collapsed`, `companies::test_b_company_j_identifiers` | codes distincts conservés | **RÉSOLU** en L04 : `normalize` garde l'identifiant brut (`quality.rules.identifiers.raw_id`) ; la clé normalisée ne sert qu'à proposer des groupes (`identifiers.similar_*`, défaut `keep_distinct`, fusion sur décision seulement) ; NA/NULL valides. 9 XPASS stricts constatés, marqueurs retirés | L04 |
| ING-02 | P1 | Un montant n'est jamais une quantité sans question | export e-commerce sans quantité ; « Ventes (€) » ; assemblage multi-fichiers | `probes::test_p02c_revenue_only_is_not_a_quantity`, `probes::test_p02d_french_amount_is_not_a_quantity`, `business::test_c_multi_file_revenue_only_asks_a_question` | quantité non proposée ou question posée | **RÉSOLU** en L03 : concepts « chiffre d'affaires » et « montant » (`ingestion/concepts.py`), « Sales »/« Ventes » ambigus, devise ou deux décimales = indice de montant ; quantité jamais proposée sans question (`mapping.Engine`, question `role:quantity`, confirmation `role:quantity:<colonne>`), assemblage bloqué tant que la question est ouverte. 3 XPASS stricts constatés, marqueurs retirés ; non-régression : `mapping::test_*revenue*`, entreprises L et Q | L03 |
| ING-03 | P1 | Aperçu = import | CSV cp1252 accentué, dépôt d'un fichier seul (entreprise A) | `probes::test_p03_cp1252_preview_matches_import`, `files::test_c_preview_matches_import_for_cp1252`, `companies::test_c_company_a_single_file_import` | mêmes colonnes, import abouti | **RÉSOLU** en L02 : aperçu et import passent par le même lecteur et le même profil (`reader.scan_csv`, profil serveur rejoué par `read_with_profile`). 3 XPASS stricts constatés, marqueurs retirés ; non-régression : `reader::test_preview_and_import_share_one_profile*` | L02 |
| ING-04 | P1 | Décodage strict | octets cp1252 après 64 Kio | `probes::test_p04_late_non_utf8_bytes_are_not_silently_replaced` | `CAFÉ` ou refus | **RÉSOLU** en L02 : décodage strict du fichier entier (`encoding.detect`), repli cp1252 contrôlé, mélange d'encodages refusé avec ligne et octet. XPASS strict constaté, marqueur retiré ; non-régression : `reader::test_late_invalid_byte*` | L02 |
| ING-05 | **P0** | Publication atomique : ancien état complet ou nouvel état complet | panne injectée à chaque étape d'`ingest` | `probes::test_p12_failed_ingest_leaves_previous_state_intact`, `integrity::test_b_failure_at_any_step_keeps_previous_training_view` (5 étapes), `integrity::test_b_late_failure_does_not_publish_data_the_user_was_told_failed` | vue d'entraînement et métadonnées inchangées | **RÉSOLU** : PR #22 (`16d254a`), fusionnée dans `main` (`2c80365`). Les 7 XFAIL sont devenus XPASS stricts, puis les marqueurs ont été retirés. Couverture complète : `tests/unit/test_import_atomicity.py` (26 tests). **L06** : garanties résiduelles traitées (lecture mixte, artefacts hors transaction, verrou de publication par espace, pannes 1 à 12, §2 quinquies) | L06 (cœur anticipé) |
| ING-06 | P1 | Les décisions de l'utilisateur survivent au réimport | exclusions, périodes non fiables, réglage de sélection, dépôt d'une période suivante (H) | `probes::test_p11_reimport_keeps_user_exclusions`, `integrity::test_c_reimport_keeps_unreliable_periods`, `integrity::test_c_custom_model_settings_survive_upgrade`, `companies::test_c_company_h_second_deposit_appends` | conservées, ou abandon confirmé ; ajout possible | **RÉSOLU** en L07 : migration de configuration versionnée et minimale (`config_migrations`, révision 3, réglages personnalisés capturés et réappliqués), réglages illisibles = blocage (`settings_unreadable`/`config_*`), dépôt d'une période suivante = ajout automatique (`delta`, mode `append`), correction/remplacement explicites et confirmés, magasin unique → magasin unique seulement proposé. 2 XPASS stricts constatés (log 123), marqueurs retirés ; non-régression : `l07_audit::test_finding_*` | L07 |
| ING-07 | P1 | Mesures brutes et retours séparées, cible explicite (D02) | retours en proportion variable ; tickets G | `probes::test_p06_returns_semantics_independent_of_line_share`, `business::test_b_returns_are_kept_as_a_separate_measure`, `companies::test_b_company_g_gross_and_returns_kept` | même cible, retours conservés | **RÉSOLU** en L04 : plus de seuil de 5 % ; ventes brutes = lignes positives, retours dans `quantity_returned` ; fichier net seulement = décision `returns.net_only` ; jamais de troncature. XPASS stricts constatés, marqueurs retirés | L04 |
| ING-08 | P1 | Absence = inconnu, statut par jour (D03) | historique creux ; entreprise I | `probes::test_p07_missing_days_keep_an_observation_status`, `business::test_b_absent_day_is_unknown_by_default`, `companies::test_b_company_i_day_status_counts` | statut d'observation, défaut inconnu | **RÉSOLU** en L04 : défaut `unknown`, colonne `day_status` (observed, explicit_zero, unknown, imputed, closed, stockout, invalid) ; zéro imputé seulement sur politique déclarée. XPASS stricts constatés, marqueurs retirés | L04 |
| ING-09 | P2 | Convention numérique profilée | `1.234`, `1.234,56`, `1,234.56` | `probes::test_p05_dot_thousands_separator_not_read_as_decimal`, `parsing::test_c_numbers_with_both_separators` (6 cas) | 1234 / 1234,56 ou ambiguïté signalée | **RÉSOLU** en L02 : convention profilée sur la colonne entière (`numbers.py`) ; `1.234` seul = question, jamais 1,234 d'office. 7 XPASS stricts constatés, marqueurs retirés ; non-régression : `reader::test_number_formats*`, `reader::test_ambiguous_numbers*` | L02 |
| ING-10 | P2 | Exclusion de dates proposée, pas appliquée | paquet isolé de 5 jours | `probes::test_p08_isolated_real_sales_not_dropped_without_decision` | conservé jusqu'à décision | **RÉSOLU** en L04 : anomalie `temporal.isolated_dates` (WARNING, défaut `keep`, option `exclude`) ; exclusion tracée dans le QualityReport. XPASS strict constaté, marqueur retiré | L04 |
| ING-11 | P2 | Cardinalité des dimensions contrôlée | catalogue avec clé en double | `probes::test_p09_duplicate_catalog_key_is_reported` | conflit rapporté | **RÉSOLU** en L05 : référentiel à clé en double reconnu (plus ignoré), doublons stricts réunis, valeurs contradictoires en conflit `reference_duplicate` (défaut neutre : code affiché, aucun nom choisi), jointure n-1 contrôlée (`assembly.cardinality`). XPASS strict constaté, marqueur retiré | L05 |
| ING-12 | P2 | Conservation entre fichiers | deux boutiques, recouvrement faible | `probes::test_p10_low_overlap_files_keep_total_or_ask` | total conservé ou question | **RÉSOLU** en L05 : aucune ligne retirée sans décision ; question bloquante `sales_overlap` (tout garder, mêmes ventes démontrées identiques, garder un fichier sur les jours communs, un magasin par fichier, corriger) avec les quantités de chaque fichier. XPASS strict constaté (2 400 unités + question), marqueur retiré | L05 |
| ING-13 | P2 | Le contenu prime sur la mémoire | colonne de dates mémorisée comme quantité | `probes::test_p13_memory_does_not_override_content` | refusée | **RÉSOLU** en L03 : la mémoire (organisation, espace, ancienne `mapping_memory.json` en lecture seule) n'est qu'un indice ; règle d'intégrité et signature de contenu vérifiées avant usage (`mapping.Engine._memory_candidates`), mémoire apprise après publication seulement (`memory.py`). 1 XPASS strict constaté, marqueur retiré ; non-régression : `mapping::test_memory_*`, entreprise T | L03 |
| ING-20 | P2 | Liaison des identifiants entre fichiers | `42` (Excel) contre `00042` (CSV) | `probes::test_c04_leading_zeros_between_excel_and_csv` | liaison proposée | **RÉSOLU** en L05 : rapprochement `id_link` proposé (couples non ambigus), jamais appliqué sans décision ; confirmé, le catalogue se rattache ; l'identifiant des ventes (42) n'est jamais remplacé par le libellé. Assertion réécrite (l'ancienne exigeait le libellé comme identifiant, interdit par L05) | L05 |
| ING-21 | P2 | Dates ambiguës → question | fichier MM/JJ entièrement ≤ 12 | `probes::test_c05_ambiguous_month_first_dates`, `parsing::test_c_fully_ambiguous_dates_are_not_silently_day_first` | question | **RÉSOLU** en L03 : ordre prouvé par les valeurs (> 12) ou par la succession des lignes (`dates.Sequence`, seuils documentés), sinon question (L02, D23) ; dans l'assemblage, question par fichier. 2 XPASS stricts constatés, marqueurs retirés ; non-régression : `mapping::test_date_order_*`, entreprise N | L03 |
| ING-22 | P2 | UTF-16 reconnu | export « Texte Unicode », BOM LE / BE | `probes::test_c08_utf16_text_export`, `files::test_c_utf16` (3 cas) | vrais en-têtes | **RÉSOLU** en L02 : BOM UTF-8/16/32 reconnus, UTF-16 sans BOM reconnu seulement si la répartition des octets nuls est nette. 4 XPASS stricts constatés, marqueurs retirés ; non-régression : `reader::test_unicode_encodings*` | L02 |
| ING-25 | P3 | Le magasin implicite ne peut pas entrer en collision (D01) | vrai magasin nommé « MAGASIN » | `business::test_b_implicit_store_cannot_collide_with_a_real_store`, `business::test_b_single_store_without_column_uses_reserved_implicit_id` | identifiant réservé | **RÉSOLU** en L04 : magasin implicite `__single__` (D01) ; « MAGASIN » reste un vrai magasin ; la valeur réservée écrite dans un fichier part en quarantaine. XPASS strict constaté, marqueur retiré | L04 |
| ING-30 | P2 | Valeurs non finies rejetées | `inf`, `-inf`, `Infinity` | `parsing::test_c_non_finite_numbers_are_rejected` (9 cas), `parsing::test_c_non_finite_quantity_does_not_reach_normalized_history` | rejet signalé | **RÉSOLU** en L02 : `inf`, `Infinity`, `NaN`… jamais des nombres, comptés à part et signalés par `normalize`. 10 XPASS stricts constatés, marqueurs retirés ; non-régression : `reader::test_non_finite*` | L02 (règle portée par le contrat L01) |
| ING-31 | P2 | Ligne CSV mal formée jamais décalée | ligne à 5 champs pour 3 en-têtes | `files::test_c_ragged_rows_are_not_silently_shifted` | refus ou signalement | **RÉSOLU** en L02 : ligne plus longue ou plus courte que l'en-tête refusée avec ses numéros de ligne (seuls des champs finaux vides sont tolérés et comptés). XPASS strict constaté, marqueur retiré ; non-régression : `reader::test_irregular_rows*` | L02 |
| ING-32 | P3 | Erreur explicite en français | fichier vide | `files::test_c_empty_file_gives_a_french_validation_error` | `DataValidationError` | **RÉSOLU** en L02 : `ReadError` (sous-classe de `DataValidationError`) « Le fichier est vide ». XPASS strict constaté, marqueur retiré ; non-régression : `reader::test_empty_files*` | L02 |
| ING-33 | P1 | Chaque fichier garde sa lecture des dates | deux fichiers de ventes, JJ/MM et MM/JJ, mêmes colonnes | `mapping_companies::test_w_each_file_keeps_its_own_number_and_date_conventions` | 112 lignes datées de mars | **RÉSOLU** en L03 (constat L03, entreprise W) : avant correction, 0 ligne sur 112 conservée (note « sans date lisible ») ; `_per_table` lit désormais chaque fichier séparément | L03 |

| ING-34 | P1 | Un identifiant est une chaîne exacte : aucun caractère invisible ne peut confondre deux codes | « M1 » et « M1\x00 » ; « M1 » et « M1\x1f » (fin de cellule) ; « M\x011 » ; CSV, XLSX forgé, ZIP, multi-fichiers, import incrémental | `l08_invalid_chars::test_invisible_control_characters_in_identifiers_are_refused`, `l08_invalid_chars::test_edge_control_character_never_merges_silently_with_the_visible_code`, `l08_invalid_chars::test_csv_with_a_nul_is_refused_at_preview`, `l08_invalid_chars::test_zip_member_with_a_nul_is_set_aside_with_an_explicit_note`, `l08_invalid_chars::test_forged_xlsx_with_a_nul_entity_is_a_controlled_refusal`, `l08_invalid_chars::test_incremental_deposit_with_a_nul_leaves_the_active_version_untouched`, `l08_exact::test_column_builder_never_merges_texts_that_differ_after_a_nul` | refus explicite ou mise de côté notée ; jamais de fusion | **RÉSOLU** en L08 (constat L08). Avant (`8ddd3d8`, `tests/performance/evidence_ing34.py`) : NUL → 2 séries reçues, 1 publiée, 910 unités reçues, 364 publiées ; « M1\x1f » → fusionné avec « M1 » (910 unités additionnées). Après : refus `DataValidationError` nommant la colonne et un exemple ; factorisation exacte (`ingestion/exact.py`) | L08 |
| ING-35 | P1 | Le nombre de lignes d'un dépôt assemblé est celui de ses fichiers | dépôt annuel, ZIP et multi-fichiers de 500 000 lignes | `l08_resources::test_assembled_table_is_written_without_doubled_line_endings`, `l08_resources::test_assembled_deposit_under_the_row_limit_is_not_refused` | 500 000 lignes, import abouti | **RÉSOLU** en L08 (constat L08, benchmark) : avant, « \r\r\n » sous Windows doublait les lignes (refus « trop de lignes ») ; table assemblée écrite en octets | L08 |

**Constat découvert en L03 :** ING-33 (entreprise W), corrigé dans le lot.

**Constats découverts en L08 :** ING-34 (caractères invisibles dans les identifiants, découvert en auditant les
fonctions de hachage de pandas) et ING-35 (fins de ligne doublées, découvert par le benchmark), corrigés dans le
lot. ING-17 (un seul import pour tout l'hôte, refus 409) est résolu en L08. ING-16 (lecture intégralement
matérialisée) est **traité pour le CSV** (lecture par lots, limites vérifiées pendant la lecture) ; une feuille
XLSX reste lue ligne à ligne dans une liste (bornée par la limite de cellules) et la table normalisée reste
entière dans le worker : ING-16 reste **partiel**. Voir §2 septies.

**Nouveaux constats découverts en L00 :** ING-30, ING-31, ING-32, l'aggravation d'ING-01 (écritures non
latines) et la collision ING-25 démontrée. Ils sont reportés dans
[AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md) §5.

## 2. Comportements corrects protégés (catégorie B)

| Domaine | Règle | Test(s) | Actuel |
|---|---|---|---|
| Identifiants | identifiant seul conservé exactement (zéros, 80 caractères, > 2**53, accents, non latin) | `parsing::test_b_single_identifier_is_preserved_exactly` (9 cas), `files::test_b_values_are_read_as_text` | OK |
| Identifiants | quantités par code sans collision | `parsing::test_b_identifier_quantities_are_kept_per_code` | OK |
| Nombres | `1 234,56`, NBSP, négatifs, zéro, décimales `,` et `.` | `parsing::test_b_numbers_read` (21 cas) | OK |
| Nombres | vide / illisible = inconnu, jamais 0 | `parsing::test_b_empty_or_unreadable_numbers_are_unknown_not_zero` | OK |
| Nombres | total journalier négatif → inconnu et signalé | `parsing::test_b_negative_daily_total_becomes_unknown_not_zero` | OK |
| Dates | ISO, JJ/MM, JJ-MM-AA, JJ.MM, 29/02 bissextile, heure ignorée | `parsing::test_b_dates_read` | OK |
| Dates | MM/JJ détecté si un jour > 12 ; dates impossibles illisibles ; > 1 % illisibles → refus | `parsing::test_b_month_first_detected_when_a_day_exceeds_12`, `parsing::test_b_impossible_dates_are_unreadable`, `parsing::test_b_too_many_unreadable_dates_refuse_the_import` | OK |
| Fichiers | séparateurs `, ; \t |` × UTF-8, UTF-8 BOM, cp1252 (lecteur d'import) | `files::test_b_separators_and_encodings` (12 cas) | OK |
| Fichiers | aperçu = import en UTF-8 | `files::test_b_preview_matches_import_for_utf8` | OK |
| Fichiers | XLSX avec titre, ZIP, oracle pandas | `files::test_b_xlsx_sheet_read_with_header_offset`, `files::test_b_zip_members_are_read`, `files::test_b_identical_frames_from_reader_and_pandas_oracle` | OK |
| Sécurité M02 | limites de lignes appliquées par le lecteur | `files::test_b_import_limits_still_apply_in_reader` | OK |
| Métier | quantité explicite préférée au montant | `probes::test_p02a_*`, `probes::test_p02b_*`, `business::test_b_explicit_quantity_column_wins_over_amount_columns` | OK |
| Métier | annulations écartées et signalées | `business::test_b_cancelled_orders_are_removed_and_reported` | OK |
| Métier | zéro écrit ≠ jour absent (mode « inconnu ») | `business::test_b_explicit_zero_is_kept_and_absent_day_unknown_when_asked` | OK |
| Métier | ruptures comptées ; doublons techniques (n° de ligne) une fois ; transactions identiques légitimes gardées ; hebdomadaire refusé | `business::test_b_stockout_days_are_counted`, `business::test_b_exact_duplicates_with_line_id_counted_once`, `business::test_b_identical_legitimate_transactions_without_line_id_are_kept`, `business::test_b_weekly_data_is_refused` | OK |
| Intégrité | conservation des quantités, identifiants, CA (Σ prix × qté), découpages sans doublon | `integrity::test_b_normalize_conserves_quantities_and_identifiers`, `integrity::test_b_daily_aggregation_conserves_revenue`, `integrity::test_b_ingest_splits_conserve_the_normalized_history` | OK |
| Intégrité | réimport identique → mêmes empreintes ; panne avant écriture → état intact | `integrity::test_b_reimport_of_identical_file_gives_identical_data`, `integrity::test_b_failure_before_any_write_keeps_previous_state` | OK |
| Isolation | un import dans A ne change aucun octet de B ; mémoire par espace ; jamais `workspaces/` réel | `integrity::test_b_ingest_in_one_workspace_leaves_another_untouched`, `integrity::test_b_mapping_memory_is_per_workspace`, `integrity::test_b_real_workspaces_dir_is_never_used` | OK |
| Jointures | stock, prix et promotions ne multiplient pas les ventes ; format large ; Excel multi-feuilles ; dates mêlées ; CSV français | `probes::test_c01_*`, `probes::test_c02_*`, `probes::test_c03_*`, `probes::test_c06_*`, `probes::test_c07_*` | OK |
| Entreprises | générateurs déterministes (< 30 s) ; A (assemblage), B, C, E, F : oracles respectés | `companies::test_b_*` | OK |

## 2 bis. Contrat canonique (L01)

| Défaut / règle | État | Tests |
|---|---|---|
| ING-18 (pas de contrat versionné) | **contrat défini et testé** ; non raccordé à l'import (L02+) | `tests/module03/test_m03_contract.py` (72), `tests/module03/test_m03_contract_legacy.py` (14) |
| ING-30 (non finis) | règle `non_finite` du contrat en place ; lecteur actuel toujours en défaut (xfail) | `test_non_finite_values_are_refused` |
| ING-01 / D01 / ING-25 | identifiant textuel exact, `__single__` réservé et déclaré | `test_leading_zero_identifiers_are_valid_text`, `test_reserved_single_store_without_declaration_is_refused` |
| ING-02 | montant sans quantité refusé | `test_amount_without_quantity_is_refused` |
| ING-07 / D02 | mesures séparées, cohérence nette | `test_explicit_returns_are_a_separate_measure`, `test_inconsistent_net_quantity_is_refused` |
| ING-08 / D03 | statuts d'observation | `test_absent_quantity_is_missing_not_zero`, `test_imputed_rows_require_a_declared_policy` |

## 2 ter. Qualité des données (L04) — constats hors registre et règles

| Constat / règle | Comportement protégé | Test(s) |
|---|---|---|
| ING-19 | prix catalogue jamais recopié sur l'historique ; aucun prix venu du futur | `test_catalog_price_is_not_copied_onto_history` (unit), `companies::test_b_company_g_gross_and_returns_kept` |
| ING-27 | « TEST » écarté seulement dans une colonne de statut ou de référence | `business::test_b_test_marker_only_drops_lines_where_it_describes_the_order` |
| ING-24 (qualité) | un seul vocabulaire oui/non, une seule normalisation des noms de colonnes | `parsing::test_b_single_yes_no_vocabulary_and_column_name_normalization` |
| Unités et devises | jamais converties ni additionnées | `test_ah_currencies_and_units_are_never_converted_or_mixed` (entreprises Y à AN) |
| Quarantaine | décision obligatoire, export protégé, rôles | `test_quarantine_needs_a_decision_and_nothing_is_published_before`, `test_report_and_quarantine_endpoints` (`test_m03_quality_api.py`) |
| Entreprises Y à AN | une entreprise par règle de qualité | `tests/module03/test_m03_quality_companies.py` |

## 2 quater. Assemblage multi-fichiers (L05)

| Constat / règle | Comportement protégé | Test(s) |
|---|---|---|
| Constat 1 / ING-11 | recouvrement contradictoire = question bloquante ; jamais « le plus récent gagne » | `assembly_companies::test_au_partial_contradictory_overlap_requires_a_decision`, `assembly_companies::test_av_identical_legit_transactions_are_never_removed_by_default` |
| Constats 2-3 | référentiel à clé dupliquée : conflit, jamais première ni dernière ligne | `assembly_companies::test_ap_duplicated_catalog_key_is_a_conflict_never_first_or_last` |
| Cardinalités | aucune multiplication, n-n refusé avant la jointure | `assembly_companies::test_aq_accidental_n_to_n_never_multiplies_sales`, `assembly_properties::test_dimensions_never_multiply_sales_and_sums_are_conserved`, `assembly_properties::test_forbidden_cardinality_is_refused_before_the_join` |
| Constat 4 | stocks contradictoires : inconnu par défaut, somme sur décision | `assembly_companies::test_az_stock_by_location_is_summed_only_on_decision` |
| Constat 5 / ING-01 (multi-fichiers) / ING-20 | identifiant conservé, libellé à part, rapprochement proposé | `assembly_companies::test_ao_valid_n_to_1_joins_keep_ids_and_rows`, `assembly_companies::test_ar_two_products_same_label_stay_distinct`, `assembly_companies::test_as_leading_zeros_csv_excel_are_proposed_not_applied` |
| Constat 6 | lignes invalides transmises au contrôle qualité avec leur provenance | `assembly_companies::test_bb_invalid_rows_stay_with_their_provenance`, `assembly_api::test_bb_invalid_rows_reach_the_quality_report_with_provenance` |
| Constat 7 / ING-12 | magasin jamais tiré du nom de fichier sans réponse ; chemins homonymes distincts | `assembly_companies::test_aw_two_stores_without_store_column_need_confirmation`, `assembly_companies::test_store_attribution_for_a_file_without_store_column` |
| Constat 8 | plan vérifié par le serveur, legacy compris | `assembly_api::test_bc_missing_corrupt_or_stale_report_blocks_publication`, `assembly_api::test_legacy_reader_also_refuses_a_corrupt_report`, `assembly_api::test_bd_plan_of_another_workspace_or_organization_is_refused` |
| Constat 9 | grands entiers non arrondis, sommes exactes | `assembly_properties::test_exact_sums_do_not_drift` |
| ING-19 (assemblage) | prix sans date non appliqués, aucun prix futur, superpositions décidées | `assembly_companies::test_ax_catalog_price_and_contradictory_price_history` |
| ING-24 (assemblage) | chaque fichier lu comme un import seul (séparateur, oui/non, nombres) | `assembly_companies::test_ing24_files_of_an_assembly_read_promo_numbers_and_separator_like_a_single_file` |
| ING-33 (multi-fichiers) | chaque fichier garde ses conventions | `mapping_companies::test_w_each_file_keeps_its_own_number_and_date_conventions` |
| Ordre des fichiers | même résultat, mêmes questions | `assembly_properties::test_file_order_never_changes_the_result`, `assembly_companies::test_file_order_does_not_change_questions_or_decisions` |
| Réimport provisoire (ING-06 partiel) | réglages repris si correspondance démontrée, sinon 409 | `assembly_api::test_bf_old_workspace_exclusions_follow_a_demonstrated_key_change`, `assembly_api::test_bf_settings_without_demonstrated_correspondence_refuse_publication` |
| Publication ING-05 | interruption sans état mixte ; documents remplacés | `assembly_api::test_be_interruption_during_publication_keeps_previous_state`, `assembly_api::test_single_file_import_resets_assembly_documents` |

## 2 quinquies. Versionnement, lignée, publication et restauration (L06)

| Exigence / constat | Attendu | Tests |
|---|---|---|
| ING-14 — bruts immuables et identifiés | octets exacts conservés par SHA-256, par espace ; noms affichés gardés par dépôt | `l06_versioning::test_finding_2_files_are_identified_by_content_not_by_cleaned_name`, `l06_versioning::test_BG_identical_files_with_different_names_share_one_blob_and_one_version`, `l06_versioning::test_BH_same_name_different_contents_are_both_preserved`, `l06_api::test_BI_zip_originals_are_preserved_byte_for_byte`, `integration/test_web_api::test_multi_file_upload_assembles_and_imports` |
| ING-15 — lignée modèle ↔ version | `run.json` cite la version, le manifeste, la config ; refus si la version a changé | `l06_versioning::test_training_is_bound_to_its_version_and_stays_bound_after_a_new_version`, `l06_versioning::test_resume_of_a_run_bound_to_another_version_is_refused`, `l06_versioning::test_worker_rejects_a_changed_version_under_its_lock` |
| ING-05 (garanties résiduelles) — constat 1 | aucune lecture mixte : nouvel essai ou refus explicite | `l06_versioning::test_finding_1_mixed_read_is_observable_raw_but_refused_by_stable_read`, `l06_versioning::test_BP_concurrent_reader_never_returns_a_mixed_state`, `l06_versioning::test_BP_http_reads_are_retried_or_refused_during_publication` |
| Constat 3 — file sans version | version épinglée, empreinte v2 vérifiée au claim (`@workspace/` compris), v1 des tâches anciennes acceptée | `l06_versioning::test_finding_3_queued_job_is_pinned_and_refused_when_version_changes`, `l06_versioning::test_finding_3b_workspace_reference_fingerprint_is_checked_at_claim`, `l06_versioning::test_legacy_v1_fingerprint_of_an_old_job_is_still_accepted`, `unit/test_training_queue::test_schema_v2_migration_preserves_publication_state` |
| Constat 4 — artefacts d'une même version | sources, métadonnées, rapports publiés et restaurés ensemble | `l06_versioning::test_finding_4_all_artifacts_of_an_import_belong_to_the_same_version` |
| Pannes étapes 1 à 12, arrêts brutaux | état antérieur ou nouvel état complet | `l06_versioning::test_fault_injection_before_publication_leaves_previous_version_intact` (1-8), `l06_versioning::test_fault_step_9*`, `l06_versioning::test_fault_step_10*`, `l06_versioning::test_fault_step_11*`, `l06_versioning::test_fault_step_12*`, `l06_versioning::test_BN*`, `l06_versioning::test_BO*` ; `unit/test_import_atomicity` (26) |
| Retour arrière | empreintes vérifiées, réglages repris, audit, refus si corrompue / périmée / déjà active | `l06_versioning::test_BL_rollback_keeps_user_settings`, `l06_versioning::test_BU_corrupted_version_or_missing_blob_is_detected_and_never_activated`, `l06_versioning::test_BX_stale_rollback_after_concurrent_change_is_refused`, `l06_api::test_versions_list_detail_diff_and_confirmed_rollback` |
| Contrôles d'accès | lecteur sans écriture, autre organisation invisible | `l06_api::test_viewer_can_read_versions_but_not_restore`, `l06_api::test_BV_versions_of_another_organization_are_invisible` |
| Espaces historiques | initialisation idempotente, aucune lignée inventée | `l06_versioning::test_BM_historical_workspace_is_initialized_idempotently_without_inventing_lineage`, `l06_versioning::test_BM_first_import_into_an_old_workspace_initializes_history_automatically` |
| Rétention | versions liées protégées, simulation seulement | `l06_versioning::test_BK_BS_old_version_referenced_by_a_model_is_protected_from_retention`, `l06_versioning::test_retention_inventory_during_publication_never_deletes` |
| Quota et disque | refus avant publication, état intact | `l06_versioning::test_BT_storage_full_or_quota_refuses_before_publication`, `l06_api::test_BT_quota_is_checked_before_publication` |
| Concurrence | publications sérialisées, préparation isolée, publication refusée pendant un entraînement | `l06_versioning::test_two_simultaneous_publications_are_serialized`, `l06_versioning::test_rollback_concurrent_with_import_is_serialized`, `l06_versioning::test_BQ_BR_publication_is_refused_while_the_workspace_is_busy`, `l06_api::test_BR_upload_during_training_is_isolated_and_publication_refused`, `integration/test_web_api::test_persistent_training_status_cancel_and_mutation_guard` |
| Sauvegarde et restauration | SQLite cohérent, restauration vérifiée sur un autre chemin | `l06_versioning::test_BW_backup_and_restore_on_a_new_path`, `l06_versioning::test_backup_during_publication_is_consistent`, `l06_versioning::test_backup_refuses_a_destination_inside_the_workspaces` |
| Empreinte exacte (BY) | 2^53 et 2^53+1 distincts, 1 = 1.0 | `l06_versioning::test_BY_large_integers_beyond_2_53_get_distinct_fingerprints`, `test_m03_contract` |
| Liens symboliques et jonctions | refusés | `l06_versioning::test_BU_links_are_refused` (lien symbolique, ou jonction sous Windows sans privilège de lien ; la sauvegarde les refuse aussi) |

## 2 sexies. Imports incrémentaux, idempotence, corrections (L07)

| Exigence / constat | Attendu | Tests |
|---|---|---|
| Audit constat 1 (MODEL-CONFIG) | réglages personnalisés `models`/`selection` conservés ; migration idempotente | `l07_audit::test_finding_1_upgrade_config_keeps_user_model_and_selection_choices`, `l07_incremental::test_upgrade_config_is_minimal_and_idempotent_on_an_old_revision` |
| Audit constat 2 (identité) | mêmes ventes réordonnées = même version | `l07_audit::test_finding_2_same_sales_reordered_is_not_a_new_version`, `l07_incremental::test_same_file_twice_renamed_or_reordered_creates_no_version` |
| Audit constat 3 (réglages illisibles) | blocage `settings_unreadable`, rien publié | `l07_audit::test_finding_3_unreadable_settings_block_instead_of_being_treated_as_empty` |
| Audit constat 4 (magasin unique) | correspondance proposée, appliquée après confirmation | `l07_audit::test_finding_4_single_store_to_other_single_store_is_not_proof_of_identity`, `l07_api::test_reimport_risk_offers_a_confirmable_correspondence_over_http` |
| Delta série × mois | mois nouveaux/identiques/corrigés, quantités avant/après, 0 ≠ inconnu, codes exacts | `l07_incremental::test_delta_classifies_months_series_and_quantities`, `l07_incremental::test_series_month_fingerprints_ignore_order_but_see_every_value`, `l07_incremental::test_delta_keeps_zero_unknown_and_identifier_text_distinct` |
| Idempotence | renommé, réordonné, CSV/XLSX, multiplicité, autre correspondance/politique | `l07_incremental::test_identical_legitimate_transactions_keep_their_multiplicity`, `l07_incremental::test_same_source_with_another_mapping_or_policy_is_re_evaluated`, `l07_incremental::test_xlsx_and_csv_with_the_same_facts_are_one_version`, `l07_api::test_csv_then_xlsx_with_the_same_facts_over_http` |
| Modes | ajout automatique, correction confirmée et bornée, remplacement explicite restaurable | `l07_incremental::test_append_keeps_history_settings_and_links_to_its_parent`, `l07_incremental::test_correction_of_one_store_changes_nothing_else`, `l07_incremental::test_correction_with_store_scope_removes_only_absent_products_of_that_store`, `l07_incremental::test_correction_deposit_outside_its_scope_is_refused`, `l07_incremental::test_explicit_replace_keeps_the_old_version_restorable`, `l07_incremental::test_append_conflict_is_never_applied` |
| Séries absentes / réapparues ; Unicode | jours inconnus, jamais zéro ; identifiants distincts | `l07_incremental::test_absent_series_in_an_append_is_unknown_never_zero_and_can_reappear`, `l07_incremental::test_unicode_identifiers_and_leading_zeros_stay_distinct_across_appends` |
| Scénario H, lignée | 3 versions, correction non annulée, empreintes hors portée inchangées, sans cycle | `l07_api::test_company_h_scenario_over_http`, `l07_incremental::test_company_h_scenario_three_versions_and_correction_survives_old_reimport`, `l07_incremental::test_monthly_imports_over_two_years_build_a_linear_lineage` |
| Plan et concurrence | plan forgé / autre organisation / réglages changés → `plan_stale` ; publications sérialisées ; espaces indépendants | `l07_incremental::test_plan_is_bound_to_what_the_user_saw`, `l07_incremental::test_two_appends_on_one_space_are_serialized_without_duplicates`, `l07_incremental::test_appends_on_two_spaces_run_independently` |
| Pannes | interruption, quota, disque plein : état entier, reprise sans doublon | `l07_incremental::test_interrupted_append_then_reimport_has_no_duplicates`, `l07_incremental::test_quota_or_full_disk_during_an_append_publish_nothing`, `l07_incremental::test_corrupted_or_unknown_config_blocks_instead_of_defaults` |
| Validation ML (sans refonte) | entraînement après import, ancien modèle intact, nouveau sur v2, réglage gardé, aucune version inventée | `l07_incremental::test_training_after_import_append_keeps_old_model_and_new_training_uses_new_data`, `l07_incremental::test_old_model_without_version_is_never_given_one` |

## 2 septies. Volumes, mémoire et file d'imports (L08)

| Exigence / constat | Attendu | Tests et preuves |
|---|---|---|
| ING-16 lecture par blocs | même résultat pour toute taille de lot ; fichier modifié depuis l'aperçu refusé ; anomalie du dernier lot vue | `l08_streaming::test_read_with_profile_is_identical_for_every_block_size`, `l08_streaming::test_scan_collect_is_identical_to_blockwise_concatenation`, `l08_streaming::test_file_growing_after_preview_is_refused`, `l08_streaming::test_anomaly_in_the_last_block_is_detected_like_in_the_first` ; mesures : `PERFORMANCE_ET_MEMOIRE.md` |
| ING-16 empreintes | octets hachés identiques à la référence L07 ; découpage invisible | `l08_streaming::test_block_fingerprint_equals_full_reference`, `l08_streaming::test_fingerprint_chunking_is_invisible`, `l08_streaming::test_series_month_fingerprints_by_series_blocks_equal_full` |
| ING-16 delta par partitions | même résultat que la comparaison complète L07 | `l08_delta::test_partitioned_compare_equals_full_comparison`, `l08_delta::test_apply_with_partitioned_delta_equals_full_delta` |
| Réimport identique | court-circuit seulement sur empreinte recalculée = empreinte enregistrée vérifiée ; ancienne source reconnue après correction | `l08_reimport::test_identical_flag_gives_exactly_the_full_comparison`, `l08_reimport::test_reimport_of_the_active_data_takes_the_short_circuit_and_changes_nothing`, `l08_reimport::test_old_source_after_a_correction_is_still_recognized_without_short_circuit`, `l08_reimport::test_an_altered_manifest_disables_the_short_circuit`, `l08_reimport::test_a_forged_recorded_fingerprint_is_rejected_by_the_identity_check` |
| ING-17 équité | deux organisations servies en alternance, jamais en même temps ; la seconde passe avant l'arriéré de la première | `l08_queue::test_two_organizations_are_served_alternately_never_concurrently`, `l08_api::test_second_organization_is_served_before_the_backlog_of_the_first` |
| ING-17 saturation | file globale ou d'organisation pleine : refus 429 propre avant réception ; attente expirée : 503, rien traité | `l08_queue::test_global_and_per_organization_limits_refuse_cleanly`, `l08_api::test_global_saturation_is_a_clean_429_for_every_organization`, `l08_api::test_full_queue_is_refused_cleanly_before_receiving`, `l08_api::test_expired_wait_is_a_503_and_nothing_is_processed` |
| ING-17 sécurité | droits revérifiés au démarrage ; visibilité et annulation par rôle et organisation ; admin plateforme | `l08_api::test_rights_revoked_while_waiting_refuse_the_import`, `l08_api::test_queue_visibility_and_cancellation_respect_roles_and_tenants`, `l08_api::test_platform_admin_sees_only_member_organizations_and_host_counters` |
| ING-17 robustesse | redémarrage brutal : tickets clos, jamais rejoués ; deux processus API, jamais deux imports ; double attente refusée ; nettoyage concurrent sûr | `l08_queue::test_tickets_of_a_dead_process_are_closed_never_rerun`, `l08_queue::test_two_api_processes_never_run_two_imports_at_once`, `l08_queue::test_a_ticket_cannot_be_waited_twice`, `l08_queue::test_concurrent_orphan_cleanup_never_removes_a_live_ticket_lock`, `l08_queue::test_schema_1_database_is_upgraded_in_place` |
| ING-17 ressources | attente asynchrone sans fil bloqué ; taille de file bornée ; dépôts en attente comptés dans le quota | `l08_queue::test_async_wait_does_not_hold_api_threads`, `l08_queue::test_queue_size_is_bounded_to_protect_api_threads`, `l08_queue::test_pending_deposits_count_against_quota_and_host_budget`, `l08_api::test_pending_uploads_count_against_the_organization_quota` |
| Version modifiée pendant l'attente ; entraînement | `plan_stale` ; un entraînement n'est pas bloqué par un import | `l08_api::test_data_version_changed_while_waiting_makes_the_plan_stale`, `l08_api::test_training_submission_is_not_blocked_by_a_running_import` |
| Limites de ressources | refus mémoire explicable (413) ; répertoires temporaires par slot | `l08_resources::test_worker_memory_error_becomes_a_controlled_413`, `l08_resources::test_each_slot_cleans_only_its_own_orphan_directories` |
| Unicode et zéros initiaux | publiés exactement (formes composée et décomposée distinctes) | `l08_invalid_chars::test_unicode_identifiers_and_leading_zeros_are_published_exactly`, `l08_invalid_chars::test_xlsx_escape_sequence_stays_a_distinct_literal_identifier` |

## 2 octies. Parcours d'import guidé (L09)

Préfixes : `l09_service` = `tests/module03/test_m03_l09_service.py`, `l09_api` = `tests/module03/test_m03_l09_api.py`.
Architecture et matrice des permissions : [PARCOURS_IMPORT_GUIDE.md](PARCOURS_IMPORT_GUIDE.md) ; décisions D68 à D74.

| Exigence / constat | Attendu | Tests et preuves | Statut |
|---|---|---|---|
| ING-23 service sans HTTP | service et worker importables et exécutables sans FastAPI, Starlette ni `src.serve` ; façades inchangées | `l09_service::test_service_module_imports_no_http_framework`, `l09_service::test_worker_runs_every_import_operation_without_the_http_modules`, `l09_service::test_http_facades_keep_the_previous_responses` ; suites L02-L08 vertes | **RÉSOLU** en L09 (réserve : `fill` charge le moteur de prévision, pas HTTP) |
| ING-26 plan de promotions illisible | journalisé, audité, note visible ; distinction illisible / erreur interne | `l09_service::test_unreadable_future_plan_is_reported_and_traced_not_ignored` (2 cas), `l09_service::test_no_future_plan_means_no_diagnostic` | **RÉSOLU** en L09 |
| ING-29 mémoire de correspondances | écriture atomique et verrouillée ; interruption sans perte ; concurrence sans perte ; fichier illisible conservé ; rien appris sans publication ; isolation par organisation | `l09_service::test_legacy_memory_write_is_atomic_and_an_interruption_keeps_the_old_file`, `::test_legacy_memory_concurrent_learning_loses_nothing` (mutant sans verrou détecté), `::test_unreadable_legacy_memory_is_kept_never_overwritten`, `::test_legacy_memory_lock_held_elsewhere_learns_nothing`, `::test_memory_learns_only_after_publication_and_stays_in_its_organization` | **RÉSOLU** en L09 |
| Contrôle sans publication | aperçu = calcul de publication, rien écrit ; jeton `plan` lié ; refus « historique trop court » dès le contrôle | `l09_service::test_dry_run_publishes_nothing_and_its_plan_binds_the_publication`, `::test_identical_dry_run_announces_no_new_version`, `l09_api::test_quality_decision_flow_and_rejection` | OK |
| Machine à états, étapes non contournables | publication directe refusée ; double clic ; révision ; abandon ; expiration ; version publiée intacte | `l09_api::test_guided_import_full_journey_and_server_side_state_guards`, `::test_abandon_and_expiry_keep_the_published_state` ; recette navigateur L09 | OK |
| Scénario H (ajout, correction, identique, retour arrière) | modes explicites ; identique = aucune nouvelle version ; retour à la version d'avant | `l09_api::test_scenario_h_incremental_correction_identical_and_rollback` ; recette navigateur L09 | OK |
| Autorisation d'entraînement par version | refus serveur sans autorisation ; non transférée ; espaces antérieurs : autorisation demandée avant le prochain entraînement (L10, D75) | `l09_api::test_training_needs_explicit_consent_bound_to_the_active_version`, `l10_consent::test_space_fed_only_by_the_old_routes_needs_consent_before_its_next_training`, `::test_deleted_registry_never_reactivates_a_permissive_policy` ; recette navigateur L09 | OK |
| Permissions et isolation | lecteur 403 ; autre organisation et identifiant forgé 404 ; anonyme 401 ; CSRF ; admin plateforme non membre 404 | `l09_api::test_role_matrix_isolation_and_csrf_for_every_import_route`, `::test_platform_admin_without_membership_sees_no_import` | OK |
| ING-16, SEC-06, SEC-07 | — | non modifiés en L09 | **restent ouverts / partiels** (preuves de résolution incomplètes) |

## 2 nonies. M03-L10 — consolidation, autorisation, anciennes routes, file, accessibilité

| Exigence / défaut | Preuve | Statut |
|---|---|---|
| D75 — registre absent = aucune autorisation | `l10_consent::test_deleted_registry_never_reactivates_a_permissive_policy`, `l10_consent::test_backup_copy_without_registry_is_refused` | RÉSOLU |
| D75 — espace ancien : autorisation avant le prochain entraînement | `l10_consent::test_space_fed_only_by_the_old_routes_needs_consent_before_its_next_training` | RÉSOLU |
| D75 — espace sans version : version historique tracée, sur demande explicite | `l10_consent::test_pre_versioning_space_gets_a_traced_historical_version_only_on_explicit_consent` | RÉSOLU |
| D75 — registre corrompu, schéma inconnu, structure invalide | `l10_consent::test_unreadable_registry_blocks_training_and_a_new_consent_repairs_it_keeping_a_copy` | RÉSOLU |
| D75 — organisation, espace, version, entrée mal formée ; affichage = contrôle | `l10_consent::test_status_and_training_check_use_the_same_matching_rule` | RÉSOLU |
| D75 — version changée, publication interrompue, restauration | `l10_consent::test_consent_for_a_version_that_changed_meanwhile_is_refused`, `l10_consent::test_interrupted_publication_keeps_the_previous_version_and_its_consent`, `l10_consent::test_restoring_an_older_version_uses_the_consent_given_for_that_exact_version` | RÉSOLU |
| D75 — tâche en file, autorisation disparue : refus au démarrage | `l10_consent::test_queued_training_is_refused_at_start_when_consent_no_longer_holds`, `l10_consent::test_queued_training_with_valid_consent_starts` | RÉSOLU |
| D75 — un refus ne modifie rien | `l10_consent::test_refused_training_changes_nothing_in_the_space` | RÉSOLU |
| D76 — anciennes routes dépréciées, mêmes refus que le parcours guidé | `l10_routes::test_old_routes_are_flagged_deprecated_and_point_to_the_guided_route`, `l10_routes::test_old_import_refuses_an_overlap_without_an_explicit_decision_like_the_guided_check`, `l10_routes::test_old_import_refuses_unanswered_quality_problems_like_the_guided_check`, `l10_routes::test_old_routes_keep_the_same_role_rules`, `l10_routes::test_old_import_is_refused_during_a_training_like_the_guided_publication` | RÉSOLU |
| L10-F — droits retirés pendant l'étape `check`, double soumission, annulation | `l10_queue::test_rights_revoked_while_the_check_step_waits_do_no_business_work`, `l10_queue::test_double_submission_and_cancellation_of_a_waiting_check` | RÉSOLU |
| ING-28 — `FutureWarning` pandas | sonde L10 sans filtre (journal 192) | RÉSOLU (constat) |
| L10-E/I — routes guidées par HTTP, Data → ML réel | `tests/e2e/http_recette.py` (`_recette_l10`) | recette |
| L10-G — accessibilité 375/768/1366 px | `tests/e2e/browser_a11y_l10.mjs` (arbre d'accessibilité, pas de lecteur d'écran réel) | recette |
| ING-16 | inchangé depuis L08 | **PARTIEL** |
| SEC-06, SEC-07 | voir `docs/security/SECURITY_TEST_REPORT.md` | **OUVERTS** |

## 3. Comportements caractérisés (catégorie A, changement prévu par décision)

| Comportement actuel | Test | Décision | Lot qui le changera |
|---|---|---|---|
| espaces de bord retirés des identifiants | `parsing::test_a_surrounding_spaces_are_trimmed` | règle conservée | — |
| date horodatée avec décalage : jour écrit retenu | `parsing::test_a_offset_timestamps_keep_the_written_calendar_day` | contrat : jour civil local | L02 (documenter dans le profil) |
| en-têtes sans ligne → table vide | `files::test_a_header_only_file_gives_an_empty_table` | — | L02 |
| jours absents = 0 par défaut | `business::test_b_zero_policy_remains_available_when_chosen` (zéro seulement sur politique choisie, statut `imputed`) | D03 | **changé en L04** : défaut `unknown` (`business::test_b_absent_day_is_unknown_by_default`) |
| sans produit → refus | `business::test_a_history_without_product_is_refused_with_explanation`, `companies::test_a_company_d_without_product_is_refused` | D10 | L04/L09 |
| sans magasin → « MAGASIN » | `business::test_b_single_store_without_column_uses_reserved_implicit_id` | D01 | **changé en L04** : identifiant réservé `__single__` |
| réimport d'une période suivante = ajout ; remplacement explicite (révisé L07) | `integrity::test_a_reimport_appends_and_replacement_is_explicit` | D07 révisée par D55-D57 / ING-06 | L07 |
| tickets G : cible actuelle = brut sans annulations | `companies::test_a_company_g_current_target_is_gross_without_cancellations` | D02 | L04 |
