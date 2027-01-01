# Matrice des tests du référentiel produits et des classifications (M06-L09-BIS, 01/01/2027)

Chaque exigence de la mission y est reliée à ses preuves. Niveaux de preuve :
- **T** : test automatisé (pytest ou `node --test`) ;
- **R-HTTP** : recette HTTP `tests/e2e/recette_m06_l09_bis.py` (16 étapes) ;
- **R-NAV** : recette navigateur `tests/e2e/recette_m06_l09_bis.mjs` (18 contrôles) ;
- **A11Y** : audit bloquant `tests/e2e/run_ui_audit.py` ;
- **P** : planche `captures/l09_bis/` ;
- **B** : banc de performance.

Toutes ces preuves portent sur des données synthétiques.

| Exigence | Preuves |
|---|---|
| B — Seul le code est obligatoire ; les autres niveaux sont facultatifs | T `test_code_and_label_only_is_a_valid_referential`, `test_column_proposals_french_english_and_one_column_per_field` |
| B — Code conservé tel qu'écrit, jamais nettoyé ; aucun rapprochement par nom | T `test_codes_are_kept_exactly_and_bad_codes_rejected_never_cleaned`, `test_upload_limits_and_bad_files` (« 0007 » signalé, jamais corrigé) ; R-HTTP 3 |
| B — Référentiel propre à l'espace, versionné, immuable ; identité M03 inchangée | T `test_publish_is_versioned_immutable_and_idempotent`, `test_corrupted_version_file_is_refused_never_read`, `test_five_steps_publish_and_parity` ; R-HTTP 2, 6, 16 (empreintes M03/M04/M05/journal/analyses) |
| B — Vendu sans correspondance = « Non classé » ; aucune vente fictive | T `test_listing_is_union_of_catalog_and_sold_codes_with_unclassified`, `test_unclassified_group_and_filters` ; R-HTTP 7 |
| C1 — Import en cinq étapes, publication explicite | T `test_five_steps_publish_and_parity` ; R-HTTP 3-5 ; P 02-06 |
| C2 — Contrôles qualité sans score global : problème, conséquence, correction, contrôle suivant | T `test_every_issue_describes_problem_consequence_fix_and_next_check`, `test_identical_duplicates_merge_and_contradictory_duplicates_block`, `test_long_label_blocks_and_is_never_truncated`, `test_blocking_issue_refuses_publication_with_details` ; P 04 |
| C3 — Mise à jour ou remplacement ; remplacement et changement massif confirmés | T `test_update_keeps_values_for_empty_cells_and_absent_codes`, `test_replace_requires_explicit_confirmation_and_never_deletes_implicitly`, `test_massive_change_requires_confirmation`, `test_stale_preview_replace_confirmation_and_reactivation` |
| C4 — Publication atomique et idempotente ; aperçu périmé refusé ; historique ; réactivation | T `test_stale_preview_is_refused_after_a_concurrent_publication`, `test_reactivation_creates_a_new_version_with_old_content`, `test_audit_failure_publishes_nothing` ; R-HTTP 15 ; R-NAV R08 ; P 11, 12 |
| D — Liste, recherche, filtres, non classés, fiche | T `test_facet_of_a_dimension_ignores_its_own_filter` (UX-87) ; R-NAV R03-R07 ; P 07-10 |
| D — La fiche ne lance aucun calcul | R-NAV R07 (seules des lectures GET) ; R-HTTP 14 |
| D — Clavier : ouverture de la fiche, Échap, retour du focus | R-NAV R06 ; A11Y (parcours clavier des pages du référentiel) |
| E — Partition : somme des groupes (« Non classé » compris) = total | T `test_property_classification_partitions_totals_and_reconciles` (génératif) ; R-HTTP 7 |
| E — Exemple calculé à la main : 1 000 EUR déplacés de A vers B, aucune variation créée | T `test_hand_example_1000_eur_moved_from_a_to_b_is_not_a_variation` ; R-HTTP 9 |
| E — Même version sur les deux périodes, affichée | R-NAV R09 ; P 13 |
| E — Descente agrégé → détail, chemin affiché | R-HTTP 8 ; R-NAV R10 ; T JS « analyses : navigation agrégé → détail… » ; P 13, 14 |
| E — CA observé et CA estimé séparés | T `test_estimated_revenue_stays_declared_per_classification_group` (jours à prix estimé comptés par groupe et au total) |
| E — Vues enregistrées et exports reproductibles | T `test_export_names_the_classification_version`, `test_export_protects_formulas_and_keeps_codes` ; T JS « vue enregistrée : la version du référentiel appliquée est figée… » (UX-88) ; R-HTTP 12, 13 |
| E — Sans référentiel : état vide explicite | R-NAV R11 ; A11Y (espace vide) ; P 01 |
| F — Intégration descriptive dans Prévoir et Approvisionner ; parité | T `test_product_labels_come_from_the_referential_numbers_unchanged` ; R-HTTP 6, 16 ; R-NAV R12, R15 ; P 15, 16 |
| G1 — Rôles, isolation entre organisations, CSRF, audit transactionnel (503) | T `test_roles_isolation_csrf_and_audit_failure`, `test_deposit_of_another_organization_is_invisible`, `test_audit_failure_publishes_nothing`, matrice `test_m06_l09_admin_api` ; R-HTTP 10, 11 ; R-NAV R13 ; P 19 |
| G1 — Limites : taille, lignes, extensions, fichier vide ; dépôt > 2 Mio (UX-86) | T `test_upload_limits_and_bad_files`, `test_deposit_follows_upload_limit_other_steps_keep_json_limit` |
| G1 — Export protégé contre les formules | T `test_export_protects_formulas_and_keeps_codes` ; R-HTTP 12 |
| G2 — Performance 100 / 1 000 / 10 000 / 50 000 | B `benchmark_catalog_l09_bis.py`, `perf_m06_l09_bis.mjs` : `RESULTATS_PERF_L09_BIS.md` |
| H — Largeurs 320 à 1 920, zoom 200 et 400 %, clair et sombre, simple et expert | R-NAV R01, R02 ; A11Y ; P 17, 18 |
| H — Lecteur d'écran réel | **non vérifié** (aucun lecteur d'écran installé ; NVDA non installé par règle) |

## Tests JavaScript

`tests/web/catalog_logic.test.mjs` : état ↔ URL et valeurs hors domaine ; textes d'état, de changement et
d'historique ; navigation agrégé → détail et filtres de classification dans l'URL, la requête et les vues ;
version figée d'une vue enregistrée. `tests/web/nav.test.mjs` : entrée « Référentiel produits » dans Données.
