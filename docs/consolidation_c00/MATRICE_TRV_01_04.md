# Matrice TRV-01 à TRV-04

Tous les tests utilisent des données synthétiques. État au SHA `9d400f4`.

| Id | Exigence | Code | Test | État |
|---|---|---|---|---|
| TRV-01 | Calendrier, exclusion, période, Z1, réglage de modèle : jeu périmé, recalcul = nouveau jeu | `src/inventory/effective_config.py`, `recommend.py` | `test_setting_change_makes_the_set_stale…` | résolu |
| TRV-01 | Changement sans effet métier : même jeu | idem | `test_J_…`, `test_K_…` | résolu |
| TRV-01 | Ancien jeu ou configuration illisible : jamais « à jour » | idem | `test_L_…`, `test_M_…` | résolu |
| TRV-01 | Entrée modifiée pendant le calcul : rien n'est publié | `recommend._require_unchanged` | `test_N_…`, `test_N2_…`, `test_settings_cannot_change_between…` | résolu |
| TRV-01 | Écriture en échec : jeu précédent conservé | `recommend.compute` | `test_write_failure_keeps_the_previous_set` | résolu |
| TRV-01 | Une quantité change, sans niveau A forcé | — | `test_c00_trv01_quantity.py` | démontré (niveau B) |
| TRV-02 | Même modèle pour Prévisions, Stocks et Données | `src/models/published.py` | `test_unpublished_training_never_replaces…`, `test_latest_published_wins…` | résolu |
| TRV-02 | Modèle endommagé : refusé, espace toujours lisible | `service._run_or_error` | `test_damaged_published_model…`, `test_damaged_model_still_lets…` | résolu |
| TRV-02 | Un seul modèle par réponse et par émission journalisée | `service.get_run`, `stable_reads.py` | `test_model_published_during_a_response…`, `test_issued_forecast_keeps_one_model…` | résolu |
| TRV-02 | Entraînement publié jamais réécrit | `train.fit_production` | `test_a_published_training_is_immutable` | résolu |
| TRV-03 | Deux organisations, même nom : aucune trace | `store.py`, `auth.py` | `test_deleted_space_never_reappears…` | résolu |
| TRV-03 | Suppression et audit indissociables | `auth.release_workspace_binding` | `test_audit_failure_deletes_nothing` | résolu |
| TRV-03 | Arrêt brutal : reprise prouvée par l'audit | `store.purge_leftovers` | `test_stop_before_the_decision…`, `test_stop_after_the_decision…` | résolu |
| TRV-03 | Réaffectation, dépôt ou création simultanés | `auth.assign_workspace`, `auth.if_unbound` | `test_reassignment_started_before…`, `test_late_upload…`, `test_failed_creation_never_erases…` | résolu |
| TRV-03 | Orphelins anciens : diagnostic en lecture seule | `src/security/orphans.py` | `test_diagnostic_is_read_only…` | résolu (aucune correction d'office) |
| TRV-04 | Tout l'état durable restauré à l'identique, vues comprises | `src/workspace/backup.py` | `test_everything_durable_is_restored_identically` | résolu |
| TRV-04 | Omission annoncée, dossier illisible refusé | idem | `test_what_is_left_out_is_declared`, `test_unreadable_folder…` | résolu |
| TRV-04 | Serveur en marche, espace transféré pendant la copie | idem | `test_backup_from_another_program…`, `test_space_moved…` | résolu |
| TRV-04 | Interruption ou manifeste altéré : jamais accepté | idem | `test_interruption_never_looks…`, `test_manifest_that_no_longer_matches…` | résolu |
| TRV-04 | Sauvegarde à froid : emplacement non copié refusé | `scripts/maintenance/cold_backup.py` | `test_cold_backup_refuses…` | résolu |
| Tous | Parcours complet, écran compris | — | `tests/e2e/recette_c00.py` | 24/24 |
