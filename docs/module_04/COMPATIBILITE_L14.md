# Module 04 — Rapport de compatibilité (L14)

Date : 26/12/2026. Ce rapport porte sur ce que deviennent les artefacts antérieurs à la consolidation
(L11-BIS à L14) une fois le code consolidé en place. Aucun artefact réel n'a été lu : les cas sont
reproduits par des tests sur des données synthétiques.

## 1. Artefacts antérieurs

| Artefact antérieur | Comportement après consolidation | Preuve |
|---|---|---|
| Modèle sérialisé avant L12 (sans attribut `zero_rule`) | Z1 ne s'applique pas, ni en validation ni en prévision (`getattr(model, "zero_rule", None)`) ; prévisions inchangées | `test_m04_l14_resilience.py::test_model_pickled_before_z1_is_unaffected` |
| `run.json` sans clé `zero_rule` | Fiche explicative : `zero_rule: null` ; aucune erreur | `test_explain_monitoring_on_a_pre_l13_run` |
| `pipeline.yaml` sans `forecasting.zero_rule` | Z1 **active** par défaut pour tout nouvel entraînement (D-M04-83). Désactivable par espace avec `forecasting.zero_rule: false` | `test_m04_l12_zero_rule.py`, test ci-dessus |
| Run sans dossier `journal/` (avant L13) | Suivi entièrement rejoué, semaines marquées `rejeu` ; fiche : 0 émission | `test_no_journal_directory_old_run`, `test_old_tracking_weeks_without_source_are_marked_replayed` |
| `tracking.json` calculé avant L13 (sans `sources`) | Lu tel quel par la fiche, avec le motif « suivi calculé avant M04-L13 » | `test_explain_monitoring_on_a_pre_l13_run` |
| Recalcul de ce `tracking.json` par le service | La clé du suivi porte désormais le nombre d'émissions (`\|j{n}`), ce qui provoque **un** recalcul à la première consultation. Coût : un rejeu par semaine suivie, en arrière-plan | code `service._data_key` |
| Journal endommagé (métadonnée tronquée, autre schéma, réels illisibles) | Émission comptée comme illisible (`journal_unreadable`), semaine rejouée ; l'émission saine reste suivie | `test_ml52_*`, `test_corrupted_actuals_counted_unreadable_other_issues_still_read` |
| Écriture interrompue (lignes sans métadonnées) ou fichiers temporaires restants | Pas d'émission : elle sera réécrite à la prochaine consultation ; les temporaires sont ignorés | `test_interrupted_write_*`, `test_leftover_temporary_files_are_ignored` |
| Échec d'écriture du journal (disque plein, droits) | La prévision est servie quand même ; motif dans le journal du serveur | code `service._journal_record` |
| Espace de démonstration de référence | Non journalisé (motif publié) | code |

## 2. Rien n'a changé dans les points suivants

- Formats publics :
  - `run.json` : clé `zero_rule` ajoutée, rien retiré ;
  - `tracking.json` : clés ajoutées (`sources`, `issued`, `journal_unreadable`, `undefined_weeks`,
    `not_evaluated`) ;
  - `explain` : section `monitoring` ajoutée.
- Routes HTTP : aucune ajoutée ni retirée.
- M02 : aucune protection modifiée (autorisation, CSRF, CSP, limites, quotas, isolation par organisation).
  La recette E2E vérifie que le suivi d'une autre organisation renvoie 404.
- M03 : contrat d'ingestion, versions, publication atomique et façades dépréciées inchangés.
- Le journal est écrit **dans le run** (`<run>/journal/`), pas dans la version de données : la règle
  « source de vérité = version pointée » de M03 est respectée.

## 3. Non-régression M01 à M03

Sur le SHA cité dans `RAPPORT_L14.md` §Tests :
- suite complète locale ;
- CI Linux 3.11 et Windows.

## 4. Réserves maintenues

- SEC-06 (charge réelle et streaming) et SEC-07 (HTTPS et domaine) : ouvertes, bloquantes pour toute
  exposition publique.
- ING-16 et ING-24 : partielles, inchangées.
- Aucune migration de données réelles n'a été faite ni n'est nécessaire : les nouveaux champs sont lus
  avec une valeur par défaut explicite.
