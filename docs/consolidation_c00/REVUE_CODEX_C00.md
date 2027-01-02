# Revue Codex du lot C00

Codex a relu le code en lecture seule, sur un worktree séparé. Il n'a modifié aucun fichier et n'a pas exécuté `pytest`.
Ses avis étaient défavorables à la fusion **en l'état examiné**. Aucune passe n'a donné d'avis favorable.

## Passes

| N° | Commande | Code examiné | Résultat |
|---|---|---|---|
| 1 | `adversarial-review` | `02f81fd..d2a663f` | 7 constats |
| 2 | `review` | `02f81fd..2162744` | 8 constats |
| 3 | `adversarial-review` | `02f81fd..2162744` | 8 constats, dont 5 communs avec la passe 2 |
| 4 | `adversarial-review` | `2162744..f7591a6` | **aucun avis** : limite d'usage de Codex atteinte |
| 5 | `review` | `2162744..f7591a6` | **aucun avis** : même cause |

Ordre demandé : `review` puis `adversarial-review`. La passe 1 était seulement adverse ; l'ordre est respecté ensuite.

**Réserve** : les commits `a8e7cbf` à `9d400f4`, qui corrigent les passes 2 et 3, n'ont pas eu de relecture indépendante.
Pour la faire : `/codex:adversarial-review --base 2162744` sur la branche.

## Constats

Gravité : celle donnée par Codex. Chaque constat a été reproduit par un test en échec avant correction.

| N° | Passe | Gravité | Constat | Avis | Correctif | Test |
|---|---|---|---|---|---|---|
| 1 | 1 | critique | Une réaffectation simultanée rend un espace supprimé à une autre organisation | retenu | dossier vérifié dans la transaction | `test_reassignment_started_before…` |
| 2 | 1 | haute | Ventes lues pendant une activation ensuite annulée | retenu | lecture sous le verrou de publication | `test_inputs_are_read_while…` |
| 3 | 1 | haute | Un dépôt tardif empêche la restauration d'un espace | retenu | restes mis de côté | `test_late_upload_does_not_prevent…` |
| 4 | 1 | haute | Une réponse mélange deux modèles | retenu | modèle inclus dans la génération lue | `test_model_published_during_a_response…` |
| 5 | 1 | haute | Un entraînement publié peut être réécrit | retenu | publication immuable | `test_a_published_training_is_immutable` |
| 6 | 1 | moyenne | Identifiant de secours refusé par le journal | retenu | format compatible | `test_different_content…` |
| 7 | 1 | moyenne | Un nom long ne peut pas être recréé | retenu | longueur réservée au suffixe | `test_long_names…` |
| 8 | 2 | P1 | Modèle endommagé : l'espace devient illisible | retenu | `model_error` dans le résumé et les écrans | `test_damaged_model_still_lets…` |
| 9 | 2, 3 | critique | Espace créé, supprimé ou transféré pendant la sauvegarde | retenu | rattachements comparés avant et après | `test_space_moved…`, `test_space_created_or_deleted…` |
| 10 | 2, 3 | haute | Dossier illisible copié comme vide | retenu | parcours qui remonte les erreurs | `test_unreadable_folder…` |
| 11 | 2, 3 | haute | Réglage modifié entre le dernier contrôle et la bascule | retenu, portée réduite | même verrou | `test_settings_cannot_change_between…` |
| 12 | 2, 3 | haute | Sauvegarde à froid : emplacement non copié accepté | retenu | contrôle sur les dossiers copiés | `test_cold_backup_refuses…` |
| 13 | 2, 3 | haute | Fichier disparu pendant sa copie | retenu | copie retirée | `test_file_removed_during_its_own_copy…` |
| 14 | 2 | P2 | Fichiers protégés jamais effacés à la reprise | retenu | protection levée | `test_recovery_erases_read_only_files` |
| 15 | 2 | P3 | Jeu de secours : métadonnées du nouveau calcul | retenu | jeu enregistré relu | `test_fallback_identifier…` |
| 16 | 3 | haute | Manifeste incohérent accepté | retenu | contrôle des sections et des comptes | `test_manifest_that_no_longer_matches…` |
| 17 | 3 | haute | Journal des prévisions : quantités et intervalles de deux modèles | retenu | modèle fixé pour la requête | `test_issued_forecast_keeps_one_model…` |
| 18 | 3 | moyenne | Une création refusée efface un espace rattaché entre-temps | retenu | vérification dans une transaction | `test_failed_creation_never_erases…` |

**Précision sur le n° 11** : un changement survenu juste après la bascule produit le même état visible, et le jeu est
déjà annoncé périmé à sa première lecture. Le verrou couvre les ventes, l'inventaire et les réglages de stock. Il ne couvre
ni le calendrier ni la publication d'un modèle : pour eux, c'est cette annonce qui protège l'utilisateur.

**Sur le n° 12**, une partie n'est pas suivie à la lettre : quand `WORKSPACES_DIR` désigne une autre installation, la
sauvegarde n'est pas refusée. Elle l'inscrit dans son manifeste (`espaces_configures_ailleurs`).

## Défauts trouvés sans Codex

- Sauvegarde lancée hors du serveur : verrous différents, copie impossible sous Windows (recette transversale).
- Garde d'immutabilité trop large (test historique de la CI).
- Base d'identité occupée prise pour une base vide (relecture du diff par Claude Code).
