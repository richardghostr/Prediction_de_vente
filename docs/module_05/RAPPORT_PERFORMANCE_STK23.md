# STK-23 — Performance et mémoire du calcul des recommandations (M05-L10-BIS, 28/12/2026)

Statut : **amélioré, objectifs partiellement atteints** (cible intermédiaire atteinte pour un second calcul
compatible, pas pour un premier calcul ; cible ambitieuse non atteinte). Aucune méthode statistique modifiée ;
équivalence démontrée sur le document publié complet à 100, 500 et 1 000 références.

## 1. Protocole

- Banc : `tests/performance/equivalence_m05_l10bis.py --ref <arbre b783bb3> --paliers 100,500,1000 --save`,
  données synthétiques du banc L10 (graine 20261229), un espace par palier, **trois processus par palier** :
  référence `b783bb3` (worktree détaché), code optimisé sans cache, code optimisé avec cache. Les jeux publiés sont
  supprimés avant chaque calcul (`--fresh`) : chaque mesure est un vrai calcul, jamais une relecture.
- Mesures par processus : durée murale de `compute`, pic de mémoire physique (PeakWorkingSetSize), pic de mémoire
  privée (PeakPagefileUsage), durée de chaque étape (`etapes_s`). Diagnostic par étape (CPU, E/S, mémoire retenue) :
  `tests/performance/diag_m05_l10bis_perf.py` → `benchmark/l10bis/diagnostic_etapes_1000.json`.
- Machine : Windows 11, Python 3.14, ≈ 16 Gio (3,1 Gio libres au départ), un calcul à la fois.
- Résultats bruts : `benchmark/l10bis/equivalence_performance.json`.

## 2. Diagnostic (code L10, 1 000 références)

| Constat | Mesure |
|---|---|
| Étape dominante | `reconstitution_m04` : 44,8 s sur 91,5 s ; pic de mémoire atteint pendant cette étape |
| Pic de mémoire physique | 1 873 Mio ; 890 Mio encore retenus après la reconstitution |
| Sous-processus | aucun : un seul processus, CPU ≈ durée murale (calcul monofil) |
| E/S | 60 Mio lus, 0 écrit pendant le calcul (hors publication) ; espace de 217,8 Mio |
| Points chauds (profil) | `baselines.predict` (historique entier relu et clé recalculée pour chaque k), sélection hebdomadaire `select`/`_weekly_wape` recalculée à chaque origine, jointure d'étalonnage série par série, filtre quadratique `_days` à la publication |
| Chaîne de décision | `chaine_decision` ≈ 26 s (`history_flags`, `regime_change`, `profile_series`, `position.project`, `rules.periodic`, `constraints.propose`) : **non optimisée** (méthode statistique, risque d'écart au dernier bit) |

Complexité observée : linéaire en nombre de références (100 → 1 000 : × 8,8 en temps, × 6,7 en mémoire) ; la
reconstitution est en O(séries × origines × horizon) ; la profondeur d'historique n'agit que sur les modèles de
référence (fenêtre désormais bornée) ; le nombre de magasins et de commandes ouvertes agit sur la chaîne de décision
seulement (non dominant au banc).

## 3. Optimisations (commit `e83ac2e`, aucune méthode statistique changée)

| Optimisation | Où | Garantie |
|---|---|---|
| Historique restreint à la fenêtre des jours visés et clé calculée une fois pour tous les k | `baselines._week_lookup` | test `test_week_lookup_equals_full_history_indexing` |
| Reconstitution par blocs de 12 origines, colonnes réduites, chaînes partagées | `backcast._candidate`, `_shared` | `test_candidate_by_blocks_equals_single_call`, `test_shared_strings_keep_values_and_types` |
| Sélection à un seul candidat : sommes hebdomadaires précalculées, fenêtre par `searchsorted` | `backcast._SingleSelect` | `test_single_select_equals_select` (dont vérité nulle, refus multi-candidats) |
| Jointure d'étalonnage unique (tri stable) | `recommend._calibration_rows` | `test_calibration_rows_equal_per_series_join` |
| Index par projection à la publication | `recommend._days` | `test_projection_days_index_equals_filter` |
| **Cache de la reconstitution M04** | `src/inventory/recon_cache.py` | §4 |

## 4. Cache de la reconstitution (dépendances couvertes)

Clé = organisation, espace, version des données, `run_id`, version des données du run, modèle retenu, empreinte de
`pipeline.yaml` (configuration, politique de cible, cadence de réentraînement), empreinte de `settings.yaml`
(calendrier d'activité, exclusions, périodes peu fiables), procédure (candidats, horizon, cadence), origine,
`H_CAL`, versions du moteur et de la reconstitution, **empreinte du code source** (backcast, backtest, baselines,
base, zero_rule, fallback, calendar, availability, recommend, recon_cache) et **empreinte du panneau de ventes lu**
(valeurs, types, prix, promotions, statut des jours). Unités : portées par le run (`series_units`), donc par
`run_id`.

- Relu seulement si la clé est identique ; sinon recalculé et motif publié (`cache_reconstitution` :
  `absent`, `cle_differente` + composantes modifiées, `donnees_alterees` contrôlé par SHA-256, `index_illisible`,
  `donnees_illisibles`). Aucun pickle ; écriture atomique (données puis index).
- Aucune donnée postérieure à l'origine : la clé contient l'origine et le panneau lu à l'origine.
- Le stock courant, les commandes et les réglages de stock **ne font pas partie** de la reconstitution (ils sont lus
  après) : un nouveau relevé réutilise le cache et produit un nouveau jeu (test bout en bout).
- Aucun réentraînement ni calcul à l'ouverture d'une page ; aucun modèle substitué (modèle retenu dans la clé).
- Taille : 63 Mo à 1 000 références (`inventory/cache/`, un seul jeu, remplacé).

Tests : `test_cache_roundtrip_is_exact`, `test_cache_is_invalidated_by_each_dependency` (paramétré par
dépendance), `test_cache_invalidated_by_settings_or_config_file_and_detects_tampering`,
`test_cache_key_covers_code_and_panel_columns`, `test_compute_reuses_reconstitution_only_when_identical`
(second calcul, nouveau relevé, calendrier modifié), `test_cancel_after_cached_reconstitution_is_a_clean_cancel`.

## 5. Résultats avant / après (document publié complet comparé, hors champs volatils)

| Palier | Référence `b783bb3` | Optimisé, premier calcul | Optimisé, second calcul compatible | Différences |
|---|---|---|---|---|
| 100 | 10,35 s / 277,8 Mio | 7,59 s / 200,7 Mio | 4,24 s / 154,4 Mio | 0 |
| 500 | 42,58 s / 1 077,8 Mio | 29,69 s / 683,8 Mio | 18,43 s / 468,6 Mio | 0 |
| 1 000 | 91,51 s / 1 873,3 Mio | **58,82 s / 1 100,9 Mio** | **39,56 s / 851,6 Mio** | 0 |

Mémoire = pic de mémoire physique ; pic privé à 1 000 : 2 212 → 1 456 → 1 187 Mio. Niveaux : 100 → A 65 / B 33 /
C 2 ; 500 → A 0 / B 35 / C 465 ; 1 000 → A 0 / B 69 / C 931 (STK-22). Empreinte de décision à 1 000 identique dans
les trois exécutions (`475de778b88a6eb0`). Comparés : niveaux, quantités, projections, calendriers,
avertissements, motifs, contraintes, décisions, unités, coûts, indicateurs, empreintes ; exclus seulement
`computed_at`, `duration_s`, `etapes_s`, `computed_by`, `cache_reconstitution`.

Étapes à 1 000 (s) : reconstitution 44,8 → 16,7 → 0,4 ; publication 4,2 → 0,8 ; émission 2,0 → 1,2 → 0 ; chaîne de
décision 25,9 → 25,9 → 26,1 (inchangée, désormais dominante).

| Cible | Premier calcul | Second calcul compatible |
|---|---|---|
| Ambitieuse ≤ 20 s et ≤ 500 Mio | non atteinte | non atteinte (39,6 s ; 852 Mio) |
| Intermédiaire ≤ 40 s et ≤ 900 Mio | non atteinte (58,8 s ; 1 101 Mio) | **atteinte** (39,6 s ; 852 Mio) |

## 6. Scénarios d'usage (1 000 références)

| Scénario | Comportement | Temps |
|---|---|---|
| Premier calcul | reconstitution calculée, cache écrit | 58,8 s |
| Second calcul compatible | cache relu | 39,6 s |
| Modification du stock courant (nouveau relevé) | cache relu, nouveau jeu | ≈ 39,6 s |
| Modification d'une série (ventes) | empreinte du panneau → recalcul | ≈ 58,8 s |
| Nouvelle version des prévisions (run) | `run_id` → recalcul | ≈ 58,8 s |
| Modification du calendrier | `settings_sha256` → recalcul | ≈ 58,8 s |
| Interruption (redémarrage du service) | tâche « interrompue » à la lecture suivante, jeu précédent consultable, relance possible | — (`test_m05_l10_journal.py::test_background_job_failure_is_published_and_interruption_detected`) |
| Annulation | `calcul_annule` entre deux étapes, rien publié (`test_background_job_progress_double_click_cancel_and_keeps_previous`) ; échec de l'écriture concurrente de l'état corrigé en L10-BIS (STK-24) | — |
| Application pendant le calcul | calcul en tâche de fond, pages servies ; recette HTTP (double clic = même tâche, progression réelle) | — |

Temps marqués « ≈ » : déduits des étapes mesurées (même chemin de code), non chronométrés séparément.

## 7. Paliers supérieurs

- **2 500** : non lancé. Estimation linéaire (pente mesurée 500 → 1 000) : premier calcul ≈ 150 s et pic
  ≈ 2,3 Gio (code optimisé) ; la comparaison avec la référence exigerait ≈ 4,7 Gio pour le processus de référence,
  pour ≈ 3 à 4 Gio libres. Refusé par le garde-fou (aucune équivalence possible sans la référence).
- **10 000** : refusé (estimation ≈ 9 Gio, au-delà de la RAM disponible).

## 8. Limites et suite

La chaîne de décision (≈ 26 s à 1 000) est désormais le poste dominant ; elle porte la méthode statistique et n'est
optimisable qu'avec une démonstration d'équivalence au dernier bit, dans un lot distinct. Le premier calcul reste
au-dessus de la cible intermédiaire. STK-23 reste **ouvert (P2), amélioré**.
