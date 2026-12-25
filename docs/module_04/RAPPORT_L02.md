# Module 04 — Rapport du lot L02 (protocole temporel et scénario d'information)

Date : 25/12/2026. Branche `feature/module-04-data-science`, depuis `7dbff8a` (L01 validé avec réserves).
Données exclusivement synthétiques. Commits : `7f8ff1d` (tests avant correction), `168855a` (consolidation
L01), `664ee1f` (protocole et scénario), puis ce rapport.

## 1. Verdict

**L02 livré, en attente de validation — GO conditionnel.** ML-02 résolu ; ML-13, ML-14, ML-15 (constats de la
consolidation L01) résolus ; **ML-01 partiellement résolu** : le protocole est en place et contrôlé, mais les
réglages hérités décidés sur le test ne sont pas re-décidés (pas de réglage lourd en L02, D-M04-23) ; ils
restent ouverts pour L06 et L07. Critères de publication gelés (§6).

## 2. Défauts traités

| Id | État | Preuve |
|---|---|---|
| ML-02 | **résolu** | 3 tests xfail stricts au commit `7f8ff1d` (promotions réelles lues, prix futurs transmis, promotion réelle passée pour planifiée), réussis ensuite |
| ML-13 | **résolu** | 2 tests xfail stricts au `7f8ff1d` : retour vide ou négatif compté comme 0 en cible nette |
| ML-14 | **résolu** | 2 tests xfail stricts au `7f8ff1d` : politique altérée ou de version inconnue acceptée |
| ML-15 | **résolu** (nouveau, P3) | concordance M03 : `carried_forward` publié, `carried` attendu ; observé avant correction : 490 jours « appris sans prix connu » publiés pour 4 réels (rapport seul, entrées du modèle inchangées) |
| ML-01 | **partiel** | volet protocole résolu ; `test_no_inherited_setting_decided_on_test` reste xfail strict (marge 0,25, `SCALING`, `calendar_events` décidés sur le test ; paramètres LightGBM sur Favorita) |
| ML-06 | partiel | quantiles étalonnés sur un bloc distinct de la sélection ; couverture au test : L09 |

## 3. Consolidation L01 (partie A)

- **Défaut `imputed: exclude`** pour tout nouvel entraînement sans politique écrite ; `train_only` ou `admit`
  seulement sur choix écrit. Aucun zéro imputé n'est une vérité d'évaluation (D-M04-18).
- **Runs existants** : politique enregistrée relue telle quelle (v1 L01 comprise, empreinte inchangée) ; run
  antérieur à L01 relu avec le masque d'apprentissage de son entraînement, sans politique attribuée
  (`target_test_policy_source: anterieure_L01`). Évaluation et production relisent les données avec la
  politique du run ; le refus compare la demande de la configuration, pas le défaut du moteur (D-M04-19).
- **`carried` / `carried_forward`** : valeurs du contrat M03 reconnues (ML-15). La configuration d'un espace
  déclare `price` reporté dès que la colonne existe (M03, vérifié) ; le moteur traite désormais le prix comme
  reporté dans tous les cas (D-M04-21).
- **Retours** : en cible nette, retour vide (jour vendu) → `retours_inconnus`, retour négatif →
  `retours_invalides`, jour ni appris ni évalué ; `target.scope` déclare que ce n'est pas une évaluation
  exhaustive des ventes nettes. En cible brute, les retours n'interviennent pas (testé).
- **Empreinte** : `policy_of_run` vérifie version connue, document et SHA-256 ; toute altération est refusée.

## 4. Protocole retenu (D-M04-22)

```
train ──────────┤ validation : SÉLECTION (2/3 des origines) │ ÉTALONNAGE (dernier tiers) ├── test scellé
apprentissage, arrêt       choix du modèle                    quantiles du modèle retenu      évalué une fois
anticipé sur la fin du train
```

- Découpage chronologique ; origines `rolling_origins` (pas fixe), coupées par position : aucun tirage de dates.
- < 2 origines de validation : `ProtocolError`, modèle **non évalué** ; < 3 : étalonnage en abstention
  (fourchettes non publiées plutôt qu'étalonnées sur les prévisions de sélection).
- Ré-entraînement final des candidats sur train + validation, documenté dans `run.json` (`protocol`).
- Le test n'est chargé qu'à l'évaluation ; `check_disjoint` vérifie qu'aucune origine de test ne précède la
  fin de la validation.
- `run.json` publie `protocol` (blocs, horizon, pas, fenêtre interne, scénario, ré-entraînement, empreinte,
  `settings_provenance`) et `availability` (effectifs du scénario).

## 5. Scénario d'information (D-M04-21) et preuves anti-fuite

`src/forecasting/availability.py`, utilisé par le backtest **et** l'inférence : calendrier connu ; prix et
`carried_forward` = dernière valeur connue à l'origine (inconnue si aucune : laissée vide et comptée) ;
promotions = plan dont `known_since` ≤ origine, sinon 0 déclaré ; stocks et observations futures jamais
transmis. Scénarios `sans_plan` (défaut : validation, sélection, test), `plan`, `oracle` (mesure seulement).

| Exigence | Test (`tests/module04/test_m04_l02_protocol.py`) |
|---|---|
| ventes après l'origine modifiées → prévisions identiques | `test_future_sales_never_seen` |
| promotions réelles futures modifiées, sans plan → identiques | `test_future_real_promotions_ignored_without_plan` |
| prix futurs observés modifiés → identiques | `test_future_observed_prices_not_transmitted`, `test_future_prices_perturbation_invariant` |
| plan disponible à l'origine pris en compte ; connu après, ignoré ; sans date, refusé | `test_plan_available_at_origin_is_used`, `test_plan_known_after_origin_is_ignored`, `test_plan_without_availability_date_refused`, `test_real_plan_changes_gbm_predictions` |
| test négatif (le garde-fou détecte une fuite réelle) | `test_negative_oracle_leak_is_detected` ; `test_history_after_origin_refused` |
| parité validation / production, avec et sans plan | `test_backtest_inference_parity[False/True]` |
| aucune donnée de sélection ou d'étalonnage dans le test | `test_final_test_disjoint_from_validation`, `test_check_disjoint_guard` |
| test jamais chargé à l'entraînement | `test_training_never_loads_test` |
| jeu final inaccessible aux scripts de développement | `test_final_seeds_unreachable_from_dev_scripts` (tous `tests/performance/*.py`) |
| reproductibilité du découpage et des prévisions | `test_split_origins_blocks`, `test_protocol_fingerprint_reproducible`, `test_backtest_is_reproducible`, `test_gbm_fit_reproducible` |
| historiques courts, horizons longs | `test_too_short_history_not_evaluated`, `test_short_validation_abstains_from_calibration`, `test_too_short_validation_refused`, `test_long_horizon_windows_stay_in_period` |
| ML-01/ML-02 reproduits avant correction | xfail stricts au commit `7f8ff1d` |

Modèles enregistrés avant L02 : le modèle global garde la règle de prix de son entraînement
(`test_legacy_gbm_keeps_its_carried_rule`).

## 6. Critères scientifiques gelés

`PLAN_VALIDATION.md` §4 (9 critères), §4.1 et §4.2, gelés le 25/12/2026 (D-M04-24) : population commune
(intersection des masques d'évaluation de tous les moteurs comparés), agrégation graine par graine puis
moyenne, vérification séparée « long » / « court », effectifs minimaux (4 origines, 28 lignes, 4 semaines ;
200 lignes pour la couverture), métrique indéfinie au volume nul = `null` (jamais d'epsilon), non vérifiable =
non satisfait, inapplicabilités déclarées d'avance, référence L00 rejouée (`3b1f1b7`) à cible, horizon et
scénario sans plan identiques, repli valable seulement s'il est choisi par la règle sur la validation,
intervalles jugés aussi par la pinball. Le jeu final reste scellé jusqu'à L11 et ne prouve pas à lui seul la
généralisation à des entreprises réelles.

## 7. Mesures (sonde `tests/performance/probe_m04_l02_scenario.py`, graine de développement)

Fichier : `docs/module_04/benchmark/probe_l02_scenario.json` ; journal QA 227 ; 234 s, pic RSS 332 Mio.
weekly_WAPE ; « test-dev » = test de la graine de développement (déjà lu en L00 : suivi, aucune décision).

| Entreprise | Mesure | LightGBM sans plan | LightGBM oracle | LightGBM plan exact connu à l'origine |
|---|---|---|---|---|
| long | test-dev global | 0,0859 (biais −1,2 %) | 0,0835 | 0,0835 (= oracle) |
| long | jours de promotion (0,8 % des lignes) | WAPE 0,509, biais −51 % | 0,244, biais −21 % | — |
| court | test-dev global | 0,1152 (biais +6,3 %) | 0,1168 | 0,1168 (= oracle) |
| court | jours de promotion (2,0 %) | WAPE 0,430, biais −43 % | 0,210, biais +0,2 % | — |

Sélection, règle du moteur inchangée (marge de référence 0,25) :

| Entreprise | Avant L02 (oracle, toutes origines) | Après L02 (sans plan, bloc de sélection) | Test-dev du retenu (sans plan) |
|---|---|---|---|
| long (13 origines : 9 + 4) | lightgbm | lightgbm | 0,0859 |
| court (4 origines : 3 + 1) | lightgbm (ETS +22 %, sous la marge) | **ets** (+32 %, au-delà de la marge) | 0,0983 (lightgbm : 0,1152) |

Lecture : sans plan, l'écart se concentre sur les jours de promotion (prévisions trop basses de 40 à 50 %) ;
il pèse peu au global car ces jours sont rares dans ce jeu. Le changement de sélection sur « court » résulte
du scénario et du bloc de sélection ensemble : il n'est pas attribué à l'un des deux, et il ne règle pas
ML-12 (marge inchangée). Reproductibilité observée : empreinte du protocole identique, LightGBM réappris →
prévisions identiques au bit près, plan exact = oracle au bit près. Modèles sans variable planifiable :
prévisions identiques dans les deux scénarios (contrôlé sur `naive`).

## 8. Tests

- Local (Windows, Python 3.14.1, venv unique), worktree `module03-dev` :
  - `tests/unit tests/integration tests/module03 tests/module04` sur l'état de `664ee1f` avant alignement de 5
    tests (journal 226) : 1 506 réussis, 9 ignorés, 7 xfail, **5 échecs**, tous dus à des changements voulus
    (prix jamais pris d'un plan ni du futur réel ; source des quantiles ; abstention hebdomadaire sur le petit
    jeu de test). Tests alignés, aucune exigence abaissée : les assertions « stock conseillé » s'exécutent avec
    une table hebdomadaire injectée, et l'abstention est testée à part.
  - Fichiers concernés + `tests/module04` après alignement : 123 réussis, 7 xfail, 0 échec.
  - `tests/module04` : 88 réussis, 7 xfail (ML-01, ML-03 ×2, ML-04, ML-05 ×2, ML-07).
  - `flake8 --select=E9,F63,F7,F82` : 0.
- Suite complète : déléguée à la CI (PR #28) ; résultat cité dans la description de la PR.

## 9. Risques et réserves

- **ML-01 ouvert** (réglages hérités) : les performances restent optimistes tant que marge, `SCALING`,
  calendrier et paramètres ne sont pas re-décidés sur la validation (L06, L07).
- **Abstention des fourchettes sur petits espaces** : le bloc d'étalonnage est plus petit que l'ancienne
  validation entière ; avec peu de séries ou une validation courte, les quantiles hebdomadaires (≥ 30 cas)
  ne sont pas publiés et le stock conseillé disparaît (« court » : 1 origine d'étalonnage). Choix voulu
  (pas d'étalonnage sur les prévisions de sélection) ; amélioration possible en L09 (ML-06).
- **Changement de comportement** : un prix saisi dans un plan n'est plus utilisé (déjà le cas dans les espaces,
  où `price` est reporté) ; les métriques de test des nouveaux runs sont « sans plan » (`information_scenario`),
  donc non comparables aux rapports antérieurs, qui restent marqués oracle.
- Modèle global : apprentissage avec les promotions réelles de la période d'apprentissage (effet d'un plan
  appris), prévision sans plan → biais sur les jours de promotion non planifiés, mesuré et publié.
- Mesures sur une seule graine de développement ; le jeu final reste scellé.
- Recette graphique manuelle : non réalisée (facultative).

L03 non commencé ; aucune fusion ; aucun déploiement.
