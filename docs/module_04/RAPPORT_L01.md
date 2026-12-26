# Module 04 — Rapport du lot L01 (cible et préparation scientifique)

Date : 24/12/2026. Branche `feature/module-04-data-science`, depuis `07e9eea` (L00 validé). Données
exclusivement synthétiques. Défauts traités : **ML-08** et **ML-10** (résolus).

## 1. Verdict

**L01 livré, en attente de validation.** La cible est préparée par une couche dédiée, distincte de
l'ingestion, utilisée par l'entraînement, l'évaluation, la production et l'inférence. Le masque
d'apprentissage et le masque d'évaluation sont séparés. La politique est publiée et vérifiée dans chaque run.

## 2. Règles de traitement (politique par défaut, D-M04-14)

| Statut M03 / situation | Appris | Évalué | Motif publié |
|---|---|---|---|
| observé, zéro réel (`explicit_zero`) | oui | oui | — |
| zéro imputé (`imputed`, option « zéro vente » à l'import) | oui | **non** | `zero_impute` |
| inconnu, jour ajouté au calendrier | non | non | `jour_inconnu` |
| fermé | non | non | `jour_ferme` |
| rupture (statut ou stock ≤ 0), même avec ventes observées | non | non | `rupture_demande_censuree` |
| invalide | non | non | `jour_invalide` |
| période déclarée non fiable (réglages) | non | non | `periode_non_fiable` |
| net négatif (cible nette) | non | non | `net_negatif` |
| série exclue par l'utilisateur | retirée (comptée : `excluded_series_rows`) | — | — |

- **Cible** : ventes observées brutes, explicitement « pas la demande » dans le rapport. Option `target.kind:
  net` = brutes − retours du jour (D-M04-15). Aucune reconstruction de la demande censurée.
- **Options des zéros imputés** : `imputed: train_only` (défaut), `admit` (comportement antérieur pour
  l'évaluation), `exclude`.
- **Chronologie** : une valeur non admissible devient NaN ; aucune ligne supprimée ni date décalée.
- **Prix** : provenance comptée (`observed`, `carried_forward`, `unknown` ; libellé `carried` corrigé en L02, ML-15) et nombre de jours appris sans prix connu.
  Aucun changement de caractéristiques (L04).
- **Configuration** : clé facultative `target` de `pipeline.yaml` ; absente = défaut ; clés et valeurs
  inconnues refusées. Aucune configuration existante réécrite.
- **Traçabilité** : `run.json` → `target` (politique, empreinte SHA-256, effectifs par motif et par période) ;
  `target_test` après évaluation ; `production_target` à la mise en production. Le test et la production sont
  refusés si la politique a changé depuis l'entraînement. L'inférence utilise la politique du run, avec un
  avertissement si la configuration diffère.
- **Données M03** : lues, jamais modifiées (empreintes vérifiées par test). La quarantaine n'est jamais lue.
- **Consentement d'entraînement, file, versions** : inchangés (aucun chemin modifié).

## 3. Métriques (ML-10) et JSON

- `MASE_coverage` : séries évaluées et exclues (`echelle_nulle`, `historique_insuffisant`, `sans_echelle`).
- `unavailable` : motif de chaque métrique indéfinie (`volume_reel_nul`, `aucune_observation_evaluable`,
  `aucune_serie_avec_echelle`, etc.).
- JSON des runs strict : `null`, jamais `NaN` ni `Infinity` (`src/utils/jsonsafe.py`, partagé avec le
  rapport de test). Les lecteurs (rapport, figures, tri) traitent `null` comme indisponible, jamais 0.
- GAIN-NA : cohérent (gain `None` si l'une des WAPE est indéfinie ; vérifié par test).

## 4. « Non évalué » au-delà de l'horizon évalué

Libellé « Non évalué » au-delà de J+H dans les prévisions, le tableau de bord, la fiche série, le
remplissage de fichier et l'avertissement d'API. Nouvelle colonne `evaluation` en fin d'export CSV. Les
prévisions existantes sont conservées.

## 5. Conséquences mesurées (sonde `tests/performance/probe_m04_l01_target.py`)

Entreprise longue du banc L00 (graine de développement, 10 séries). Hypothèse de la sonde : 352 jours absents
de l'export puis imputés à 0, dont 206 cachaient des ventes réelles. Population **commune** de test-dev :
863 lignes. Résultats : `benchmark/probe_l01_target.json`.

| Baseline | weekly_WAPE commune : imputés appris | imputés exclus | Biais : appris / exclus | Biais affiché par l'ancienne évaluation |
|---|---|---|---|---|
| naive | 0,259 | 0,221 | −15,8 % / −11,9 % | −11,8 % (907 lignes, zéros imputés compris) |
| seasonal_naive | 0,145 | 0,121 | −5,7 % / −1,8 % | −0,9 % |
| weekday_mean | 0,106 | 0,090 | −5,5 % / −1,2 % | −0,9 % |

- `admit` et `train_only` apprennent la même chose : sur la population commune, les scores sont identiques.
  La différence est dans **ce qui est mesuré** : l'ancienne évaluation comptait les zéros imputés comme
  vérité, ce qui **masquait** le biais vers le bas (−0,9 % affiché au lieu de −5,5 % sur les jours observés).
- Ces chiffres dépendent de l'hypothèse « une partie des jours imputés cachait des ventes ». Si les zéros
  imputés sont de vrais zéros, les exclure de l'apprentissage biaiserait à la hausse. Le défaut
  `train_only` reste donc fidèle à la déclaration de l'utilisateur. L'option `exclude` est disponible.
- Cible nette : 95 jours non admissibles (net négatif), dont 91 retours sans vente ; grandeur différente,
  non comparée à la brute.

## 6. Tests

| Commande | Résultat |
|---|---|
| `pytest tests/module04` au commit `3c71e6a` (avant correction) | 13 réussis, 13 xfail stricts (dont 7 nouveaux ML-08 / ML-10) |
| `pytest tests/module04 tests/unit` (après correction) | 339 réussis, 9 ignorés, 6 xfail ; 7 XPASS stricts attendus (défauts résolus → marqueurs retirés) ; 1 échec → corrigé |
| `pytest tests/integration tests/module03 tests/module04` (journal QA 224) | 1 127 réussis, 6 xfail, 1 échec → corrigé |
| `pytest tests/integration/test_fast_pages_flow.py` (après correction) | 2 réussis |
| Suite complète | CI de la PR #28 (voir l'état de la PR) |

Corrections pendant le lot (aucune assertion affaiblie) :

- `test_job_concurrency` : le faux jeu de données de test reçoit le nouveau champ `target_report`.
- `test_short_horizon_is_prefix` : l'avertissement garde son préfixe « Horizon 14 > 7 » ; « non évalué »
  y est ajouté.

## 7. Ressources

- Un job à la fois ; RAM libre 3,4 à 3,8 Go.
- Tests ciblés en local (le plus long : 13 min, intégration + M03 + M04) ; suite complète par la CI.
- Sonde : quelques secondes, baselines seulement. Le banc L00 n'a pas été relancé.
- Aucune dépendance ajoutée ; aucun processus laissé actif.

## 8. Risques et décisions du propriétaire

1. **Zéros imputés** : garder `train_only` par défaut (déclaration de l'utilisateur) ou passer à `exclude` ?
   La sonde montre le risque si la déclaration est fausse ; elle ne prouve pas qu'elle l'est.
2. **Évaluation** : les métriques des nouveaux runs ne sont plus calculées sur les zéros imputés. Les espaces
   importés avec « zéro vente » verront des effectifs d'évaluation plus faibles. Les anciens runs ne sont pas
   recalculés (D-M04-17).
3. **Demande censurée** : non reconstruite. Un éventuel modèle de demande exigera une hypothèse explicite et
   une validation (hors L01).
4. **Réserves maintenues** : SEC-06, SEC-07, ING-16, ING-24. Recette graphique non réalisée (facultative).
