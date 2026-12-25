# Module 04 — Protocole de la validation finale (L11), préparé en L10

Statut : **préparé, non exécuté.** Le jeu final n'a été ni ouvert, ni généré, ni évalué. L11 n'est pas
autorisé. Ce document fixe, avant toute ouverture, comment L11 sera conduit. Les critères et leurs règles de
calcul sont ceux de `PLAN_VALIDATION.md` §4, gelés le 25/12/2026 (D-M04-24) ; rien ici ne les modifie.

## 1. Décisions du propriétaire (25/12/2026, autorisation L10)

- Le critère « 95 % » désigne l'intervalle central P2,5-P97,5. Le P95 unilatéral reste une information distincte.
- Aucun seuil scientifique gelé n'est modifié.
- Le changement de tranches de L09, fait après consultation du test-dev, est un écart au protocole. Les résultats
  concernés sont exploratoires.
- La méthode d'incertitude actuelle (multiplicative corrigée) est la candidate pour L11. Elle n'est pas optimisée
  davantage sur le test-dev.
- Toute abstention reste explicite et compte comme critère non satisfait lorsque le plan de validation l'exige.

## 2. Ce qui est comparé

| Moteur | Code | Configuration | Test |
|---|---|---|---|
| M04 | SHA du dépôt au lancement (arbre propre exigé) | `configs/pipeline.yaml` livrée, découpage `plan_splits` | `evaluate_test` du pipeline : scénario sans plan |
| L00 | `3b1f1b7`, extrait par `git archive` (empreinte publiée) | `configs/pipeline.yaml` de L00 | modèle retenu par la sélection de L00, test rejoué sans plan (`ProductionDefaults` de L00) |
| Baselines | `naive`, `seasonal_naive`, `weekday_mean` du pipeline M04 | idem M04 | idem M04 |

Données : `m04_synth.company(s)` pour chacune des 5 graines finales, entreprises « long » (730 jours) et
« court » (160 jours, 4 profils). Les deux moteurs reçoivent les mêmes fichiers train / validation / test : la vue
moteur, où les jours de rupture sont rendus inconnus.

Apprentissage : M04 est entraîné deux fois sur les mêmes données, avec les graines d'apprentissage 42 et 7
(critère 6) ; L00 une fois, avec sa graine 42.

## 3. Runner

`tests/validation/runner_m04_l11.py`. Un sous-processus à la fois, avec un garde-fou mémoire (2 Gio libres au
minimum). Le runner publie un JSON strict comprenant :

- le SHA, l'empreinte de l'archive L00 et les versions ;
- les résultats par entreprise et par graine (effectifs, abstentions, métriques par moteur et par profil, stabilité,
  horizons, scénario, temps et pic RSS) ;
- le verdict automatique de chaque critère, entreprise par entreprise.

Essai autorisé avant L11 : `--jeu dev` uniquement, sur les entreprises de développement des bancs L06-L09. Le
résultat est publié dans `benchmark/l11_runner_essai_dev.json`, sous l'étiquette « essai technique, aucune
conclusion ».

### Verrous du jeu final

1. Le runner ne contient ni ne calcule les graines finales. Il les demande à `m04_synth.sealed_seeds`, qui refuse
   en l'absence d'une référence d'autorisation (`--autorisation`) et de `HORIZON_M04_L11_AUTORISE=1`.
2. Le runner refuse un arbre de travail modifié (`src`, `configs`, runner, générateur) : le SHA doit reproduire le
   calcul.
3. Avant toute génération, il écrit le sceau `benchmark/l11_ouverture.json` (date, autorisation, SHA, commande).
   **Si le sceau existe, le runner refuse.** Aucun rejeu du jeu final.
4. Tests : `tests/module04/test_m04_l10_runner.py` vérifie le refus sans autorisation sans aucune génération, le
   refus après ouverture, et l'absence des graines dans le runner.

## 4. Application des règles gelées (arbitrages du propriétaire, 25/12/2026, avant ouverture)

Les règles du §4.2 ne tranchaient pas certains détails d'application. Le propriétaire les a arbitrés dans son
message « Mission M04-L11 » du 25/12/2026, **avant l'ouverture du jeu final** (D-M04-79). Le runner les applique
comme ci-dessous ; les tests `tests/module04/test_m04_l10_runner.py` (`test_arbitration_*`) les vérifient sur des
résultats fabriqués à la main.

| # | Point | Arbitrage | Application dans le runner |
|---|---|---|---|
| a | Métrique d'entreprise | Validé | Moyenne des 5 graines de la métrique calculée graine par graine ; aucune graine défavorable exclue (valeurs individuelles publiées, `seeds_weekly_WAPE`). Une métrique requise indisponible sur une graine rend le critère non satisfait (statut « non vérifiable », compté comme non satisfait au verdict). |
| b | Population commune et abstentions | Validé avec renforcement | Les erreurs sont comparées sur la population commune (série × origine × h ≤ 7, vérité connue, prévue par tous les moteurs). La **couverture** de chaque moteur est publiée à part (`coverage` : lignes admissibles, prévues, part). Toute **abstention supplémentaire de M04** sur une ligne admissible prévue par L00 (prévision absente ou ligne manquante) rend le critère 1 non satisfait pour l'entreprise ; elle n'est **jamais** remplacée par zéro ni par une pénalité numérique. Même règle **par profil** pour le critère 2 (`extra_abstentions_vs_l00` du profil). |
| c | Critère 2, repli | Validé avec précision | M04 sélectionne au niveau global. Le repli ne compte pour un profil que si la baseline retenue par la règle de sélection sur la **validation** (graine d'apprentissage 42, celle des métriques) est, pour **chaque** graine de données, la meilleure baseline de ce profil sur la population commune. Une baseline retenue globalement ne satisfait donc pas d'office C2 pour chaque profil. Aucune sélection rétrospective. |
| d | Critère 5 | Validé | Intervalles **centraux** ; 95 % = P2,5-P97,5. Couverture sur l'union des lignes des 5 graines, population commune, au jour, au moins 200 lignes ; un niveau en abstention rend le critère non satisfait. Pinball moyenne des niveaux 0,1, 0,5 et 0,9, M04 ≤ L00 sur les mêmes lignes. Largeurs publiées pour les deux moteurs. |
| e | Critère 6 | Validé | m₄₂ et m₇ = weekly_WAPE moyenne des graines, sur la population commune aux deux entraînements ; écart = \|m₄₂ − m₇\| / min (formule gelée), maximum entre entreprises. Les écarts **par graine** sont publiés en plus (`seed_gaps`). |
| f | Critère 7 | Validé | Seuils pré-enregistrés inchangés : temps M04 (`run_training` + `evaluate_test`, entreprise longue, moyenne des graines) ≤ 2 × 254,3 s (`reference_l00.json`, même machine). Le temps de L00 rejoué sur les mêmes données est publié pour juger la comparabilité (`l00_replay_seconds`). Pic RSS mesuré sur **tout l'arbre** du sous-processus (lanceur du venv, interpréteur, éventuels processus ETS) : la plus prudente de trois mesures (pic propre de l'interpréteur, pic de la somme instantanée, somme des pics propres), ≤ 1 024 Mio ; une mesure indisponible rend le critère non vérifiable. |
| g | Critère 4 | Validé | Chaque horizon 7, 14, 28 et 90 de chaque run M04 doit porter une **mesure effectivement calculée** (tranches « évaluées » avec effectif > 0, WAPE finie et au moins une origine) ou le statut « non évalué » avec un motif. Un statut « évalué » sans chiffres échoue (`horizon_proof`). |
| h | Critère 8 | Validé | `run.json` → `protocol.information_scenario` et `metrics_test.json` → `information_scenario` valent `sans_plan` pour chaque run : aucun plan, aucune information future. |
| i | Critère 9 | Validé | Preuve `<sha>:<run-id>:success` de la CI Linux et Windows (suite complète, dont les tests de sécurité M02) sur le **SHA exact exécuté** : un SHA différent ou abrégé à moins de 7 caractères rend le critère non vérifiable, une conclusion autre que `success` le rend non satisfait. |

Preuves conservées en cas d'interruption : après chaque graine, `partiel.json` (état complet, lignes d'intervalles
comprises) dans le dossier de travail et `l11_validation_finale.partiel.json` à côté du résultat ; le sceau
d'ouverture n'est jamais supprimé ; aucune reprise automatique. Une analyse impossible est publiée « non mesurée »
avec son motif, jamais écartée. La référence L00 est vérifiée : commit complet `3b1f1b7…` et empreinte de l'archive.

Aucun moteur n'est réglé, aucun repli n'est choisi et aucun seuil n'est fixé après lecture du jeu final. Aucune
graine ni aucun profil n'est retiré.

## 5. Politique en cas d'échec

- Un critère échoué est publié comme échoué, avec ses chiffres, par entreprise. Aucun seuil n'est assoupli et aucun
  critère n'est requalifié a posteriori.
- Le jeu final n'est jamais rejoué pour obtenir un meilleur résultat (sceau d'ouverture unique). Une correction
  éventuelle du moteur après L11 exigerait un nouveau jeu final (graines nouvelles, décision datée), jamais la
  réutilisation de celui-ci.
- Le rapport L11 dira que le jeu final est synthétique : le réussir ne prouve pas, à lui seul, la généralisation à
  des entreprises réelles.

## 6. Commande prévue (L11, après autorisation)

```powershell
$env:HORIZON_M04_L11_AUTORISE = "1"
& $PY -X utf8 tests/validation/runner_m04_l11.py --jeu final --autorisation "<référence de l'autorisation>" `
    --work "$env:TEMP\horizon-qa-l11" --out docs/module_04/benchmark/l11_validation_finale.json `
    --ci-evidence "<sha>:<run-id>:success"
```

Durée estimée, d'après l'essai sur le développement : voir `RAPPORT_L10.md` §6.
