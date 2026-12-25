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

## 4. Application des règles gelées (précisions à valider par le propriétaire avant L11)

Les règles du §4.2 ne tranchent pas certains détails d'application. Le runner les applique comme ci-dessous ; une
modification exige une décision datée avant L11.

| # | Point | Application dans le runner |
|---|---|---|
| a | Métrique d'entreprise | Moyenne des 5 graines de la métrique calculée graine par graine. Une seule graine non vérifiable (effectif minimal, volume nul) rend la métrique de l'entreprise non vérifiable, donc le critère non satisfait. |
| b | Population commune | Lignes (série × origine × h ≤ 7) à vérité connue **et** prévues par tous les moteurs comparés. Les abstentions de chaque moteur sur les lignes à vérité connue sont publiées (`abstentions`). **Question ouverte** : faut-il qu'une abstention de M04 sur une ligne prévue par L00 compte contre M04 au-delà de sa publication ? |
| c | Critère 2, repli | M04 sélectionne au niveau global. Le repli ne compte que si le modèle retenu sur la validation est une baseline (`selection.json`) ; il s'applique alors à tous les profils. |
| d | Critère 5 | Couverture comptée sur l'union des lignes des 5 graines, au jour : 80 % = part de y dans [q10, q90], 95 % = part de y dans [q2,5, q97,5]. Il faut au moins 200 lignes. Un niveau non étalonné pour une graine (abstention) rend le critère non satisfait pour l'entreprise. Pinball moyenne des niveaux 0,1, 0,5 et 0,9 (médiane, pas la prévision ponctuelle), M04 ≤ L00 sur les mêmes lignes. Largeur moyenne et relative publiées pour les deux moteurs. |
| e | Critère 6 | m₄₂ et m₇ = weekly_WAPE moyenne des graines, sur la population commune aux deux entraînements. Écart = \|m₄₂ − m₇\| / min. Le critère porte sur le maximum des écarts entre entreprises. |
| f | Critère 7 | Temps M04 = `run_training` + `evaluate_test` de l'entreprise longue, moyenne des graines, comparé à 2 × la référence L00 : somme des temps d'apprentissage et de prévision de validation et de test de `reference_l00.json`, soit 254,3 s, mesurée sur la même machine. Pic RSS : maximum de tous les sous-processus M04, au plus 1 024 Mio. |
| g | Critère 4 | Satisfait si, dans chaque run M04, chacun des horizons 7, 14, 28 et 90 a le statut « évalué », ou « non évalué » avec un motif. |
| h | Critère 8 | `run.json` → `protocol.information_scenario` et `metrics_test.json` → `information_scenario` valent `sans_plan` pour chaque run. |
| i | Critère 9 | Hors runner : CI Linux et Windows verte sur le SHA du runner, et tests de sécurité M02. Sans preuve fournie (`--ci-evidence`), le critère est « non vérifiable ». |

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
