# Module 04 — Revue de performance (L14)

Date : 26/12/2026. Script : `tests/performance/benchmark_m04_l14.py`. Résultats bruts :
`benchmark/l14_performance.json`. Journaux QA : 290 (L00 et M04 L11) et 291 (consolidé).

## Conditions de mesure

- **Machine** : Windows 11, Python 3.14, 12 cœurs logiques, 16 Go de RAM, plus de 4 Gio libres pendant les
  mesures. `OMP_NUM_THREADS=2`, `HORIZON_NUMERIC_THREADS=2`.
- **Exécution** : un sous-processus par mesure, un seul à la fois.
- **Données** : graines de développement **nouvelles**, 31401 pour l'entreprise « long » (730 jours,
  40 séries, 27 125 lignes) et 31402 pour « court » (160 jours, 16 séries, 2 560 lignes). Même
  générateur que L11, mêmes paramètres d'entreprise. Aucune graine finale n'a été utilisée.
- **Moteurs** :

| Nom | Code mesuré | Dépôt au moment de la mesure |
|---|---|---|
| L00 | `git archive 3b1f1b7` | `69cc1dc` |
| M04 L11 | `git archive e898445` | `69cc1dc` |
| M04 consolidé | dépôt courant | `35fa2cd` ; le `src` de `35fa2cd` est celui de `43fc3d1`, ML-52 (journal seul) a été corrigé ensuite |

- **Étapes** : mêmes fonctions publiques pour les trois moteurs : `import_sources`, `run_training`,
  `evaluate_test` et `predict.forecast` à 90 jours, graine d'apprentissage 42.
- **Mémoire** : pic de l'arbre de processus, mesure la plus prudente du runner L11.
- **Répétitions** : une mesure par moteur et par entreprise. En L11, la même étape variait de 102 à 185 s
  selon la graine de données : des écarts de quelques pour cent sont **dans le bruit**.

Ce banc **ne modifie pas** le critère 7 de L11 ni sa référence (`reference_l00.json`, 254,3 s), et il ne
sert pas de critère d'acceptation.

## Durées par étape (secondes)

| Entreprise | Moteur | Apprentissage | Test | Prévision 90 j | Total (arbre) |
|---|---|---|---|---|---|
| long | L00 | 55,3 | 52,2 | 0,57 | 109,3 |
| long | M04 L11 | 90,9 | 95,0 | 4,41 | 191,7 |
| long | **M04 consolidé** | 93,8 | 96,3 | 4,64 | 196,3 |
| court | L00 | 7,5 | 7,0 | 0,29 | 16,0 |
| court | M04 L11 | 6,6 | 7,3 | 0,50 | 15,6 |
| court | **M04 consolidé** | 6,8 | 7,3 | 0,51 | 15,8 |

L'import des sources prend 0,01 s dans tous les cas : les fichiers sont déjà découpés.

Lecture :
- **Consolidé et L11.** L'écart est de +2,4 % sur « long » et de +1 % sur « court » : il est dans le
  bruit. Le surcoût attendu (Z1 en validation et en prévision, journal) est petit. L'écriture d'une émission
  prend 0,018 s pour 3 600 lignes.
- **Consolidé et L00.** Le total est multiplié par 1,8 sur « long ». La cause, déjà connue depuis L08, est
  la qualification par horizon, l'étalonnage des intervalles et les candidats supplémentaires. La prévision
  à 90 jours est 8 fois plus lente (0,57 s → 4,64 s pour 40 séries) : stratégie directe ou récursive selon
  le modèle (D-M04-61), quantiles et hiérarchie. Le résultat est mis en cache et préchauffé ; à suivre sur
  de gros catalogues (registre des risques).
- **Critère 7.** La valeur d'apprentissage plus test du consolidé sur « long » (190 s) reste sous la limite
  de L11 (508,6 s). Cette lecture est **indicative** : C7 est jugé par le runner L15.

## Mémoire (pic de l'arbre de processus, Mio)

| Entreprise | L00 | M04 L11 | M04 consolidé | Processus |
|---|---|---|---|---|
| long | 360,9 | 362,8 | 363,6 | 2 |
| court | 240,2 | 238,8 | 239,2 | 2 |

La mémoire est stable entre les trois moteurs. La limite du critère 7 est de 1 024 Mio.

## Taille des artefacts

| Entreprise | Moteur | Run | Fichiers | Rapports |
|---|---|---|---|---|
| long | L00 | 2,70 Mo | 14 | 2,76 Mo |
| long | M04 L11 | 3,34 Mo | 17 | 2,99 Mo |
| long | M04 consolidé | 3,56 Mo | 17 | 3,20 Mo |
| court | L00 | 0,86 Mo | 14 | 0,81 Mo |
| court | M04 L11 | 0,63 Mo | 17 | 0,83 Mo |
| court | M04 consolidé | 0,64 Mo | 17 | 0,83 Mo |

Le surcoût du consolidé sur L11 (+0,22 Mo de run sur « long ») vient de `validation_predictions.csv`
(+207 Ko, même nombre de lignes et mêmes colonnes) : 2 184 lignes portent la traçabilité de la règle Z1
(`zero_observe` et son motif).

## Croissance du journal des prévisions émises

| Entreprise | Lignes par émission (90 j) | Taille d'une émission | Octets par ligne |
|---|---|---|---|
| long (40 séries) | 3 600 | 194 Ko | 54 |
| court (16 séries) | 1 440 | 79 Ko | 55 |

Une émission par (origine, horizon, scénario, version).
- **Avec préchauffage.** Le service calcule 90 jours, et les horizons courts sont découpés dans le cache :
  il y a donc **une** émission par version publiée, environ 90 × N séries × 54 octets.
- **Sans préchauffage**, dans le pire cas : une émission par horizon consulté (7, 14, 28, 56, 90), soit
  environ 195 × N lignes par version.
- **Estimation** pour 1 000 séries et un import par semaine : de 250 Mo à 550 Mo par an et par run en
  service. Aucune purge n'est prévue (`REGISTRE_RISQUES.md`, JOURNAL-TAILLE) ; une rétention reste à décider.
