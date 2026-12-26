# Mission courte du 26/12/2026 — diagnostic ML-45 et parité des unités

Cadre : décision du propriétaire du 26 décembre 2026. Il valide L11-BIS à L14 et laisse L15 scellée. Le verdict
historique de L11 reste **7/9, NO GO**. Branche `feature/module-04-data-science`, PR brouillon #28, départ `9550847`.

Ce qui reste hors mission :

- les deux jeux finaux ;
- la variable `HORIZON_M04_L15_AUTORISE`, qui reste désactivée ;
- la fusion, le déploiement, toute donnée réelle et le module 05.

Données synthétiques uniquement. Les journaux QA vont de 296 à 299. Le journal 296 est invalide : il visait un
fichier de test inexistant et aucun test n'a tourné.

## 1. Résumé

| Point | Résultat |
|---|---|
| ML-45 | Diagnostic conclu « **D, valeurs discrètes** », sur le cumul comme sur A et sur B. **Aucune variante justifiée** : arrêt dès le diagnostic, comme le demande le propriétaire. ML-45 **reste ouvert** et l'abstention par défaut (`bloc`) est conservée. La limite produit est publiée (§2.5). |
| Parité des unités | Défaut **ML-53** constaté, reproduit (`9b5b9f2`), puis **corrigé** (`4dff909`). La validation et la production rendent la même prévision, ou la même abstention avec le même motif. La règle d'unité s'applique sur les deux chemins. |
| Autres décisions | Figées, sans changement de code : Z1, sélection ML-46, sensibilité aux hausses durables, croissance du journal (D-M04-89 à D-M04-91). |
| L15 | Décision à prendre par le propriétaire (§4). |

## 2. ML-45 — diagnostic de la sur-couverture « court »

### 2.1 Méthode, fixée avant mesure (`75ff081`)

- **Script** : `tests/performance/experiment_m04_ml45_diag.py`. Ses règles de lecture sont commitées avant la
  production des runs et testées dans `tests/module04/test_m04_ml45_diag.py`.
- **Données** : 12 runs de développement de la variante `anterieur`. Historiques de 160 et 180 jours, graines A
  (30101 à 30103) et B (30201 à 30203) de L11-BIS. Aucune graine nouvelle, aucun jeu final.
- **Lignes** : modèle retenu, horizons 1 à 7, réel et prévision renseignés. Même population que
  `interval_metrics`, soit 448 lignes par run et 5 376 au total.
- **Classement des lignes** :
  - chaque ligne est classée une seule fois : intérieur strict, sur la borne basse, sur la borne haute, sur les
    deux bornes confondues (comptée une fois), sous, au-dessus ;
  - une ligne est « sur une borne » si son écart à la borne est d'au plus 1e-9 unité.
- **Couverture officielle inclusive** : pour chaque run, elle est égale à `interval_metrics`, ce que le script
  vérifie.
- **Règles de lecture** :
  - **D** (valeurs discrètes) : couverture inclusive > 85 %, couverture stricte ≤ 85 % et au moins 3 points sur
    les bornes ;
  - **S** (erreur asymétrique) : écart |sous − au-dessus| ≥ 5 points, avec le même signe dans au moins 10 runs
    sur 12 ;
  - **L** (fourchettes trop larges) : couverture stricte > 85 % et les deux queues sous 10 % ;
  - « **ne permet pas de trancher** » : aucune règle, ou des règles différentes entre A et B.
- **Conséquence prévue** : D seule entraîne l'absence de variante.

### 2.2 Reproduction

Les 12 runs ont été régénérés sur le code courant (`75ff081`), car le dossier de L11-BIS avait été nettoyé. La
couverture 80 % est **identique** à celle publiée par L11-BIS (`5bf93a6`) : écart de 0,000 sur les 12 runs
(journaux 298 et 299).

### 2.3 Résultats (`benchmark/ml45_diagnostic.json`)

| Groupe | Lignes | Couv. inclusive | Couv. stricte | Sur borne basse | Sur borne haute | Deux bornes | Sous | Au-dessus | Largeur moy. / méd. (unités) | Larg. rel. | Pinball 10/50/90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cumul | 5 376 | **86,9 %** | 55,0 % | 31,8 % | 0,0 % | 0,0 % | 5,3 % | 7,9 % | 8,34 / 7,10 | 0,89 | 0,434 / 1,211 / 0,715 (moy. 0,786) |
| A | 2 688 | 86,2 % | 54,3 % | 31,9 % | 0,0 % | 0,0 % | 5,7 % | 8,1 % | 8,20 / 7,36 | 0,88 | moy. 0,785 |
| B | 2 688 | 87,5 % | 55,8 % | 31,7 % | 0,0 % | 0,0 % | 4,9 % | 7,6 % | 8,48 / 6,87 | 0,90 | moy. 0,788 |

**Ventilation par fréquence des zéros**, calculée sur l'historique de train et de validation de la série, avant
toute origine de test (cumul) :

| Zéros de la série | Lignes | Couv. inclusive | Couv. stricte | Sur borne basse | Sous | Au-dessus | Borne basse = 0 | Réels nuls | Largeur moy. |
|---|---|---|---|---|---|---|---|---|---|
| aucun | 2 632 | **81,7 %** | 81,7 % | 0,0 % | 10,5 % | 7,8 % | 0 % | 0 % | 13,49 |
| ]0 ; 10 %] | 56 (A seulement) | 76,8 % | 76,8 % | 0,0 % | 12,5 % | 10,7 % | 0 % | 0 % | 11,50 |
| ]10 ; 30 %] | 0 | — | — | — | — | — | — | — | — |
| > 30 % | 2 688 | **92,1 %** | 28,5 % | 63,7 % | 0,0 % | 7,9 % | **100 %** | 63,7 % | 3,23 |

Les 56 lignes de la tranche « ]0 ; 10 %] » sont en effectif insuffisant (moins de 50 par groupe) : elles sont
publiées mais pas lues.

**Ventilation par niveau prévu**, en couverture inclusive :

| Niveau prévu | Lignes | Couv. inclusive |
|---|---|---|
| [0 ; 1) | 1 987 | 91,9 % |
| [1 ; 3) | 701 | 92,6 % |
| [3 ; 10) | 336 | 74,7 % |
| ≥ 10 unités | 2 352 | 82,6 % |

Les lignes sur une borne n'apparaissent que sous 3 unités.

**Ventilation par origine de test**, du rang 1 au rang 4 : 88,2 %, 86,5 %, 86,4 % et 86,3 %. L'écart est stable.
**Par historique** : 87,2 % à 160 jours, 86,5 % à 180 jours.

### 2.4 Lecture

- **Toutes les égalités sont sur la borne basse, et elles valent 0.** Toutes les lignes sur une borne sont des
  jours sans vente dont la borne basse est nulle. La borne est tronquée à 0 par `uncertainty` et vaut 0 sur 50 %
  des lignes. Il n'y a aucune égalité sur la borne haute.
- **La population se partage en deux moitiés.**
  - Séries sans zéro : la bande 80 % est **étalonnée**. La couverture inclusive est égale à la couverture stricte,
    à 81,7 %, dans l'intervalle [75 %, 85 %]. Les queues valent 10,5 % et 7,8 %.
  - Séries intermittentes : plus de 30 % de jours sans vente, et 63,7 % de réels nuls sur la période de test. Le
    vrai quantile à 10 % y vaut donc 0. Une borne basse correcte est 0, et chaque jour sans vente tombe dans la
    bande. Une fourchette exacte couvre alors environ 1 − P(y > q90) ≈ 90 %. Mesure : 92,1 %, dont 7,9 %
    au-dessus.
  - Le cumul de 86,9 % est la moyenne de ces deux moitiés.
- **L'erreur n'est pas asymétrique (S non vérifiée).** Au cumul, l'écart sous − au-dessus vaut 2,6 points. Le
  signe est le même dans 11 runs sur 12, mais l'écart reste sous le seuil de 5 points.
- **Les fourchettes ne sont pas trop larges (L non vérifiée).** La couverture stricte n'est que de 55,0 %, et la
  queue basse des séries sans zéro est nominale.
- **A et B donnent la même conclusion.** La règle D est vérifiée seule sur le cumul, sur A et sur B.
- **Conclusion pré-enregistrée : D.** L'excès au-dessus de 85 % vient des valeurs discrètes, c'est-à-dire de la
  masse de zéros, dans une couverture officielle inclusive. Ce n'est pas une erreur d'étalonnage.
- **Aucune variante d'étalonnage n'est justifiée.** Pour ramener la couverture inclusive sous 85 %, il faudrait
  une borne basse au-dessus de 0 sur des séries où 64 % des jours sont nuls. Cette borne serait fausse.
- **Observation secondaire, non corrigée.** La tranche de niveau prévu [3 ; 10) couvre 74,7 % sur 336 lignes,
  juste sous 75 %. Elle n'entre dans aucune règle.

Ce diagnostic ne mesure pas les historiques de 365 et 730 jours. Il n'affirme donc pas que la sur-couverture
d'environ 86 % observée en L11-BIS sur ces historiques a la même cause. Les profils synthétiques sont les mêmes,
ce qui la rend seulement compatible avec cette cause.

### 2.5 Limite produit publiée (historiques courts)

Pour un historique de 140 à 364 jours, Horizon affiche les fourchettes comme « **non étalonnées** ». Il n'existe
qu'une origine d'étalonnage pour un minimum de 2, et l'abstention est conservée (D-M04-81).

Pour les produits souvent sans vente, la borne basse vaut 0 et la fourchette contient les jours sans vente. Elle
couvre donc plus souvent que 8 jours sur 10 : environ 9 sur 10 sur les données de développement. C'est l'effet
attendu de ventes en nombres entiers, pas une erreur.

Le texte destiné à l'utilisateur figure dans `GUIDE_UTILISATEUR_FIABILITE.md`. ML-45 reste ouvert dans
`REGISTRE_DEFAUTS_ML.md` et `REGISTRE_RISQUES.md`.

## 3. Parité des unités (ML-53)

- **Défaut.** `fallback.resolve` ne lisait l'unité que dans une colonne `unit` de l'historique.
  - Le backtest, qui sert à la validation et au test, ne la reçoit jamais.
  - `predict.forecast` retire cette colonne avant d'appeler le modèle.
  - La règle de ML-49 (même unité seulement, unité inconnue jamais empruntée) ne s'appliquait donc sur **aucun**
    des deux chemins. Les deux chemins restaient identiques entre eux, mais empruntaient toutes unités
    confondues.
  - La mention « production » de la correction ML-49 en L12 était inexacte. Le registre est rectifié.
- **Reproduction** (`9b5b9f2`, xfail strict) : `tests/module04/test_m04_parite_unites.py`.
  - Même produit P1 dans deux magasins établis : S1 au niveau 2, S2 au niveau 40.
  - Un magasin S4 sans aucun jour observé avant l'origine, donc en repli obligatoire.
  - Modèle construit par `make_model`, sérialisé puis rechargé comme en production.
  - Métadonnées lues dans `labels.json` de la version.
  - Comparaison du chemin `backtest` et du chemin `predict.forecast` à origine, historique et métadonnées
    identiques.
- **Correction** (`4dff909`).
  - `units.key_map` donne l'unité par clé de série, ou « inconnue ».
  - `registry.make_model` porte les unités de la version d'entraînement dans `series_units`.
  - `baselines`, `global_gbm` et `intermittent` les transmettent à `fallback.resolve(units=…)`.
  - Les unités restent hors des variables du modèle.
  - Les anciens artefacts sont préservés : un modèle sérialisé sans `series_units`, ou un espace sans colonne
    d'unité, garde le comportement précédent sur les deux chemins.
- **Preuve.** Dans chaque cas, la prévision ou l'abstention et le motif sont identiques sur les deux chemins.

  | Cas | Validation (`backtest`) | Production (`predict.forecast`) |
  |---|---|---|
  | unités identiques (kg partout) | médiane 21, `meme_produit_autres_magasins` | idem |
  | S4 en kg, S1 en kg, S2 à la pièce | 2 (S1 seulement) | idem |
  | unité incompatible (S4 en kg, les autres à la pièce) | abstention, motif « même produit vendu dans une autre unité que « kg » : jamais emprunté » | abstention déclarée (`abstained_series`), même motif |
  | unité inconnue (S4 absent des métadonnées) | abstention, motif « unité du produit inconnue » | idem |
  | ancien run sans métadonnées d'unités | 21 (comportement antérieur) | idem |
  | espace sans colonne d'unité | 21 | idem |

  Ces 6 tests tournent dans `tests/module04`, donc dans la suite normale et en CI. Le défaut ML-53 est passé
  dans `RESOLVED_DEFECTS`.
- **Effet sur les risques.** UNITES-VAL (la validation ne porte pas les unités, L12) est **résolu** par la même
  correction.

## 4. Décision à prendre pour L15

Sans nouvelle décision, ouvrir L15 donne un NO GO certain sur C5. Les fourchettes « court » restent en
abstention, et C5 « court » est **non satisfait** par construction (`PROTOCOLE_L15.md` §3).

Activer `anterieur` ne suffirait pas. Le diagnostic montre que, sur des données discrètes, une fourchette correcte
couvre environ 87 % sous la règle inclusive : au-dessus du plafond gelé de 85 %.

| Option | Effet |
|---|---|
| **A. Différer L15** et assumer l'abstention « court » comme limite produit (ML-45 ouvert). | Aucun jeu final consommé pour un échec connu. |
| **B. Décision datée sur la lecture de C5 pour les données discrètes**, avant tout scellement : par exemple la couverture des séries sans masse à zéro, ou une règle propre aux bornes nulles, puis le choix d'une stratégie d'étalonnage court. | Modifie un critère gelé. Seul le propriétaire peut le faire, avant d'ouvrir un nouveau jeu, et cela exige un nouveau protocole. |
| **C. Ouvrir L15 tel quel.** | Mesure utile pour C2 (ML-46), mais NO GO certain sur C5. |

**Recommandation : A.** Si le propriétaire souhaite une validation de C2, B doit précéder toute ouverture.

## 5. Validations

| Contrôle | Commande | SHA | Résultat |
|---|---|---|---|
| Parité, ML-49, démarrage à froid | `pytest tests/module04/test_m04_parite_unites.py test_m04_l12_defects.py test_m04_l12_cold_start.py` | `4dff909` (avant commit) | 6/6 tests de parité réussis |
| M04 ciblé et modèles | `pytest tests/module04 tests/unit/test_models_eval.py` (journal 297) | `4dff909` (avant commit) | **493 réussis**, 0 échec |
| Diagnostic et garde-fous de graines | `pytest tests/module04/test_m04_ml45_diag.py test_m04_l02_protocol.py` | après `75ff081` | 43 réussis |
| Lint bloquant | `flake8 src tests --select=E9,F63,F7,F82` | idem | 0 |
| Diagnostic | `experiment_m04_ml45_diag.py produce` puis `analyse` (journaux 298-299) | `75ff081` | 12 runs, 273 s, conclusion D |
| Suite complète | CI de la PR #28 | voir la description de la PR | — |

La recette graphique manuelle n'a pas été réalisée ; elle est facultative.

## 6. Ce qui ne change pas

- Seuils gelés, `MIN_ORIGINS`, `n_min(τ)`, purge et séparation chronologique.
- Défaut `validation.calibration_strategy: bloc`.
- Modèle ponctuel et scénario sans plan.
- Jeux finaux et sceau de L15.
- Réserves SEC-06 et SEC-07.
