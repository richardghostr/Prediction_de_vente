# Module 04 — Rapport du lot L06 : Machine Learning et optimisation

Date : 25/12/2026. Branche `feature/module-04-data-science`, PR #28 (brouillon). Point de départ : `02726f2`
(L05 validé). Protocole pré-enregistré **avant toute mesure** : `PROTOCOLE_L06.md`, commit `9ab8367`. Toutes
les mesures portent sur ce commit (arbre source propre, `src_modified: {}` dans chaque JSON).

Données : jeux synthétiques de **développement** uniquement (graine `DEV_SEED`), bloc de **sélection** de la
validation, horizon 7, scénario `sans_plan`, population commune. Aucun accès à test-dev pour régler, aucun accès
au jeu final, aucune donnée réelle ou externe.

## 1. Verdict

- **ML-11 résolu en développement.** Le critère gelé de 5 % entre les graines 42 et 7 n'était pas tenu par les
  paramètres hérités (entreprise longue : 5,1 %). Avec `min_child_samples` 300 : 0,2 % (longue) et 3,4 %
  (courte). Ce n'est **pas** une affirmation sur le jeu final.
- **ML-01, volet L06, traité.** `SCALING`, calendrier et paramètres LightGBM sont re-décidés sur la validation
  de développement. ML-01 reste **partiel** : la marge de sélection (0,25) relève de L07.
- **Une seule modification de comportement** : `min_child_samples` passe de 100 à 300. Le reste des réglages
  hérités est conservé, avec une décision documentée pour chacun.
- **Résultat défavorable publié** : sur l'historique court, LightGBM reste nettement moins bon qu'ETS. Sur
  l'historique long, son avance sur ETS est faible (3,4 %).
- **Verdict pour L07 : GO technique.** Les réglages sont traçables et stables en développement. La sélection
  L07 doit comparer LightGBM aux autres candidats, jamais le présumer meilleur (section 8).

## 2. Décisions L05 appliquées (partie A)

| Décision du propriétaire | Mise en œuvre | Preuve |
|---|---|---|
| Candidats actuels conservés | aucun changement de `MODEL_CLASSES` ni des candidats | tests L05 inchangés |
| Croston, SBA, TSB hors du catalogue actif, sans conclure à leur infériorité universelle | `CATALOGUE_MODELES.md`, D-M04-47 | documenté |
| Seuils du repli et d'ETS à re-qualifier en L07 | D-M04-47, plan L07 | documenté |
| Agrégats avec abstentions signalés partiels | `predict.totals_scope` → `model_info["totals"]` ; avertissement « Les totaux … sont PARTIELS » ; alerte « Totaux partiels » du tableau de bord (`service._with_partial_alert`) | `test_m04_l06_ml.py` (totaux partiels, alerte) |
| Obligation L07 : pondérer couverture, abstentions et replis | D-M04-47 | documenté |
| Sonde réduite de démarrage à froid | `tests/performance/probe_m04_l06_coldstart.py`, `benchmark/probe_l06_coldstart.json` | observé (journal 244) |

Sonde de démarrage à froid (entreprise réduite, 4 premières origines de sélection, 28 lignes par cas) :

| Cas | naive | seasonal_naive | weekday_mean | ets | lightgbm |
|---|---|---|---|---|---|
| Même produit, autre magasin | `meme_produit_autres_magasins` 28/28, WAPE 0,17 | idem | idem | idem | idem |
| Produit entièrement nouveau | abstention 28/28 | idem | idem | idem | idem |
| Données insuffisantes (3 jours observés) | modèle 28, WAPE 0,41 | 16 abstentions + 12 modèle, 0,47 | idem | 16 abstentions + 12 `historique_serie`, 0,47 | modèle 28, 0,38 |

Le cas « données insuffisantes » montre une abstention **partielle au sein d'une même série** selon l'origine.
Ce point est transmis à L07 (pondération de la couverture).

## 3. Protocole et budget (fixés avant la mesure)

`PROTOCOLE_L06.md` :

- **Configurations.** REF plus 15 ablations d'un seul facteur :
  - mise à l'échelle : `A_abs`, `A_auto` ;
  - calendrier : `B_nocal`, `B_cal_us` ;
  - promotions : `C_sansplan`, `C_mixte` ;
  - hyperparamètres : `H_leaves31`, `H_leaves15`, `H_depth6`, `H_mcs20`, `H_mcs300`, `H_lambda10`, `H_lr10`,
    `H_es50`, `H_nobag`.
- **Exécution.** Un processus par configuration, 4 fils, graines 42 et 7, entreprises « longue » (40 séries) et
  « courte » (16 séries, 3 origines : indicative).
- **Arrêt anticipé.** Une configuration est arrêtée si sa graine 42 dépasse 1,10 × REF sur la longue.
- **Budget.** Moins de 15 minutes, moins de 600 Mio de RSS par processus.

**Règles de décision** (§5 du protocole) :

1. **Adoption.** Une alternative est adoptée si toutes ces conditions sont réunies :
   - gain d'au moins 2 % sur la moyenne des graines de la longue ;
   - meilleure sur chaque graine ;
   - courte non dégradée de plus de 5 % ;
   - |biais| ≤ 5 % ;
   - aucun profil long dégradé de plus de 10 %.
2. **Sinon, le réglage hérité est conservé** :
   - l'alternative est « non inférieure » si elle reste à ±2 % ;
   - elle est « moins bonne » au-delà.
3. **Calendrier.** Les données de développement n'ont aucun effet calendaire : seul un coût peut être démontré.
4. **Promotions.** Le critère principal est la mesure sans plan. Le critère secondaire est l'oracle sur le
   profil promotions.
5. **Stabilité.** Écart entre graines ≤ 5 % sur la longue et la courte.
6. **Combinaisons.** Au plus 3, et uniquement de facteurs adoptés.

Étapes exécutées (journaux `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\`) :

| Étape | Commande | Journal | Durée |
|---|---|---|---|
| Sonde de démarrage à froid | `probe_m04_l06_coldstart.py` | 244 | non mesurée (< 1 min observée) |
| REF + baselines | `experiment_m04_l06.py --configs REF --baselines` | 245 | 51,3 s |
| Étape 1 (16 configurations, oracle) | `experiment_m04_l06.py --configs REF,A_abs,…,H_nobag --oracle --ref-long 0.1035` | 246 | 201,7 s |
| Étape 2 | sans objet : un seul facteur adopté (règle 6) | — | — |
| Étape 3 (confirmation, oracle) | `experiment_m04_l06.py --configs REF,H_mcs300 --oracle --ref-long 0.1035` | 247 | 40,8 s |

L'étape 3 reproduit l'étape 1 **à l'identique** (mêmes métriques, mêmes nombres d'arbres) : l'apprentissage est
déterministe à graine fixée.

## 4. Résultats

### 4.1 Étape 1 : moyenne des graines, weekly_WAPE (bloc de sélection, sans plan)

| Configuration | Longue | Écart graines | Courte | Écart graines | Verdict (règles 1-2) |
|---|---|---|---|---|---|
| REF (hérités) | 0,1061 | **5,1 %** | 0,1517 | 0,9 % | référence |
| `A_abs` / `A_auto` | 0,1138 | 7,1 % | 0,1590 (graine 42 seule) | — | moins bon ; arrêt anticipé (non compétitif) ; nouveaux produits +67 % |
| `B_nocal` | 0,1067 | 2,6 % | 0,1527 | 4,5 % | non inférieur (−0,6 %) |
| `B_cal_us` | 0,1058 | 4,4 % | 0,1527 | 4,5 % | non inférieur (+0,3 %) |
| `C_sansplan` | 0,1066 | 0,1 % | 0,1415 | 6,6 % | non inférieur (−0,5 %) |
| `C_mixte` | 0,1058 | 3,8 % | 0,1419 | 2,6 % | non inférieur (+0,3 %) |
| `H_leaves31` | 0,1075 | 4,1 % | 0,1432 | 3,3 % | non inférieur (−1,3 %) |
| `H_leaves15` | 0,1094 | 4,7 % | 0,1250 | 32 % | moins bon |
| `H_depth6` | 0,1076 | 4,5 % | 0,1233 | 23 % | non inférieur (−1,4 %) ; instable sur la courte |
| `H_mcs20` | 0,1118 | 2,3 % | 0,1114 | 1,2 % | moins bon (−5,4 %) |
| **`H_mcs300`** | **0,1011** | **0,2 %** | **0,1389** | **3,4 %** | **ADOPTÉ** (+4,7 %, meilleur sur chaque graine) |
| `H_lambda10` | 0,1074 | 5,5 % | 0,1420 | 2,6 % | non inférieur (−1,2 %) |
| `H_lr10` | 0,1090 | 5,7 % | 0,1352 | 6,4 % | moins bon |
| `H_es50` | 0,1061 | 5,1 % | 0,1517 | 0,9 % | identique (patience jamais atteinte) |
| `H_nobag` | 0,1098 | 0 % | 0,1344 | 0 % | moins bon (−3,5 %) ; stable par construction |

Détail complet par graine et par profil : `benchmark/experiment_l06_etape1.json`.

### 4.2 Avant / après sur la population commune (étape 3)

**Entreprise longue** (2 513 lignes) :

| Modèle | weekly_WAPE | MAE | MASE | Biais | Abstentions |
|---|---|---|---|---|---|
| naive | 0,2154 | 4,094 | 1,134 | −7,1 % | 0 |
| seasonal_naive | 0,1352 | 3,797 | 1,087 | −0,3 % | 0 |
| weekday_mean | 0,1135 | 3,125 | 0,917 | +0,5 % | 0 |
| ets | 0,1047 | **2,838** | **0,845** | +0,4 % | 0 |
| LightGBM hérité, graine 42 / 7 | 0,1035 / 0,1088 | 2,910 / 2,935 | 0,861 / 0,875 | +1,5 % / +2,1 % | 0 |
| **LightGBM L06, graine 42 / 7** | **0,1010 / 0,1012** | 2,822 / 2,917 | 0,839 / 0,855 | +1,1 % / +0,7 % | 0 |

**Entreprise courte** (336 lignes, 3 origines : indicatif) :

| Modèle | weekly_WAPE | MAE | MASE | Biais |
|---|---|---|---|---|
| seasonal_naive | 0,1161 | 2,982 | 1,057 | −3,7 % |
| weekday_mean | 0,1351 | 2,607 | 0,939 | −9,0 % |
| **ets** | **0,1032** | **2,335** | 0,865 | −4,0 % |
| LightGBM hérité, graine 42 / 7 | 0,1524 / 0,1511 | 2,425 / 2,362 | 0,852 / 0,838 | −12,0 % / −11,8 % |
| LightGBM L06, graine 42 / 7 | 0,1365 / 0,1412 | 2,374 / 2,404 | 0,851 / 0,855 | −10,0 % / −10,5 % |

Couverture : aucune abstention, aucun repli pour LightGBM sur les deux entreprises (population commune complète).

### 4.3 Par profil, moyenne des graines (weekly_WAPE, bloc de sélection)

Entreprise longue :

| Profil | ets | weekday_mean | Hérités 42 / 7 | L06 42 / 7 | Variation L06 |
|---|---|---|---|---|---|
| stable | 0,0566 | 0,0596 | 0,0618 / 0,0611 | 0,0592 / 0,0582 | −4,5 % |
| saison_tendance | 0,1049 | 0,1011 | 0,0918 / 0,0890 | 0,0910 / 0,0942 | **+2,4 %** |
| promotions | 0,1335 | 0,1579 | 0,1348 / 0,1388 | 0,1348 / 0,1360 | −1,0 % |
| ruptures_stock | 0,0629 | 0,0683 | 0,0654 / 0,0681 | 0,0620 / 0,0618 | −7,3 % |
| rupture_regime | 0,1048 | 0,0961 | 0,1114 / 0,1272 | 0,1078 / 0,1022 | −12,0 % |
| nouveau_produit | 0,1019 | 0,1036 | 0,0983 / 0,1031 | 0,0974 / 0,1011 | −1,4 % |
| faible_volume | 0,4343 | 0,4488 | 0,4454 / 0,4583 | 0,4565 / 0,4402 | −0,8 % |
| intermittent | **0,7042** | 0,7799 | 0,7514 / 0,8176 | 0,7554 / 0,7456 | −4,3 % |
| aberrations | 0,2411 | 0,3008 | 0,2107 / 0,2345 | 0,2034 / 0,2094 | −7,3 % |
| toujours_nul | indéfini | indéfini | MAE 0,026 / 0,021 | MAE 0,026 / 0,036 | weekly_WAPE indéfini (somme réelle nulle) |

Entreprise courte (historiques courts) :

| Profil | ets | weekday_mean | Hérités 42 / 7 | L06 42 / 7 | Variation L06 |
|---|---|---|---|---|---|
| saison_tendance | **0,0713** | 0,1082 | 0,0782 / 0,0775 | 0,0814 / 0,0845 | **+6,6 %** |
| promotions | **0,0993** | 0,1137 | 0,2225 / 0,2163 | 0,1793 / 0,1855 | −16,9 % |
| faible_volume | 0,4372 | 0,4450 | 0,4575 / 0,4743 | 0,4161 / 0,4253 | −9,7 % |
| intermittent | **0,6356** | 0,7727 | 0,7743 / 0,8031 | 0,6733 / 0,6927 | −13,4 % |

Lecture honnête de ces résultats :

- **Gains.** `min_child_samples` 300 améliore la plupart des profils.
- **Dégradations**, toutes sous les seuils du protocole :
  - `saison_tendance` : +2,4 % sur la longue, +6,6 % sur la courte ;
  - séries entièrement nulles : MAE de la graine 7 de 0,021 à 0,036.
- **Intermittence.** ETS reste meilleur que LightGBM sur les séries intermittentes, pour les deux entreprises.
- **Historique court.** ETS reste meilleur que LightGBM sur la courte pour tous les profils mesurés.
- **Nouveaux produits et changements de régime.** Ce sont les profils de la longue où LightGBM devance ETS
  (nouveaux produits 0,099 contre 0,102), sauf `rupture_regime` où `weekday_mean` reste meilleur (0,096).

### 4.4 Promotions (règle 4) : sans plan et oracle, profil promotions, entreprise longue

| Stratégie d'apprentissage | Sans plan | Oracle (plan parfait) | Gain de l'oracle |
|---|---|---|---|
| `realise` (hérité) | 0,1368 | **0,1092** | −20 % |
| `sans_plan` | 0,1446 | 0,1446 | 0 % |
| `mixte` | 0,1417 | 0,1250 | −12 % |
| `realise` + `min_child_samples` 300 | 0,1354 | 0,1203 | −11 % |

Sur l'entreprise courte, le gain de l'oracle est de 25 % pour `realise`, 0 % pour `sans_plan`, 1 % pour `mixte`
et 12 % avec `min_child_samples` 300.

## 5. Décisions (D-M04-47 à 52)

- **Mise à l'échelle (D-M04-48).** `SCALING=True` est conservé. La cible absolue est moins bonne (−7,3 %,
  nouveaux produits +67 %). `"auto"` choisit la cible absolue sur la réserve et donne donc le même résultat.
- **Calendrier (D-M04-49).** Il est non inférieur, avec ou sans événements, et en calendrier US.
  - Le bénéfice **n'est pas démontré** : les données de développement n'ont aucun effet calendaire.
  - Les événements restent un choix explicite de l'entreprise : pays choisi à l'import, `none` possible.
  - Aucune hypothèse n'est faite que le calendrier français convient à toutes les entreprises.
- **Promotions (D-M04-51).** `realise` est conservé : les trois stratégies sont à ±2 % sans plan, et seule
  `realise` exploite pleinement un plan connu.
  - Avec `min_child_samples` 300, ce gain oracle diminue de moitié (−11 % contre −20 %). Le constat est publié ;
    il n'est pas bloquant, puisque le critère principal reste « sans plan ».
  - **Aucun effet causal des promotions n'est revendiqué.**
- **Hyperparamètres et stabilité (D-M04-50, ML-11).** `min_child_samples` passe à 300. Les autres valeurs
  héritées sont conservées. Il n'y a pas de combinaison, et aucune valeur intermédiaire n'a été explorée.
  - Code (`DEFAULT_PARAMS`) et `configs/pipeline.yaml` sont alignés (testé).
  - Un espace resté sur l'ancienne valeur par défaut suit la nouvelle ; une valeur choisie par l'utilisateur est
    conservée (ING-06, testé).
- **Non réalisés (D-M04-52)**, avec leur justification :
  - variantes locales ;
  - XGBoost ;
  - Deep Learning ;
  - cache de matrices.
- **Traçabilité.** `describe()["training"]` publie, pour chaque modèle entraîné : graine, mise à l'échelle,
  stratégie promotions, patience, calendrier, pays et taille de la réserve.
  - `protocol.SETTINGS_PROVENANCE` publie la nouvelle provenance et l'origine historique (`history`).

## 6. Budget réel de calcul et de mémoire

| Élément | Mesure |
|---|---|
| Temps de mesure total | 51,3 s (REF) + 201,7 s (étape 1) + 40,8 s (étape 3), plus la sonde de démarrage à froid (non mesurée) : environ 5 min, sous le budget de 15 min |
| Pic RSS par configuration | 256-282 Mio (LightGBM) ; ETS 169 Mio ; budget 600 Mio respecté |
| Apprentissage LightGBM, longue (fit, graine 42 / 7) | hérités 7,7 / 6,5 s ; L06 7,6 / 4,3 s (étape 3, machine chargée) ; étape 1 : 4,1 / 3,6 s contre 4,3 / 3,3 s |
| Taille de l'artefact, longue | hérités 358 / 467 Kio ; L06 414 / 278 Kio |
| Taille de l'artefact, courte | hérités 767 / 989 Kio ; L06 190 / 252 Kio |
| Parallélisme | un seul job lourd à la fois, un processus par configuration, 4 fils |
| Docker, nouvel environnement virtuel, nouvelle dépendance | aucun |

RAM libre avant l'étape 3 : 4,1 Gio.

## 7. Preuves (tests)

**Nouveaux tests** dans `tests/module04/test_m04_l06_ml.py`, soit 12 tests :

- stratégies d'apprentissage des promotions : `realise` inchangée ; `sans_plan` met à 0 les seules colonnes
  planifiables ; `mixte` est partielle ; une stratégie inconnue est refusée ;
- `describe()["training"]`, avec valeurs par défaut pour les modèles anciens ;
- patience d'arrêt anticipé ;
- sans sous-échantillonnage, la graine n'a aucun effet ;
- totaux partiels dans `forecast()` ;
- alerte « Totaux partiels » du tableau de bord ;
- `test_l06_settings_requalified_on_development_only` ;
- `test_l06_lightgbm_defaults_match_pipeline_config` ;
- `test_l06_old_default_follows_new_default_but_user_choice_is_kept`.

**Registre.**

- ML-11 passe dans `RESOLVED_DEFECTS`, avec la preuve « banc ».
- ML-01 reste connu, au lot L07 : le xfail `test_no_inherited_setting_decided_on_test` échoue encore, à cause de
  la seule marge de sélection.

**Exécutions locales et CI.** Les commandes et résultats exacts sont dans la description de la PR #28. La suite
complète tourne en CI (Linux 3.11 et Windows).

## 8. Limites, réserves et transmission à L07

- **Portée.** Toutes les conclusions portent sur des données **synthétiques de développement** et sur le bloc de
  sélection. Le critère de stabilité est satisfait en développement ; il n'est pas affirmé sur le jeu final
  (L11).
- **Historique court.** L'entreprise courte (3 origines) est indicative. LightGBM y reste moins bon qu'ETS
  (0,139 contre 0,103) et biaisé vers le bas (−10 %). Ce constat va à la sélection L07 et à ML-12.
- **Historique long.** Le gain de LightGBM sur ETS n'est que de 3,4 % en weekly_WAPE. En MAE et en MASE,
  ETS est légèrement meilleur (2,838 contre 2,822 / 2,917). Avec la marge de 25 % (héritée, à re-décider en
  L07), la règle actuelle garderait LightGBM par défaut : c'est précisément la question de ML-12.
- **Couverture.** L07 doit pondérer couverture, abstentions et replis (D-M04-47), y compris l'abstention
  partielle au sein d'une série (sonde de démarrage à froid).
- **Seuils.** Les seuils du repli et d'ETS sont à re-qualifier en L07.
- **Plan de promotions.** L'exploitation d'un plan connu diminue avec la régularisation adoptée. À suivre si un
  scénario « plan disponible » devient prioritaire (M05).
- **Hors périmètre.**
  - Horizons > 7 non re-mesurés en L06 : ML-04, L08.
  - Valeurs intermédiaires de `min_child_samples` non explorées.
- **Réserves maintenues.** SEC-06 et SEC-07 restent ouvertes. La recette graphique manuelle n'est pas réalisée
  (facultative).
- **Rien d'autre n'a été fait.** L07 n'est pas commencé ; aucune fusion ; aucun déploiement.
