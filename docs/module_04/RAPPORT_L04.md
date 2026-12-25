# Module 04 — Rapport du lot L04 (Feature Engineering)

Date : 25/12/2026. Branche `feature/module-04-data-science`, depuis `4b62d92` (L03 validé).

Données exclusivement synthétiques. Le jeu final n'a pas été lu, et le banc L00 n'a pas été relancé.

Commits :
- `4904fe9` : tests avant correction, avec des modèles figés au code de `4b62d92` ;
- `1c4dfdb` : caractéristiques v2 ;
- ce rapport, avec la documentation du contrat et la sonde.

## 1. Verdict

**L04 livré, en attente de validation — GO conditionnel.**
- Cinq défauts nouveaux ont été reproduits puis corrigés : ML-20 à ML-24.
- Le volet caractéristiques de **ML-04** est résolu : les caractéristiques sont valides et sans fuite aux
  horizons 7, 14, 28 et 90.
- ML-04 reste ouvert pour la **mesure de la précision** au-delà de 7 jours (L08).
- ML-01 reste partiel (L06/L07).
- Les anciens modèles sérialisés prévoient à l'identique.
- La construction des caractéristiques est 1,9 à 2,5 fois plus rapide et consomme 32 à 40 % de mémoire de
  crête en moins à l'horizon 7.

Conditions de validation : accepter la décision D-M04-37 (apprentissage en « plan parfait », réserve
d'arrêt anticipé « sans plan »). Les horizons supérieurs à 7 restent « non évalués » jusqu'à L08.

## 2. Décisions L03 appliquées (partie A)

D-M04-32 :
- les profils sont descriptifs ;
- les seuils seront requalifiés en L07 ;
- `mk_z` est une statistique descriptive, sans significativité confirmée en présence d'autocorrélation ;
- les anomalies ne sont jamais supprimées ;
- un profil est recalculé à l'origine de chaque décision qui l'utilise.

Ces règles sont publiées dans `series_profiles.json` (`interpretation`) et testées.

## 3. Défauts reproduits et corrigés

Avant correction (`4904fe9`), les défauts sont démontrés par des tests xfail stricts. Après correction
(`1c4dfdb`), ces tests sont devenus des non-régressions.

| Id | Point de la consigne | Constat avant correction | Correction |
|---|---|---|---|
| ML-04 (volet caract.) | C1 | `_Panel.aggregates` ne crée `store_dow_h` et `tot_dow_h` que pour h ≤ 7 : `KeyError` dès h = 8 | profils de jour de semaine pour tout h ≤ H (D-M04-34) |
| ML-20 (P1) | C2 | `wd_k = Y[:, t − 7k]` avec k ≥ 1 : pour h > 7, le jour t − 7 est **après l'origine**. La vente future est lue à l'apprentissage et vaut NaN en prévision | semaines k ≥ ⌈h/7⌉. Pour h ≤ 7, les jours lus sont les mêmes qu'avant (D-M04-34) |
| ML-21 (P2) | C3 | `nan_to_num` puis division par 28 jours calendaires : un magasin dont les 28 derniers jours sont **inconnus** a le même niveau que s'il avait vendu 0 | moyenne par série-jour observée ; aucun jour observé donne NaN (D-M04-35) |
| ML-22 (P2) | C3 | `max(sm28, 1e-6)`, `max(tot56, 1e-6)`, `max(nz, 1e-3)` : un magasin sans vente sur 28 jours obtient un ratio de jour de semaine d'environ 10⁶ | dénominateur nul : NaN (D-M04-35) |
| ML-23 (P2) | C7 | le magasin est retrouvé par `k.split(" / ")` : le code « Nord / Est » donne −1. Les clés (« A / B », « C ») et (« A », « B / C ») sont **fusionnées en silence** | identifiants lus dans les colonnes ; clé ambiguë refusée au chargement et à l'apprentissage (D-M04-36) |
| ML-24 (P3) | C4 | la réserve d'arrêt anticipé lit `on_promo` réel des jours prévus (oracle), alors que la sélection est « sans plan » | réserve en scénario sans plan (D-M04-37) |

Vérifiés **sans défaut**, preuves en §5 :
- `l0…l6`, moyennes glissantes et écart-type : jours ≤ o, absences en NaN (C2) ;
- `_next` des lignes d'apprentissage : promotions réalisées traitées comme un plan parfait, choix explicite
  (C4) ;
- prix lu à l'origine et reporté du passé seulement ; un prix catalogue n'est jamais recopié sur
  l'historique, M03 l'interdit (ING-19) (C5) ;
- parité apprentissage / prévision (C6) ;
- isolation des espaces : aucun état global (C7) ;
- `src/features/build.py` (xgboost) : invariant aux ventes futures pour h = 7, 14, 28, puisque la
  configuration impose des lags ≥ horizon.

## 4. Architecture et caractéristiques retenues

### 4.1 Contrat versionné

`src/features/contract.py` est en version 2 ; le document `CONTRAT_CARACTERISTIQUES.md` en est généré et un
test le contrôle.
- **Description.** Pour chacune des 50 entrées : nom, définition, type, provenance, disponibilité à
  l'origine et traitement des absences. Les entrées à motif `{c}` et `{event}` couvrent plusieurs colonnes.
- **Liste positive.** Une colonne hors contrat est refusée à l'apprentissage.
- **Publication.** Version et empreinte SHA-256 sont publiées dans `run.json` (`feature_contract`),
  `feature_contract.json` et la description du modèle.

### 4.2 Variables retenues

Ce sont les mêmes familles qu'avant, sans nouvelle variable :

| Famille | Caractéristiques |
|---|---|
| lags | `l0…l6` |
| fenêtres | `m7…m364`, `sd28`, `zero28` |
| tendance et intermittence | `trend`, `nz_mean56`, `since_sale`, `age` |
| agrégats | `prod_m28`, `store_m28`, `prod_trend`, `share_prod`, `store_dow_ratio`, `tot_dow_ratio` |
| même jour de semaine | `wd1…wd8`, `wd_mean4` |
| calendrier | `dow`, `dom`, `month`, `month_end`, fériés et événements |
| an dernier | `ly*` |
| prix et promotions | `price_o_rel`, `{c}_hist28`, `{c}_next`, `{c}_t` |
| identifiants | `store`, `product` |
| conception | `h` |
| mise à l'échelle | `level` |

### 4.3 Compatibilité des anciens artefacts

Un modèle sérialisé sans `feature_version` est en version 1 : ses caractéristiques sont recalculées comme à
son entraînement. Un ré-apprentissage garde la version du modèle.

Preuve : deux modèles figés au code de `4b62d92` (`tests/module04/fixtures/`), l'un avec et l'autre sans
les variables « an dernier », prévoient au 1e-9 près.

### 4.4 Construction

- La matrice d'apprentissage est remplie en place : une seule allocation, sans concaténation de copies.
- Le calendrier et les codes d'identifiants sont mis en cache par panneau.
- La réserve interne est au moins égale à l'horizon.
- Le pas entre origines est libre pour h > 7, jamais multiple de 7, afin de borner la matrice à environ
  2,5 M lignes (D-M04-38).
- Les profils L03 ne sont pas utilisés comme caractéristiques : le coût par ligne serait disproportionné, et
  la décision relève de L07.

## 5. Preuves (tests)

`tests/module04/test_m04_l04_features.py` contient 35 tests (paramètres compris), tous réussis. Ils couvrent :
- **Ventes futures modifiées** : caractéristiques à une origine antérieure **identiques** pour h = 7, 14,
  28 et 90.
- **Contrôle négatif** : une caractéristique qui lit la vente de o + 1 est détectée par le même test.
- **Promotions futures modifiées sans plan** : prévisions identiques.
- **Plan disponible à l'origine** : un plan connu avant l'origine est utilisé ; publié après l'origine, il
  est ignoré.
- **Parité apprentissage / prévision** : vecteurs identiques pour une même origine et un même scénario
  (h = 7, 14, 28).
- **Jours manquants contre vrais zéros** : `l*` à NaN contre 0, `zero28`, `m7` et `age` distincts.
- **Séries courtes (3 jours), inconnues, intermittentes et entièrement nulles** : aucune valeur infinie ;
  une série inconnue reçoit une prévision finie.
- **Agrégats** : égaux au calcul manuel. Un jour inconnu n'est pas un zéro ; aucun epsilon.
- **Identifiants composites** : un séparateur seul est conservé, une ambiguïté est refusée (modèle et
  chargement). Les codes Unicode et à zéros initiaux sont préservés.
- **Indépendance des espaces** : un autre espace entraîné dans le même processus ne change rien.
- **Contrat** : toutes les colonnes y figurent pour chaque horizon ; document à jour.
- **Anciens modèles sérialisés** : prévisions identiques.
- **De bout en bout** : `run_training` à l'horizon 14 avec LightGBM. Le contrat est publié et les
  prévisions de validation sont finies jusqu'à h = 14.

Résultats (Windows, Python 3.14.1, arbre de travail de ce rapport) :
- **`tests/module04`** : 155 réussis, 6 xfail : ML-01, ML-03 ×2, ML-05 ×2 et ML-07, tous connus. Aucun
  XPASS.
- **Tests ciblés** unit, integration et module03 des modules touchés (`global_gbm`, `load`, `keys`,
  `train`) : **259 réussis** (journal QA 232), dont `test_last_year`, `test_level_scaling`, `test_pipeline`,
  `test_plan_flow`, `test_m03_contract*` et `test_m03_integrity`.
- **Lint bloquant** : 0.
- **Suite complète** : CI de la PR #28.

## 6. Mesures avant / après

Benchmark `tests/performance/benchmark_features.py` : construction du jeu d'apprentissage complet de `fit`,
sans LightGBM. Entreprise synthétique sur 730 jours. Fichier `docs/module_04/benchmark/features_l04.json`,
journaux 230 (avant) et 231 (après).

| Séries | Horizon | Lignes × colonnes | Construction avant → après | RSS de crête avant → après |
|---:|---:|---|---|---|
| 100 | 7 | 392 584 × 42 | 2,62 s → 1,05 s | 224 → 157 Mio |
| 500 | 7 | 1 963 386 × 42 | 3,65 s → 1,68 s | 822 → 495 Mio |
| 2 000 | 7 | 1 965 631 × 42 | 2,09 s → 1,12 s | 979 → 663 Mio |
| 2 000 | 14 | 1 950 942 × 42 | impossible → 0,81 s | — → 664 Mio |
| 2 000 | 28 | 2 023 797 × 42 | impossible → 0,72 s | — → 679 Mio |
| 100 | 90 | 2 151 438 × 42 | impossible → 3,16 s | — → 485 Mio |
| 2 000 | 90 | 2 312 410 × 42 | impossible → 0,68 s | — → 758 Mio |

À l'horizon 7, les lignes, les colonnes et le pas des origines sont identiques avant et après. Ces mesures
décrivent cette machine ; aucun seuil universel n'en est tiré.

**Sonde de non-dégradation** (`probe_m04_l04_features.py`, `benchmark/probe_l04_features.json`,
journal 233). Conditions : LightGBM avec les paramètres du moteur, horizon 7, **validation** de
développement en scénario sans plan, une graine.

| Entreprise | weekly_WAPE v1 | weekly_WAPE v2 |
|---|---|---|
| longue | 0,1079 | 0,1063 |
| courte | 0,1534 | 0,1535 |

Les deux versions sont équivalentes, dans le bruit de graine connu (ML-11, environ 9 %). Aucun réglage n'a
été choisi d'après ces chiffres, et le test n'a pas été lu.

## 7. Limites et risques

- **Précision aux horizons 14, 28 et 90 non mesurée.** Les caractéristiques sont valides, mais
  l'interface doit continuer à afficher « non évalué » au-delà de l'horizon mesuré (D-M04-05) jusqu'à L08.
- **Apprentissage en « plan parfait ».** Sans plan, les jours de promotion restent sous-prévus (biais
  publié en L02). Ce prix de l'absence de plan n'est pas corrigé ici.
- **Horizon 90.** Peu d'origines par série, car le pas d'origine grandit pour borner la matrice. La réserve
  interne ne compte qu'une origine sur un historique de 2 ans. À requalifier en L06 et L08.
- **Clés ambiguës refusées.** Un espace dont deux codes se confondent par le séparateur « / » ne peut plus
  être entraîné : il devra renommer ses codes. C'est voulu, car la fusion silencieuse était fausse.
- **Les modèles v1 gardent leurs défauts d'origine** : epsilon, jours inconnus comptés comme zéros, magasin
  « / » à −1. Un nouvel entraînement les met en v2.
- Avertissement LightGBM `eval_set` toujours présent (ML-07, L05).
- Réserves hors registre ML : SEC-06 et SEC-07 restent ouverts, ING-16 et ING-24 partiels.

## 8. Hors périmètre respecté

- Aucun nouveau modèle, aucun réglage lourd. L05 n'est pas commencé.
- Aucune nouvelle dépendance, aucun Docker local, un traitement lourd à la fois.
- Jeu final scellé ; banc L00 non relancé.
- Aucune donnée réelle, aucun dataset M03 modifié.
- Aucune fusion, aucun déploiement.
