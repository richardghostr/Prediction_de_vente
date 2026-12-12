# Méthodologie

Tous les paramètres cités ici sont dans [configs/pipeline.yaml](../configs/pipeline.yaml), la seule
source de paramètres du projet.

## 1. Problème

| | Choix | Raison |
|---|---|---|
| Unité de prévision | série = magasin × produit, au jour | granularité des données et des décisions de commande |
| Cible | `quantity` (unités vendues) | on commande des unités ; le CA (`value` = quantité × prix dans 99,9 % des lignes) se déduit |
| Horizon | 7 jours | cycle de commande hebdomadaire |
| Variables connues à l'avance | `price`, `on_promo` | le prix et les promotions sont planifiés par l'entreprise |

À l'inférence, si le plan prix/promo n'est pas fourni, le dernier prix est prolongé et aucune
promotion n'est supposée. Cette hypothèse est **signalée** dans chaque réponse.

### Prix « reporté » (`data.carried_forward`)

Quand le prix n'existe que dans les lignes de vente (cas courant des tickets de caisse), il n'est
connu **que les jours où le produit s'est vendu** ; les autres jours reçoivent le dernier prix vu.
Un changement de prix signale alors à lui seul qu'une vente a eu lieu : sur un jeu réel, la
probabilité d'une vente passe de 8,5 % à 98,5 % le jour où le prix change. Donner ce prix futur au
modèle est une **fuite**. Ces variables sont listées dans `data.carried_forward` : pour chaque jour
futur, backtest comme production, elles valent la dernière valeur connue **à l'origine**, et le
modèle n'utilise pas leur valeur du jour prévu. Conséquence assumée : pour ces données, l'effet d'un
changement de prix ne peut pas être simulé (l'interface le dit). Un vrai plan tarifaire (fichier de
prix daté) n'est pas concerné.

## 2. Données et découpage

Les trois fichiers fournis sont le découpage officiel : chronologiques, sans chevauchement,
15 séries complètes (aucun trou, aucun doublon).

| Période | Dates | Rôle |
|---|---|---|
| train | 2024-01-01 → 2025-06-30 (18 mois) | apprentissage, EDA, audit qualité |
| validation | 2025-07-01 → 2025-09-30 | comparaison des modèles et sélection |
| test | 2025-10-01 → 2025-12-31 | évaluation finale unique (scellé jusque-là) |

- Les originaux (`data/interim/`) ne sont jamais modifiés. Ils sont copiés dans `data/raw/sales/`
  avec une empreinte SHA-256, vérifiée à chaque chargement.
- L'entraînement ne charge **pas** le fichier de test : `load_sales(splits=("train", "validation"))`.
- Les cibles ne sont jamais modifiées : pas de plafonnement, pas d'imputation. Un jour manquant
  reçoit une cible vide, qui est ignorée à l'apprentissage et à l'évaluation.

### Qualité et quarantaine

L'audit qualité ([src/data/quality.py](../src/data/quality.py)) porte sur **le train uniquement** :
- `level_vs_peers > 20` : la médiane de la série dépasse 20 fois celle des autres séries du même
  produit. Cela signale **S001/P002**, de niveau ≈ 1,3 × 10⁶ fois les autres (croissance
  exponentielle jusqu'à 10¹⁴ dans le train) ;
- `inactive` : 90 jours consécutifs sans vente (4 séries, produits arrêtés).

La série corrompue n'est pas « réparée » : sa vraie valeur est inconnaissable. Elle est mise en
**quarantaine**, c'est-à-dire exclue de l'entraînement et des métriques. La décision est écrite
dans la configuration (`data.excluded_series`), pas dans le code. Les séries inactives sont gardées :
prévoir zéro pour un produit arrêté est une prévision correcte et utile.

## 3. Protocole d'évaluation : backtest à origine glissante

Sur chaque période évaluée, une origine `o` est placée chaque semaine (`validation.step_days: 7`) :

- le modèle reçoit l'historique des ventes **≤ o** ;
- pour les jours o+1 … o+7, il ne reçoit que la date, la série, le prix et la promo, avec la cible
  effacée ([src/evaluation/backtest.py](../src/evaluation/backtest.py)) ;
- chaque jour de la période est prévu exactement une fois ;
- validation et test comptent chacun 14 origines.

**Tous les modèles, références comprises, passent par ce même code**, sur les mêmes lignes et avec
les mêmes métriques. Un test vérifie que les ensembles évalués sont identiques. La comparaison est
donc équitable.

## 4. Variables explicatives (LightGBM global « à l'origine »)

([src/models/global_gbm.py](../src/models/global_gbm.py)) Chaque exemple d'apprentissage est un
triplet (série, origine o, horizon h = 1…7) : les variables sont calculées **avec les ventes ≤ o**
exactement comme au moment de la prévision, et la cible est la vente du jour o+h. Le modèle voit donc
les ventes des derniers jours (lag 0 à 6), ce que l'ancienne stratégie « lag ≥ 7 » interdisait, sans
aucune fuite : c'est la même information que celle dont on dispose le jour où l'on commande.

| Groupe | Variables (calculées à l'origine o) |
|---|---|
| Récent | ventes des 7 derniers jours, moyennes 7/14/28/56/112/364 jours, écart-type et part de jours nuls sur 28 jours, tendance, moyenne des jours avec vente, jours depuis la dernière vente, ancienneté |
| Jour visé (o+h) | mêmes jours de semaine passés (1, 2, 3, 4 et 8 semaines), leur moyenne, profil jour de semaine du magasin et de l'ensemble, jour de semaine, jour du mois, mois, fin de mois, horizon |
| Global | niveau 28 jours du produit (tous magasins) et du magasin, tendance du produit, part de la série dans son produit, codes magasin et produit |
| Événements | jours fériés du pays choisi, Black Friday, avant Noël, 31 décembre (jour visé) |
| Prix, promo | prix relatif à l'origine ; prix et promo du jour visé **seulement s'ils sont planifiés** (pas pour une variable reportée, § 1) |

Les origines d'apprentissage sont espacées de 1 à 7 jours selon la taille des données (au plus
2,5 millions de lignes). Des tests vérifient que modifier les ventes futures, ou empoisonner
l'historique après l'origine, ne change aucune prévision, et que prévoir une seule série donne le
même résultat que le panel complet.

## 5. Modèles candidats

Du plus simple au plus complexe (cet ordre sert à la règle de sélection) :

| Modèle | Principe |
|---|---|
| `naive` | dernière vente connue |
| `seasonal_naive` | vente du même jour la semaine précédente |
| `weekday_mean` | moyenne des 4 mêmes jours de semaine précédents |
| `ets` | Holt-Winters par série (tendance amortie, saisonnalité hebdomadaire additive), sur les 365 derniers jours |
| `lightgbm` | modèle global à l'origine (§ 4), objectif Tweedie (puissance 1,2), arrêt anticipé |
| `ensemble` | moyenne simple de `weekday_mean`, `ets` et `lightgbm` |

- **Objectif Tweedie** : la cible est un comptage, souvent nul. On prédit directement des unités,
  sans transformation logarithmique, donc sans biais de retransformation à corriger.
- **Nombre d'arbres** : choisi par arrêt anticipé sur les derniers jours du **train** (holdout
  interne). La validation n'est utilisée que pour comparer les modèles. Le modèle est ensuite
  réentraîné sur tout le train avec ce nombre d'arbres.
- **Ensemble** : ses prévisions de validation et de test sont la moyenne exacte de celles de ses
  membres, sur les mêmes lignes ; il passe la même règle de sélection (il est jugé le plus complexe).
- L'ancien LightGBM/XGBoost « lag ≥ 7 » ([src/models/gbm.py](../src/models/gbm.py)) n'est plus
  candidat ; il reste lisible pour recharger les anciens runs.
- **Graine fixe** (42), LightGBM en mode déterministe : deux exécutions donnent des métriques
  identiques, ce qu'un test vérifie.

## 6. Métriques

| Métrique | Rôle |
|---|---|
| **WAPE** = Σ\|y−ŷ\| / Σy | **critère principal** : part du volume mal prévue, robuste aux ventes nulles |
| WAPE hebdo | même calcul sur les totaux 7 jours par série : l'erreur qui compte pour une commande hebdomadaire |
| MAE, RMSE | erreur en unités (le RMSE pénalise les grosses erreurs) |
| Biais = Σ(ŷ−y) / Σy | négatif = sous-prévision (risque de rupture) |
| MASE | MAE / MAE du naïf saisonnier sur le train ; < 1 = mieux que la référence |
| R², MAPE | informatifs seulement : le R² est gonflé par les écarts de niveau entre séries, et le MAPE est indéfini sur les zéros |

## 7. Sélection, évaluation finale, production

1. **Règle fixée avant l'expérience** : on retient la WAPE de validation minimale. À moins de
   0,01 près, le modèle **le plus simple** l'emporte : un gain inférieur à un point ne justifie
   pas plus de complexité. Si même le meilleur atteint une WAPE ≥ 1, il ne fait pas mieux qu'une
   prévision « zéro partout » : la sélection l'écrit, et l'interface classe la fiabilité
   « insuffisante » avec une alerte critique (biais et WAPE hebdomadaire en mode Expert).
2. Chaque candidat est réentraîné sur train + validation (mêmes hyperparamètres).
3. **Évaluation unique sur le test** (`python -m src.evaluation.report`) : tous les candidats sont
   évalués pour information, et l'analyse détaillée (horizon, série, jour, promo, mois, résidus)
   porte sur le modèle retenu. Le run est marqué `test_evaluated` ; une seconde évaluation est
   signalée par un avertissement.
4. **Production** : le modèle retenu est réentraîné sur les trois périodes. Cette étape est refusée
   si le test n'a pas été évalué ou si les données sources ont changé.

## 8. Données d'entreprise (espaces)

Le même pipeline est rejoué pour chaque entreprise sur ses propres données
([docs/entreprise.md](entreprise.md)). Ce qui change :
- **Découpage** : automatique selon la durée d'historique. Le test = les 91, 56 ou 28 derniers jours,
  la validation = la même durée juste avant ; c'est toujours chronologique.
- **Ruptures** : si une colonne de stock est fournie, les jours de stock de fin de journée ≤ 0 sont
  exclus de l'apprentissage et des métriques, car la vente y est une borne basse de la demande.
- **Jours absents** : interprétés comme « aucune vente » ou « inconnus », selon le choix explicite
  de l'utilisateur.
- **Quarantaine** : proposée par l'audit, soit niveau > 20× les autres magasins, soit croissance
  > 50× entre les 90 premiers et les 90 derniers jours. Elle est **décidée par l'utilisateur**.

## 9. Inférence

Un seul chemin ([src/inference/predict.py](../src/inference/predict.py)), utilisé par la CLI, l'API
et l'interface :
- il valide le schéma de l'historique, comme à l'entraînement ;
- il complète le calendrier sans inventer de ventes ;
- il prend le plan futur de prix et de promo s'il est fourni, sinon applique l'hypothèse signalée ;
- au-delà de 7 jours, il prévoit par blocs de 7 en réinjectant ses propres prévisions. Cette
  précision **n'a pas été mesurée**, et un avertissement le dit ;
- il signale aussi : les séries en quarantaine, les séries inconnues, un historique trop court
  (< 35 jours) et des versions de bibliothèques différentes de l'entraînement.

## 10. Lire la prévision selon le type de ventes (phase 2)

Chaque piste a d'abord été **mesurée sur la validation** (test non utilisé), sur Favorita et
teeka-sarl. Seules celles qui apportent quelque chose sont en service.

### Profil de demande ([src/data/demand.py](../src/data/demand.py))

Classement de Syntetos et Boylan, calculé sur le **train** : ADI (intervalle moyen entre deux ventes)
et CV² (variabilité des quantités vendues). Profils : régulier, variable, intermittent, rare et par
gros volumes, trop peu de ventes (< 5 jours de vente), nouveau (absent du train).

| Part du volume du train | Favorita | teeka-sarl |
|---|---|---|
| « régulier » | 95 % | < 1 % |
| « rare, gros volumes » | < 1 % | 90 % |

**Un modèle par profil ? Non.** Sur la validation, le LightGBM global est le meilleur ou à moins de
0,01 du meilleur dans chaque profil, au jour comme à la semaine : router par profil n'apporterait
presque rien et ajouterait un choix de plus à sur-ajuster. Le profil sert à **lire** la prévision :
pour les profils autres que « régulier », l'interface montre l'erreur et la fiabilité **à la
semaine** (teeka-sarl, profil rare : WAPE 1,20 au jour, 0,75 à la semaine).

### Cohérence avec le total du magasin

Les prévisions par produit sont additionnées (approche ascendante) : la somme est cohérente par
construction. On a mesuré l'alternative « descendante » (prévoir le total avec un ETS, puis répartir) :

| Validation | total magasin, somme des produits | total, ETS direct | produits ramenés à l'ETS |
|---|---|---|---|
| teeka-sarl | **0,301** | 0,322 | 1,183 (contre 1,144) |
| Favorita | **0,120** | 0,128 | 0,161 (contre 0,154) |

La somme des produits est déjà le meilleur total, et réconcilier dégrade les produits : **non
retenu**. La fiabilité du total est affichée (tableau de bord, alertes) : chez teeka-sarl, le total
du magasin se trompe de 28 % par jour au test, contre 96 % produit par produit.

### Correction du biais : non retenue

Un facteur appris sur la 1re moitié des origines de validation, appliqué à la 2nde, dégrade la WAPE
sur les deux jeux (teeka 1,135 → 1,150 ; Favorita 0,156 → 0,163).

### Quantiles et stock conseillé ([src/models/uncertainty.py](../src/models/uncertainty.py))

« 90 % de chances que la demande de la semaine ne dépasse pas X ». Méthodes comparées (étalonnage
sur les 7 premières origines de validation, contrôle sur les 6 suivantes) : loi de Poisson autour de
la prévision, rapport réel/prévu global, **rapport réel/prévu par tranche de niveau prévu** (retenue :
couverture la plus juste et plus faible perte pinball pour les niveaux 80 à 95 %, au jour comme à la
semaine ; Poisson sous-couvre nettement Favorita : 74 % au lieu de 90 % à la semaine).

En production : tables étalonnées sur **toute la validation** du modèle retenu (`quantiles.json`),
vérifiées une fois sur le **test** (rapport, page Fiabilité). Résultats au test :

| Couverture du quantile 90 % | jour | semaine |
|---|---|---|
| Favorita | 90,6 % | 90,2 % |
| teeka-sarl | 94,2 % | 91,9 % |
| démonstration (15 séries, peu de données d'étalonnage) | 85,0 % | 88,8 % |

La fourchette 80 % affichée = quantiles 10 % et 90 % au jour ; le stock conseillé = quantile 90 %
de la somme des 7 prochains jours. Avec beaucoup de jours sans vente, les petits niveaux sont
« sur-couverts » (un quantile nul couvre une vente nulle) : c'est attendu pour des comptages.
Un run antérieur est complété sans ré-entraînement par `enrich_run` (mêmes fichiers de prévisions).

### Commandes exceptionnelles et ruptures probables : non retenues

Variantes appliquées aux seules cibles et historique du **train**, ventes de validation brutes
(on mesure sur les vraies ventes) ; LightGBM ré-entraîné à chaque fois, mêmes origines.

| Validation (WAPE jour / semaine / biais) | Favorita | teeka-sarl |
|---|---|---|
| référence | 0,1536 / 0,084 / −0,6 % | 1,1437 / 0,712 / −6,7 % |
| plafond au quantile 99 % de la série | 0,1534 / 0,084 / −3,1 % | 1,1196 / 0,695 / −11,8 % |
| plafond à 10 × la médiane de la série | 0,1561 / 0,085 / −0,5 % | 1,0947 / 0,684 / −18,2 % |
| suites de zéros improbables (séries régulières) marquées inconnues | 0,1609 / 0,086 / −0,2 % | 1,1469 / 0,712 / −6,0 % |

Plafonner les grosses commandes fait baisser la WAPE de teeka-sarl, mais **en creusant la
sous-prévision** (jusqu'à −18 %, en retirant 20 % du volume appris) : sur des ventes par gros
volumes, la WAPE récompense une prévision tirée vers le bas, alors que le magasin manquerait de
stock. Ce serait améliorer le score en modifiant les données : refusé. Deviner des ruptures sans
colonne de stock n'aide nulle part. Une colonne de stock reste le seul moyen fiable (§ 8).

## 11. Suivi des prévisions dans le temps ([src/evaluation/tracking.py](../src/evaluation/tracking.py))

Le modèle en service est entraîné jusqu'au dernier jour importé, T (`production_trained_through`).
Quand l'entreprise importe ensuite ses nouvelles ventes, l'application rejoue **ce que ce modèle
aurait prévu** chaque semaine depuis T : origines T, T+7, T+14…, historique limité à l'origine,
7 jours prévus, comparés aux ventes réelles. Seules les semaines complètes comptent. C'est le
protocole du test (§ 3), appliqué à des ventes que le modèle n'a jamais vues : les chiffres se
comparent directement à ceux du test.

**Vérification.** Le même code, rejoué sur la période de test de teeka-sarl avec le modèle
entraîné jusqu'à la fin de la validation, redonne exactement les métriques du test : WAPE 0,956792,
WAPE hebdomadaire 0,615061, biais −19,07 %, 443 482 lignes. Le calcul tourne en arrière-plan (environ
7 minutes pour 13 semaines sur teeka-sarl) et son résultat est enregistré dans le run
(`tracking.json`), recalculé seulement quand les données changent.

**Référence.** Les semaines du test (`analysis.by_origin` de `metrics_test.json`) : moyenne et pire
semaine de la WAPE hebdomadaire, biais.

**Règle**, en WAPE hebdomadaire :

| Statut | Condition |
|---|---|
| dégradée | moyenne des 4 dernières semaines > pire semaine du test **et** > 1,25 × moyenne du test ; ou 3 dernières semaines toutes > pire semaine du test |
| à surveiller | 2 dernières semaines > pire semaine du test ; ou, sur 4 semaines, biais écarté de plus de 10 points de celui du test ; ou stock conseillé (quantile 90 %) suffisant moins de 75 % du temps |
| stable | sinon ; au-delà de 8 semaines, une mise à jour est simplement conseillée |

**Comment la règle a été fixée.** Une première version, écrite a priori, déclarait « dégradée »
dès 2 semaines au-dessus de la pire semaine du test ou une moyenne de 4 semaines > 1,25 × le test,
et « à surveiller » dès une seule semaine au-dessus de la pire. Le test de bout en bout l'a prise en
défaut : sur des ventes **sans aucun changement**, elle concluait « dégradée ». Avec peu de séries,
l'erreur d'une semaine varie beaucoup, et la pire semaine du test (9 à 14 semaines) est souvent
dépassée par hasard. La règle a donc été calibrée par simulation, **uniquement sur données
synthétiques** (jamais sur les données des entreprises). Protocole : le modèle du jeu de test est
entraîné sur 2023, puis 9 semaines de ventes nouvelles sont ajoutées, issues du même processus avec
un autre tirage, avec ou sans dérive. On compte les cas où le statut apparaît au moins une fois sur
ces 9 semaines, en le recalculant après chaque semaine comme à chaque import.

| Scénario (nombre de tirages) | 1re version : « dégradée » | Règle retenue : « dégradée » | Règle retenue : « à surveiller » |
|---|---|---|---|
| aucun changement (40) | 30 % | 5 % | 8 % |
| ventes plus erratiques, × U(0,3 ; 1,7) (15) | 100 % | 80 % | 60 % |
| grosses commandes aléatoires, 5 % des jours × 4 (15) | 100 % | 80 % | 73 % |
| profil de la semaine inversé (15) | 47 % | 7 % | 20 % |
| niveau × 3 d'un coup (5) | 100 % | 100 % | 100 % |

Lecture :
- Le profil de semaine inversé et le saut de niveau sont **absorbés** par le modèle, qui s'appuie
  sur les ventes des semaines précédentes. Après le saut, seule la première semaine est fausse
  (WAPE 0,68), puis l'erreur revient au niveau du test. Après 9 semaines, 60 % de ces cas sont de
  nouveau « stables ». C'est le comportement attendu : il n'y a plus rien à corriger.
- « À surveiller » n'est pas déclenché par une seule mauvaise semaine (50 % de fausses alertes
  sinon).

**Limites.**
- Calibrage fait sur 4 séries synthétiques : c'est le cas le plus bruité. Avec des milliers de
  séries, l'erreur hebdomadaire varie beaucoup moins, et la règle, relative aux semaines du test,
  s'y adapte d'elle-même.
- La référence vient d'un seul trimestre de test. Une saison très différente (par exemple Noël
  absent du test) peut déclencher une alerte qui reflète la saison plus que le modèle.
- Le suivi ne réentraîne rien : il signale. Mettre à jour reste une décision de l'utilisateur.

## 12. Plans futurs : promotions décidées à l'avance ([src/workspace/plan.py](../src/workspace/plan.py))

**Constat.** Le backtest (§ 3) donne au modèle les vraies valeurs des variables connues à l'avance
pour les jours prévus : les métriques du test supposent donc que l'entreprise a fourni son plan.
Sans plan, la production suppose « dernier prix connu, aucune promotion ». L'écart a été mesuré en
rejouant le test avec le même modèle, les mêmes origines et les mêmes lignes, et ces valeurs par
défaut à la place des vraies (`ProductionDefaults`, src/evaluation/backtest.py) :

| Test | Avec les promotions réelles (= test publié) | Valeurs par défaut de la production |
|---|---|---|
| Favorita, WAPE jour / semaine / biais | 0,1235 / 0,0721 / −2,6 % | 0,1833 / 0,1516 / −13,9 % |
| Favorita, jours de promotion (93 % des ventes) | WAPE 0,1211, biais −2,4 % | WAPE 0,1857, biais −14,6 % |
| Démo, WAPE jour / semaine / biais | 0,1515 / 0,1062 / −5,8 % | 0,1632 / 0,1165 / −7,5 % |
| Démo, jours de promotion (18 % des ventes) | WAPE 0,1728, biais −11,2 % | WAPE 0,2364, biais −21,0 % |

La mesure indépendante (script hors projet) et la fonction intégrée `report.without_plan` donnent
des valeurs identiques. teeka-sarl n'est pas concernée : aucune variable planifiable.

**Conséquences.**
- Chaque évaluation du test mesure désormais aussi l'erreur « sans plan »
  (`analysis.without_plan` de metrics_test.json), pour toute entreprise dont le modèle utilise
  promotions ou prix. L'application l'affiche : page Fiabilité, carte du plan, alerte du tableau de
  bord si l'écart hebdomadaire est supérieur de plus de 10 %.
- L'entreprise peut déposer son plan. Il est appliqué par le chemin unique de prévision
  (`forecast(..., future=plan)`) : rien n'est réentraîné, rien n'est modifié dans l'historique.

**Plan accepté.**
- Une ligne par jour, ou par période (début, fin), et par produit, pour un magasin ou pour tous.
  Colonnes reconnues comme à l'import (src/workspace/assemble.py).
- Une colonne magasin presque vide est reconnue à son seul nom : sinon une ligne prévue pour un seul
  magasin s'appliquerait à tous.
- Produits reconnus par code ou par nom, y compris quand les ventes affichent « Nom (code) ».
- Promotion « oui » = le niveau habituel de promotion de la série quand l'historique la mesure
  autrement qu'en 0/1, comme le simulateur.
- Un prix vaut jusqu'au prix suivant, ou jusqu'à la fin de sa période.
- Chaque dépôt est une source enregistrée à part, avec ses fichiers d'origine ; les sources se
  superposent, la plus récente l'emportant ; chacune peut être retirée.

**Variables planifiables.** Celles qui sont connues à l'avance, non reconstituées des tickets
(`carried_forward`) et présentes dans l'historique. Dans un espace entreprise, le prix vient des
tickets (§ 4, correctif de fuite de la phase 1) : seules les promotions sont planifiables. Les prix
d'un plan y sont ignorés et signalés.

**Effet attendu.** Le modèle utilise la promotion du jour prévu (`on_promo_t`) et le nombre de jours
de promotion de la semaine prévue (`on_promo_next`). Une promotion relève donc la prévision du jour,
et peut modifier les autres jours de la même semaine pour ce produit ; les autres produits ne
bougent pas (vérifié par test d'intégration, à 1e-12 près). Seuls LightGBM et XGBoost (et un
ensemble qui en contient) utilisent ces variables : avec un autre modèle en service, le plan est
conservé mais sans effet, et l'application le dit.
