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
