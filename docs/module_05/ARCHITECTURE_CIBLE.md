# M05 — Architecture cible du moteur d'aide à la décision de stock

Principe directeur : **aucune quantité plus précise que l'information disponible**. Chaque recommandation porte :

- son niveau de décision (chiffrée, conditionnelle ou abstention) ;
- ses hypothèses ;
- ses sources datées ;
- la politique appliquée.

Aucune commande réelle automatique : l'utilisateur décide.

## 1. Contrat scientifique M04 → M05 (obligatoire)

| # | Règle | Traduction dans le moteur |
|---|---|---|
| C1 | Ventes observées ≠ demande | Toute quantité est dite « ventes probables ». Une demande n'est estimée que si les ruptures sont connues, et l'estimation est marquée « estimée ». |
| C2 | Une rupture masque la demande | Une série dont la part de jours censurés dépasse un seuil (fixé en L03 avant mesure) passe en **revue humaine**. |
| C3 | Prévision nulle ≠ abandon | Le motif `zero_observe` (Z1) n'est jamais une raison d'arrêter le réapprovisionnement. La série passe en **revue humaine**, avec un stock minimal déclaré ou simulé. |
| C4 | Fourchette absente ou non étalonnée → jamais inventée | Sans quantile étalonné au niveau et à la durée de protection, il n'y a **pas** de stock de sécurité chiffré, au mieux une simulation conditionnelle. |
| C5 | Horizon non évalué identifié | Une durée de protection au-delà de l'horizon évalué ne donne qu'une recommandation conditionnelle, avec avertissement. |
| C6 | Pas de somme de quantiles journaliers | La demande sur la durée de protection (délai + révision) vient d'un étalonnage **direct** des totaux sur cette durée, ou d'une simulation par trajectoires. |
| C7 | Unités et devises jamais fusionnées | Les contrôles d'unité portent sur le stock, les commandes, les conditionnements et les coûts. Une unité incompatible donne une abstention. |
| C8 | Fermeture confirmée respectée | Aucune livraison un jour fermé (calendrier de livraison distinct). Le stock nécessaire à la réouverture est constitué avant la fermeture. |
| C9 | Jour inconnu ≠ fermé | Un jour inconnu n'est ni une fermeture ni un zéro. S'il tombe dans une durée de protection, il est signalé. |
| C10 | Absence d'alerte ≠ stabilité | Le suivi des décisions publie l'écart toléré et l'effectif. |
| C11 | Réserves M04 | Elles sont reprises dans les conditions d'emploi : ML-45 (pas de fourchette sur historique court), ML-46 (saisonnier à tendance), REEL-BIAIS (commandes intermittentes sous-prévues), REEL-Z1. |

## 2. Niveaux de décision

| Niveau | Conditions (toutes requises) | Ce qui est affiché |
|---|---|---|
| **A — recommandation chiffrée** | Stock disponible connu et daté, dans la limite de fraîcheur. Commandes ouvertes connues ou déclarées nulles. Délai connu, ou distribution de délais mesurée. Quantile étalonné pour la durée de protection. Durée de protection dans l'horizon évalué. Unités compatibles. Série hors revue humaine (pas de Z1, censure sous le seuil, profil admissible). | Quantité suggérée, point de commande, date limite, hypothèses et sources |
| **B — simulation conditionnelle** | Une donnée opérationnelle manque (stock, délai) et l'utilisateur la remplace par une **hypothèse déclarée**. Ou l'horizon n'est pas évalué. Ou seul un étalonnage commun existe pour un profil difficile. | « Si votre stock est X et votre délai Y, alors… » : plusieurs scénarios, jamais une quantité unique présentée comme sûre |
| **C — abstention ou validation humaine** | Aucun quantile (ML-45). Z1 ou reprise après longue période sans vente. Unité incompatible. Stock inconnu sans hypothèse. Censure élevée. Commandes intermittentes de détaillants (REEL-BIAIS). Prévision indisponible. | Motif, données manquantes, action proposée (déclarer, vérifier, décider) |

## 3. Données opérationnelles : contrat `horizon.inventory` (L01)

Chaque valeur porte sa **date d'effet** et sa **date de connaissance**. Une décision au jour *t* ne lit que ce qui
était connu à *t*. Origine de chaque champ :

- **obligatoire** pour le niveau A ;
- **facultatif** ;
- **déclaré** par l'utilisateur (hypothèse) ;
- **inconnu** : jamais remplacé par une valeur par défaut silencieuse.

| Bloc | Champs | Origine |
|---|---|---|
| Position de stock | Physique, disponible, réservé, en transit ; date de relevé ; unité | Disponible : obligatoire (A). Les autres : facultatifs |
| Commandes ouvertes | Fournisseur, quantité, unité, date de commande, date de réception prévue, statut | Obligatoire (A), « aucune » devant être déclarée explicitement |
| Réceptions | Quantité reçue, date réelle, lien avec la commande | Facultatif ; sert à mesurer les délais |
| Délais fournisseur | Délai nominal déclaré ; délais mesurés (distribution) ; jours de livraison | Déclaré ou mesuré, l'un des deux pour A |
| Contraintes | Minimum de commande, multiple ou conditionnement, plafond, cadence de révision | Facultatives, déclarées |
| Calendriers | Ouverture (M04 L-A), livraison, fournisseur | Déclarés ; un jour inconnu reste inconnu |
| Coûts | Achat, possession (taux), commande (fixe), rupture (ou niveau de service cible) | Facultatifs. Sans coût, la politique est choisie par **niveau de service** déclaré, jamais par un coût supposé |
| Péremption | Durée de vie, dates de lots | Facultative. Sans ces données, **aucune** optimisation de péremption n'est prétendue |

## 4. Modules (package `src/inventory/`, sans dépendance FastAPI)

```text
contract.py      contrat horizon.inventory, validation, origines des champs, unités (L01)
snapshot.py      lecture « telle que connue à t », fraîcheur, provenance (L01)
position.py      position de stock projetée jour par jour : disponible + en transit − ventes probables,
                 réceptions et calendriers (L02)
protection.py    demande sur la durée de protection : étalonnage direct des totaux sur L+R jours,
                 ou trajectoires simulées ; abstention motivée (L03)
eligibility.py   niveau de décision A/B/C et motifs (L03, L06)
policies/        couverture en jours, point de commande (s, Q), min-max (s, S), révision périodique (R, S),
                 stock de sécurité empirique, quantiles de protection, EOQ conditionnelle (L04, L05)
constraints.py   minimum, multiples, plafonds, coûts ; arrondis tracés (L05)
simulate.py      simulateur chronologique, indépendant des politiques testées (L07)
backtest.py      rejeu décisionnel par origine, métriques de service et de coût (L08)
recommend.py     recommandations versionnées (empreinte, données, prévision, politique) (L09)
journal          décisions émises, puis observées (L10, sur le modèle du journal M04)
```

Dans l'interface : un onglet « Réapprovisionnement » (L09) avec routes `/api/spaces/{space}/inventory/...`, protégées
par le RBAC, le CSRF et les limites de M02.

## 5. Politiques étudiées (aucune adoptée d'office)

| Politique | Hypothèses | Données requises | Limites | Profils adaptés a priori |
|---|---|---|---|---|
| Couverture en jours | Demande assez stable | Stock, prévision | Pas de risque explicite | Réguliers à fort volume |
| Point de commande (s, Q) | Suivi continu, délai connu | Stock en continu, délai, quantiles L | Révision réelle souvent périodique | Réguliers, fournisseurs fiables |
| Min-max (s, S) | Idem, commandes de taille variable | Idem + S | Réglage de deux paramètres | Volumes moyens, minimums de commande |
| Révision périodique (R, S) | Commandes à date fixe | Quantiles sur R+L | Stock plus élevé que (s, Q) | Supermarché, commandes hebdomadaires |
| Stock de sécurité empirique | Erreurs passées représentatives | Erreurs étalonnées sur la durée de protection | Non stationnarité | Tous, si l'effectif suffit |
| Quantiles de protection | Quantiles étalonnés sur L+R | Table directe sur L+R | ML-45 sur historique court | Tous profils étalonnés |
| EOQ | Demande stable, coûts connus, pas de rupture | Coûts de commande et de possession | Fausse sans coûts réels | Réguliers **avec** coûts déclarés seulement |

Les profils difficiles (intermittent, commandes rares, Z1, historique court, saisonnier) sont traités en L06, par
simulation conditionnelle ou revue humaine par défaut.

## 6. Simulation et validation

Le simulateur rejoue jour par jour :

1. réceptions ;
2. ventes servies = min(demande, disponible) ;
3. ventes perdues **estimées** ;
4. révisions ;
5. commandes ;
6. calendriers.

La demande vient de scénarios **indépendants des politiques testées** : synthétiques à vérité connue, ou réels avec
une demande observée seulement hors rupture. Métriques :

- taux de rupture ;
- taux de service par cycle ;
- taux de satisfaction des quantités ;
- ventes perdues estimées, séparées des observées ;
- stock moyen et surstock ;
- rotation ;
- coût total si les coûts sont connus ;
- fréquence des commandes ;
- part des recommandations A, B et C.

La comparaison se fait sur la même population et les mêmes scénarios que les politiques simples (`PLAN_VALIDATION.md`).
