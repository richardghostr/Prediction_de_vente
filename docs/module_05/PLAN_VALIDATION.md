# M05 — Plan de validation

## 1. Séparation des données

| Usage | Données | Règle |
|---|---|---|
| Développement | Graines synthétiques 50501-50599 ; données publiques déjà autorisées, **parties de développement seulement** | Libre ; publié |
| Sélection des politiques (L08) | Graines 52001-52020 | Lues une fois par décision de sélection ; règles fixées avant |
| Validation finale (L11) | Graines 95001-95010, réservées dès L00 et **jamais utilisées** avant L11 | Une seule ouverture ; critères gelés en L08 |
| Interdit | Graines 91001-91005 et 33201 (M04) ; L15 et parties réelles finales M04 (scellées) ; données privées | Jamais lus |

## 2. Entreprises synthétiques indépendantes (L07)

Chacune a sa demande **vraie** (connue du simulateur), ses ventes observées (censurées par ses ruptures), son stock,
ses délais et ses calendriers.

| Entreprise | Traits | Ce qu'elle éprouve |
|---|---|---|
| Supermarché | Forte rotation, révision hebdomadaire, fermetures dominicales | (R, S), calendriers, conservation |
| Commerce électronique | Pics promotionnels, délais courts | Quantiles sur pics, plan futur |
| Réseau multi-magasins | Même produit dans N magasins | Pas de somme de quantiles, agrégats directs |
| Grossiste | Commandes rares et grosses (REEL-BIAIS) | Revue humaine, surstock |
| Saisonnier | Saison et tendance (ML-46) | Horizon évalué, constitution avant saison |
| Pièces détachées | Très faible rotation, intermittent | Couverture par unités, abstention |
| Périssables | Durée de vie courte, péremption **non fournie** | Aucune optimisation de péremption prétendue |
| Historique court | Moins de 6 mois (ML-45) | Niveau B ou C seulement |
| Fournisseur à délais variables | Délai aléatoire, retards | Distribution des délais, protection |
| Ventes seules | Aucun stock ni délai | Niveau B (hypothèses déclarées) ou C, jamais A |

Cas limites communs :

- ruptures prolongées ;
- stock inconnu ;
- livraison retardée ;
- unités incompatibles ;
- reprise après une longue période sans vente (Z1) ;
- prévision indisponible ;
- calendrier incomplet (jours inconnus) ;
- fermeture longue avec constitution de stock à la réouverture.

## 3. Métriques (même population, mêmes scénarios pour toutes les politiques)

| Métrique | Définition |
|---|---|
| Taux de rupture | Part des jours ouverts où le disponible est nul alors que la demande vraie est positive |
| Taux de service par cycle | Part des cycles de réapprovisionnement sans rupture |
| Taux de satisfaction des quantités | Demande servie / demande vraie (synthétique) ; ventes / (ventes + perdues estimées) sur des données réelles, marqué « estimé » |
| Ventes perdues | Observées si le scénario les connaît, sinon estimées, et toujours séparées |
| Stock moyen, surstock | Disponible moyen ; part au-delà de la couverture de N jours |
| Rotation | Ventes / stock moyen |
| Coût total | Seulement si les coûts sont déclarés dans le scénario |
| Fréquence de commande | Commandes par période |
| Couverture des décisions | Part A / B / C, motifs |

## 4. Politiques de référence

Toutes les politiques sont comparées sur la même population et les mêmes scénarios :

- (a) couverture naïve de N jours sur la prévision ponctuelle ;
- (b) `stock_90` actuel utilisé comme niveau cible ;
- (c) (R, S) avec quantiles de protection.

## 5. Critères d'acceptation proposés

Ces critères sont **à geler en L08**. Ils ne sont fixés définitivement qu'avant toute lecture du jeu de sélection.

1. Sur chaque profil couvert au niveau A : satisfaction des quantités ≥ la cible déclarée − 2 points, **et**
   stock moyen ≤ celui de la meilleure référence au même service, + 5 %.
2. Aucune recommandation A pour une série en revue humaine (Z1, ML-45, censure élevée, unité incompatible). Exigence :
   0 cas.
3. Conservation exacte du stock dans 100 % des simulations.
4. Aucune réception planifiée un jour fermé ; aucun jour inconnu traité comme fermé. Exigence : 0 cas.
5. Toute recommandation rejouable à partir de son empreinte (100 %).
6. Part des décisions A, B et C publiée par entreprise. Aucun critère ne récompense une abstention moindre.
7. Ressources : un palier par processus, garde-fou mémoire, temps publié.

## 6. Référence initiale (L00)

- `docs/module_05/benchmark/m05_l00_couverture.json` : couverture et satisfaction des quantités du `stock_90`
  actuel, par profil (sonde 50501) ;
- `tests/module05/test_m05_l00_caracterisation.py` : comportements actuels figés (9 tests).
