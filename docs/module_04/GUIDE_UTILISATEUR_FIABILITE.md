# Lire la page « Fiabilité » : ce que Horizon prévoit et jusqu'où s'y fier

*Pour les responsables de magasin et les gestionnaires de stock. Aucune connaissance en statistiques n'est
nécessaire.*

## Ce que vous voyez en haut de la page

Deux badges, puis une liste de points courts.

| Badge | Ce qu'il veut dire | Que faire |
|---|---|---|
| **Appris sur les données actuelles** | Le modèle a appris sur les données actuellement publiées. | Rien. |
| **Données plus récentes que le modèle** | Vous avez importé, corrigé ou restauré des ventes depuis la préparation des prévisions. | Relancez la préparation (bouton de cette page). Les prévisions affichées restent celles de l'ancien modèle. |
| **Version des données non suivie** | L'espace date d'avant le suivi des versions. | Importez à nouveau vos ventes pour activer le suivi. |
| **Alignement non vérifiable** | Horizon n'arrive pas à lire la version des données publiées. | Signalez-le à votre administrateur. |
| **Méthode actuelle / partielle / ancienne** | Le modèle a été vérifié avec la méthode actuelle, ou avec une méthode plus ancienne et moins complète. | Si la méthode n'est pas « actuelle », relancez la préparation pour profiter des vérifications actuelles. |

## Les points de la fiche

- **Ce que nous prévoyons.** Des **ventes**, pas la demande réelle. Un jour de rupture de stock compte comme
  un jour de faibles ventes. La fiche précise aussi l'unité de vos quantités (pièce, kg…). Si vos produits
  sont dans plusieurs unités, les totaux sont donnés **unité par unité** et ne sont jamais additionnés.
- **Méthode retenue.** Horizon compare plusieurs méthodes, dont des méthodes très simples (« comme la
  semaine dernière »). Il garde la plus fiable sur une période qu'il n'a pas vue pendant l'apprentissage. La
  fiche dit pourquoi cette méthode a été choisie, et lesquelles ont été écartées.
- **Fiabilité mesurée.** L'écart moyen observé entre prévision et ventes réelles, comparé à la méthode
  simple « comme l'an dernier à la même période ». Ce chiffre a été mesuré sur le passé : il ne garantit
  rien pour l'avenir.
- **Jusqu'où se fier aux prévisions.** Chaque horizon (7, 14, 28 jours…) a été évalué ou non. Au-delà de
  l'horizon évalué, la prévision reste affichée avec la mention « non évalué ». Prenez-la comme une
  tendance, pas comme un engagement.
- **Fourchettes.** Une fourchette à 80 % signifie que, sur le passé, environ 8 jours sur 10 sont tombés
  dedans. La fourchette à 95 % est **centrée** : elle laisse environ 2,5 % de cas au-dessus et 2,5 % en
  dessous. Quand l'historique est trop court pour mesurer une fourchette (moins d'un an), Horizon affiche
  « non étalonnée » au lieu d'en inventer une. Pour un produit qui passe souvent des jours sans vente, le bas
  de la fourchette vaut 0 et les jours sans vente tombent dedans : la fourchette à 80 % couvre alors plus
  souvent que 8 jours sur 10 (environ 9 sur 10 sur nos essais). C'est l'effet de ventes comptées en nombres
  entiers, pas une erreur.
- **Promotions.** La fiche dit si la méthode retenue tient compte des promotions et des prix que vous avez
  prévus. Si ce n'est pas le cas, une simulation de promotion ne change rien aux prévisions, et la fiche
  vous le signale.
- **Produits sans prévision.** Pour certains produits, l'historique est trop pauvre. Horizon applique alors
  une règle simple, qu'il nomme, ou s'abstient. Une abstention n'est jamais remplacée par zéro.

## Chiffre d'affaires et devise

Horizon affiche la devise de vos fichiers quand une colonne « Devise » est fournie. Sinon, il affiche « ¤ »
avec la mention « devise non précisée ». Il n'affiche jamais l'euro par défaut. Quand une partie des
produits n'a pas de prix, le chiffre d'affaires est marqué **partiel**.

## Mode expert

Le bouton **Expert**, en bas du menu, ajoute une fiche technique. Elle contient :

- les métriques détaillées ;
- le tableau des horizons ;
- l'étalonnage des fourchettes ;
- la version des données ;
- les bibliothèques utilisées.

L'importance des variables y apparaît comme une **association apprise par le modèle, pas comme une cause** :
une variable importante n'explique pas à elle seule pourquoi vous vendez.

## Ce que la fiche ne fait pas

- Elle n'explique pas les ventes d'un jour précis.
- Elle ne dit pas ce qui se serait passé sans une promotion : c'est une simulation, pas une mesure.
- Elle ne remplace pas votre connaissance du terrain (travaux, concurrence, météo exceptionnelle).
