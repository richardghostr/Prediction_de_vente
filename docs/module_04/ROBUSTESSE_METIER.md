# Horizon — Robustesse des prévisions selon le type de commerce

Ce guide est destiné aux responsables d'un espace Horizon, qui ne sont pas statisticiens. Il décrit ce que fait
le moteur de prévision selon la situation de vos ventes, ce qu'il refuse de faire, et comment lire les cas
difficiles.

Les chiffres viennent de données **synthétiques** de développement (`RAPPORT_L12.md`). Ce sont des ordres de
grandeur, pas une promesse sur vos données. La fiabilité réelle de votre espace se lit dans le menu
**Fiabilité**.

## Règles valables partout

- **Un jour inconnu n'est jamais une vente nulle.** Fermeture, jour absent du fichier ou rupture de stock
  signalée : le jour est inconnu et n'entre dans aucune moyenne.
- **Aucune vente n'est inventée et aucune vente n'est répartie entre produits.** Un produit nouveau n'emprunte
  jamais les ventes d'un autre produit.
- **Rien n'est emprunté à une autre entreprise.** Seul l'historique de votre espace est lu.
- **Quand le moteur ne sait pas, il le dit.** La prévision est absente (« abstention »), avec le motif. Les totaux
  qui omettent ces produits sont signalés comme partiels.
- **Une fourchette n'est affichée que si elle a été vérifiée.** Sinon, elle est marquée « non étalonnée ».

## Matrice des situations

| Situation | Ce que fait Horizon | Ordre de grandeur observé | À savoir |
|---|---|---|---|
| Commerce alimentaire, ventes très variables | modèle retenu par comparaison (ici ETS) | erreur hebdomadaire 17 % | la fourchette 95 % demande au moins 200 prévisions vérifiables |
| Produit qui ne vend plus (56 jours observés sans vente) | prévision **0**, tracée « règle Z1 » | aucune quantité fantôme | la règle s'arrête dès qu'une vente est observée |
| Produit qui reprend après une longue pause | prévision prudente, sans pic inventé | erreur élevée (58 %) les premières semaines | la reprise n'est pas anticipée |
| Commerce très saisonnier (2 ans d'historique) | saison apprise sur l'an dernier | erreur hebdomadaire 16 % | il faut au moins un an d'historique pour voir la saison |
| Pièces détachées, ventes rares | prévision faible ; 0 après 56 jours sans vente | erreur hebdomadaire > 100 % pour tous les modèles | lisez des totaux par mois, pas des jours ; le stock de sécurité reste une décision métier |
| Commerce en ligne, croissance et pics | modèle retenu (ici ETS) | erreur hebdomadaire 20 % | la fourchette 80 % couvre moins que promis sur les pics (75 %) |
| Promotions fréquentes | prévision selon le modèle retenu | erreur hebdomadaire 19 % | si le modèle retenu n'utilise pas les promotions, la simulation est **indisponible** et l'écran le dit |
| Réseau de magasins, produit lancé dans un nouveau magasin | médiane du même produit dans les autres magasins, **même unité** seulement | — | unité inconnue ou différente : abstention motivée |
| Produit sans aucun comparable | **abstention** avec motif | 0,9 % des lignes du scénario réseau | le total est déclaré partiel |
| Magasin ouvert récemment | son propre niveau dès 7 jours observés | erreur hebdomadaire 17 % | jamais le volume d'un magasin établi |
| Activité récente (moins d'un an) | prévision possible dès 140 jours | erreur hebdomadaire 18 % | **pas de fourchette** sous un an d'historique : une seule période de vérification |
| Moins de 140 jours d'historique | import refusé pour l'entraînement | — | « il en faut au moins 140 (20 semaines) » |
| Fermeture temporaire | jours fermés inconnus | erreur hebdomadaire 19 % | aucun creux artificiel |
| Hausse ou baisse durable | le modèle s'ajuste avec quelques semaines de retard | erreur hebdomadaire 16 à 17 % | aucune anomalie n'est supprimée automatiquement |

## Ce que le moteur ne fait pas, volontairement

- Il n'affiche pas de probabilité de vente du jour : elle a été mesurée et n'est pas assez bien calibrée
  (`RAPPORT_L12.md` §4).
- Il ne mesure pas l'effet causal d'une promotion.
- Il ne choisit pas un modèle différent par produit sur la base d'un seul résultat. Les exceptions par type de
  série ont été testées et ne tiennent pas sur des données nouvelles.
- Il ne relance jamais un entraînement de lui-même.

## Réglage disponible

`forecasting.zero_rule: false` désactive la règle Z1 pour un espace. Elle peut être jugée trop prudente pour un
stock de pièces détachées. Ce réglage relève du responsable de l'espace.
