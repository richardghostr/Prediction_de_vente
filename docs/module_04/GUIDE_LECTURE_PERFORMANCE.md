# Guide de lecture des performances (utilisateurs non data scientists)

Ce guide explique comment lire la page **Fiabilité** et le suivi des prévisions.
Le contrat technique est dans `CONTRAT_SURVEILLANCE.md`.

## 1. L'erreur sur une semaine

La page indique une erreur du type « ± 18 % sur une semaine » : sur une semaine complète, l'écart entre la
prévision et les ventes représente en moyenne 18 % des ventes.

- Ce n'est pas une « précision de 82 % ». Horizon n'affiche jamais ce chiffre, parce qu'il laisse croire
  qu'on a raison 82 fois sur 100.
- Une semaine sans aucune vente n'a pas d'erreur définie. Elle est signalée comme « non comptée », jamais
  comme « 0 % » ni comme « 100 % ».

## 2. La comparaison avec la méthode de bon sens

« 12 % d'erreur en moins que la méthode de bon sens » : la méthode de bon sens consiste à reprendre les
ventes de la même semaine passée. Le gain n'est affiché que s'il est calculable. Sinon, la page le dit.

## 3. Les fourchettes

« 8 fois sur 10 entre 40 et 60 » : sur les vérifications passées, une fourchette de ce type contenait les
ventes réelles environ 8 fois sur 10.

- « Non étalonnée » signifie que l'historique ne permet pas encore de la vérifier. Il manque par exemple
  des origines de vérification sur un historique de moins d'un an.
- Une fourchette non étalonnée n'est jamais remplacée par une fourchette inventée.

## 4. Le suivi après la mise en service

Chaque semaine suivie compare deux choses : **ce qui vous a été montré** et **ce qui s'est vendu**.

- **Prévision « émise »** : c'est la prévision réellement affichée ou exportée à l'époque. Elle n'est
  jamais recalculée.
- **Prévision « rejouée »** : aucune prévision n'avait été consultée pour cette semaine. Horizon recalcule
  ce que le modèle aurait prévu, avec les seules informations disponibles à l'époque. Elle est signalée
  comme telle.
- **Ventes corrigées** : si vous avez corrigé des ventes après coup, la page montre le chiffre d'origine et
  le chiffre corrigé. L'évaluation se fait sur le chiffre connu à l'époque ; le chiffre corrigé est indiqué
  à côté.

## 5. Les statuts

| Statut | Ce qu'il veut dire | Que faire |
|---|---|---|
| Stable | l'erreur reste dans ce qui a été observé pendant les vérifications | rien |
| À surveiller | 2 semaines de suite plus mauvaises que la pire semaine vérifiée, prévisions devenues trop basses ou trop hautes, ou stock conseillé trop souvent insuffisant | regarder les ventes récentes (nouveau produit, rupture, promotion) |
| Dégradée | l'erreur des 4 dernières semaines dépasse nettement celle des vérifications | envisager une mise à jour du modèle : Horizon ne la lance jamais seul |
| Inconnu | aucune semaine mesurable (aucune vente, aucune référence) | attendre des ventes |

Une seule mauvaise semaine ne déclenche rien, parce que c'est le bruit normal des ventes. Avec peu de produits,
le contrôle du stock conseillé n'est pas évalué : il faut au moins 50 valeurs sur 4 semaines. La page le
signale avec la mention « non évalué : effectif insuffisant ».

## 6. Ce que le suivi ne détecte pas bien

- **Une hausse durable sur très peu de produits à ventes rares.** Le suivi est relu chaque semaine : une
  hausse ou une baisse de 50 % est signalée dans tous les tirages simulés, en 2 semaines en général
  (`benchmark/k2_hk2b_verification.json`). Le chiffre de 5,5 % publié en L13 venait d'une lecture unique et ne
  décrit pas l'usage réel. En revanche, avec 4 produits seulement, tous à ventes rares, une hausse se confond
  avec le bruit : elle n'est signalée qu'une fois sur quatre environ.
- **L'alerte « prévisions trop hautes ou trop basses »** tient compte du bruit normal : l'écart toléré est de
  10 % au moins, et davantage quand les volumes sont faibles et irréguliers. Sans cela, un petit commerce à
  ventes rares recevait cette alerte presque chaque semaine sans aucun changement réel.
- **Un jour de fermeture que vous n'avez pas déclaré.** Horizon ne déduit jamais une fermeture de l'absence de
  ventes : un jour sans vente peut être un jour ouvert calme. Déclarez vos fermetures (jour habituel, congés,
  travaux) dans la carte « Jours de fermeture » de l'écran Données. Un jour déclaré fermé est prévu à 0 avec
  le motif « magasin fermé selon votre calendrier d'activité », et il compte pour une vente nulle dans le total
  de la semaine. Horizon peut vous **proposer** une fermeture (8 semaines au moins sans aucune donnée
  enregistrée ce jour-là, pas même un zéro) : elle ne s'applique qu'après votre confirmation.
- **Peu de produits et ventes rares.** Avec très peu de ventes, le statut « Stable » est moins informatif :
  une hausse ou une baisse de près de moitié peut rester dans les variations normales. Un statut « signal
  insuffisant » a été étudié mais n'est pas encore en service (critère non atteint).
- **Une dérive sur un seul produit d'un grand catalogue.** Le statut est global. Pour voir ce produit, il
  faut consulter son détail.

## 7. Les variations d'une prévision à l'autre

La page Fiabilité explique une variation par des faits enregistrés :
- nouvelle version des données ;
- autre modèle retenu ;
- règle Z1 (produit sans vente depuis 56 jours observés) ;
- repli pour une série trop courte ;
- abstention d'une fourchette.

Il n'y a aucune explication générée automatiquement par un modèle de langage.
