# Propositions pour le protocole M05-L08-B (sélection de politiques)

Statut : **proposition** rédigée pendant L08-A. Rien n'y est adopté. L08-B n'est pas autorisé : aucune ouverture des
graines de sélection 52001-52020 ni des graines finales 95001-95010. Le propriétaire arbitre le texte définitif, qui
sera versionné (`PROTOCOLE_L08_B.md`) avant toute mesure.

## 1. Objet

Choisir, sur le jeu de sélection, la configuration de décision (politique, secours, règles candidates issues de
L08-A) recommandée pour la validation finale, par entreprise type. La sélection ne modifie aucune protection et ne
retient jamais une configuration sur un indicateur global de taux A.

## 2. Candidats admis

- Référence obligatoire : configuration L07 corrigée en L08-A (corrections démontrées STK-14a, STK-16, STK-17, communes
  à toutes les stratégies) avec le secours F0.
- Candidats : seulement ceux que L08-A déclare « candidats pour L08-B » d'après ses critères pré-enregistrés (secours
  F1 ou F2, règle de censure R15, plafond de péremption P1). Un candidat rejeté en L08-A n'entre pas en L08-B.
- Aucun nouveau candidat ne peut être ajouté après l'ouverture du jeu de sélection.

## 3. Admissibilité d'une configuration (avant toute comparaison)

Une configuration est **inadmissible** pour une entreprise si l'un de ces points est vrai :

1. écart de conservation des stocks non nul, ou demande et perturbations différentes de celles de la référence ;
2. une commande exécutée viole une contrainte déclarée (minimum, multiple, plafond, calendrier, capacité) ;
3. une décision B ou C a été exécutée comme A ;
4. un gain du secours ou de l'humain simulé est attribué au moteur prédictif ;
5. un indicateur obligatoire manque ou n'est pas documenté (motif absent) : le résultat est **insuffisamment
   documenté**, ce qui vaut inadmissibilité et non égalité.

## 4. Non-régression du service (par entreprise, contre la référence, même graine)

- satisfaction des quantités ≥ référence − 0,5 point ;
- couverture des besoins (dénominateur indépendant du moteur, `PROTOCOLE_L08_A.md` §5) ≥ référence − 1 point ;
- fréquence de rupture ≤ référence + 0,5 point ; durée moyenne de rupture ≤ référence + 0,5 jour ;
- aucune entreprise ne perd plus d'un point de satisfaction : une économie obtenue en dégradant fortement le service
  n'est jamais retenue.

## 5. Économie à service comparable

Seulement entre configurations qui satisfont le §4 : coût comparable (postes déclarés seulement ; un poste absent
reste absent, jamais 0), stock moyen et maximal, nombre de commandes. Une différence de coût inférieure à la
dispersion entre graines (§8) est une égalité.

## 6. Gaspillage

Pour les entreprises périssables : pertes par péremption ≤ référence ; sans durée de vie ni lots déclarés : la
configuration ne peut promettre aucune réduction de la péremption (revue humaine publiée).

## 7. Interventions humaines

Publiées sans jamais être un critère d'optimisation à elles seules : part des décisions non A, alertes de revue du
secours, interventions de l'humain simulé (règle fixée, sans connaissance du futur). Une configuration qui ne gagne
qu'en multipliant les interventions humaines est signalée.

## 8. Stabilité entre graines

- Chaque comparaison est faite graine par graine (mêmes trajectoires exogènes) ; la configuration doit satisfaire le
  §4 sur au moins 18 des 20 graines de sélection et ne jamais perdre plus de 2 points de satisfaction sur une graine.
- Les écarts sont publiés avec leur dispersion (médiane, minimum, maximum) ; aucun intervalle n'est calculé sur un
  effectif inférieur à 10 graines.

## 9. Abstention

- Si aucun candidat ne satisfait les §3 à §8, la référence est conservée ; ce n'est pas un échec du protocole.
- Si la référence elle-même n'atteint pas un seuil de service fixé à l'avance par entreprise type, L08-B conclut
  « aucune configuration recommandable » pour cette entreprise et propose la revue humaine.

## 10. Ressources

Un processus par entreprise et configuration ; garde-fou RAM conservé ; budget publié avant l'ouverture. Le jeu de
sélection est exécuté une fois ; un incident d'exécution est publié et ne justifie pas un second tirage.
