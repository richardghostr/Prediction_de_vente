# Propositions pour le protocole M05-L08-B (sélection de politiques)

Statut : **proposition** rédigée pendant L08-A, précisée en L08-A-BIS (§11 à §14). Rien n'y est adopté. L08-B n'est pas autorisé : aucune ouverture des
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

## 11. Précisions L08-A-BIS : niveaux d'agrégation et ordre des règles

Trois règles du texte L08-A pouvaient se contredire :
- « aucune entreprise ne perd plus d'un point » (§4) ;
- « une graine ne peut perdre plus de deux points » (§8) ;
- « 18 graines sur 20 » (§8).

Proposition : Δ = candidat − référence, en points de satisfaction des quantités, calculé sur les mêmes trajectoires.

| Ordre | Règle | Niveau d'agrégation | Effet |
|---|---|---|---|
| 1 | Admissibilité §3 | chaque graine × entreprise | une seule violation rend la configuration inadmissible pour l'entreprise |
| 2 | Veto par graine : Δ ≥ −2 pts | chaque graine × entreprise | une seule graine sous −2 pts : rejet pour l'entreprise |
| 3 | Non-régression §4 complète | graine × entreprise, comptée | satisfaite sur au moins 18 des 20 graines |
| 4 | Perte agrégée : médiane et moyenne de Δ ≥ −1 pt | entreprise, sur les 20 graines | sinon rejet pour l'entreprise |
| 5 | Économie §5, gaspillage §6 | entreprise, médiane sur les graines | seulement après 1 à 4 |
| 6 | Égalité | écart dans l'intervalle interquartile entre graines | la configuration la plus simple (la référence) est gardée |

Une règle de rang inférieur ne compense jamais une règle de rang supérieur. La conclusion porte sur chaque
entreprise type. Une recommandation globale exige qu'aucune entreprise ne soit rejetée par les règles 1 à 4.

## 12. Définitions à figer avant l'ouverture

- **Seuil de service absolu par entreprise type** (§9) : à arbitrer par le propriétaire avant l'ouverture.
  Proposition par défaut : satisfaction des quantités ≥ 0,95 pour toutes les entreprises, et ≥ 0,90 pour les pièces
  intermittentes, assortie d'une revue humaine. Si la référence est sous le seuil, le verdict de l'entreprise est
  « aucune politique recommandable ».
- **Satisfaction des quantités ≠ cycles sans rupture.** La satisfaction mesure la part de la demande servie. Les
  cycles sans rupture mesurent la part des cycles de réapprovisionnement sans aucune rupture. τ = 0,90 vise un
  quantile cumulé, donc des cycles, pas la satisfaction. Les deux sont publiés et ne sont jamais substitués l'un à
  l'autre.
- **Couverture statistique ≠ niveau de service.** La couverture est la part des fenêtres de contrôle où la demande
  cumulée reste ≤ quantité protégée : c'est un étalonnage de la prévision. Le service est réalisé en simulation et
  dépend de la politique, des délais, de la censure et des contraintes. Une couverture conforme ne garantit pas le
  service.
- **Résultats par profil** : publiés (régulier, promotions, corrélé, intermittent, Z1, périssable…), sans sélection
  par profil sauf règle pré-enregistrée.
- **Effectifs minimaux** : une conclusion sur la fiabilité des cycles A exige au moins 20 cycles après une commande A
  exécutée, par entreprise et par graine. En dessous, le résultat est « insuffisant », jamais compté comme réussi.
  Une configuration qui n'exécute aucune commande A positive ne peut pas être recommandée comme politique Horizon.
- **Données insuffisantes** : un indicateur au dénominateur nul ou sans motif rend la configuration « insuffisamment
  documentée » (§3.5).
- **Incertitude entre graines** : médiane, minimum, maximum et intervalle interquartile de Δ. Un intervalle par
  bootstrap des graines (90 %) est publié à titre informatif, sans décision.
- **Dénominateurs indépendants d'Horizon** : besoins calculés par l'évaluateur sur la vérité (D-M05-63) ; le taux de
  A n'est jamais un critère.
- **Performance réelle de M04** : L08-B mesure avec le moteur simplifié. L08-A-BIS a démontré l'exécutabilité de la
  chaîne réelle M03 → M04 → M05 (recette 50592), pas son service. Une configuration retenue en L08-B devra être
  revérifiée avec la procédure M04 réelle avant L09. Le transfert n'est pas démontré.
- **Limites de la simulation simplifiée** :
  - demande synthétique stationnaire par morceaux ;
  - délais tirés de lois déclarées ;
  - aucune promotion annoncée (E1 et E3 non modélisés) ;
  - unités entières ;
  - versions de données non réimportées pendant la simulation ;
  - coût limité aux postes déclarés.

## 13. Candidats et verdicts possibles

- Référence F0. R15 reste **candidate**. F1, P1, M1 et M2 restent rejetées. R1b reste un déclassement prudent.
- Verdicts possibles par entreprise :
  - configuration recommandée ;
  - référence conservée ;
  - **aucune politique recommandable** (référence sous le seuil absolu, ou aucune commande A positive) ;
  - insuffisamment documenté.

## 14. Budget estimé

Voir `RAPPORT_L08_A_BIS.md` §9 : temps par graine mesuré après optimisation, et estimation pour 20 graines × 5
entreprises × configurations. À confirmer par le propriétaire avant l'ouverture.
