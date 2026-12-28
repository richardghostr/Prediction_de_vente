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
| Taux de rupture | Part des jours ouverts où le disponible ne couvre pas la demande vraie, en distinguant rupture totale (disponible nul) et **partielle** (disponible positif mais insuffisant) |
| Taux de service par cycle | Part des cycles de réapprovisionnement sans rupture |
| Taux de satisfaction des quantités | Demande servie / demande vraie (synthétique) ; ventes / (ventes + perdues estimées) sur des données réelles, marqué « estimé » |
| Ventes perdues | Observées si le scénario les connaît, sinon estimées, et toujours séparées |
| Stock moyen, surstock | Disponible moyen ; part au-delà de la couverture de N jours |
| Rotation | Ventes / stock moyen |
| Coût total | Seulement si les coûts sont déclarés dans le scénario |
| Fréquence de commande | Commandes par période |
| Couverture des décisions | Part A / B / C, motifs |

## 3 bis. Précisions du propriétaire (M05-L01, 27/12/2026)

1. **Deux mesures distinctes, jamais confondues** :
   - taux de service par cycle : part des cycles sans rupture ;
   - taux de satisfaction des quantités : demande servie / demande.
2. **Ruptures partielles.** Le stock ne suffit pas à toute la consommation du jour, même si le disponible du matin
   n'était pas nul. Elles sont détectées et comptées à part des ruptures totales.
3. **Couverture A/B/C et motifs d'abstention publiés.**
   - Un **seuil minimal d'évaluabilité** (part des séries de la population évaluées au niveau A ou B) sera justifié
     et fixé **avant** la sélection (L08). Une politique qui ne l'atteint pas n'est pas sélectionnable : elle ne
     peut pas gagner en excluant les séries difficiles.
   - Les métriques sont aussi publiées sur la population complète, abstentions comprises, avec la règle de repli
     déclarée pour les séries abstenues.
4. **Comparaisons sur des populations et des conditions comparables.**
   - Mêmes séries, mêmes scénarios, mêmes données connues à chaque date.
   - Toute différence de population entre deux politiques est publiée, et la comparaison est faite aussi sur
     l'intersection.
5. **Aucune garantie de service.** Une cible de service non démontrée n'est jamais présentée comme une garantie.
   Elle reste une « cible » tant que la couverture mesurée, par profil, ne la confirme pas.
6. **Priorité stricte des motifs bloquants.**
   - Un motif du niveau C (`ARCHITECTURE_CIBLE.md` §2) l'emporte toujours sur les conditions du niveau A.
   - Une simulation conditionnelle (niveau B) ne devient jamais une recommandation opérationnelle sans une action
     explicite de l'utilisateur qui remplace ses hypothèses par des données connues.
   - Les tests de L03 et L06 le vérifieront.
7. **Données publiques.**
   - Online Retail II et Iowa sont autorisés **uniquement sur leurs parties de développement déjà disponibles**,
     pour éprouver les niveaux B et C.
   - Aucun stock ni délai réel n'en est inventé : toute hypothèse de stock sur ces jeux est déclarée comme telle,
     et un résultat obtenu sous hypothèse n'est jamais présenté comme observé.
8. **Critères chiffrés provisoires** jusqu'à leur gel, avant toute lecture du jeu de sélection (L08).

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

## 7. Robustesse statistique (L06, 27/12/2026)

Protocole pré-enregistré `PROTOCOLE_L06.md` (critères C1-C6, R1, G1) ; résultats `RAPPORT_L06.md`. Décisions
D-M05-48 à 54. Points à reprendre en L07-L08 :

- critères de regroupement : M1 et M2 rejetées ; M2 à τ 90 % ne peut être réévaluée que sous un **nouveau** protocole
  et sur des graines neuves ;
- G1 (contrôle direct du mélange) adoptée ; le simulateur fournit les durées réalisées et publie les commandes non
  reçues ;
- R1b adoptée (durcissement) ; la rupture **après** décision n'est pas détectable à t et relève du suivi (L10) ;
- la tolérance ±5 sur environ 50 fenêtres laisse passer des séries sous τ − 5 (≈ 26 % des mal étalonnées en
  Monte-Carlo) : les métriques de politique (service en quantités, ruptures, stock moyen) restent nécessaires ;
- graines L06 consommées (50560-50575 selon `PROTOCOLE_L06.md` §2) : ne pas les réutiliser comme vérification.

## 8. Simulation chronologique (L07, 27/12/2026)

Protocole `PROTOCOLE_L07.md`, contrat `CONTRAT_SIMULATION.md`, résultats `RAPPORT_L07.md` et `benchmark/l07/`.
Décisions D-M05-55 à 61. Pour L08 :

- banc `tests/performance/experiment_m05_l07.py` réutilisable ; graines L07 (50576-50582) consommées ; graines de
  sélection 52001-52020 intactes ;
- critères bloquants d'intégrité (conservation, équité exogène, séries sans décision identiques au repli, aucun A sur
  Z1 ou ventes seules) repris tels quels ;
- comparer les politiques sur les métriques de service, de stock et de coût en boucle fermée, jamais sur le taux de A
  (STK-14) ; gains mesurés contre le repli seul ;
- M2 rejetée (D-M05-59) ; M0 reste la référence ;
- péremption : critère explicite à fixer avant mesure (STK-18).

## 9. Consolidation L08-A (27/12/2026)

Protocole `PROTOCOLE_L08_A.md` (§1-§11 avant mesure, addendum §12 avant vérification), rapport `RAPPORT_L08_A.md`.
Vérification 50585, une exécution : secours F1 **rejeté** (V2, V4) ; règle de censure R15 **candidate L08-B** (R1 0,86
sur 50 cycles, R2, R3) ; plafond de péremption P1 **rejeté** (satisfaction −3,9 pts). Recette M04 → M05 (50587) :
traçabilité complète, 100 % C par absence d'étalonnage sur les artefacts M04 (STK-19, préalable à L08-B). Propositions
pour L08-B : `PROPOSITIONS_PROTOCOLE_L08_B.md` (non adoptées). Jeux de sélection et finaux non ouverts.

## 10. Consolidation L08-A-BIS (27/12/2026)

Recette réelle M03 → M04 → M05 (50592) : premières commandes A positives exécutées avec le vrai moteur M04
(supermarché 20, périssables 6). C'est une preuve d'exécutabilité, pas une validation. E-commerce : D1 rejetée
(50590), D2 confirmée, D3 non évaluée (E1 reporté). STK-21 : cause isolée (variabilité des délais), toujours ouvert.
Graines 50588 à 50592 consommées ; 50586 et 50593 non consommées. Jeux de sélection et finaux non ouverts.

## 11. Sélection L08-B (27/12/2026)

Protocole `PROTOCOLE_L08_B.md` gelé (`24fe8a9`) avant l'ouverture unique de 52001-52020 (désormais **consommées**).
Résultat (`RAPPORT_L08_B.md`) : R15 **rejetée** ; référence H_F0 conservée (supermarché) ; aucune recommandation
globale. Les graines finales 95001-95010 restent fermées. Conditions pour L09 : `RAPPORT_L08_B.md` §10.

## 12. Intégration L09 (27/12/2026)

- L09-A : protocole de transfert gelé (`eb53ffc`), 50594-50596 consommées, verdict « transfert observé en
  développement » (D-M05-81). Validation indépendante non réalisée ; adoption commerciale non autorisée.
- L09-B/C : import, réglages, API, interface et exports livrés ; critères du plan L09 vérifiés par tests
  (`test_m05_l09_api.py`), recette HTTP (53/53) et navigateur Edge (43/43, 375 / 768 / 1 366 px), graine 50597.
- Restent fermés : 95001-95010, 91001-91005, 33201. Réserve : 50586, 50599. L10 non commencé.

## 13. Consolidation L10 (28/12/2026)

- Aucune nouvelle comparaison scientifique : promotions traitées par déclassement prudent (D-M05-90), sans mesure
  d'effet ; optimisations vérifiées par empreinte fonctionnelle (aucune décision changée).
- Recette L10 : graine 50599 **consommée** (HTTP 46/46, navigateur 52/52). Libre : 50586.
- L11 : `PROTOCOLE_L11.md` **proposé, non gelé, non exécuté** ; 95001-95010, 91001-91005 et 33201 restent fermées.

## 14. Stabilisation L10-BIS (28/12/2026)

- STK-23 amélioré (équivalence complète à 100, 500 et 1 000 ; 1 000 : 91,5 s / 1 873 Mio → 58,8 s / 1 101 Mio au
  premier calcul, 39,6 s / 852 Mio au second) : `RAPPORT_PERFORMANCE_STK23.md`.
- STK-22 diagnostiqué, aucun seuil changé : `DIAGNOSTIC_STK22.md`.
- `PROTOCOLE_L11.md` révisé (candidat au gel) ; runner `tests/validation/runner_m05_l11.py` et tests sur résultats
  fictifs ; essai technique sur 50586 (**consommée** pour l'essai). Restent fermées : 95001-95010, 91001-91005,
  33201. Recette L10-BIS : rejeu technique des données de la graine 50599 déjà consommée (aucune mesure
  scientifique).
