# M05-L08-A — Protocole pré-enregistré : consolidation scientifique et défaillances opérationnelles

- **Autorisation** : propriétaire, 27/12/2026. Simulateur L07 validé au SHA `9d4f4d0` (CI 6/6, run 52115767897).
  L08 est scindé : **L08-A** (correction et consolidation sur le développement, autorisé) et **L08-B** (sélection des
  politiques sur les jeux réservés, **non autorisé**).
- **Interdits** : graines de sélection 52001-52020 et finales 95001-95010 (ainsi que 91001-91005 et 33201) ; rejeu
  des campagnes L07 (50576-50582) ; nouvelle expérience M2 (rejetée, D-M05-59) ; adoption définitive d'une politique ;
  toute donnée privée ; toute commande réelle ; HTTP et interface.
- Ce document est commité **avant toute mesure**. Toute modification ultérieure est un addendum daté, publié avec ses
  raisons ; aucun critère n'est modifié après lecture d'un résultat.

## 1. Objet

Corriger les mécanismes qui empêchent Horizon d'agir au moment où une entreprise doit commander. Le taux de niveau A
n'est **jamais** un indicateur de performance : la performance se mesure aux besoins réels de commande (§5) et sur la
trajectoire complète du stock.

## 2. Graines (plage de développement 50501-50599, jamais utilisées auparavant)

| Usage | Graine | Règle |
|---|---|---|
| Mise au point du banc (trajectoires courtes, non probantes) | 50584 | jamais publiée comme mesure |
| Audit causal « avant » et ajustement (choix F1/F2, lecture des corrections) | 50583 | lue librement |
| Vérification indépendante | 50585 | « avant » exécuté avec le code de départ et **enregistré sans lecture** ; lu seulement après le choix de la configuration sur 50583 ; exécutée une fois |
| Recette d'intégration M04 → M05 | 50587 | données synthétiques, une exécution |
| Réserve (incident d'exécution seulement) | 50586 | publiée si utilisée |

Cas minimaux déterministes (tests) : sans graine aléatoire ou graine locale des tests.

## 3. L08-A1 — audit causal de STK-14 et tests de reproduction

1. Tests de reproduction écrits **avant** correction (`tests/module05/test_m05_l08a_reproduction.py`) ; leur état avant
   correction est publié (nombre d'échecs).
2. Campagne « avant » (code de départ, stratégies `repli_F0` et `H_F0`) sur les entreprises e-commerce, fournisseur
   variable, périssables, supermarché, réseau, graines 50583 et 50585 (cette dernière non lue).
3. Matrice par entreprise et par profil des jours de **besoin** (§5) × catégorie de la chaîne (A sans commande, A
   commande exécutable, A commande non exécutable, B, C, hors chaîne) × réponse (Horizon, secours, humain simulé,
   aucune) ; motifs dominants des besoins sans commande Horizon ; épisodes de besoin et délai jusqu'à la première
   commande.
4. Défauts démontrés au départ (diagnostic du code, à confirmer par la matrice) :
   - **STK-14a** : les commandes clients en attente n'ont pas de mesure dans le contrat ; l'adaptateur les retranche
     du disponible, qui devient négatif → B `disponible_negatif_declare` (« réservations supérieures au stock ») ;
   - **STK-14b** : en révision continue, le secours n'agit que le lundi ;
   - **STK-14c** : « faisabilité logistique non vérifiable » sans capacité déclarée (réseau) : comportement voulu
     (jamais d'exécution sans faisabilité démontrée), publié, non corrigé.

## 4. L08-A2 — secours (comparaison limitée à F0, F1, F2)

- **F0** (référence inchangée, L07) : chaque lundi, commande jusqu'à m × (R + L + R) ; m = moyenne des ventes
  observées non censurées sur 28 jours ; L = délai déclaré, sinon 7 ; R = 7. Aucune condition d'admissibilité
  (comportement L07 conservé).
- **F1** (évaluation quotidienne) : le lundi, comme F0 ; les autres jours, si la chaîne ne produit aucune action
  exécutable, commande jusqu'à m × (R + L + R) lorsque la position ≤ m × (L + R).
- **F2** (risque avant la prochaine révision réalisable) : le lundi, comme F0 ; les autres jours, si la chaîne ne
  produit aucune action exécutable, commande jusqu'à m × (R + L + R) lorsque la position < m × (j + L), j = jours
  jusqu'au prochain lundi.
- Position = disponible − attente + restes ouverts connus : les commandes déjà émises sont comptées, aucune commande
  en double.
- **Admissibilité propre de F1 et F2** (sinon **alerte de revue humaine**, aucune commande) : au moins 7 jours de
  ventes observées non censurées sur 28 jours (sinon sur 91) ; contraintes déclarées compatibles (minimum ≤
  plafond) ; quantité arrondie aux contraintes déclarées (minimum, multiple, plafond) et, si une capacité de stockage
  est déclarée, bornée par capacité − (physique + restes ouverts) ; une quantité sous le minimum après cette borne →
  alerte, jamais une quantité interdite. Stock inconnu : F1 et F2 se comportent comme F0 (« vendu-remplacé » hebdomadaire).
- F1 et F2 ne s'appliquent qu'en **révision continue** (e-commerce, fournisseur variable, périssables) : en révision
  périodique, la fréquence déclarée de commande est respectée (F0 seul).
- Une décision B ou C ne devient jamais A ; le secours est publié comme secours, jamais crédité à Horizon.
- **Humain simulé** (règle fixée ici, sans connaissance du futur) : le jour de revue (lundi), pour une décision de la
  chaîne de niveau B dont la quantité est conforme (scénario B publié), l'humain exécute cette quantité ; une décision
  C n'est jamais exécutée par l'humain simulé (revue sans information supplémentaire) ; les autres jours, aucune
  intervention. Stratégie `H_Fk_humain`, publiée séparément.
- **Publication séparée** : résultat Horizon (commandes A exécutées), secours, humain simulé, combiné (trajectoire),
  absence de décision exploitable (jours de besoin sans commande, alertes).
- **Choix** sur 50583 (après corrections du §7) entre F1 et F2 : meilleure satisfaction moyenne des trois entreprises
  en révision continue ; à égalité (≤ 0,2 point), stock moyen le plus bas.
- **Critères de candidature pour L08-B** (vérification 50585, configuration choisie contre F0 au même code corrigé,
  pour chacune des trois entreprises en révision continue) :
  - V1 : satisfaction ≥ F0 − 0,5 point ;
  - V2 : couverture des besoins (§5) ≥ F0 ;
  - V3 : fréquence de rupture ≤ F0 + 0,5 point ;
  - V4 : stock moyen ≤ 1,15 × F0 ;
  - V5 : aucune entreprise ne perd plus d'un point de satisfaction (une économie obtenue en dégradant fortement le
    service n'est jamais retenue).
  Tous satisfaits → candidat pour L08-B (aucune adoption définitive) ; sinon rejet publié, F0 conservé.

## 5. Indicateur de couverture des besoins (dénominateur indépendant du moteur)

Calculé par l'évaluateur seul (`sim_metrics.order_needs`), sur la vérité, jamais accessible au décideur :

- jour évaluable : jour de décision possible (chaque jour en révision continue, le lundi en révision périodique),
  dans la fenêtre d'évaluation, dont l'arrivée a d'une commande passée à la prochaine occasion (d + 1 ou d + 7) avec
  le délai réel et le report aux jours de livraison ouverts tombe dans la simulation ;
- **besoin** : position vraie avant décision (physique début − réservé − attente + restes ouverts) < demande vraie des
  jours d … a − 1 (jours d'ouverture réelle) ;
- **couverture des besoins** = jours de besoin avec une commande positive le jour même (toute source) / jours de
  besoin ; publiée par source de réponse ; « besoins sans réponse suivis de rupture » ; épisodes et délai.

Indicateurs publiés par entreprise et stratégie : satisfaction des quantités, service par cycle, fréquence, durée et
quantités des ruptures, stock moyen et maximal, coûts comparables, péremption, décisions A positives et A sans
commande, commandes exécutables et exécutées, recours au secours, délai besoin → intervention, motifs d'abstention,
résultats des actions de secours, part des décisions nécessitant une intervention humaine. Les gains du secours ne sont
jamais attribués au moteur prédictif : gain Horizon = (Horizon + Fk) − (Fk seul).

## 6. L08-A3 — STK-15 (censure)

- Référence conservée : tout jour censuré dans les 364 derniers jours → B `censure_partielle` (`censure_rule =
  "reference"`, défaut).
- Règle alternative pré-enregistrée **R15** (`censure_rule = "qualite_fenetres"`) : B `censure_partielle` si la part
  de jours censurés > 1 %, ou un jour censuré dans les 28 derniers jours (rupture récente : état courant incertain), ou
  une rupture d'au moins 3 jours consécutifs (prolongée) ; sinon information `censure_isolee` (non bloquante, publiée).
  Au-delà de 5 % : C `censure_excessive`, inchangé. Une vente censurée n'est jamais une demande connue ; les fenêtres
  censurées restent exclues de l'étalonnage.
- Situations décrites séparément par des cas déterministes : rupture isolée, récente, répétée, prolongée,
  indisponibilité de données (jour inconnu), rupture liée aux décisions antérieures (jours de rupture produits par la
  simulation). « Rupture pendant une promotion » : aucune information de promotion dans la chaîne de développement →
  publiée comme non étudiée.
- Perte d'information publiée : part des fenêtres de contrôle exclues par la censure.
- Évaluation en boucle fermée (`H_Fk_R15` contre `H_Fk`) sur supermarché et périssables. **Critères** (vérification
  50585) : R1 — service par cycle réalisé des commandes « nouvellement A » (A sous R15, B `censure_partielle` sous la
  référence) ≥ τ − 5 points avec au moins 20 cycles, sinon « non concluant » = échec ; R2 — satisfaction ≥ référence −
  0,5 point dans chaque entreprise ; R3 — stock moyen ≤ 1,10 × référence. Tous satisfaits → candidate L08-B ; sinon
  rejet, la référence reste.

## 7. Corrections démontrées (adoptées sur preuve de défaut, effets publiés avant/après)

- **STK-14a** : mesure de stock `attente_clients` (commandes clients en attente, ≥ 0) ; la projection part de cette
  attente en mode commandes en attente ; en ventes perdues, motif B `attente_clients_hors_mode`. L'adaptateur publie
  disponible = physique − réservé et l'attente séparément.
- **STK-16** : un jour de rupture **avec** ventes est une vente ; un jour de rupture sans vente ou inconnu n'est jamais
  un zéro observé ; un jour fermé n'est ni un zéro ni un inconnu (sauté) pour la reprise. Si la période qui précède une
  reprise (ou les 56 derniers jours ouverts) ne contient aucune vente mais au moins un jour sans information →
  `inactivite_indeterminee` (C, revue humaine). Z1 inchangé (règle M04, 56 jours calendaires tous observés et nuls).
- **STK-17** : (a) délais observés sans les réceptions dont le délai nominal est indéterminable (réception le premier
  jour ouvert après un jour de livraison fermé ou inconnu), autres fournisseurs et commandes non reçues exclus, exclusions
  comptées ; (b) report calendaire connu à t appliqué à la durée de protection (`delivery_postponement =
  "jour_ouvert_suivant"`, comme la projection) : une durée entièrement déterminée par le calendrier n'introduit aucune
  incertitude de délai ; un jour inconnu reste un motif. G1 inchangé quand l'incertitude est réelle.
- Ces corrections sont **communes** à toutes les stratégies « après ».

## 8. L08-A6 — STK-18 (péremption)

- `perishability.shelf_life_cap` : quantité consommable avant expiration (FEFO sur prévision centrale, lots et dates
  connus) = consommation prévue sur la durée de vie du lot − stock existant consommé sur la même fenêtre ; information
  manquante → non vérifiable, jamais « sans risque ».
- Variante **P1** (« périssables » seulement) : durée de vie (6 j) et lots déclarés ; toute quantité exécutée (Horizon,
  secours, humain) est plafonnée, arrondie au multiple inférieur, tracée ; P0 = sans déclaration.
- **Critères** (vérification 50585) : pertes par péremption ≤ 0,75 × P0 et satisfaction ≥ P0 − 1 point → candidate
  L08-B ; sinon rejet. Sans données suffisantes : revue humaine et aucune promesse d'optimisation de la péremption.

## 9. L08-A7 — recette d'intégration M04 → M05

Graine 50587, données synthétiques : supermarché, e-commerce, historique court, intermittent, Z1. Moteur M04 réel
(composants de production, modèles inchangés), version de données, autorisation d'entraînement, prévision émise à
l'origine, horizon, unités, calendrier, quantiles présents ou absents, repli, niveaux A/B/C, contraintes, traçabilité.
Aucun modèle entraîné sur le futur d'une origine évaluée ; réentraînements limités à la recette. Résultats publiés à
part de ceux du moteur simplifié. Critère : traçabilité complète et aucune incohérence d'unité, de date ou de version ;
toute incohérence est un défaut publié.

## 10. Ressources et ordre de priorité

Budget indicatif 45 min de calcul ; un traitement lourd à la fois ; venv existant ; aucun Docker. Profilage avant les
campagnes ; optimisations seulement si elles préservent exactement les résultats (contrôle par égalité des
trajectoires). Si le budget manque : STK-14, puis STK-15 et 16, STK-17, recette M04, STK-18. Aucune protection mémoire ni
aucun critère n'est réduit.

## 11. Préparation de L08-B

Proposition de protocole de sélection (`PROPOSITIONS_PROTOCOLE_L08_B.md`) : admissibilité, non-régression du service,
économie à service comparable, couverture des besoins, gaspillage, interventions humaines, stabilité entre graines,
résultats insuffisamment documentés, abstention. Aucune ouverture du jeu de sélection.

## 12. Addendum (27/12/2026, après lecture de 50583 « après », avant toute lecture de 50585)

Constats sur 50583 qui modifient le protocole, publiés avant la vérification :

1. **Défaut de mesure** : la catégorie de chaîne comparait le statut proposé à « commande » au lieu de
   `commande_theorique` ; les fichiers « avant » (code `f849001`) comptent donc toute décision A comme « A sans
   commande ». Corrigé avant la campagne « après » (test `test_categorie_de_chaine_lit_le_statut_publie_par_la_politique`).
   Les autres indicateurs « avant » sont inchangés.
2. **STK-14d** (cause nouvelle) : en e-commerce, les décisions A avec commande positive ont une logistique démontrée et
   sont conformes, mais leur quantité est fractionnaire : aucun pas de commande n'est déclaré et le contrat L05
   (« sans multiple ni conditionnement, besoin non entier : quantité telle quelle, avertissement ») est respecté. Le
   monde simulé ne compte qu'en unités entières : la quantité n'est pas exécutable. Aucun arrondi caché n'est ajouté au
   produit. **Correction de scénario** : variante `_pas1` = l'entreprise déclare un pas de commande d'une unité
   (`order_multiple = 1`) quand elle ne déclarait aucune contrainte. Mesurée sur 50583 (H_F0_pas1, H_F1_pas1) pour
   lecture, puis appliquée en vérification à **toutes** les stratégies « e-commerce » (référence comprise), de sorte que
   la comparaison F0 / F1 reste à déclaration identique.
3. **Choix du secours** (règle §4) : F1 (satisfaction moyenne 0,969 contre 0,948 pour F2), `benchmark/l08a/50583/choix_secours.json`.
4. **Fournisseur variable** : 100 % des décisions en C `etalonnage_heterogene` (contrôle L03 d'hétérogénéité),
   avant comme après ; protection conservée, aucune correction en L08-A, constat transmis.

Vérification 50585 (une exécution) : continu F0 contre F1 (`_pas1` pour e-commerce) ; supermarché H_F0, H_F0_R15 ;
périssables H_F0, H_F1, H_F0_R15, H_F0_P1 ; réseau H_F0. Critères inchangés (§4, §6, §8).
