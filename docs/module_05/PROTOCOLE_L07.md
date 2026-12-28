# M05-L07 — Protocole pré-enregistré : simulateur chronologique des décisions de stock

Commité **avant toute mesure** de la campagne L07 (graine 50577) et de l'expérience M2 (graines 50580, 50581,
50582). Seules exceptions, sans lecture de résultat de politique : les sondes de temps de calcul du chemin de décision
(L07, scratchpad hors dépôt), qui ont fixé le périmètre du §5.

Contrat du simulateur : `CONTRAT_SIMULATION.md`. Références conservées sans rejeu comme preuve : résultats L03 à L06
(`RAPPORT_L06.md`) ; M2 historique rejetée par C6 (D-M05-49) et inchangée ; G1 et R1b adoptées (D-M05-50, 51).

## 1. Objet

Mesurer, en boucle fermée et sur données synthétiques, ce que produisent les décisions de la chaîne L02-L06 quand
elles sont réellement appliquées jour après jour : service, ruptures, stock, coûts déclarés, répartition A/B/C et
part des décisions exécutables. Aucune politique par défaut n'est choisie (L08). Aucune commande réelle.

## 2. Architecture (rappel, détail dans le contrat)

Quatre couches séparées : environnement (vérité synthétique tirée avant la simulation), information (connue au
début du jour), décision (adaptateurs), évaluation (seule à lire la vérité). Ordre des événements d'un jour :
décision → réceptions → péremption → demande → service → démarque → observation.

Conventions fixées ici :

| Sujet | Convention |
|---|---|
| Délai nul | arrivée le jour même, à l'étape des réceptions, **avant** les ventes |
| Jour de livraison fermé | réception interdite, reportée au prochain jour de livraison ouvert (comptée) ; la projection déclare la règle `jour_ouvert_suivant` |
| Jour fermé du magasin | aucune demande (rien n'est perdu) ; ni vente nulle ni rupture |
| Réservations | quantité réservée constante par série ; disponible = max(0, physique − réservé), déduit une fois |
| Commandes en attente | servies d'abord (FIFO), jamais comptées comme demande nouvelle ; le décideur reçoit disponible = physique − réservé − attente (négatif possible, signe conservé) |
| Observation en ventes perdues | ventes = servies ; fin de journée à zéro un jour ouvert = jour **censuré** (le décideur ne sait pas si la demande dépassait) |
| Observation en commandes en attente | demande enregistrée = servie + mise en attente |
| Unités | pièces entières ; une quantité non entière est refusée (jamais arrondie en silence) |
| Péremption | vérité physique (lots, premier périmé premier sorti) ; **non déclarée** au décideur pour l'entreprise « périssables » |
| Initialisation | stock initial = ventes moyennes observées des 91 derniers jours × (R + L) jours, identique pour toutes les politiques ; aucune commande ouverte au jour 0 ; 26 délais de commandes passées connus (sauf « ventes seules ») |
| Fin | 210 jours simulés ; métriques sur [28, 210) ; stock final et commandes ouvertes publiés à part |

## 3. Environnement : dix entreprises (`tests/performance/m05_sim_companies.py`)

Historique observé de 1 095 jours avant le jour 0 (sauf historique court : 120 jours), 210 jours simulés. Flux
aléatoires séparés par entreprise et par usage (demande, événements, fournisseur, démarque) ; tirages fournisseur
indexés par le jour de passation.

| Entreprise | Révision | Mode | Délai déclaré | Séries | Événements |
|---|---|---|---|---|---|
| supermarché | périodique 7 j (lundi) | ventes perdues | 2 | 8 | dimanche fermé, fermeture exceptionnelle j120-124 annoncée 14 j avant, hausse et baisse durables (j60-120), rupture de niveau ×2 à j100, période de forte censure dans l'historique ; coûts déclarés ; capacité déclarée ; multiple 6 |
| commerce électronique | continue | attente | 2 (1 ou 2 réalisés) | 8 | promotions ×3 inconnues de la prévision, chocs hebdomadaires corrélés, réservations ; coûts, capacité |
| réseau multi-magasins | périodique 7 j | ventes perdues | 3 | 9 (3 × 3) | baisse de niveau ×0,5 à j90 (S3), fermeture S2 j60-69 ; capacité **non** déclarée |
| grossiste | continue | attente | 5 | 6 | commandes rares et volumineuses ; minimum 20, multiple 10 ; capacité |
| saisonnier | périodique 7 j | ventes perdues | 7 | 6 | saison, tendance (3 séries) ; plafond de commande **inconnu** ; capacité non déclarée |
| pièces détachées | continue | attente | 10 | 8 | intermittent ; Z1 : inactif, reprise progressive, reprise brutale, très rare, stock minimal déclaré (2) ; capacité non déclarée |
| périssables | continue | ventes perdues | 1 | 6 | durée de vie réelle 6 j, non déclarée ; multiple 4 ; capacité ; coûts (péremption non déclarée) |
| historique court | périodique 7 j | ventes perdues | 3 | 6 | 120 jours d'historique ; calendrier de livraison incomplet (un jour inconnu tous les 30 j) ; capacité non déclarée |
| fournisseur variable | continue | ventes perdues | 5 (3-9 réalisés) | 8 | retard +7 j des commandes passées j100-114, réceptions partielles 20 %, annulation du reste 5 %, démarque ; G1 |
| ventes seules | périodique 7 j | ventes perdues | inconnu | 6 | stock non publié, aucun délai connu : jamais A attendu |

## 4. Stratégies et décideurs (fixés ici)

- **Repli seul** (`repli_seul`, référence (a)) : chaque lundi, cible = moyenne des ventes observées non censurées des 28
  derniers jours × (R + L + R), commande = cible − (disponible − attente + restes ouverts), arrondie au-dessus aux
  contraintes déclarées. L = délai déclaré, sinon 7 (hypothèse de la règle). Stock inconnu : « vendu-remplacé »
  (ventes observées des 7 derniers jours). C'est aussi la **règle de continuité** des stratégies Horizon.
- **Référence stock_90** (b) : chaque lundi, recomplètement jusqu'au quantile empirique 90 % des sommes glissantes de
  ventes observées non censurées sur R + L jours de la dernière année.
- **Horizon + repli** (`horizon_plus_repli`) : chaîne L02-L06 au niveau nominal τ = 90 % ; politique (R, S) pour les
  entreprises en révision périodique ; (s, Q) et (s, S) pour les entreprises en révision continue (Q = 14 jours, écart
  S − s = 7 jours de ventes moyennes observées au jour 0, arrondis au multiple déclaré). Une décision est **exécutée par
  Horizon** si et seulement si : niveau final A (après `constraints.propose`) **et** soit quantité proposée commandable
  avec faisabilité logistique `demontree`, soit décision A de ne pas commander. Sinon : règle de continuité le lundi,
  créditée au repli. Une abstention n'est jamais comptée comme une décision de commander zéro.
- **Horizon + B** (`horizon_plus_B`) : comme ci-dessus, mais une décision B avec quantité proposée conforme (ou le
  scénario de stock minimal déclaré) est exécutée **comme si un humain l'acceptait** ; publiée à part, jamais créditée à
  Horizon A. Politique principale seulement ((R, S) ou (s, S)).
- **R1b désactivée** : variante de **mesure** (alerte ignorée), supermarché et réseau seulement, politique (R, S).
- La politique « couverture en jours » n'est pas simulée en boucle fermée : sans risque explicite et budget de calcul
  (une décision chaque jour). Elle reste évaluée en L04.

Prévision : règle de développement des expériences L03/L06 (moyenne des 28 derniers jours observés × facteurs de jour
de semaine), émise au soir de t − 1 ; ce n'est pas le moteur M04, qui n'est ni modifié ni appelé. Étalonnage L03 :
fenêtres disjointes des prévisions hebdomadaires sur l'historique **observé de la trajectoire de la politique**,
contrôle sur la dernière année, réétalonnage tous les 91 jours ; groupes M0 (classe de demande M04).

**Attribution des gains.** Le gain d'Horizon = écart entre une stratégie Horizon et le repli seul, sur la même
entreprise. Une série dont aucune décision n'a été exécutée par Horizon a une trajectoire **identique** au repli seul
(contrôle publié) : aucun gain ne lui est attribué. Les unités commandées sont publiées par source.

## 5. Graines et budget

| Usage | Graines |
|---|---|
| Développement du simulateur (mise au point, résultats non probants) | 50576 |
| Campagne L07 en boucle fermée (une exécution, au SHA du code figé) | 50577 |
| M2 confirmatoire, prévisions figées (protocole L06) | 50580, 50581 |
| M2 confirmatoire, boucle fermée | 50582 |
| Tests du simulateur | graines locales des tests (aucune graine du registre) |

Graines non utilisées : vérification L06 (50570, 50571, 50575, consommées), sélection L08 (52001-52020), finales
(95001-95010), graines finales M04. Budget : environ 45 minutes de calcul ; un processus lourd à la fois ; garde-fou
RAM 1,5 Gio ; un processus par entreprise.

## 6. Métriques (évaluateur `sim_metrics.py`)

Par entreprise, stratégie et profil, sur la fenêtre [28, 210) : service par cycle (cycles complets entre deux
réceptions), satisfaction des quantités (servi le jour même / demande vraie), fréquence de rupture (jours ouverts),
ruptures totales et partielles, durée moyenne des ruptures, ventes perdues, unités mises en attente, attente moyenne,
stock moyen et maximal, jours de couverture, surstock (stock au-delà de la demande vraie des N jours suivants, N = 2 ×
(R + L), convention), rotation, fréquence des commandes, réceptions en retard, périmés, démarque, coûts déclarés
(postes absents listés, une devise par entreprise), répartition A/B/C, part exécutable, unités par source.
Chaque métrique publie numérateur, dénominateur et nature (synthétique connue, estimation, hypothèse).

## 7. Intégrations L06

- **G1** : cas de contrôle = décisions où la protection est un mélange de durées et où une commande a été passée au jour
  de fin de révision (o + R) ; durée réalisée = R + délai réalisé de cette commande ; consommation observée sur cette
  durée (fenêtre censurée exclue). Seules les origines o ≤ t − 2 × durée maximale sont lues. **Biais des commandes non
  reçues** : si plus de 5 % des commandes éligibles ne sont pas entièrement reçues, le contrôle n'est pas utilisé (le
  motif `melange_delais_non_controle` reste). Le délai réalisé futur n'entre jamais dans la décision initiale.
  Publié : décisions avec contrôle G1, couverture du mélange, A et service de l'entreprise « fournisseur variable ».
- **R1b** : séries à rupture de niveau (supermarché P6 à j100, réseau S3|R2 à j90) : détection = première alerte dans
  les 56 jours suivant la rupture, délai en jours ; fausses alertes = part des décisions avec alerte sur les autres
  séries des mêmes entreprises ; effet sur A/B/C, ruptures et stock dans [rupture, rupture + 56) avec et sans R1b. Une
  alerte antérieure à la rupture est une fausse alerte (changement imprévisible avant la décision).
- **Z1** : pièces détachées. Unités manquées (perdues ou mises en attente) pendant les reprises, immobilisation
  (stock moyen) des séries inactives ; **critère** : aucune décision A sur une série signalée Z1 (sinon défaut bloquant).
- **Fiabilité de la qualification** : pour chaque commande exécutée par Horizon en A, cycle réalisé = de son arrivée à
  l'arrivée suivante ; service par cycle réalisé comparé au niveau nominal, par tranche d'effectif de contrôle
  (< 60 fenêtres et ≥ 60) pour vérifier le risque L06 vers 50 fenêtres. La couverture d'un quantile n'est jamais
  présentée comme un taux de service.

## 8. Expérience M2 confirmatoire (une seule, τ = 90 %)

**Méthode** : M2 exactement comme en L06 (`experiment_m05_l06.m2_tables`, `scope_for`, groupes M1), sans variante.
Résultat historique de M2 inchangé ; aucune adoption à 95 %.

**Volet figé** (graines 50580, 50581, générateur et blocs L06) : τ = 0,90, P = 5 et P = 12, méthodes M0, M1 (pour les
groupes), M2. Critères L06 C1 à C5 par configuration ; C6 = C1 à C5 vrais sur les deux graines dans chaque
configuration où M2 produit au moins 5 séries A ; **C7** (profils minoritaires) : aucun profil comptant au moins 3 séries
nouvellement A n'a une couverture de vérification inférieure à τ − 10 points.

**Volet boucle fermée** (graine 50582, entreprises en révision continue et périodique, politique (s, S) ou (R, S),
stratégie Horizon + repli) : M0 et M2 sur la même population et les mêmes trajectoires exogènes. Une décision est
« nouvellement A » si elle est A avec M2 et que la portée M0 de la même série au même jour n'est pas qualifiée.
- **Q1** : satisfaction des quantités M2 ≥ M0 − 1 point, sur l'ensemble et dans chaque entreprise ;
- **Q2** : stock moyen M2 ≤ 1,10 × M0 sur l'ensemble ;
- **Q3** : service par cycle réalisé des commandes nouvellement A ≥ τ − 5 points si au moins 20 cycles, sinon « non
  concluant » (échec du critère).

**Décision** : M2 reste candidate pour L08 si C1 à C7 et Q1 à Q3 sont satisfaits, avec sa portée exacte publiée ;
sinon elle est rejetée, le résultat est publié et la référence M0 est conservée.

## 9. Critères d'intégrité du simulateur (bloquants)

- zéro écart de conservation (toutes entreprises, toutes stratégies) ; une erreur inexpliquée bloque la validation ;
- trajectoires exogènes identiques entre stratégies (demande, ouvertures, délais par jour de passation) ;
- séries sans décision exécutée par Horizon : trajectoire identique au repli seul ;
- aucune décision A sur une série signalée Z1 ou « ventes seules » ;
- tests de référence et de propriétés (`tests/module05/test_m05_l07_*.py`) verts.

## 10. Non-régression

Aucun module L01-L06 modifié ; ensemble ciblé `tests/module05` vert ; rejeu L04 (69 A) inchangé par construction.

## 11. Addendum avant mesure (27/12/2026, commité avant toute exécution des graines 50577, 50580-50582)

Mise au point sur la graine de développement 50576 (49 jours, résultats non probants, non publiés comme mesure) :

1. **Coût mesuré** : environ 0,6 à 0,85 s par jour simulé pour une entreprise de 6 à 8 séries en révision continue,
   presque entièrement dans les modules produits (projection L02 ≈ 165 ms par jour, `constraints.propose` ≈ 20 ms et
   `history_flags` ≈ 11 ms par série), qui ne sont pas modifiés. Le périmètre du §4 dépasserait nettement le budget.
   Périmètre retenu, fixé ici sans lecture d'un résultat de la graine 50577 :
   - révision continue : (s, S) avec repli et (s, S) avec B dans les cinq entreprises ; (s, Q) avec repli seulement chez
     « périssables » ;
   - M2 en boucle fermée (§8, Q1 à Q3) : supermarché, réseau, saisonnier, historique court, ventes seules ((R, S)) et
     périssables ((s, S)). Q1 « dans chaque entreprise » porte sur ces six entreprises.
2. **Référence stock_90 corrigée** : un jour fermé comptait comme inconnu, ce qui invalidait toutes les fenêtres d'une
   entreprise fermée le dimanche et faisait retomber la référence sur la règle de continuité. Jour fermé = consommation
   nulle, jour censuré = fenêtre exclue ; un repli éventuel est compté.
3. **Scénario « périssables »** : la capacité déclarée (10 jours de ventes) était inférieure au lot Q déclaré (14 jours),
   ce qui rendait (s, Q) incompatible par construction. Capacité portée à 20 jours de ventes moyennes.
4. **Constats de mise au point, sans correction (produit L03-L06 inchangé, à publier)** : un seul jour censuré dans
   l'année suffit au motif B `censure_partielle`, si bien que les ruptures d'une politique dégradent ses propres A ;
   la règle `reprise_apres_absence` ne se déclenche pas si un jour censuré interrompt les 56 jours nuls (mesuré au §7,
   Z1 : A dans les 56 jours suivant un signal Z1).

## 12. Addendum après exécution (27/12/2026), sans changement de critère

1. **Arrêt de M2 en boucle fermée** chez « supermarché » et « réseau » (graine 50582) : `protection.protect` a levé
   `TypeError` parce que la portée M2 (un quantile rétréci, sans rapports par durée) ne peut pas alimenter un mélange de
   délais (plusieurs durées). Aucun résultat de ces deux entreprises n'a été produit ni lu. M2 n'est pas défini pour un
   mélange : pour une décision dont la protection porte sur plus d'une durée, M2 reprend la portée M0 (même règle que
   l'expérience L06, où M2 ne concernait que le délai fixe). Seules ces deux entreprises sont relancées, sur la même
   graine 50582, aucune autre n'est rejouée. Une décision « nouvellement A » reste définie comme A sous M2 et non
   qualifiée sous M0.
2. **Journal complet de la chaîne** : les résultats de la campagne 50577 (SHA `1d90088`) comptent les décisions
   transmises au moteur (actions et abstentions A « ne pas commander »). Le décideur publie désormais en plus le journal
   de toutes les qualifications de la chaîne ; il sert aux comptes M2 (« nouvellement A »). La campagne 50577 n'est pas
   rejouée (budget, graine consommée) ; ses comptes restent ceux du SHA `1d90088`.
3. **Rejeu déterministe** des quatre autres entreprises du volet en boucle (même graine 50582, même code de décision)
   pour publier le journal de chaîne : métriques M0 et M2 identiques, octet pour octet, à la première exécution.
4. **Verdict** calculé par `experiment_m05_l07.py m2_verdict` à partir des seuls fichiers publiés
   (`benchmark/l07/m2/verdict.json`), selon les règles du §8 sans modification.
