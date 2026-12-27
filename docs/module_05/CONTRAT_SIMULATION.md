# Contrat du simulateur chronologique (M05-L07)

Modules : `src/inventory/simulate.py` (environnement, information, moteur, conservation),
`src/inventory/sim_deciders.py` (adaptateurs de décision), `src/inventory/sim_metrics.py` (évaluateur). Sans FastAPI,
sans route HTTP ni interface, sans nouvelle dépendance. **Aucune commande réelle** : tout se passe dans un environnement
synthétique. Protocole de la campagne L07 : `PROTOCOLE_L07.md`.

## 1. Couches

| Couche | Contenu | Qui la lit |
|---|---|---|
| A. Environnement (`SeriesSpec`, `Environment`) | demande vraie, ouvertures et livraisons réelles, délai réalisé par jour de passation, part livrée, délai du reste, annulation du reste, démarque, réservé, durée de vie physique, capacité physique ; déclarations (délai, calendriers avec date de connaissance, contraintes, capacité, coûts, paramètres par série) | le moteur ; l'évaluateur |
| B. Information (`InfoView`) | historique observé (jours < t), relevé de fin de t − 1, attente connue, lignes de commande et réceptions connues, délais observés, déclarations connues à t | le décideur |
| C. Décision (`decide(t, view)`) | quantité entière ≥ 0 par série, source, niveau, détail | le moteur |
| D. Évaluation (`sim_metrics`) | métriques avec numérateur, dénominateur, nature | rapports |

Règles :

- La vérité future n'est jamais accessible au décideur : elle n'est pas dans `InfoView`, et les observations des jours
  ≥ t n'existent pas encore quand le décideur est appelé (moteur séquentiel). Changer le futur ne change aucune décision
  passée (test `test_aucune_fuite_temporelle`).
- Tous les tirages exogènes sont faits **avant** la simulation et indexés par jour (le sort d'une commande dépend de son
  jour de passation, jamais de son rang ni de sa quantité, sauf l'arrondi de la part livrée). Une politique ne consomme
  aucun tirage : toutes les politiques voient la même demande, les mêmes fermetures et les mêmes perturbations.
- Chaque politique garde ses conséquences : ses ruptures censurent ses propres ventes observées, qui nourrissent sa
  prévision et son étalonnage suivants.
- Le décideur n'a jamais la demande vraie : il lit les ventes observées (ventes perdues) ou la demande enregistrée
  (commandes en attente).
- Les expériences à prévisions figées (L03, L06, volet figé de M2) restent séparées des simulations en boucle fermée.

## 2. Ordre des événements d'un jour

1. **Décision** (début de journée, information ≤ fin de t − 1). Commande passée à t : délai réalisé `lead[t]` ; délai nul
   = arrivée le jour même avant les ventes (`ZERO_LEAD`).
2. **Réceptions** dues ; jour de livraison fermé = réception interdite, reportée au prochain jour ouvert (comptée par
   ligne et par jour). Part livrée `partial_share[t]` à la première arrivée, reste `remainder_delay[t]` jours plus tard
   (au moins 1) ou annulé (`cancel_remainder[t]`, annulation connue le jour de la première arrivée).
3. **Péremption** : lots dont la date limite est atteinte (premier périmé, premier sorti).
4. **Demande** vraie, jours d'ouverture réelle seulement (un jour fermé n'a pas de demande, rien n'est perdu ; la
   valeur ignorée est publiée).
5. **Service** : disponible = max(0, physique − réservé), une fois ; commandes en attente servies d'abord (FIFO), puis la
   demande nouvelle ; manque perdu (`ventes_perdues`) ou mis en attente (`commandes_en_attente`).
6. **Démarque** exogène (au plus le physique non réservé).
7. **Observation** : ventes ou demande enregistrées, statut du jour (`observed`, `explicit_zero`, `stockout`,
   `closed`), relevé de fin de journée.

## 3. Conservation (bloquante)

Chaque jour et pour chaque série, en entiers exacts :

- physique_fin = physique_début + réceptions − périmés − servis (attente + nouvelle) − démarque ;
- attente_fin = attente_début − servie_attente + nouvelle_attente ;
- demande = servie_nouvelle + perdue + nouvelle_attente ;
- somme des lots = physique ; disponible_fin = max(0, physique_fin − réservé) ;
- enchaînement physique_fin(d) = physique_début(d + 1) ; aucune valeur négative ;
- par ligne : commandé = reçu + annulé + reste ; réceptions du jour = réceptions des lignes (aucun double compte).

`SimResult.conservation` liste chaque violation ; une liste non vide bloque toute conclusion.

## 4. Adaptateurs (`sim_deciders.py`)

- **Chaîne Horizon** : prévision de développement émise à t − 1 (pas le moteur M04) → `position.project` (relevé de fin
  de t − 1, disponible = physique − réservé − attente, lignes et réceptions connues, calendriers connus, report
  `jour_ouvert_suivant`) → `protection.protection_period` (délai déclaré ou distribution observée) → `protection.protect`
  (tables L03 réétalonnées tous les 91 jours avec l'historique observé de la trajectoire, contrôle sur la dernière
  année ; contrôle G1 du mélange de délais) → `protection.history_flags` (Z1, reprise, R1b, censure) →
  `eligibility.qualify` → politique L04 → `constraints.propose` (contraintes, capacité, calendrier fournisseur) →
  `scenarios.declared_minimum` (Z1 avec stock minimal déclaré).
- **Exécution par Horizon** : niveau final A **et** (quantité commandable dont la faisabilité logistique est démontrée,
  ou décision A de ne pas commander). Rien d'autre n'est exécuté au nom d'Horizon.
- **Continuité** (`Fallback`) : règle indépendante, les jours de commande, pour toute série non exécutée par Horizon.
  Une abstention n'est jamais traduite en « commander zéro ».
- **Scénarios B** (`horizon_plus_B`) : quantités B conformes ou stock minimal déclaré, exécutées comme si un humain les
  acceptait ; publiées à part, jamais créditées à Horizon A.
- **G1** : contrôle groupé, calculé une fois par jour, sur les origines dont la durée réalisée est observable
  (origine ≤ t − 2 × durée maximale) ; refusé si plus de 5 % des commandes éligibles ne sont pas reçues (biais de
  censure à droite).

## 5. Évaluateur (`sim_metrics.py`)

Métriques sur la fenêtre d'évaluation, chacune avec numérateur, dénominateur et nature (`synthetique_connue`,
`estimation`, `hypothese`) ; non calculable = `null` avec motif. Coûts : seulement des montants déclarés, une devise par
organisation, postes absents listés, total « comparable » entre politiques d'une même organisation seulement.

## 6. Limites connues

- Prévision de développement simple (pas le moteur M04) ; résultats valables pour ce prédicteur seulement.
- Réservations constantes ; capacité physique non bloquante (dépassement compté, jamais refusé) ; démarque exogène.
- Délai réalisé tiré par jour de passation : deux commandes passées le même jour pour deux séries d'un même fournisseur
  partagent leur sort (choix délibéré : une perturbation fournisseur touche toute la commande).
- Données synthétiques seulement ; aucune conclusion sur des données réelles.
