# M05-L07 — Rapport : simulateur chronologique des décisions de stock

- **Autorisation** : propriétaire, 27/12/2026. L06 validé au SHA `bcc47ed` sous réserve d'une CI verte : run
  52103821674, 6/6 verts, consigné dans `RAPPORT_L06.md` §1. L07 autorisé sur la PR brouillon #31. L08 non commencé.
- **Données** : synthétiques seulement (`tests/performance/m05_sim_companies.py`). Graines L07, jamais utilisées
  auparavant et désormais consommées : 50576 (mise au point), 50577 (campagne), 50580 et 50581 (M2 figé), 50582 (M2 en
  boucle fermée). Aucune graine de sélection (52001-52020) ou finale (95001-95010, 91001-91005, 33201), aucune donnée
  réelle ou privée.
- **Inchangés** : modules L01-L06 (aucune ligne modifiée dans `position`, `protection`, `policies`, `constraints`,
  `economics`, `feasibility`, `scenarios`), moteur M04, seuils, références (69 A à P = 5, τ 90 %). Aucune route HTTP,
  aucune interface, aucune commande réelle, aucune politique par défaut.
- **Protocole** : `PROTOCOLE_L07.md`, commité avant toute mesure (§1-§10), addendum avant mesure (§11), addendum après
  exécution (§12, sans changement de critère). Contrat : `CONTRAT_SIMULATION.md`.

## 1. SHA et ordre des commits

| Étape | SHA |
|---|---|
| Départ (L06) | `bcc47ed` |
| 1. Protocole et tests de référence (61 tests du simulateur) | `51d3692` |
| 2. Simulateur et métriques | `9c57a20` |
| 3. Décideurs, repli, G1/R1b/Z1/faisabilité, entreprises, banc, addendum §11 ; campagne 50577 exécutée à ce code | `1d90088` |
| 4. Expérience M2 confirmatoire, addendum §12, verdict | `ddaf764` |
| 5. Documentation et résultats (ce rapport) | `9d4f4d0` |

**CI de L07 (consignée en L08-A)** : SHA `9d4f4d0`, run GitHub Actions 52115767897, **6/6 verts** (`test` 10 min 8 s,
GitGuardian, `windows-import-worker` 3.11 et 3.14, `windows-qa-script`, `windows-training`).

## 2. Intégrité et conservation (critères bloquants du §9)

| Contrôle | Résultat |
|---|---|
| Conservation journalière par série (stock, commandes ouvertes, attente, ventes perdues, péremption, démarque) | **0 écart** sur les 43 exécutions de la campagne, les 12 exécutions M2 en boucle et les 80 scénarios aléatoires des tests de propriétés |
| Trajectoires exogènes (demande, ouvertures, tirages fournisseur indexés par jour de passation) identiques entre stratégies | **vrai** pour toutes les stratégies de toutes les entreprises |
| Série sans décision exécutée par Horizon : trajectoire identique au repli seul | **vrai** partout où le cas existe (contrôle `series_sans_decision_horizon`) |
| Aucun A sur une série Z1 ou « ventes seules » | **vrai** (0 sur 58 décisions Z1 ; 0 sur 180 décisions « ventes seules ») |
| Vérité future inaccessible au décideur ; changer le futur ne change aucune décision passée | tests `test_aucune_fuite_temporelle`, `test_invariance_exogene` |
| Tests | `tests/module05` : **271 réussis** (commande et SHA au §10) |

Règles de dynamique (ordre des événements, réception un jour fermé, réservations, attente servie d'abord, unités
entières, observation censurée) : `CONTRAT_SIMULATION.md` §2-§4, chacune couverte par un scénario calculé à la main.

## 3. Résultats par entreprise et par politique (graine 50577, 210 jours, évaluation jours 28-210)

Satisfaction = unités servies / demande vraie (y compris la demande mise en attente) ; stock = stock physique moyen
par série et par jour (u) ; coût = coûts déclarés seulement, une seule devise, « — » si un composant manque.

| Entreprise (politique) | Stratégie | Satisfaction | Fréq. rupture | Stock | Coût (EUR) | A | Exécutables |
|---|---|---|---|---|---|---|---|
| supermarché (R, S) | repli seul | 1,000 | 0,000 | 314 | 14 358 | — | — |
| | référence stock_90 | 0,956 | 0,053 | 97 | 10 353 | — | — |
| | Horizon + repli | 0,999 | 0,002 | 278 | 13 339 | 25,4 % | 25,4 % |
| | Horizon + B | 0,992 | 0,013 | 190 | 11 174 | 25,4 % | 25,4 % |
| réseau (R, S) | repli seul | 1,000 | 0,000 | 164 | 12 326 | — | — |
| | référence stock_90 | 0,999 | 0,005 | 79 | 9 529 | — | — |
| | Horizon + repli | 1,000 | 0,000 | 155 | 11 269 | 71,9 % | 11,9 % |
| e-commerce (s, S), attente | repli seul | 0,979 | 0,010 | 126 | 4 064 | — | — |
| | référence stock_90 | 0,961 | 0,019 | 83 | 3 612 | — | — |
| | Horizon + repli | **0,912** | **0,095** | 102 | 3 557 | 79,4 % | 77,3 % |
| | Horizon + B | 0,930 | 0,072 | 117 | 3 750 | 78,6 % | 77,2 % |
| fournisseur variable (s, S) | repli seul | 0,996 | 0,006 | 141 | 8 352 | — | — |
| | référence stock_90 | 0,896 | 0,114 | 62 | 8 310 | — | — |
| | Horizon + repli | 0,995 | 0,010 | 139 | 8 218 | 19,2 % | 19,2 % |
| | Horizon + B | 0,996 | 0,005 | 163 | 9 066 | 16,7 % | 16,7 % |
| périssables (s, Q) / (s, S) | repli seul | 0,874 | 0,163 | 116 | 9 687 | — | — |
| | référence stock_90 | 0,872 | 0,174 | 63 | 6 790 | — | — |
| | (s, Q) Horizon + repli | 0,873 | 0,163 | 116 | 9 696 | 13,9 % | 13,9 % |
| | (s, S) Horizon + repli | 0,881 | 0,147 | 116 | 9 539 | 13,9 % | 13,9 % |
| | (s, S) Horizon + B | 0,886 | 0,143 | 116 | 9 428 | 13,8 % | 13,8 % |
| grossiste (s, S), attente | repli / Horizon + repli | 0,713 | 0,017 | 80 | — | 0 % | 0 % |
| | référence stock_90 | 0,812 | 0,010 | 83 | — | — | — |
| | Horizon + B | 0,825 | 0,010 | 147 | — | 0 % | 0 % |
| pièces (s, S), attente | repli / Horizon + repli | 0,655 | 0,021 | 3,0 | — | 0 % | 0 % |
| | référence stock_90 | 0,638 | 0,020 | 4,0 | — | — | — |
| | Horizon + B | 0,672 | 0,021 | 3,1 | — | 0 % | 0 % |
| saisonnier (R, S) | repli / Horizon (+ repli ou B) | 1,000 | 0,001 | 175 | — | 0 % | 0 % |
| | référence stock_90 | 0,933 | 0,064 | 130 | — | — | — |
| historique court (R, S) | repli / Horizon | 1,000 | 0,000 | 119 | — | 0 % | 0 % |
| | référence stock_90 | 0,988 | 0,025 | 47 | — | — | — |
| ventes seules (R, S) | toutes | 1,000 | 0,000 | 113 | — | 0 % | 0 % |

Le détail (service par cycle, ruptures totales et partielles, attente, surstock, rotation, fréquence de commande,
réceptions en retard, unités par source, résultats par profil) est dans `benchmark/l07/50577/<entreprise>.json` ;
la synthèse dans `benchmark/l07/50577/synthese.json`.

Lecture :

- **Supermarché** : avec Horizon + repli, le stock baisse de 36 u par série (−11,5 %) et le coût déclaré de 1 018 EUR
  (−7,1 %) pour −0,07 point de satisfaction. Ce gain vient des 54 commandes A exécutées par Horizon.
- **Réseau** : 72 % de A, mais tous « ne pas commander ». Horizon n'a commandé aucune unité. L'écart avec le repli
  (−9 u, −1 057 EUR) vient de commandes du repli que ces abstentions A ont remplacées, et non d'une quantité calculée
  par Horizon.
- **E-commerce** : **dégradation** de 6,7 points de satisfaction et de 8,5 points de fréquence de rupture. Toutes les
  décisions A exécutées sont « ne pas commander ». Quand une commande devient nécessaire, la chaîne passe en B
  (`disponible_negatif_declare`, mélange non contrôlé) et le repli n'agit que le lundi. Voir STK-14.
- **Périssables** : environ 13 600 unités périmées sur 36 000 commandées, quelle que soit la stratégie. La durée de vie
  n'est pas déclarée au moteur (vérification préparatoire L06 seulement, D-M05-53), le service par cycle est d'environ
  0,7 %, et aucune politique ne traite la péremption. Le stock_90 en périme 4 000.
- **Référence stock_90** : stock plus bas, satisfaction plus basse que le repli, sauf chez le grossiste (0,812 contre
  0,713), où le repli sous-dimensionne une demande intermittente.
- **Horizon + B** (scénarios conditionnels exécutés à titre d'expérience) : il change les trajectoires même là où
  Horizon ne donne aucun A (grossiste +11 points et stock +84 %, pièces +1,7 point). Ce gain n'est **pas** crédité à
  Horizon (§5).

## 4. Décisions exécutables (règle du §4 du protocole)

Horizon n'exécute que les décisions de niveau final A avec une faisabilité logistique `demontree` et une quantité
entière conforme, ou un A « ne pas commander ». Toute autre décision passe au repli. Une abstention n'est jamais une
commande de zéro.

| Entreprise | Décisions de la chaîne | A | dont exécutées | Commandes A | Unités Horizon | Motifs non-A principaux |
|---|---|---|---|---|---|---|
| supermarché | 240 | 61 | 61 | 54 | 9 210 | `censure_partielle` 55, `melange_delais_non_controle` 49, `etalonnage_heterogene` 30, `censure_excessive` 28 |
| réseau | 270 | 194 | 32 | 0 | 0 | `melange_delais_non_controle` 57, `changement_de_regime_recent` 6 |
| e-commerce | 744 | 591 | 575 | 0 | 0 | `melange_delais_non_controle` 64, `etalonnage_commun_seulement` 54, `disponible_negatif_declare` 27 |
| fournisseur variable | 287 | 55 | 55 | 2 | 255 | `melange_delais_non_controle` 159, `commande_en_retard_date_inconnue` 73 |
| périssables (s, S) | 201 | 28 | 28 | 5 | 704 | `censure_partielle` 102, `censure_excessive` 71 |
| grossiste | 180 | 0 | 0 | 0 | 0 | `profil_intermittent_REEL_BIAIS` 91, `prevision_nulle_revue_humaine` 34, `reprise_apres_absence` 31 |
| pièces | 240 | 0 | 0 | 0 | 0 | `profil_intermittent_REEL_BIAIS` 95, `z1_revue_humaine` 92, `reprise_apres_absence` 37 |
| saisonnier, historique court, ventes seules | 180 chacune | 0 | 0 | 0 | 0 | `quantile_non_qualifie`, `stock_inconnu`, contraintes inconnues |

Chez réseau, 162 des 194 A ne sont pas exécutés. Sonde sur la graine consommée 50582 (même code, M0, hors
publication) : les 135 A non exécutés sont tous des commandes théoriques dont la faisabilité logistique est
`non_verifiable`, et les 20 A exécutés sont tous « aucune commande nécessaire ». Un A « commander » n'est donc jamais
exécuté chez réseau ; le repli commande à sa place (STK-14).

**Fiabilité des A exécutés** (cycle réalisé entre deux réceptions après une commande A, sans rupture) : supermarché
31 sur 33 (0,94), tous dans la tranche « au moins 60 fenêtres de contrôle ». La tranche « moins de 60 fenêtres »
(risque L06 : environ 26 % de séries mal étalonnées acceptées à ±5) n'a **aucun cycle** : elle n'est pas mesurée.
Une couverture n'est jamais lue comme un service.

## 5. Performance du repli et attribution des gains

Le repli (règle de continuité indépendante, `CONTRAT_SIMULATION.md` §4) agit seul sur toutes les séries sans A et
sur toutes les entreprises sans A. Les gains publiés pour Horizon sont des écarts avec le repli seul, sur la même
entreprise et les mêmes trajectoires exogènes. Une série sans décision Horizon exécutée a une trajectoire identique au
repli et ne contribue pas (contrôlé).

| Entreprise | Écart Horizon + repli vs repli seul |
|---|---|
| supermarché | satisfaction −0,07 pt ; stock −36 u ; coût −1 018 EUR |
| réseau | satisfaction 0 ; stock −9 u ; coût −1 057 EUR (aucune unité commandée par Horizon) |
| e-commerce | satisfaction **−6,7 pts** ; fréquence de rupture +8,5 pts |
| fournisseur variable | satisfaction −0,1 pt ; stock −2 u ; coût −134 EUR |
| périssables (s, S) | satisfaction +0,7 pt ; coût −148 EUR |
| autres | 0 (aucune décision Horizon exécutée) |

Les résultats de la stratégie « Horizon + B » sont publiés séparément et ne sont jamais attribués à Horizon. Le repli
lui-même est un plancher raisonnable (satisfaction ≥ 0,97 hors grossiste, pièces et périssables) mais il surstocke
(supermarché : 3,2 fois le stock du stock_90).

## 6. Résultats L06 intégrés (§7 du protocole)

**G1** (contrôle direct du mélange de délais) :

| Entreprise | Décisions sur mélange | G1 utilisé | A sur mélange |
|---|---|---|---|
| e-commerce | 744 | 656 | 591 (79 %) |
| fournisseur variable | 287 | 55 | 55 (19 %) |
| supermarché | 88 | **0** | 0 |
| réseau | 57 | **0** | 0 |

En boucle fermée, les commandes non reçues à la décision sont exclues du contrôle (censure à droite, origines
≤ t − 2·dmax, G1 refusé au-delà de 5 % non reçues). La durée réalisée future n'est jamais utilisée. Chez
supermarché et réseau, le mélange vient des réceptions reportées par les livraisons fermées le dimanche ; G1 n'y est
jamais qualifié, et la cause n'est pas diagnostiquée (STK-17).

**R1b** (changement de régime) :

| Entreprise | Rupture injectée | Alertes avant | Détection | Délai | Fausses alertes | A dans les 56 j après, R1b active / désactivée |
|---|---|---|---|---|---|---|
| supermarché (S1/P6) | jour 100 | 0 | oui | 12 j | 7/210 (3,3 %) | 0/8 / 0/8 |
| réseau (S3/R2) | jour 90 | 0 | oui | 22 j | 0/240 | 3/8 / **8/8** |

Une rupture **après** la décision reste indétectable au moment de la décision (suivi, L10). Chez supermarché, la série
est déjà en B pour d'autres motifs, donc R1b n'y change pas la trajectoire.

**Z1** (pièces, trois séries) : 0 A sur 58 décisions Z1, et 0 A dans les 56 jours suivant un signal. Unités manquées à
la reprise : progressive 5, brutale 52, inactive sans objet (stock 0). Le scénario B « stock minimal déclaré » est
publié à part et n'est jamais exécuté dans « Horizon + repli ». Aucune série n'est promue A automatiquement.

**Fiabilité de la qualification** : voir §4. Aucun cycle dans la tranche de moins de 60 fenêtres, donc le risque L06
reste ouvert et n'est pas mesurable sur cette campagne.

## 7. Expérience M2 confirmatoire (τ = 90 %, §8 du protocole)

**Verdict : rejetée. La référence M0 est conservée** (`benchmark/l07/m2/verdict.json`).

| Critère | Résultat |
|---|---|
| C1-C5, P = 5 | 50580 : C2 **faux** (C1, C3, C4, C5 vrais) ; 50581 : tous vrais |
| C1-C5, P = 12 | tous vrais sur les deux graines (M0 : 0 A ; M2 : 140 et 139 A ; couverture des nouveaux A 0,915) |
| C6 (C1-C5 sur les deux graines, dans chaque configuration concernée) | **faux** (P = 5) |
| C7 (profils minoritaires) | vrai |
| Q1 (satisfaction M2 ≥ M0 − 1 pt, ensemble et par entreprise) | vrai (0,9800 → 0,9800) |
| Q2 (stock M2 ≤ 1,10 × M0) | vrai (rapport 0,997) |
| Q3 (service par cycle des commandes nouvellement A, ≥ 20 cycles) | **non concluant = échec** : 0 décision nouvellement A en boucle fermée |

Portée exacte : en conditions figées, M2 fait passer des séries de C à A à P = 12 (0 → 140), avec une couverture de
vérification correcte. Mais à P = 5 sur 50580, ses 20 nouveaux A (tous du profil `fermeture`) échouent à C2. En
boucle fermée, sur six entreprises, elle ne crée aucune décision nouvellement A. Les gains P = 12 ne sont donc pas
transmis à L08 comme candidats. Un réexamen exigerait un nouveau protocole. Rien n'est adopté à 95 %.

Arrêt documenté (addendum §12) : chez supermarché et réseau, M2 n'est pas défini pour un mélange de délais (un seul
quantile rétréci). La première exécution s'est arrêtée sans produire de résultat ; la portée M0 a été reprise pour ces
décisions, puis seules ces deux entreprises ont été relancées sur la même graine.

## 8. Limites et risques

- **Biais de sélection de l'exécution (STK-14, P1)** : dans les entreprises en révision continue, A correspond surtout
  aux jours où rien n'est à commander. Les décisions qui demandent une commande tombent en B, et le repli hebdomadaire
  arrive trop tard. Le taux de A n'est donc pas un indicateur de valeur. L08 doit comparer les politiques en boucle
  fermée, pas sur les taux de A.
- **Auto-dégradation par la censure (STK-15)** : un seul jour censuré dans l'année donne B `censure_partielle`. Les
  ruptures d'une politique dégradent donc ses propres A (supermarché : 55 décisions).
- **Reprise masquée (STK-16)** : un jour censuré interrompt les 56 jours nuls et empêche `reprise_apres_absence`.
- **G1 jamais qualifié en révision périodique (STK-17)**.
- **Péremption** non optimisée (D-M05-53) : les résultats « périssables » mesurent un échec commun à toutes les
  stratégies, pas une politique.
- **Périmètre réduit** (addendum §11) : (s, Q) seulement chez « périssables » ; une seule graine de campagne ; 210 jours
  (environ 7 à 30 cycles selon les entreprises). Aucun intervalle de confiance entre graines.
- **Prévision de développement** (règle L06, moyenne 28 jours × facteurs de semaine) : elle ne remplace pas le moteur
  M04. Les résultats portent sur la chaîne de décision, pas sur la qualité de la prévision.
- Demande synthétique connue (`synthetique_connue`) ; aucune donnée réelle.

## 9. Préparation de L08

- Graines de sélection 52001-52020 intactes ; aucun réglage fait sur elles.
- Banc réutilisable : `experiment_m05_l07.py campagne --seed <s> --company <c>`. Une politique se branche par
  `HorizonDecider(policy, params, review, strategy)`.
- À trancher en L08, sous protocole pré-enregistré : traitement de STK-14 (repli quotidien sur les séries en B, ou
  exécution de B sous condition) ; comparaison par entreprise des politiques L04 et des références ; critère explicite
  pour la péremption.
- Transmis sans changement de seuil : STK-15, STK-16, STK-17 ; risque des ~50 fenêtres non mesuré.

## 10. Temps, mémoire, commandes

| Étape | Durée | Pic mémoire Python |
|---|---|---|
| Campagne 50577 (10 entreprises, 43 exécutions) | 36 min (13:36 → 14:12) | ≤ 28 Mio par entreprise (tracemalloc) |
| M2 figé (50580, 50581) | 101 s par graine | 694 Mio |
| M2 en boucle fermée (6 entreprises × M0/M2), dont relances §12 | environ 3 min, plus 2 min de rejeu | < 30 Mio |

Coût dominant : les modules produits (projection L02 environ 165 ms par jour, `constraints.propose` environ 20 ms par
série). Un seul calcul lourd à la fois ; aucun processus QA laissé actif.

Commandes (worktree, venv unique) :

```
python -X utf8 tests/performance/experiment_m05_l07.py campagne --seed 50577 --company <c>
python -X utf8 tests/performance/experiment_m05_l07.py synthese --seed 50577
python -X utf8 tests/performance/experiment_m05_l07.py m2_fige --seed 50580   (puis 50581)
python -X utf8 tests/performance/experiment_m05_l07.py m2_boucle --seed 50582 --company <c>
python -X utf8 tests/performance/experiment_m05_l07.py m2_verdict --seed 50582
python -X utf8 -m pytest -o addopts="" -q tests/module05      → 271 réussis (SHA ddaf764 + docs)
python -m flake8 src tests --select=E9,F63,F7,F82              → 0
```

CI du SHA final : voir §1 (run 52115767897, 6/6 verts).

## 11. Verdict technique

**Simulateur : GO.** Conservation exacte, équité exogène, absence de fuite temporelle, scénarios de référence calculés
à la main et propriétés vérifiées.

**Chaîne de décision en boucle fermée : GO CONDITIONNEL pour L08, sans adoption.**
- Les protections L03-L06 tiennent : aucun A sur Z1, ventes seules, historique court ou contraintes inconnues.
- Les A exécutés sont fiables là où ils sont mesurables : 94 % des cycles sans rupture.
- Mais le biais de sélection STK-14 (P1) dégrade l'e-commerce de 6,7 points. Il doit être traité ou contourné par le
  protocole L08 avant toute recommandation.

**M2** : rejetée. Aucune politique par défaut. Recette graphique : non réalisée (aucune interface dans ce lot).
