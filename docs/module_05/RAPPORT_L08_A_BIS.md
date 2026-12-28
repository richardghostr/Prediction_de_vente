# Rapport M05-L08-A-BIS — consolidation opérationnelle et intégration réelle M04 → M05

Date : 27/12/2026. Branche `feature/module-05-inventory-optimization`, PR brouillon #31 (non fusionnée).
Protocole versionné avant toute mesure : `PROTOCOLE_L08_A_BIS.md` (§1-§10, `391abe5`), addendum de mise au point §11
(`f8c1b5d`, avant les graines 50589 à 50592).

Quatre niveaux de preuve, jamais confondus :
1. **code fonctionnel** : tests ;
2. **simulation réussie** : graines de développement ;
3. **validation scientifique** : non faite, L08-B non autorisé ;
4. **utilisation commerciale** : aucune.

Aucune graine de sélection (52001-52020) ni finale (95001-95010) n'a été utilisée. Aucun jeu final M04 n'a été
touché. Aucune donnée réelle ni privée n'a été lue.

## 1. SHA et CI

- Base : `08cceb8` (L08-A, CI run 52136216761, 6/6, consignée dans `RAPPORT_L08_A.md` §10).
- Commits :
  - `391abe5` : protocole ;
  - `2b910fd` : STK-19, STK-20 ;
  - `1207838` : STK-14, optimisation ;
  - `f8c1b5d` : procédure v2, recette, diagnostics, addendum ;
  - puis le commit des résultats et de la documentation.
- SHA final `b821cc5`, CI run 52146917263 : 6/6 verte (consigné au début de M05-L08-B, 27/12/2026 ; lot validé par le propriétaire).
- Tests locaux (Windows, Python 3.14, venv unique) :
  - `pytest tests/module05` → **337 réussis** (115,8 s) ;
  - lint bloquant `flake8 --select=E9,F63,F7,F82` → **0** ;
  - lint du module (`--max-line-length=120`) propre sur les fichiers nouveaux et modifiés.
- Recette graphique : non réalisée (facultative).

## 2. Défauts reproduits puis corrigés

| Défaut | Reproduction | Correction | Preuve |
|---|---|---|---|
| STK-19 : aucune table d'étalonnage avec le moteur réel | recette L08-A 50587 : 9 origines, toutes dans l'année de contrôle ; matrice analytique (`benchmark/l08a_bis/faisabilite.json`) : 6 et 12 mois jamais qualifiables, 36 mois et d ≤ 7 qualifiables par série à 90 % | procédure glissante `backcast` (D-M05-70) | `test_m05_l08a_bis_backcast.py` (9 tests) |
| Sélection glissante toujours « par défaut » si un jour par semaine est sans vérité (v1) | mise au point 50588 (supermarché fermé le dimanche) | weekly_WAPE aligné sur M04, procédure v2 | `test_selection_avec_un_jour_inconnu_par_semaine` |
| Veille de décision sans ligne : reconstitution refusée | mise au point 50588 | `known_through` : cible inconnue, jamais 0 | `test_periode_connue_sans_ligne_finale` |
| STK-20 : M05 ignorait horizon, unité, provenance, version | recette 50587 (`qualification_lue_par_m05` faux) | contrat `forecast_contract` v1 (D-M05-69) | `test_m05_l08a_bis_contract.py` (19 tests) |
| STK-14 : 13,3 u sans pas ni nature d'unité jugé A « commandable », alors qu'aucun exécutant ne commande 13,3 unités | `test_reproduction_fractional_need_unknown_unit_kind` | nature d'unité, B `pas_de_commande_inconnu`, règle d'exécutabilité unique (D-M05-71) | `test_m05_l08a_bis_quantities.py` (15 tests) |
| Étalonnage sans la règle de fermeture de la prévision centrale | mise au point 50588 : B `stock_securite_negatif` | même règle (jour fermé connu = 0 prévu) des deux côtés | recette 50592 |

Aucune protection n'a été retirée. Aucun seuil ni effectif minimal n'a été réduit.

## 3. Connexion réelle M04 → M05

Recette `tests/e2e/recette_m05_l08a_bis.py`, graine 50592, 28 jours. Résultats :
`benchmark/l08a_bis/50592/recette.json`.

Chaîne exercée par cas :
1. M03 : fichier de caisse (jours inconnus absents, jamais 0) → `create_workspace` → `ingest`, qui produit une
   version immuable.
2. Autorisation d'entraînement :
   - **refus** sans autorisation (`training_consent_required`) ;
   - `grant` sur la version active ;
   - `check` accepté.
3. M04 : `jobs.run_job`, tâche réelle de l'espace. Candidats sans état et horizon 42 sont déclarés dans le
   `pipeline.yaml` de l'espace. Le run mesure 7, 14 et 28 jours « évalué », 90 jours « non évalué ».
4. Reconstitution glissante, puis prévision émise à t − 1. Cache : 1 calcul complet, puis réutilisations
   incrémentales (27 sur 28 jours).
5. Contrat par série et par décision, puis chaîne M05 et simulateur.

Contrôles :

| Contrôle | Résultat |
|---|---|
| Isolation (cas H : supermarché et e-commerce) | prévision d'un espace présentée à l'autre → C (`prevision_autre_organisation`, `modele_non_aligne`, `version_donnees_differente`) ; autorisation **non transférable** ; versions distinctes |
| Unité de M03 à M05 | colonne `Unite` → `labels.json` → `units.json` du run → contrat : « u » partout |
| Unité absente | espace dédié sans colonne : run sans unité → C `unite_prevision_inconnue` |
| Version | version du run = version active (aucun motif `version_donnees_differente` dans les espaces) |
| Conservation | 0 écart sur toutes les entreprises |
| Double commande | 0 |
| B ou C transformé en A | jamais (plafonnement : 0 cas nécessaire, aucun motif de contrat B ou C sur les séries consommées) |
| Absence de fuite | tests a et b (`backcast`) ; données ≤ t − 1 seulement ; vérité jamais en cache |

Réserves :
- les jours simulés ne sont pas réimportés dans M03 (la version reste celle du jour 0) ;
- le run est restreint aux candidats sans état, donc un modèle actif GBM donnerait C
  `etalonnage_historique_indisponible` (non exercé) ;
- le calendrier de l'espace n'est pas déclaré (empreinte `None` des deux côtés).

## 4. Décomptes A, A positives, exécutables, exécutées (recette réelle 50592, 28 jours)

| Entreprise (cas) | Décisions chaîne | A | A exécutables | Commandes A positives exécutées | B | C | Motif principal non A |
|---|---|---|---|---|---|---|---|
| supermarché (A) | 32 | 27 | 27 | **20** | 1 | 4 | `censure_excessive` (P7, censure forte) |
| e-commerce (B) | 224 | 0 | 0 | 0 | 224 | 0 | `melange_delais_non_controle` (196), `etalonnage_commun_seulement` (28) |
| pièces : intermittent (C), Z1 (D) | 224 | 0 | 0 | 0 | 51 | 173 | `z1_revue_humaine` (112), `profil_intermittent_REEL_BIAIS` (51), `prevision_nulle_revue_humaine` (41), `reprise_apres_absence` (20) |
| historique court (E) | — | — | — | — | — | — | import **refusé par M03** (120 jours < 140) |
| fournisseur variable (F) | 224 | 0 | 0 | 0 | 0 | 224 | `quantile_non_qualifie` |
| périssables (G) | 168 | 28 | 28 | **6** | 140 | 0 | `censure_partielle` (140) |

**Premier A positif authentique avec le vrai moteur M04** : supermarché, 20 commandes A exécutées par le
simulateur, sur 7 séries sur 8. Ce sont des preuves d'**exécutabilité technique**, pas une validation scientifique :
une graine, 28 jours, aucun critère de service. Aucun tableau de qualification n'a été fabriqué. Toutes les tables
viennent des prévisions reconstituées.

## 5. Résultats par entreprise : synthèse

- **Supermarché** : STK-19 levé. Les A sont qualifiés par série. La seule série en C est celle à censure forte
  (conforme).
- **Périssables** : A sur les jours sans censure récente, B `censure_partielle` ensuite. STK-15 (auto-dégradation par
  la censure) reste visible : R15 reste candidate pour L08-B.
- **E-commerce** : B partout. Le mélange de délais (1 ou 2 jours) n'est pas contrôlé (G1). Voir §6.
- **Pièces** : C ou B conformes aux règles Z1 et intermittent (revue humaine). Aucune commande A attendue.
- **Fournisseur variable** : C, voir §7.
- **Historique court** : refus M03 publié. Aucune prévision, aucune décision.

## 6. E-commerce (moteur simplifié, `benchmark/l08a_bis/5058{9,0}/ecommerce_E0_E2.json`)

E1 (promotions annoncées) et E3 (calendrier incomplet ou modifié) sont **reportés** (§11 du protocole, D-M05-73).

| Graine | Scénario | Stratégie | Satisfaction | Cycles sans rupture | Attente (u) | Stock moyen | Jours de besoin (sans réponse) | Commandes A positives | Fiabilité cycles A (n) |
|---|---|---|---|---|---|---|---|---|---|
| 50589 | E0 sans promo | repli F0 | 0,999 | 0,995 | 14 | 115,9 | 3 (1) | — | — |
| 50589 | E0 | Horizon + F0 | 0,999 | 0,995 | 14 | 115,9 | 3 (1) | 0 (C 1 680 / 1 680, `etalonnage_heterogene`) | non évaluable (0) |
| 50589 | E2 promo non annoncée | repli F0 | 0,946 | 0,958 | 958 | 138,2 | 38 (27) | — | — |
| 50589 | E2 | Horizon + F0 | 0,934 | 0,911 | 1 159 | 129,1 | 61 (34) | 41 | 0,788 (33) |
| 50590 | E0 | repli F0 | 1,000 | 1,000 | 0 | 115,7 | 6 (0) | — | — |
| 50590 | E0 | Horizon + F0 | 0,984 | 0,818 | 244 | 91,6 | 93 (38) | 120 | **0,767 (120)** |
| 50590 | E2 | repli F0 | 0,996 | 0,990 | 62 | 123,5 | 12 (3) | — | — |
| 50590 | E2 | Horizon + F0 | 0,976 | 0,862 | 387 | 100,1 | 69 (27) | 97 | 0,794 (97) |

Critères pré-enregistrés (§6, seuil τ − 5 pts = 0,85) :
- **D1** (sans promotion, la fiabilité des cycles A atteint au moins 0,85) : non évaluable sur 50589 (aucune
  commande A, 100 % C) ; **rejetée sur 50590** (0,767 sur 120 cycles) ;
- **D2** (avec promotions non annoncées, elle reste sous 0,85) : confirmée (0,788 et 0,794) ;
- **D3** : non évaluée (E1 reporté).

Décomposition du déficit :
- le déficit des commandes A **ne s'explique pas seulement par les promotions**. Sans promotion, les cycles après
  une commande A restent sous τ − 5 ;
- Horizon commande moins que le secours : stock moyen 91,6 contre 115,7 en E0 50590, au prix du service ;
- le secours seul sert presque toute la demande, en stockant davantage. Aucun gain du secours n'est attribué à
  Horizon ;
- par profil (50590, E0) : fiabilité 0,68 sur les séries corrélées, 0,82 sur les séries à promotion, 0,75 sur les
  séries régulières.

Risque publié : la promesse « service des cycles à 90 % » n'est **pas tenue** pour l'e-commerce, avec ou sans
promotion. Aucun coefficient de sécurité arbitraire n'est ajouté. STK-14 (biais d'exécution) reste ouvert pour cette
entreprise.

## 7. Fournisseurs variables (STK-21) et périssabilité (STK-18)

Diagnostic par contrefactuels (50591, 84 jours, moteur simplifié ;
`benchmark/l08a_bis/50591/stk21_fournisseur_variable.json`) :

| Variante | Niveaux | Motifs principaux | Durées de protection distinctes | Délais exclus (ambigus) |
|---|---|---|---|---|
| V : délais réels variables (3 à 9 jours), historique variable | C 672 | `etalonnage_heterogene` 672 | 5 à 8 | 584 |
| V_fixe : délais fixés à 5 jours | A 215, B 457, **C 0** | `melange_delais_non_controle`, `censure_partielle`, `commande_en_retard_date_inconnue` | 1 à 4 | 533 |
| V_hist_fixe : délais réels variables, historique déclaré fixe | A 158, B 210, C 304 | `etalonnage_heterogene` 304 | 1 à 7 (croît avec les délais observés) | 509 |

- **Cause isolée** : la variabilité réelle des délais. À demande identique, des délais fixes suppriment tous les C.
  Plus le mélange compte de durées, plus une durée a une table hétérogène entre séries, ce qui donne C. G1 n'est
  jamais qualifié (0 dans les trois variantes).
- Le biais « commandes reçues seulement » est réel : entre 509 et 584 délais ambigus sont exclus (comptés, publiés).
- G1 avec délais réels connus à la décision : non testé au-delà de cette mesure (G1 = 0). Aucune nouvelle hypothèse
  n'est adoptée.
- Avec le vrai moteur (recette 50592), le motif est différent : C `quantile_non_qualifie`. Au moins une durée du
  mélange n'a aucune table mesurable. La cause précise n'est pas isolée.
- **STK-21 reste ouvert.** La protection est conservée. L'information à fournir est un délai fournisseur stabilisé
  ou un historique de délais par commande avec date de réception.

Périssabilité : P1 reste rejetée. P2 (FEFO, durée de vie résiduelle, lots) est **reportée** (budget). STK-18 reste
ouvert.

## 8. Temps et mémoire

- **Optimisation** (D-M05-72), équivalence exacte sur 50588, 3 entreprises × 56 jours (jours, lignes, décisions,
  conservation, état terminal, journal de chaîne identiques) :

  | Entreprise | Avant (s) | Après (s) |
  |---|---|---|
  | e-commerce | 32,7 | 27,9 |
  | supermarché | 5,1 | 5,0 |
  | périssables | 22,6 | 21,9 |

  Le gain est modeste (−15 % en e-commerce). Les coûts dominants restent la projection et la proposition sous
  contraintes (profil : `project` 16 s, `propose` 15 s sur 61 s).
- Simulations de 210 jours sans instrumentation : e-commerce 105 à 122 s par stratégie Horizon (L08-A, avec
  tracemalloc : 261 s).
- Recette réelle : M03 + M04 en 6 à 11 s par entreprise ; 28 jours de chaîne en 64 à 214 s par entreprise.
- Mémoire : pic Python 27 à 28 Mio par entreprise en L08-A (tracemalloc). La sonde de pic de processus du banc
  d'équivalence était défaillante (valeur nulle) : elle est corrigée (13,9 Mio à vide) mais n'a pas été rejouée.
- **Calcul cumulé L08-A-BIS : environ 50 minutes**, sous le budget de 60 minutes. Détail :
  - recette 50592 : 15 min ;
  - e-commerce : 8 min ;
  - STK-21 : 4 min, dont une exécution interrompue par un défaut d'affichage, sans lecture de résultat ;
  - mise au point : 8 min ;
  - équivalence : 4 min ;
  - tests : 8 min.

## 9. Estimation du budget L08-B

Par graine, sans instrumentation mémoire :
- par configuration Horizon : e-commerce ≈ 115 s, fournisseur variable ≈ 125 s, périssables ≈ 70 s, supermarché et
  réseau ≈ 15 s chacun, soit ≈ 340 s ;
- référence F0 + candidate R15 + replis ≈ 12 min par graine ;
- **20 graines ≈ 4 h** en séquentiel, un processus à la fois ;
- **≈ 8 h** avec la mesure tracemalloc de L08-A.

La mémoire n'est pas limitante (moins de 30 Mio Python par processus). Cette estimation est à confirmer par le
propriétaire avant l'ouverture.

## 10. Risques, limites, décisions restantes

- **E-commerce** : service des cycles A sous τ − 5 avec et sans promotions. Horizon y dégrade le service par rapport
  au secours seul. Aucune recommandation possible en l'état.
- **Fournisseur variable** : aucune décision A. Information manquante à demander à l'entreprise.
- **Moteur réel** :
  - seuls les modèles sans état sont étalonnables ;
  - un espace dont le modèle actif est GBM recevra C `etalonnage_historique_indisponible` tant qu'aucun
    réentraînement par origine n'est budgété ;
  - la performance de service de la chaîne réelle n'est pas mesurée (une graine, 28 jours).
- **Simulation** : unités entières, promotions non annoncées seulement, versions non réimportées, coûts limités aux
  postes déclarés.
- **Décisions du propriétaire** :
  - seuils absolus de service par entreprise type (`PROPOSITIONS_PROTOCOLE_L08_B.md` §12) ;
  - ordre des règles §11 ;
  - autorisation et budget de L08-B ;
  - priorité entre E1/E3, P2 et STK-21 ;
  - déclaration de la nature d'unité par les entreprises (question L09).
- Dossiers QA temporaires de la recette (marqués `.horizon-owner.json`) : nettoyage par `horizon-clean.bat`
  seulement. Voir la PR.

## 11. Verdict sur la préparation de L08-B

**L08-B est techniquement préparable, mais pas recommandé en l'état pour toutes les entreprises.**

- Levés pour les modèles sans état : STK-19 (A authentiques avec le moteur réel, 20 commandes A positives exécutées
  chez le supermarché), STK-20 (contrat) et STK-14, volet quantités. L'optimisation est vérifiée et le budget estimé
  (≈ 4 h).
- Bloquants **par périmètre** :
  - e-commerce : D1 rejetée, D2 confirmée, Horizon sous le secours. L08-B y conclurait au mieux « référence
    conservée » ;
  - fournisseur variable : STK-21 ouvert, 100 % C. L08-B ne peut rien y sélectionner ;
  - pièces : revue humaine par construction.
- Proposition : ouvrir L08-B seulement avec les précisions §11 à §14 arbitrées, et avec le verdict explicite
  « aucune politique recommandable » prévu pour l'e-commerce et le fournisseur variable. R15 reste candidate ; F1,
  P1, M1 et M2 restent rejetées ; F0 reste le secours.
- **L08-B n'est pas commencé.** Aucune fusion, aucun déploiement.
