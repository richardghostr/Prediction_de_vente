# Protocole L11-BIS — validation finale du module 05 (successeur de L11)

Statut : **gelé** le 28/12/2026, non exécuté.

Rédigé le 28/12/2026 après la clôture de L11 « non concluante — incident technique du runner, aucune observation
scientifique » (`RAPPORT_L11.md`, STK-25, D-M05-108). L11-BIS est une campagne **indépendante** : nouvelles graines,
nouvelle identité, nouveau dossier, nouveau marqueur ; L11 reste archivée telle quelle (`benchmark/l11/`). Les
règles scientifiques sont **identiques** à celles de L11 (§10). Le protocole ne devient applicable qu'après : (1) gel,
matérialisé par la seule ligne de statut ci-dessus portant « Statut : » suivi de « gelé » en gras, dans un commit
dédié qui ne modifie que cette ligne ; (2) CI verte sur le SHA de ce commit ; (3) autorisation **datée** du
propriétaire nommant **L11-BIS** et ce SHA. Le gel et l'ouverture sont deux décisions distinctes ; tant que la ligne
de statut ne porte pas la mention de gel, le runner refuse toute ouverture.

Runner : `tests/validation/runner_m05_l11_bis.py` (règles recopiées sans changement du runner L11 gelé) ; tests :
`tests/module05/test_m05_l11_bis_runner.py` (vrais sous-processus) ; procédure :
`PROCEDURE_VALIDATION_FINALE_L11_BIS.md` ; répétition générale : `benchmark/l11_bis_repetition.json`.

## 1. Objet et limites

L11-BIS vérifie **une seule fois**, sur des graines jamais vues, ce que L08-B et L09 ont observé en développement. Il ne
sélectionne rien : aucune configuration nouvelle, aucun seuil ajusté, aucun réglage après ouverture.

Ce que L11-BIS peut conclure :
- pour chaque entreprise synthétique, confirmer ou non la référence H_F0 retenue en L08-B (moteur simplifié) ;
- pour le supermarché seul, confirmer ou non le transfert « moteur simplifié → chaîne réelle M03 → M04 → M05 »
  observé en L09 ;
- publier les contrôles d'intégrité.

Ce que L11-BIS ne peut pas conclure : une validation sur données réelles, une recommandation commerciale, un gain
économique (aucun coût réel documenté), l'efficacité des promotions (D-M05-90), la valeur du suivi des décisions
(L10-E), la performance à grande échelle (STK-23) ni l'hétérogénéité d'étalonnage à grande échelle (STK-22).

## 2. Graines et populations

| Usage | Graines | Règle |
|---|---|---|
| Validation finale L11-BIS | **96001-96010** (réservées le 28/12/2026) | une seule ouverture, jamais rejouées ; aucun nouveau tirage si un résultat déplaît ; citées dans le seul runner L11-BIS parmi le code (test `test_m05_l11_bis_seeds_sealed`) |
| Consommées ou interdites | 95001-95010 (L11, consommées sans observation, D-M05-108) ; 91001-91005, 33201 (M04) ; 52001-52020 (L08-B) ; 50599 (L10) ; 50586 (essai L11) ; L15 et parties réelles finales M04 | jamais lues ; refusées par le runner (`nature_of`) |
| Répétition technique | étiquettes **−1 à −10** | jamais des graines : refusées par tout générateur numpy, charge factice seulement, hors dépôt |

Disponibilité de 96001-96010 (vérifiée sans générer de données) : aucune occurrence dans le code suivi ni dans
l'historique Git ; les unités transmettent la graine telle quelle à `SeedSequence([graine, indice_entreprise])`
(`m05_sim_companies`), sans réduction ni modulo ; la seule dérivation arithmétique du code de simulation
(`experiment_m05_l06`, `graine + 1000`, protocole L06) n'est pas sur le chemin des unités L11-BIS et n'a jamais été
exécutée sur 95001-95010.

Populations, jamais mélangées dans un même agrégat :
- **P-SIMPLIFIÉ** : six entreprises de `m05_sim_companies` (supermarché, e-commerce, réseau, fournisseur variable,
  périssables, pièces), moteur simplifié, unité de L08-B **inchangée** (`experiment_m05_l08b.unit`), configurations
  `repli_F0` et `H_F0` ; variante « pas d'une unité » pour une entreprise sans contrainte déclarée (L08-B §4) ;
  durée complète de l'environnement, fenêtre d'évaluation après le rodage de 28 jours.
- **P-RÉEL** : supermarché seul, unité de L09-A **inchangée** (`transfer_m05_l09.unit`), T0 (secours seul), T1
  (H_F0, moteur simplifié), T2 (H_F0, chaîne réelle M03 → M04 → M05, candidats sans état, révision 7 j, τ = 0,90),
  210 jours.

## 3. Configurations (aucun ajout après gel)

| Code | P-SIMPLIFIÉ | P-RÉEL |
|---|---|---|
| `repli_F0` / T0 | comparateur (secours F0 seul) | idem |
| `H_F0` / T1 | **référence** (L08-B) | moteur simplifié, mêmes trajectoires |
| T2 | — | H_F0 sur la chaîne réelle |

Absentes : R15 (rejetée en L08-B), F1, P1, M1, M2, diagnostics par modèle T2[m].

## 4. Règles de décision

Les seuils sont ceux de `PROTOCOLE_L08_B.md` §5 et `PROTOCOLE_TRANSFERT_L09.md` §5, sans changement. Seuls les
effectifs « sur 20 graines » sont proportionnés à 10 (18/20 → **≥ 9 graines sur 10**).

### 4.1 Définitions

- **Unité** : un fichier de résultat par (population, graine, entreprise), écrit une seule fois.
- **Satisfaction** : taux de satisfaction des quantités sur la fenêtre d'évaluation. **Non mesurable** (aucune
  demande évaluée) = jamais conforme ; exclue de la moyenne et de la médiane, comptée.
- **Admissibilité / intégrité mesurée** (0 attendu, sur chaque configuration de chaque graine, référence ET
  comparateur) : conservation du stock, trajectoires exogènes identiques entre configurations, quantité exécutée
  hors multiple / minimum / maximum, B ou C exécutée comme A, double commande, quantité non entière.
- **Intégrité garantie par construction et par tests** (citée, non recomptée) : aucune réception un jour de
  livraison fermé (`simulate.py` : réception seulement si `delivery_open`) ; aucun jour inconnu traité comme fermé ;
  aucune A en revue humaine (Z1, ML-45, censure élevée, unité incompatible : niveaux de la chaîne, tests M05-L07 à
  L09) ; recommandation rejouable par son empreinte (tests M05-L09/L10) ; aucune information future (InfoView).
- **Commande A positive** : commande de source `horizon_A`, quantité > 0, exécutée. Les commandes du secours sont
  comptées à part et ne valent jamais une A.
- **Cycle** (L08-B §5.6, `cycles()`) : de la première réception d'une commande A positive à la première réception
  suivante de la même série, toute source. **Incomplet** (pas de réception suivante), **hors fenêtre**, **sans
  réception** : exclus et comptés. **Chevauchement** : gardé et compté. **Clos par le secours** : gardé, attribué à
  la commande A d'origine, compté à part. **Graine évaluable** : ≥ 20 cycles complets.
- **Hypothèses calendaires** : calendriers d'ouverture et de livraison de chaque entreprise synthétique, connus du
  simulateur ; P-RÉEL : aucun calendrier déclaré dans l'espace M04 (inconnu, jamais supposé).

### 4.2 P-SIMPLIFIÉ, par entreprise, dans cet ordre (première règle non satisfaite = verdict)

| # | Règle | Si non satisfaite |
|---|---|---|
| R0 | Complétude : 10 unités présentes | **non concluant** (une unité absente n'est jamais un succès) |
| R1 | Admissibilité / intégrité mesurée : 0 violation, référence et comparateur, toutes graines | **aucune politique recommandable** |
| R2 | Activité : ≥ 1 commande A positive exécutée par la référence sur **chaque** graine | **aucune politique recommandable** |
| R3a | ≥ 9 graines à satisfaction mesurable | **données insuffisantes** |
| R3b | Seuil absolu : moyenne ≥ seuil ET médiane ≥ seuil ET ≥ 9 graines ≥ seuil − 1 point (limite incluse) | **aucune politique recommandable** |
| R4a | ≥ 9 graines évaluables pour les cycles | **données insuffisantes** |
| R4b | Moyenne ET médiane de la part de cycles sans rupture ≥ 0,85 (graines évaluables) | **aucune politique recommandable** |
| R5 | Médiane appariée Δsatisfaction (H_F0 − repli_F0) non inférieure à −1 point ; non mesurable = échec | **simulation conditionnelle seulement** |
| — | Toutes satisfaites | **référence confirmée** (qualification expérimentale, synthétique) |

Seuils : 0,95 (supermarché, e-commerce, réseau, fournisseur variable, périssables) ; 0,90 (pièces). Pièces :
**revue humaine obligatoire** quel que soit le verdict. « Négatif » (mesuré sous le seuil) et « non évaluable »
(effectif insuffisant) sont distincts : données insuffisantes ≠ échec mesuré, et ni l'un ni l'autre n'est un succès.
Le taux de A ne sert jamais à juger. Comparaisons en virgule flottante sans arrondi, comme en L08-B (une différence
de −1 point exactement n'est pas représentable ; les tests encadrent la limite à ± 0,01 point).

### 4.3 P-RÉEL : transfert, sur chacune des 10 graines

Règles L09-A §5 par graine : 1 admissibilité (T0, T1, T2) ; 2 satisfaction T2 ≥ 0,95 ; 3 veto T2 − T1 ≥ −2 points ;
4 non-régression conjointe (Δsat ≥ −0,5 pt, Δfréquence de rupture ≤ +0,5 pt, Δdurée ≤ +0,5 j) ; 5 au moins une A
positive en T2 ; 6 cycles (≥ 20 cycles : part ≥ 0,85 ; sinon « données insuffisantes », noté, jamais un succès).

Comme en L09-A §5, la règle 6 est **descriptive** : le verdict de transfert porte sur les règles 1-5 (transfert
prédictif et opérationnel observé). La règle 6 est publiée à part (`service_cycles`, aucun nouveau seuil) :
**qualifié** (les 10 graines évaluables et ≥ 0,85), **non qualifié** (une graine évaluable sous 0,85) ou
**insuffisamment documenté** (sinon). Une insuffisance de cycles ne vaut jamais validation du service sur les cycles ;
le rapport L11 distingue donc transfert observé, qualification du service sur les cycles et résultat insuffisamment
documenté.

| Ordre | Condition | Verdict |
|---|---|---|
| 1 | une unité absente | **non concluant** |
| 2 | sur une graine : T2 refusé par la chaîne (M03 / M04), règle 1, 2 ou 3 non satisfaite, ou satisfaction non mesurable | **transfert rejeté** |
| 3 | sur une graine : règle 4 ou 5 non satisfaite | **transfert non démontré** |
| 4 | règles 1-5 sur les 10 graines | **transfert confirmé** (règle 6 publiée à part, `service_cycles`) |

### 4.4 Agrégation

- **Aucune recommandation globale** si une entreprise n'est pas « référence confirmée ».
- Un NO GO d'une entreprise **n'invalide pas** la qualification limitée des autres (`recommandation_globale` :
  `qualification_limitee`, `no_go`).
- P-SIMPLIFIÉ et P-RÉEL sont publiés séparément ; le verdict de transfert ne modifie aucun verdict P-SIMPLIFIÉ.

## 5. Orchestration, refus, incidents, reprise

Refus d'ouvrir (avant toute unité, message explicite) : variable `HORIZON_M05_L11_BIS_AUTORISE=1` absente ;
autorisation absente, non datée, datée dans le futur, ne nommant pas le SHA exécuté ou ne nommant pas « L11-BIS » ;
L11 non close (sceau et analyse définitive « non concluant » exigés) ; SHA exécuté différent du SHA de gel complet ;
arbre de travail modifié ; protocole non marqué « gelé » ; CI absente ou non vérifiée ; sceau ou marqueur déjà
présent, ou sceau présent dans l'historique Git ; campagne en cours (verrou) ; RAM ou disque non mesurable ou < 2 Gio.

- **CI** (`--ci-run <identifiant>`) : lue par l'API GitHub, jamais déclarée : dépôt, workflow « CI », SHA exact,
  run terminé en « success », jobs `test`, `windows-import-worker-versions (3.11)` et `(3.14)`, `windows-qa-script`,
  `windows-training`, contrôle `GitGuardian Security Checks`, dernière exécution de chacun.
- **Emplacement canonique** `docs/module_05/benchmark/l11_bis/` (aucune option `--out` pour l'ouverture) ; sceau
  `ouverture.json` créé de façon exclusive **avant** la première unité (identité, nature `finale`, autorisation, SHA,
  CI, ressources, empreinte de configuration, prédécesseur L11, **plan des 70 unités**) ; marqueur hors dépôt
  `%LOCALAPPDATA%\Horizon-QA\m05_l11_bis_campagne.json` (distinct de celui de L11).
- **Rattachement d'une unité à la campagne (correction de STK-25).** Le contrôleur crée le verrou `campagne.lock` de
  façon exclusive avec son PID et l'empreinte SHA-256 d'un jeton aléatoire (`secrets`), transmis à ses seules
  unités par l'environnement (hérité à travers un lanceur intermédiaire ; jamais écrit sur disque ni journalisé).
  Dans son sous-processus, avant toute génération, une unité exige : variable d'autorisation, emplacement canonique,
  sceau et marqueur lisibles de même identité et de nature `finale`, verrou présent dont l'empreinte correspond à son
  jeton, contrôleur vivant, SHA scellé, arbre propre, même empreinte de configuration, unité prévue au plan
  (population, graine, entreprise, durée, fichier), résultat absent, aucun incident. Aucun contrôle de PID parent ni
  de nom de processus, aucune attente temporelle.
- **Publication** : calcul dans `_en_cours/` ; verrou revérifié ; contenu contrôlé (graine, entreprise,
  configurations) ; publication atomique par lien (jamais d'écrasement). Un calcul interrompu est conservé
  (`.abandonne`), jamais publié.
- **Perte du contrôleur** : l'entrée standard de l'unité est un tube tenu par le contrôleur ; s'il disparaît, l'unité
  s'arrête immédiatement sans publier (aucun orphelin). Délai par unité : 3 600 s (le tube est fermé, puis arrêt).
- **Arrêt systémique (règle fixée avant exécution).** Un refus d'autorisation (code 3) d'une unité **prévue** lancée
  par le contrôleur prouve un défaut structurel de l'orchestrateur : la campagne s'arrête à ce premier refus,
  journalise `arret_systemique` et devient close `non_concluant` (jamais reprise). Cette règle ne porte que sur
  l'autorisation : un résultat scientifique, même défavorable, ne produit jamais de refus et n'arrête jamais une
  campagne. Un incident d'unité (erreur de calcul, délai, résultat incohérent) est journalisé et ne relance rien.
- **Reprise** (`--reprise`) : sceau et marqueur concordants, même SHA, même empreinte, campagne non close ; seules les
  unités sans résultat publié et sans incident sont lancées ; une unité terminée n'est jamais recalculée ; verrou
  orphelin (contrôleur mort) écarté par renommage atomique et conservé.
- **Résultats** : `ok`, `absent`, `partiel` (calcul commencé, non publié), `illisible`, `incoherent` ; seul `ok` est
  lu par les règles ; un fichier hors plan est une anomalie. **États** : `en_cours`, `interrompu`, `termine` (70
  unités valides, aucun incident, aucune anomalie), `non_concluant`. `analyse.json` n'est écrit qu'une fois, pour une
  campagne `termine` ou `non_concluant` ; sinon `analyse_provisoire.json`, libellée PROVISOIRE.
- **Répétition technique** (`repetition --out <dossier QA>`) : même chemin d'orchestration (verrou, jeton,
  sous-processus, plan, autorisation, journal, publication, analyse), nature `repetition`, étiquettes négatives,
  charge factice déterministe, hors dépôt, marqueur voisin du dossier. Elle ne peut ni lire ni écrire une campagne
  finale : nature, graines et emplacement sont vérifiés par chaque unité.
- **Garanties et limites.** Ces mécanismes empêchent les erreurs d'exécution, les doubles exécutions, les unités non
  prévues et les résultats non rattachés. Ils ne protègent pas contre un propriétaire qui modifierait volontairement
  son propre code ou effacerait sciemment sceau, marqueur et historique ; le jeton protège contre l'erreur, pas
  contre un processus du même utilisateur qui lirait l'environnement du contrôleur. Une unité arrêtée par la perte de
  son contrôleur pendant une sous-tâche M04 externe ne garantit pas l'arrêt immédiat de cette sous-tâche.

## 6. Coût estimé

Identique à L11 (mêmes unités) : 70 processus séquentiels, **≈ 1 h 15 à 2 h** ; pic < 0,5 Gio par processus, 2 Gio
de RAM libre exigés ; résultats < 15 Mo, 2 Gio de disque exigés. Surcoût d'orchestration mesuré par la répétition
générale (70 unités factices) : 24,8 s au total (≈ 0,35 s par unité).

## 7. Vérifications préalables (toutes requises)

1. L11 close (`RAPPORT_L11.md`, `benchmark/l11/analyse.json`) ; SHA de gel L11-BIS publié, CI verte sur ce SHA.
2. `test_m05_l11_bis_runner.py` vert (vrais sous-processus, dont le lanceur du venv Windows) et
   `test_m05_l11_bis_seeds_sealed` vert.
3. Répétition générale réussie et archivée (`benchmark/l11_bis_repetition.json`) : 70/70, interruption et reprise
   sans recalcul, incident non rejoué, deuxième ouverture refusée, aucun orphelin.
4. RAM libre mesurable ≥ 2 Gio, disque ≥ 2 Gio ; aucun autre processus lourd ; instance du propriétaire non touchée.

## 8. Ouverture unique

1. Le propriétaire fournit une autorisation datée nommant **L11-BIS** et le SHA de gel.
2. Exécution séquentielle (P-SIMPLIFIÉ puis P-RÉEL) par `runner_m05_l11_bis.py ouverture`, puis `analyse`.
3. `RAPPORT_L11_BIS.md` : verdicts appliqués mécaniquement par entreprise et par graine, transfert, incidents,
   limites ; résultats défavorables publiés intégralement.
4. Les graines 96001-96010 sont déclarées **consommées**, quel que soit le résultat.

## 9. Hors L11-BIS

STK-14, STK-15, STK-18, STK-21, STK-22, STK-23 : non jugés ; risques ouverts du registre.

## 10. Comparaison L11 / L11-BIS (invariance scientifique)

| Élément | L11 | L11-BIS |
|---|---|---|
| Graines finales | 95001-95010 (consommées, sans observation) | **96001-96010** |
| Effectif | 10 graines | 10 graines |
| Stabilité | ≥ 9 graines sur 10 (seuil − 1 point, limite incluse) | identique |
| Cycles | ≥ 20 cycles complets par graine évaluable ; ≥ 9 graines évaluables | identique |
| Cycles sans rupture | ≥ 0,85 (moyenne et médiane) | identique |
| Satisfaction | ≥ 0,95 ; pièces ≥ 0,90 avec revue humaine obligatoire | identique |
| Comparaison au secours | médiane Δ(H_F0 − repli_F0) ≥ −1 point | identique |
| Populations | P-SIMPLIFIÉ (6 entreprises) et P-RÉEL (supermarché, chaîne M04) séparées | identique |
| Configurations | repli_F0, H_F0 ; T0, T1, T2 ; R15 absente | identique |
| Durées | environnement complet ; P-RÉEL 210 jours | identique |
| Transfert | règles 1-5 de L09-A ; règle 6 publiée à part (`service_cycles`) | identique |
| Agrégation | aucune recommandation globale si une entreprise n'est pas confirmée | identique |
| Orchestration | contrôle du PID parent (STK-25) | jeton de campagne, contrôleur vivant, arrêt systémique |
| Emplacement, marqueur | `benchmark/l11/`, `m05_l11_campagne.json` | `benchmark/l11_bis/`, `m05_l11_bis_campagne.json` |

Preuve exécutable : `test_rules_identical_to_l11` compare le **code source** des règles (`verdict_simplifie`,
`transfer_rules`, `service_cycles`, `verdict_transfert`, `recommandation_globale`…), des contrôles (`check_ci`,
`check_tree`, `check_resources`, `check_authorization`) et toutes les constantes scientifiques des deux runners,
ainsi que le plan (populations, entreprises, durées) ; seules les graines, les chemins et l'orchestration diffèrent.
Aucun modèle, aucune sélection, aucune politique, aucune contrainte, aucune méthode de simulation, aucune distribution,
aucune métrique ni aucun critère d'adoption n'est modifié.
