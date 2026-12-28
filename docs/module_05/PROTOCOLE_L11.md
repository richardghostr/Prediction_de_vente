# Protocole L11 — validation finale du module 05

Statut : **gelé** le 28/12/2026, non exécuté.

Révisé en L10-BIS puis au précontrôle du gel (28/12/2026). Le protocole ne devient applicable qu'après : (1) gel,
matérialisé par la seule ligne de statut ci-dessus portant « Statut : » suivi de « gelé » en gras, dans un commit
dédié qui ne modifie que cette ligne ; (2) CI verte sur le SHA de ce commit ; (3) autorisation **datée** du
propriétaire nommant ce SHA pour l'ouverture unique des graines finales. Le gel et l'ouverture sont deux décisions
distinctes. Aucune graine finale n'a été lue ; tant que la ligne de statut ne porte pas la mention de gel, le
runner refuse toute ouverture (test `test_tree_sha_and_frozen_protocol`).

Runner : `tests/validation/runner_m05_l11.py` (règles mécaniques en fonctions pures, testées sur des résultats
fictifs : `tests/module05/test_m05_l11_runner.py`). Procédure pas à pas : `PROCEDURE_VALIDATION_FINALE.md`.

## 1. Objet et limites

L11 vérifie **une seule fois**, sur des graines jamais vues, ce que L08-B et L09 ont observé en développement. Il ne
sélectionne rien : aucune configuration nouvelle, aucun seuil ajusté, aucun réglage après ouverture.

Ce que L11 peut conclure :
- pour chaque entreprise synthétique, confirmer ou non la référence H_F0 retenue en L08-B (moteur simplifié) ;
- pour le supermarché seul, confirmer ou non le transfert « moteur simplifié → chaîne réelle M03 → M04 → M05 »
  observé en L09 ;
- publier les contrôles d'intégrité.

Ce que L11 ne peut pas conclure : une validation sur données réelles, une recommandation commerciale, un gain
économique (aucun coût réel documenté), l'efficacité des promotions (D-M05-90), la valeur du suivi des décisions
(L10-E), la performance à grande échelle (STK-23) ni l'hétérogénéité d'étalonnage à grande échelle (STK-22).

## 2. Graines et populations

| Usage | Graines | Règle |
|---|---|---|
| Validation finale | **95001-95010** (réservées dès L00) | une seule ouverture, jamais rejouées ; aucun nouveau tirage si un résultat déplaît ; citées dans le seul runner parmi le code (test `test_m05_l11_seeds_sealed`) |
| Interdites | 91001-91005, 33201 (M04) ; 52001-52020 (consommées L08-B) ; 50599 (consommée, recette L10) ; L15 et parties réelles finales M04 | jamais lues ; refusées par le runner (`check_seeds`) |
| Essai technique du runner | **50586** | 30 jours simulés, sortie hors dépôt, jamais comparée ni utilisée pour régler quoi que ce soit |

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

## 5. Refus, incidents, reprise

Refus d'ouvrir (avant toute unité, message explicite) : variable `HORIZON_M05_L11_AUTORISE=1` absente ;
autorisation absente, non datée (AAAA-MM-JJ), datée dans le futur ou ne nommant pas le SHA exécuté ; SHA exécuté
différent du SHA de gel ; arbre de travail modifié (fichiers suivis) ; protocole non marqué « gelé » ; preuve de CI
absente ou non vérifiée ; sceau ou marqueur déjà présent, ou sceau présent dans l'historique Git ; campagne en cours
(verrou) ; RAM non mesurable ou < 2 Gio ; espace disque non mesurable ou < 2 Gio ; graine hors liste.

- **CI** (`--ci-run <identifiant>`) : lue par l'API GitHub, jamais déclarée. Exigés : dépôt
  `richardghostr/Prediction_de_vente`, workflow « CI », SHA exact (40 caractères) du gel, run terminé en
  « success », jobs `test`, `windows-import-worker-versions (3.11)`, `(3.14)`, `windows-qa-script`,
  `windows-training` et contrôle `GitGuardian Security Checks` réussis dans leur dernière exécution.
- **Emplacement canonique unique** `docs/module_05/benchmark/l11/` (aucune option `--out` pour l'ouverture).
  **Sceau** `ouverture.json` créé de façon exclusive **avant** la première unité (identifiant de campagne, date,
  autorisation, SHA, CI, ressources, empreinte SHA-256 de la configuration, **plan exhaustif des 70 unités** :
  population, graine, entreprise, durée, fichier), doublé d'un **marqueur hors dépôt**
  `%LOCALAPPDATA%\Horizon-QA\m05_l11_campagne.json`. **Verrou** `campagne.lock` exclusif : deux ouvertures ou
  reprises simultanées impossibles ; un verrou orphelin (processus mort) est écarté par renommage atomique.
- **Autorisation par unité**, dans le sous-processus, avant toute génération : variable présente, identité de
  campagne du sceau et du marqueur, SHA scellé, arbre propre, même empreinte, unité prévue au plan, emplacement
  canonique, résultat absent, aucun incident, verrou détenu par le processus parent. Une unité finale lancée hors
  campagne est refusée ; l'essai (50586) reste indépendant, hors dépôt et hors campagne.
- **Deuxième ouverture** : refusée, y compris dans un autre dossier (marqueur) ou après effacement du sceau
  (marqueur, historique Git). **Reprise** (`--reprise`) : seulement avec sceau et marqueur concordants, au même
  SHA et à la même empreinte ; ne lance que les unités sans fichier et sans incident ; une unité terminée n'est
  jamais recalculée ni écrasée ; aucun doublon après interruption.
- **Incident** (code non nul, délai de 3 600 s dépassé, résultat absent ou incohérent) : journalisé, jamais
  relancé ; l'unité vaut absente → R0 « non concluant » pour l'entreprise concernée (les autres continuent).
- **Résultats** : `ok`, `absent`, `partiel` (temporaire sans résultat), `illisible`, `incoherent` (graine,
  entreprise ou configurations différentes du plan) ; seul `ok` est lu par les règles.
- **États de campagne** : `en_cours` (verrou détenu), `interrompu` (unités restantes), `termine` (70 unités
  valides), `non_concluant` (close avec incident ou anomalie). L'analyse définitive `analyse.json` n'est écrite
  qu'une fois, pour une campagne `termine` ou `non_concluant` ; sinon `analyse_provisoire.json`, libellée
  PROVISOIRE et remplaçable.
- **Ressources** : RAM et disque vérifiés avant l'ouverture et avant chaque unité ; mesure impossible = refus ;
  sous 2 Gio, arrêt propre journalisé (reprise possible).
- **Erreur du runner** : aucune reprise avec un code modifié (SHA et empreinte l'interdisent) ; verdict
  « non concluant » publié tel quel.
- Journal horodaté `journal.jsonl` (ligne tronquée signalée) ; résultats immuables par unité.
- **Limites** : ces garanties empêchent les erreurs et les doubles exécutions ; elles ne protègent pas contre un
  propriétaire qui modifierait volontairement son propre code ou effacerait sciemment sceau, marqueur et historique.

## 6. Coût estimé

Mesures de développement : L08-B 9 203 s pour 120 unités à 3 configurations ; L09 ≈ 85 s par configuration de
chaîne réelle ; essai du runner sur 50586 (30 jours) : `RAPPORT_L10_BIS.md` §10.

| Population | Unités | Estimation | Pic par processus |
|---|---|---|---|
| P-SIMPLIFIÉ | 60 (2 configurations) | ≈ 50 à 77 min | ≈ 110 Mio |
| P-RÉEL | 10 (T0, T1, T2) | ≈ 25 à 35 min | ≈ 300 Mio |
| Total | 70 processus séquentiels | **≈ 1 h 15 à 2 h** | < 0,5 Gio ; 2 Gio libres exigés |

Disque : résultats < 15 Mo ; espaces temporaires P-RÉEL supprimés à la fin de chaque unité ; 2 Gio libres exigés
(dépôt et dossiers QA).

## 7. Vérifications préalables (toutes requises)

1. SHA de gel publié, CI 6/6 verte sur ce SHA, PR brouillon à jour.
2. Test de scellement `test_m05_l11_seeds_sealed` vert (aucune occurrence de 95001-95010 dans le code suivi hors du
   runner ; aucune graine interdite dans le runner ; pas de sceau existant).
3. Essai technique du runner sur 50586 réussi (30 jours), sortie hors dépôt, jamais comparée.
4. RAM libre mesurable et ≥ 2 Gio, disque ≥ 2 Gio ; aucun autre processus lourd ; instance du propriétaire non
   touchée.
5. Empreinte de configuration publiée dans le sceau.

## 8. Ouverture unique

1. Le propriétaire fournit une autorisation datée (message ou commit) nommant ce protocole et le SHA de gel.
2. Exécution séquentielle (P-SIMPLIFIÉ puis P-RÉEL) par `runner_m05_l11.py ouverture`, puis `analyse`.
3. `RAPPORT_L11.md` : tableau par entreprise et par graine, verdicts appliqués mécaniquement, niveaux de preuve,
   incidents, limites.
4. Les graines 95001-95010 sont déclarées **consommées**, quel que soit le résultat.

## 9. Hors L11

STK-14, STK-15, STK-18, STK-21, STK-22, STK-23 : non jugés ; risques ouverts du registre.
