# Protocole M05-L11-TRANSFERT — validation du transfert sur la chaîne réelle du supermarché

Statut : **gelé** le 28/12/2026 (décision du propriétaire), non exécuté. Ni ouverture, ni génération de données, ni variable
d'autorisation positionnée. Le gel et l'ouverture exigent chacun une décision datée du propriétaire.

Successeur de la population P-RÉEL de L11-BIS, close « non concluant — incident technique STK-26 » (D-M05-112,
`RAPPORT_L11_BIS.md`). Runner : `tests/validation/runner_m05_l11_transfert.py`. Tests :
`tests/module05/test_m05_l11_transfert_runner.py`. Procédure : `PROCEDURE_VALIDATION_L11_TRANSFERT.md`.

## 1. Objet et limites

Mesurer **une seule fois** si la chaîne réelle M03 → M04 → M05 transfère au supermarché synthétique le résultat de
la politique de référence (T2 face à T1 et T0), selon les règles de L09-A §5 reprises sans changement par L11-BIS
§4.3. Données **synthétiques** : ni validation réelle, ni recommandation commerciale.

Hors périmètre : P-SIMPLIFIÉ (déjà publiée par L11-BIS, D-M05-112, jamais rejouée) ; les cinq autres entreprises ;
tout nouveau modèle, seuil, règle ou configuration.

## 2. Graines et population

- **Graines finales : 97001 à 97010** (dix), citées seulement dans le runner et dans son test de scellement
  (`test_m05_l11_transfert_seeds_sealed`). Vérifiées le 28/12/2026, avant tout usage : absentes du dépôt et de tout
  l'historique Git (`git grep`, `git log -G`), disjointes des graines consommées ou réservées (91001-91005, 33201,
  95001-95010, 96001-96010, 52001-52020, 50599, 50586) et des graines de mesure et de mise au point de L09
  (50594-50596, 50598). **Aucune donnée n'a été générée avec elles.**
- **Population** : supermarché, une unité par graine, `reel/<graine>/T0_T1_T2.json`, 210 jours (= L09-A, L11-BIS).
  T0, T1 et T2 sont simulés sur **les mêmes trajectoires exogènes** par graine (empreinte `dig == ref`, contrôlée par
  l'admissibilité, règle 1).
- **Indépendance.** P-SIMPLIFIÉ de L11-BIS (graines 96001-96010, moteur simplifié, six entreprises) et cette
  population (graines 97001-97010, chaîne réelle, supermarché) proviennent de **campagnes indépendantes** : autres
  graines, autre sceau, autre marqueur, autre emplacement. Aucun résultat de L11-BIS n'est lu, combiné ni moyenné ;
  le rapport publiera les deux verdicts séparément.

## 3. Configurations (aucun ajout après gel)

T0 `repli_F0` (secours seul) ; T1 `H_F0` (référence, prévision interne) ; T2 `H_F0_M04` (référence, prévisions de
la chaîne M03 → M04 : import, version, autorisation, `run_job`, procédure glissante, contrat M04 → M05). Identiques à
L09-A et L11-BIS (`transfer_m05_l09.unit`, inchangé).

## 4. Règles de décision (identiques à L11-BIS §4.3)

Par graine (L09-A §5) : 1 admissibilité (T0, T1, T2) ; 2 satisfaction T2 ≥ 0,95 ; 3 veto T2 − T1 ≥ −2 points ;
4 non-régression conjointe (Δsat ≥ −0,5 pt, Δfréquence de rupture ≤ +0,5 pt, Δdurée ≤ +0,5 j) ; 5 au moins une A
positive en T2 ; 6 cycles (descriptive, publiée à part dans `service_cycles`).

| Ordre | Condition | Verdict |
|---|---|---|
| 1 | une unité absente | **non concluant** |
| 2 | sur une graine : T2 refusé par la chaîne, règle 1, 2 ou 3 non satisfaite, ou satisfaction non mesurable | **transfert rejeté** |
| 3 | sur une graine : règle 4 ou 5 non satisfaite | **transfert non démontré** |
| 4 | règles 1-5 sur les 10 graines | **transfert confirmé** (règle 6 publiée à part) |

Le code des règles (`transfer_rules`, `service_cycles`, `verdict_transfert`, constantes) est **identique octet pour
octet** à celui de L11-BIS (`test_transfer_rules_identical_to_l11_bis`). Une insuffisance de cycles ne vaut jamais
validation du service sur les cycles.

## 5. Orchestration, surveillance, refus, reprise

Repris de L11-BIS sans changement (le test d'identité couvre `authorize_unit`, `lock_problem`, `acquire_lock`,
`check_unique`, `check_ci`, `check_tree`, `check_authorization`, `campaign_state`, `publish_analysis`, `run_units`) :
refus d'ouvrir (variable `HORIZON_M05_L11_TRANSFERT_AUTORISE=1`, autorisation datée nommant **L11-TRANSFERT** et le
SHA, SHA de gel, arbre propre, protocole « gelé », CI vérifiée par l'API, unicité, ressources) ; emplacement
canonique `docs/module_05/benchmark/l11_transfert/` ; sceau exclusif avant la première unité ; marqueur hors dépôt
`%LOCALAPPDATA%\Horizon-QA\m05_l11_transfert_campagne.json` ; verrou + jeton ; autorisation dans le sous-processus ;
publication atomique ; arrêt systémique au premier refus structurel ; reprise sans recalcul ; analyse définitive
écrite une fois. **Prédécesseur** : ouverture refusée tant que L11-BIS n'est pas close par D-M05-112 (sceau, état
« interrompu » conservé, contrôleur arrêté, décision et rapport publiés).

### 5.1 Correction de STK-26 (seul changement d'orchestration)

**Cause** (reproduite, `RAPPORT_L11_BIS.md` §3 et test `test_stk26_reproduced_with_the_frozen_l11_bis_watcher`) :
l'unité L11-BIS surveillait son contrôleur par une lecture bloquante de son **entrée standard**. Sous Windows, une
lecture synchrone en attente sur un tube bloque toute autre opération sur le même objet fichier ; or chaque
sous-processus créé ensuite (worker d'entraînement M04, puis ses propres processus) hérite de cette entrée standard.
La création du sous-processus reste donc bloquée, et l'unité tombe sur le délai de 3 600 s. Reproduction sur la
chaîne réelle (graine de mise au point 50598, 30 jours) : blocage à l'étape « ré-entraînement des candidats sur
train + validation », comme pendant la campagne ; la même chaîne sans cette surveillance termine en 46 s.

**Correction** (la plus simple qui conserve la surveillance, sans délai arbitraire, active sous Windows comme sous
POSIX, sans modifier M04 ni M05) :

1. **Flux explicites** : entrée standard de l'unité = `DEVNULL` ; sortie et erreurs dans deux fichiers distincts
   (fin publiée dans l'incident, `[stderr]` puis `[stdout]`).
2. **Canal de contrôle dédié**, dissocié de l'entrée standard : tube anonyme dont l'unité ne reçoit que l'extrémité de
   lecture, transmise **explicitement** (liste de handles hérités sous Windows ; `pass_fds` sous POSIX), puis rendue
   non héritable dès son ouverture : aucun descendant ne la reçoit, donc aucune opération d'un descendant ne la
   touche. La lecture bloquante se fait sur ce seul canal ; fin du canal = contrôleur disparu ou délai.
3. **Confinement de la descendance** : sous Windows, l'unité se place, avant tout sous-processus, dans un objet Job
   « tuer à la fermeture » (le worker M04 n'en sort pas : `CREATE_NEW_PROCESS_GROUP` seulement) ; sous POSIX, l'unité
   est chef de son groupe et chaque unité porte un marqueur non secret (`HORIZON_M05_L11_TRANSFERT_UNITE`) hérité par
   toute sa descendance, y compris le worker M04 qui ouvre sa propre session. Fin de l'unité (normale, perte du
   contrôleur, délai, lanceur tué) = fin de toute sa descendance ; échec du confinement = refus, jamais de mode
   dégradé.
4. **Refus de publier** après la perte de l'autorisation (verrou, jeton ou contrôleur) : inchangé, revérifié avant le
   lien de publication ; la fin du canal arrête l'unité avant toute publication.

Limites : POSIX hors Linux (sans `/proc`) ne couvre que le groupe de l'unité (CI : Linux) ; un descendant qui
effacerait sciemment son environnement ou quitterait volontairement le Job n'est pas couvert (M04 ne le fait pas ;
tests à vrais processus) ; mêmes limites de confiance que L11-BIS face à un propriétaire qui modifierait son code.

### 5.2 Répétition technique

`repetition --out <dossier QA> [--charge factice|chaine]`, étiquettes négatives, hors dépôt, même chemin
d'orchestration. Charge `chaine` : la **vraie** chaîne M03 → M04 (entraînement en sous-processus) → M05 sur la
graine de **mise au point** de L09 (50598, 30 jours), jamais une graine de mesure ; résultat relabellisé
(`graine` = étiquette, `graine_de_mise_au_point` = 50598), sans valeur scientifique.

## 6. Coût estimé

Mesuré en L09-A sur des unités identiques (210 jours) : 212 à 223 s par unité (T2 : 202 à 212 s, dont M03 → M04
5 à 6 s), pic 306 à 310 Mio. Dix unités séquentielles : **≈ 36 à 40 min**, plus l'orchestration (< 1 s par unité).
RAM libre ≥ 2 Gio et disque ≥ 2 Gio exigés ; résultats < 3 Mo. Délai par unité : 3 600 s (inchangé, ≈ 16 fois la
durée mesurée). Répétition `chaine` : ≈ 50 s par unité.

## 7. Vérifications préalables (toutes requises avant le gel)

1. L11-BIS close et archivée (`466c3be`, CI 52272081356 verte).
2. `test_m05_l11_transfert_runner.py` vert sous Windows (venv avec lanceur et interpréteur direct, CI 3.11 et 3.14) et
   Linux : reproduction de STK-26, absence de blocage, arrêt de la descendance, chaîne réelle, interruption pendant
   l'entraînement M04.
3. Répétition générale archivée (`benchmark/l11_transfert_repetition.json`) : campagne fictive complète sur la
   chaîne réelle, interruption pendant un entraînement imbriqué, reprise sans recalcul, aucun orphelin.
4. RAM libre ≥ 2 Gio, disque ≥ 2 Gio ; aucun autre processus lourd ; instance du propriétaire non touchée.

## 8. Gel et ouverture unique (décisions du propriétaire, non prises)

1. Gel : commit ne modifiant que la ligne de statut (« Statut : **gelé** le … »), CI verte sur ce SHA.
2. Autorisation datée nommant **L11-TRANSFERT**, le SHA de gel et le run CI ; variable positionnée dans le seul
   processus de campagne.
3. `runner_m05_l11_transfert.py ouverture …`, puis `analyse` ; rapport `RAPPORT_L11_TRANSFERT.md`, résultat publié
   tel quel, favorable ou non.
4. Graines 97001-97010 **consommées** quel que soit le résultat ; aucune reprise après clôture.

## 9. Comparaison L11-BIS / L11-TRANSFERT

| Élément | L11-BIS (P-RÉEL) | L11-TRANSFERT |
|---|---|---|
| Graines | 96001-96010 (consommées) | 97001-97010 (vierges) |
| Population, configurations, durée | supermarché, T0/T1/T2, 210 j | identiques |
| Règles et seuils de transfert | L09-A §5 | identiques (code identique) |
| Surveillance du contrôleur | lecture de stdin (STK-26) | canal dédié, stdin `DEVNULL`, descendance confinée |
| P-SIMPLIFIÉ | publiée | hors périmètre (jamais rejouée) |
