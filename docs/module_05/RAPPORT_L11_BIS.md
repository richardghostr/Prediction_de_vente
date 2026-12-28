# M05-L11-BIS — Rapport de clôture exceptionnelle (28/12/2026)

**État mécanique du runner : `interrompu` (analyse PROVISOIRE, libellé conservé).** Exécution restante abandonnée
définitivement par décision du propriétaire du 28/12/2026 pour incident technique reproductible **STK-26** ; décision
prise sans lecture d'aucun résultat scientifique, sans modification de seuil ni de règle. Aucune reprise de L11-BIS.
Graines 96001-96010 **consommées**.

| Population | Résultat |
|---|---|
| P-SIMPLIFIÉ (6 entreprises × 10 graines) | **complète (60/60)**, règles gelées appliquées sans changement : supermarché **référence confirmée** ; e-commerce, réseau, fournisseur variable, périssables, pièces **aucune politique recommandable**. Statut formel : verdicts mécaniques publiés dans une analyse provisoire de campagne interrompue (§5) |
| P-RÉEL (transfert M03 → M04 → M05) | **Non concluant — incident technique STK-26** : aucune observation ; aucune validation du transfert n'est revendiquée |

Niveaux de preuve : *mesuré* (unités exécutées, archivées), *appliqué* (règles gelées du runner), *descriptif*
(résumé chiffré sans règle de décision).

## 1. Intégrité (A)

| Élément | Valeur |
|---|---|
| Protocole | `PROTOCOLE_L11_BIS.md`, gelé au SHA `049cec58ce054438d9333e2fbf3be87b437dda7d` |
| CI du gel | run 52227530878 (`CI`, 6/6 dont GitGuardian), vérifiée par l'API à l'ouverture |
| Autorisation | datée du 2026-12-28, nommant L11-BIS et ce SHA |
| Campagne | `05562a4e74ad4bbe9d8d13650dd57cc9`, nature `finale`, prédécesseur L11 close (D-M05-108) |
| Ouverture | 2026-12-28T06:19:00 ; sceau et marqueur hors dépôt créés avant la première unité |
| P-SIMPLIFIÉ | 06:19:00 → 06:56:45 (37 min ; 2 264 s de calcul, 8,6 à 75,3 s par unité ; pic 112 Mio par processus) |
| P-RÉEL | 96001 à 96004 arrêtées au délai de 3 600 s (07:56:45, 08:56:45, 09:56:45, 10:56:45) ; 96005 commencée à 10:56:45 |
| Interruption | 2026-12-28T10:59:32, arrêt du contrôleur (PID du verrou) sur décision du propriétaire |
| Analyse officielle | 11:00:23, commande `analyse` du runner au SHA gelé → `interrompu`, `analyse_provisoire.json` |
| Ressources | RAM libre 2,9 Gio à l'ouverture ; unités P-RÉEL bloquées ≈ 160 Mio, CPU nul ; résultats 1,2 Mo |
| Processus résiduels | aucun (lanceur, contrôleur, lanceur d'unité et unité terminés ; instance du propriétaire intacte) |
| Variable d'autorisation | portée par le seul processus de la campagne, disparue avec lui |

Inventaire des 70 unités (sans double compte) :

| Catégorie | Nombre | Unités |
|---|---|---|
| réussies | 60 | `simplifie/96001-96010/*` (6 entreprises) |
| refusées (autorisation) | 0 | — |
| en incident (délai, STK-26) | 4 | `reel/96001` à `reel/96004` |
| interrompues (arrêt du contrôleur) | 1 | `reel/96005` |
| jamais commencées | 5 | `reel/96006` à `reel/96010` |

Artefacts conservés tels quels dans `benchmark/l11_bis/` : sceau `ouverture.json` (SHA-256 `375ccbeb…bd2f42e`),
`journal.jsonl` (`85850015…0fe47e6`), 60 résultats `simplifie/`, preuves des calculs commencés
`_en_cours/reel/*/T0_T1_T2.json.encours`, verrou orphelin `campagne.lock` (PID et empreinte du jeton seulement),
`analyse_provisoire.json` (`92926da5…63d81e`). Empreintes des 60 unités : `benchmark/l11_bis_empreintes.json`.
Marqueur hors dépôt et espaces de travail QA des unités P-RÉEL conservés localement, non versionnés. Contrôle avant
publication : aucun chemin local, secret ni jeton en clair ; seule donnée personnelle, le nom du propriétaire dans
l'autorisation qu'il a rédigée.

Intégrité des 60 unités P-SIMPLIFIÉ : statut `ok` (graine, entreprise, configurations `H_F0` et `repli_F0`
conformes au plan scellé), protocole d'unité L08-B, aucun fichier hors plan, aucun calcul partiel, admissibilité
mesurée par les règles (R1). Indépendance vis-à-vis de STK-26 : le défaut ne fait que **bloquer** la création d'un
sous-processus (il ne modifie aucun calcul) ; le chemin P-SIMPLIFIÉ n'en crée aucun ; les 60 unités se sont terminées
normalement, loin du délai.

## 2. Cause technique (STK-26)

Le fil de surveillance du contrôleur (correction de STK-25) lit en bloquant l'entrée standard héritée (tube).
Sous Windows, tant qu'une lecture synchrone est en attente sur ce tube, **toute création d'un sous-processus qui
hérite de l'entrée standard se bloque**. Le ré-entraînement M04 de T2 lance un tel sous-processus : l'unité reste à
l'étape « ré-entraînement des candidats sur train + validation » (pouls à jour, CPU constant à 11 s, aucun enfant).
Reproduction isolée sur le venv réel (sans graine) : lancement d'un sous-processus 0,04 s sans surveillance,
bloqué > 5 s avec. La répétition générale ne l'a pas détecté : sa charge factice ne crée aucun sous-processus.
Localisation : `runner_m05_l11_bis.py`, `_watch_controller` (lecture `os.read` sur l'entrée standard). Le délai
de 3 600 s a fonctionné comme prévu (tube fermé, unité arrêtée sans publication) ; l'arrêt systémique, réservé aux
refus d'autorisation, ne s'est pas déclenché, conformément au protocole.

## 3. Verdicts P-SIMPLIFIÉ (B) — règles gelées, sans modification

| Entreprise | Verdict mécanique | Motif (première règle non satisfaite) |
|---|---|---|
| Supermarché | **référence confirmée** | toutes les règles satisfaites |
| E-commerce | aucune politique recommandable | R4b : cycles sans rupture, moyenne 0,818, médiane 0,801 < 0,85 (service 0,968, 9/10 graines ≥ 0,94) |
| Réseau | aucune politique recommandable | R2 : aucune commande A positive (10 graines sur 10) |
| Fournisseur variable | aucune politique recommandable | R2 : aucune commande A positive (9 graines sur 10) |
| Périssables | aucune politique recommandable | R2 : aucune commande A positive (graines 96001, 96004, 96007) |
| Pièces intermittentes | aucune politique recommandable + revue humaine obligatoire | R2 : aucune commande A positive (10 sur 10) |

Recommandation globale : **aucune** ; qualification limitée : supermarché seul (moteur simplifié, synthétique).

## 4. Résultats opérationnels (C) — descriptifs, moyennes sur 10 graines (H_F0 / repli_F0)

| Entreprise | Satisfaction (min) | Cycles sans rupture | Stock moyen (max) | Fréquence de rupture ; durée (j) | A positives | Besoins sans réponse | B / C | Périmés | Coût comparable (EUR, hyp.) |
|---|---|---|---|---|---|---|---|---|---|
| Supermarché | 0,9990 (0,9985) / 1,000 | 0,898 (min 0,857) | 261 (646) / 312 (644) | 0,40 % ; 1,06 / 0 % | 65,1 | 0 / 0 | 53 % / 17 % | 0 / 0 | 12 784 / 14 227 |
| E-commerce | 0,9676 (0,9056) / 0,9795 | 0,818 (min 0,719) | 109 (466) / 130 (476) | 2,19 % ; 1,68 / 0,96 % ; 2,31 | 91,5 | 30,8 / 14,2 | 35 % / 20 % | 0 / 0 | 3 752 / 4 100 |
| Réseau | 0,9996 / 1,000 | aucun cycle | 154 (476) / 166 (515) | 0,11 % ; 1,0 / 0 % | 0 | 1,7 / 0 | 13 % / 16 % | 0 / 0 | 11 156 / 12 396 (rupture non chiffrée) |
| Fournisseur variable | 0,9951 (0,9834) / 0,9951 | non évaluable | 140 (476) / 140 (465) | 0,73 % ; 1,77 / identique | 1,8 | 19,3 / 19,3 | 7 % / 93 % | 0 / 0 (démarque 80) | 8 345 / 8 334 |
| Périssables | 0,8795 (0,8726) / 0,8770 | aucun cycle évaluable | 116 (427) / 116 (442) | 15,6 % ; 1,09 / 16,0 % ; 1,11 | 4,3 | 30,7 / 39,3 | 35 % / 63 % | 13 612 / 13 601 | 9 534 / 9 604 |
| Pièces | 0,7318 (0,6719) / 0,7318 | aucun cycle | 3,1 (22) / 3,1 (22) | 1,92 % ; 1,17 / identique | 0 | 129,2 / 129,2 | 39 % / 61 % | 0 / 0 | inconnu (coûts non déclarés) |

Écarts H_F0 − repli (médianes) : satisfaction −0,10 pt (supermarché), −1,12 pt (e-commerce), ≈ 0 ailleurs ; coût
comparable −1 230 EUR (supermarché), −380 (e-commerce), −1 309 (réseau, poste rupture non chiffré), 0 (fournisseur
variable), −48 (périssables). Coûts = hypothèses déclarées par entreprise ; la péremption n'est jamais chiffrée ; un
coût inconnu reste inconnu. Détail : `benchmark/l11_bis_resume_operationnel.json`.

## 5. Statut des verdicts P-SIMPLIFIÉ

La population est **complète** (10/10 unités par entreprise, R0 satisfaite) et les règles sont appliquées sans
changement. La campagne étant interrompue, le runner les publie dans une analyse **provisoire** ; l'analyse
définitive n'est pas écrite et ne le sera pas (aucune reprise). Lecture retenue : verdicts mécaniques complets sur
P-SIMPLIFIÉ, de statut **partiel au regard de la campagne** (P-RÉEL absente), jamais présentés comme une
validation intégrale de L11-BIS.

## 6. Transfert M04 (D)

Aucune unité P-RÉEL terminée : aucune comparaison T0 / T1 / T2, aucune règle 1-6 évaluable, `service_cycles`
« insuffisamment documenté ». Verdict : **non concluant — incident technique STK-26**. Ce n'est ni un échec du
transfert, ni un échec du modèle. Validation complémentaire ciblée : préparée dans un commit ultérieur (`PROTOCOLE_L11_TRANSFERT.md`), campagne indépendante.

## 7. Comparaison avec le développement (E, L08-B, graines 52001-52020)

| Entreprise | L08-B | L11-BIS | Lecture |
|---|---|---|---|
| Supermarché | référence conservée | référence confirmée | **confirmé** |
| E-commerce | données insuffisantes (16/20 graines évaluables, cycles 0,833) | aucune politique recommandable (10/10 évaluables, cycles 0,818) | défaut de cycles **confirmé** ; ici mesuré (négatif) au lieu d'insuffisant |
| Réseau | aucune politique (0 A) | aucune politique (0 A) | confirmé |
| Fournisseur variable | aucune politique (0 A) | aucune politique (A sur 1 graine) | confirmé |
| Périssables | aucune politique (seuil absolu manqué, 111 A) | aucune politique (A absente sur 3 graines ; satisfaction 0,88) | confirmé ; motif atteint plus tôt (R2) |
| Pièces | aucune politique + revue humaine | idem | confirmé |

Résultat infirmé : aucun. Non évaluable : transfert P-RÉEL. Écart inattendu : aucun sur P-SIMPLIFIÉ ; seul écart
technique, STK-26. Aucun ajustement après lecture.

## 8. Verdicts distincts (F)

| Question | Réponse |
|---|---|
| Intégrité du simulateur (P-SIMPLIFIÉ) | conforme : 0 violation d'admissibilité mesurée, 60/60 unités cohérentes |
| Validation scientifique par entreprise | supermarché : référence H_F0 confirmée (synthétique, moteur simplifié) ; les cinq autres : non |
| Transfert M03 → M04 → M05 | non concluant (STK-26), aucune validation revendiquée |
| Développement local | possible avec la réserve du transfert non validé |
| Usage commercial | non qualifié (données synthétiques, coûts hypothétiques, transfert non validé) |
| Exposition publique | non (SEC-06, SEC-07 ouverts) |
| Défauts STK ouverts | STK-22, STK-23 (P2), STK-26 (bloquant pour P-RÉEL, corrigé dans un runner successeur) |

## 9. Graines

96001-96010 : consommées (P-SIMPLIFIÉ observée ; P-RÉEL jamais observée), jamais réutilisées. 95001-95010 (L11),
91001-91005, 33201, 52001-52020, 50599, 50586 : inchangées.
