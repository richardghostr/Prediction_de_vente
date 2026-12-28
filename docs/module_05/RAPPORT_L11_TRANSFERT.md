# Rapport M05-L11-TRANSFERT — validation du transfert sur la chaîne réelle du supermarché

Date : 28/12/2026. Protocole : `PROTOCOLE_L11_TRANSFERT.md`, gelé au SHA scientifique
**`192518cbabb724f927bccc5f08f1e29f1f9f9f61`** (CI 52285763920, 6/6 verte). Runner :
`tests/validation/runner_m05_l11_transfert.py`. Résultats : `benchmark/l11_transfert/`.

**Verdict officiel du transfert : « transfert non démontré »** (règle 4 non satisfaite sur la graine 97004 ;
règles 1-3 satisfaites sur les 10 graines ; aucun rejet). Données synthétiques : ni validation réelle, ni
recommandation commerciale.

## 1. Intégrité de la campagne

| Élément | Valeur |
|---|---|
| Autorisation | datée du 28/12/2026, propriétaire, nomme L11-TRANSFERT, le SHA et le run CI |
| Campagne | `d7b85501c8a74910aa334933fd6f5372`, nature `finale`, ouverte le 28/12/2026 à 14:57:19 |
| SHA exécuté | `192518c…` = SHA de gel ; arbre propre ; CI vérifiée par l'API (6 contrôles, GitGuardian compris) |
| Prédécesseur | L11-BIS close par D-M05-112 (contrôlé par le runner avant l'ouverture) |
| Ressources à l'ouverture | 4,25 Gio de RAM libres ; 89 Gio de disque libres |
| Unités | **10/10 valides** (`ok`), 0 incident, 0 anomalie, 0 résultat hors plan, aucun arrêt systémique |
| État | **`termine`** ; `analyse.json` définitive écrite une fois |
| Durée | 14:57:19 → 15:18:02 (20 min 43 s) ; 118,5 à 137,6 s par unité ; pic 305 à 308 Mio par processus |
| Chaîne M04 | 10 entraînements M04 réels imbriqués terminés (4,9 à 5,8 s chacun) ; version rattachée sur chaque graine ; modèle actif `weekday_mean` sur les 10 runs |
| Trajectoires exogènes | identiques entre T0, T1 et T2 sur chaque graine (`exogene_different` = 0) |
| Surveillance | aucun blocage (STK-26 corrigé) ; aucun délai, aucune reprise, aucun rejeu |
| Variable d'autorisation | positionnée dans le seul processus de campagne, disparue avec lui ; aucun processus résiduel |
| Graines | **97001-97010 consommées** (jamais réutilisées) |

Aucune modification de code, de modèle, de paramètre, de politique ou de seuil n'a eu lieu après l'ouverture.

## 2. Règles 1 à 5 par graine (verdict mécanique)

Règles de L09-A §5, code identique à L11-BIS : 1 admissibilité (T0, T1, T2) ; 2 satisfaction T2 ≥ 0,95 ;
3 veto T2 − T1 ≥ −2 pts ; 4 non-régression conjointe (Δsat ≥ −0,5 pt, Δfréquence ≤ +0,5 pt, Δdurée ≤ +0,5 j) ;
5 au moins une A positive exécutée en T2.

| Graine | R1 | R2 | R3 | R4 | R5 | Δsat T2−T1 | Δfréq. T2−T1 | Δdurée T2−T1 (j) |
|---|---|---|---|---|---|---|---|---|
| 97001 | oui | oui | oui | oui | oui | −0,011 pt | +0,166 pt | 0,000 |
| 97002 | oui | oui | oui | oui | oui | −0,020 pt | −0,166 pt | 0,000 |
| 97003 | oui | oui | oui | oui | oui | +0,026 pt | −0,083 pt | 0,000 |
| **97004** | oui | oui | oui | **non** | oui | +0,060 pt | −0,579 pt | **+0,714** |
| 97005 | oui | oui | oui | oui | oui | −0,080 pt | +0,083 pt | +0,167 |
| 97006 | oui | oui | oui | oui | oui | +0,068 pt | −0,083 pt | 0,000 |
| 97007 | oui | oui | oui | oui | oui | +0,331 pt | −0,083 pt | −0,500 |
| 97008 | oui | oui | oui | oui | oui | 0,000 pt | 0,000 pt | 0,000 |
| 97009 | oui | oui | oui | oui | oui | −0,034 pt | +0,083 pt | +0,200 |
| 97010 | oui | oui | oui | oui | oui | +0,060 pt | −0,166 pt | +0,167 |

Ordre de décision : aucune unité absente ; aucune graine ne viole la règle 1, 2 ou 3 (donc pas de rejet) ; une
graine (97004) ne satisfait pas la règle 4 → **transfert non démontré**. Le verdict est appliqué tel quel.

**Effectif de l'écart (limite, aucune réinterprétation).** Sur 97004, la règle 4 échoue sur la seule durée
moyenne de rupture : T1 compte 7 épisodes pour 9 jours ouverts (1,29 j), T2 **un seul épisode** de 2 jours
(2,00 j). La fréquence de rupture de T2 y est plus basse (−0,58 pt) et sa satisfaction plus haute (+0,06 pt). La
durée moyenne repose donc sur un épisode unique. Le protocole ne prévoit aucun effectif minimal pour cette règle ;
aucun n'est ajouté après coup, et le verdict reste « non démontré ».

## 3. Comparaison T0 / T1 / T2 (10 graines, descriptif)

T0 = secours seul ; T1 = H_F0 avec prévision interne du moteur simplifié ; T2 = H_F0 alimentée par la chaîne réelle
M03 → M04 → M05. Moyenne (médiane ; min-max).

| Mesure | T0 | T1 | T2 |
|---|---|---|---|
| Satisfaction des quantités | 1,0000 (1,0000 ; 0,9998-1,0000) | 0,9976 (0,9983 ; 0,9945-0,9991) | 0,9980 (0,9987 ; 0,9937-0,9993) |
| Fréquence de rupture | 0,0001 (0 ; 0-0,0008) | 0,0056 (0,0050 ; 0,0041-0,0083) | 0,0048 (0,0046 ; 0,0017-0,0091) |
| Durée moyenne de rupture (j) | 1,00 (une seule graine avec rupture) | 1,20 (1,10 ; 1,00-1,67) | 1,27 (1,00 ; 1,00-2,00) |
| Ventes perdues (unités) | 0,7 (0 ; 0-7) | 83,7 (61 ; 33-194) | 69,7 (44,5 ; 24-222) |
| Stock moyen (unités) | 311,7 (311,6 ; 309,0-314,7) | 254,1 (259,8 ; 212,9-271,8) | 238,5 (232,6 ; 206,2-288,1) |
| Stock maximal (unités) | 641,6 (641 ; 618-668) | 633,6 (639 ; 597-682) | 629,9 (627,5 ; 601-676) |
| Commandes A positives exécutées | 0 | 70,7 (67,5 ; 54-102) | 86,6 (98 ; 24-118) |
| Coût simulé comparable (EUR, hypothèse) | 14 224 (14 203 ; 14 163-14 301) | 12 653 (12 851 ; 11 486-13 208) | 12 153 (12 114 ; 11 092-13 524) |

Écarts appariés par graine :

| Écart | Satisfaction | Coût comparable (EUR) |
|---|---|---|
| T2 − T0 (face au secours seul) | −0,20 pt (médiane −0,13 ; −0,63 à −0,07) | −2 071 (médiane −2 123 ; −3 071 à −669) |
| T2 − T1 | +0,04 pt (médiane +0,01 ; −0,08 à +0,33) | −500 (médiane −526 ; −1 530 à +316) |
| T1 − T0 | −0,24 pt (médiane −0,17 ; −0,55 à −0,08) | −1 570 (médiane −1 387 ; −2 678 à −986) |

Coûts : somme des seuls postes déclarés (commande, possession, rupture ; péremption non déclarée), taux
**hypothétiques** de la simulation ; comparables entre politiques d'une même organisation, jamais un coût réel.
Face au secours seul, T2 conserve un service ≥ 0,9937 avec un stock moyen inférieur d'environ 23 % ; le secours seul
garde le meilleur service (quasi parfait) au prix du stock le plus élevé. Ces constats sont descriptifs : aucune
règle du protocole ne les juge, et aucune nouvelle sélection de politique n'en découle.

## 4. Règle 6 — cycles sans rupture (publiée séparément, descriptive)

| Graine | Cycles complets T1 | Part T1 | Cycles complets T2 | Part T2 | Règle 6 (T2) |
|---|---|---|---|---|---|
| 97001 | 40 | 0,900 | 55 | 0,891 | conforme |
| 97002 | 34 | 0,824 | 56 | 0,929 | conforme |
| 97003 | 74 | 0,932 | 81 | 0,951 | conforme |
| 97004 | 35 | 0,829 | **18** | 0,944 | **données insuffisantes** (< 20 cycles) |
| 97005 | 45 | 0,867 | 75 | 0,920 | conforme |
| 97006 | 56 | 0,893 | 75 | 0,933 | conforme |
| 97007 | 79 | 0,949 | 95 | 0,947 | conforme |
| 97008 | 37 | 0,865 | 37 | 0,865 | conforme |
| 97009 | 48 | 0,917 | 76 | 0,947 | conforme |
| 97010 | 51 | 0,882 | 93 | 0,957 | conforme |

`service_cycles` : **insuffisamment documenté** (9 graines conformes, 0 sous 0,85, 1 insuffisante). Aucune
validation du service sur les cycles n'est revendiquée. T2 : moyenne 0,928 (médiane 0,939) sur 66,1 cycles complets
en moyenne.

## 5. Indépendance vis-à-vis de L11-BIS

Cette campagne est **indépendante** des 60 simulations P-SIMPLIFIÉ archivées de L11-BIS : autres graines
(97001-97010 contre 96001-96010), autre chaîne (M03 → M04 → M05 réelle contre moteur simplifié), autre sceau, autre
marqueur, autre emplacement. Aucun résultat de L11-BIS n'a été lu, combiné ni moyenné. Les verdicts de L11-BIS
(supermarché « référence confirmée » sur P-SIMPLIFIÉ ; cinq autres entreprises « aucune politique recommandable »)
restent inchangés et distincts de celui-ci.

**Aucune validation n'est attribuée aux cinq autres entreprises** (e-commerce, réseau, fournisseur variable,
périssables, pièces) : elles sont hors du périmètre de L11-TRANSFERT.

## 6. Verdict et lecture

- **Verdict officiel : transfert non démontré** (règle 4 sur 97004).
- Ce qui est observé : sur les 10 graines, la chaîne réelle est admissible, dépasse le seuil de service de 0,95
  (minimum 0,9937) et ne franchit jamais le veto face à T1 ; 9 graines sur 10 satisfont les règles 1 à 5.
- Ce qui n'est pas établi : la non-régression conjointe sur toutes les graines (critère gelé) ; la qualification
  du service sur les cycles (insuffisamment documentée).
- Le transfert n'est **ni rejeté ni confirmé**. Ce n'est ni un succès ni un échec mesuré au sens du protocole.

## 7. Limites et risques résiduels

1. **Données synthétiques** : un seul profil d'entreprise (supermarché), 8 séries, 182 jours évalués par graine ;
   aucune extrapolation commerciale ni aux données réelles.
2. **Règle 4 sur un épisode** : l'échec de 97004 repose sur un seul épisode de rupture en T2 ; le protocole ne
   prévoyait pas d'effectif minimal pour la durée moyenne. Toute évolution de cette règle exigerait un nouveau
   protocole gelé avant de nouvelles graines, jamais une relecture de celles-ci.
3. **Modèle M04 unique** : la sélection M04 a retenu `weekday_mean` sur les 10 runs ; le transfert n'est donc
   observé que pour ce modèle.
4. **Coûts hypothétiques** : taux de simulation, péremption non déclarée.
5. Risques ouverts du registre inchangés (STK-14, 15, 18, 21, 22, 23 notamment) ; recette graphique manuelle non
   réalisée.

## 8. Graines et références

| Campagne | Graines | État |
|---|---|---|
| L11 | 95001-95010 | consommées, close non concluante (STK-25) |
| L11-BIS | 96001-96010 | consommées, clôture exceptionnelle (STK-26) |
| **L11-TRANSFERT** | **97001-97010** | **consommées, close `termine`, transfert non démontré** |

SHA scientifique gelé : `192518cbabb724f927bccc5f08f1e29f1f9f9f61` (CI 52285763920). Le commit qui publie ces
résultats ne modifie ni le moteur, ni le runner, ni le protocole.
