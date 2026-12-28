# M05 — Synthèse de validation (clôture, 28/12/2026)

Document unique de lecture des campagnes scientifiques du module 05. Il **ne refait aucun calcul** : il relit les
résultats bruts publiés, vérifiés par `tests/validation/audit_cloture_m05.py` (lecture seule, aucune simulation ;
sortie `benchmark/audit_cloture_m05.json`, contrôle `--check`). Aucun verdict n'est modifié, aucun critère n'est
réinterprété. Données **synthétiques** uniquement : rien ici n'est une validation réelle ni commerciale.

## 1. Campagnes, séparées

| Campagne | Nature | Graines | Population | Verdict publié (inchangé) | Rapport |
|---|---|---|---|---|---|
| L08-B | sélection de politique, développement | 52001-52020 (consommées) | 6 entreprises synthétiques, moteur simplifié | supermarché : référence H_F0 conservée ; e-commerce : données insuffisantes ; réseau, fournisseur variable, périssables, pièces : **aucune politique recommandable** (pièces : revue humaine) ; R15 rejetée ; **aucune recommandation globale** | `RAPPORT_L08_B.md` |
| L09-A | transfert M04 → M05, développement | 50594-50596 (mise au point) | supermarché, chaîne réelle | « transfert observé en développement » (règles 1-6, 3 graines) | `RAPPORT_L09.md` |
| L11 | validation finale (premier runner) | 95001-95010 (consommées) | — | **non concluante** : runner inexécutable sous Windows avec un venv (STK-25) | `RAPPORT_L11.md` |
| L11-BIS | validation finale (runner successeur) | 96001-96010 (consommées) | P-SIMPLIFIÉ complète ; P-RÉEL interrompue (STK-26) | **clôture exceptionnelle** (D-M05-112) : P-SIMPLIFIÉ publiée, analyse **mécaniquement provisoire** ; supermarché : référence confirmée ; cinq autres entreprises : aucune politique recommandable ; P-RÉEL non concluante | `RAPPORT_L11_BIS.md` |
| L11-TRANSFERT | transfert sur la chaîne réelle, graines finales | 97001-97010 (consommées) | supermarché, chaîne réelle M03 → M04 → M05 | **transfert non démontré** (règle 4, graine 97004) ; règle 6 **insuffisamment documentée** | `RAPPORT_L11_TRANSFERT.md` |

Les trois campagnes finales sont **indépendantes** : aucun résultat de l'une ne complète, ne remplace ni ne
corrige une autre. L11-TRANSFERT ne rouvre pas L11-BIS ; L11-BIS ne réinterprète pas L11.

Intégrité (audit du 28/12/2026, arbre au commit `5236f72`) : empreinte d'ensemble de chaque dossier de résultats
recalculée et **conforme au commit** (L08-B 122 fichiers, L09-A 11, L11 3, L11-BIS 69, L11-TRANSFERT 13) ; les 60
empreintes de fichiers publiées par L11-BIS sont toutes conformes ; états des campagnes : L11 `non_concluant`,
L11-BIS `interrompu`, L11-TRANSFERT `termine`.

## 2. Ce que démontre L11-TRANSFERT, et ce qu'elle ne démontre pas

T0 = secours seul ; T1 = H_F0 alimentée par la prévision interne du moteur simplifié ; T2 = H_F0 alimentée par la
chaîne réelle M04. Mêmes trajectoires exogènes par graine. Moyennes sur 10 graines :

| Mesure | T0 | T1 | T2 |
|---|---|---|---|
| Satisfaction des quantités | 0,99998 | 0,99762 | 0,99802 |
| Jours / épisodes de rupture (par graine) | 0,1 / 0,1 | 6,8 / 5,7 | 5,8 / 4,8 |
| Stock moyen (unités) | 311,7 | 254,1 | 238,5 |
| Coût simulé comparable (EUR **hypothétiques**, péremption non déclarée) | 14 224 | 12 653 | 12 153 |

- **Démontré (mécaniquement)** : règles 1 à 3 satisfaites sur les 10 graines (aucun rejet) ; règle 5 satisfaite.
- **Non démontré** : la non-régression conjointe de T2 face à T1 (règle 4) échoue sur 97004 ; le verdict est
  « transfert non démontré ». Il n'est **ni** un rejet, **ni** une validation.
- Le secours seul (T0) garde le meilleur service, au prix du stock le plus élevé. Les écarts de stock et de coût
  sont **descriptifs** : aucune règle du protocole ne les juge et aucune sélection de politique n'en découle.

## 3. Contribution respective des commandes Horizon et du secours (configuration hybride)

La politique exécutée est **hybride** : une commande n'est passée par Horizon que pour une proposition A ; tout le
reste (B, C, A sans commande) est couvert par la règle de secours. Moyennes par graine :

| Mesure | T1 | T2 |
|---|---|---|
| Commandes exécutées : Horizon (A) / secours | 70,7 / 159,4 | 86,6 / 143,5 |
| Part des commandes passées par Horizon | 30,7 % | 37,6 % |
| Part des **unités** commandées par Horizon | 29,4 % | 35,9 % |
| Décisions A avec commande / A sans commande / B / C | 70,7 / 8,0 / 125,4 / 35,9 | 86,6 / 8,2 / 100,6 / 44,6 |

Conséquences de lecture, obligatoires :

1. **Environ 64 % des unités de T2 viennent encore du secours.** Le résultat de T2 est celui d'un couple
   « Horizon + secours », jamais celui d'Horizon seul.
2. **Les gains ne s'attribuent pas au seul M04.** Sur l'écart de coût T2 − T0 (−2 071 EUR hypothétiques en
   moyenne), T1 − T0 en explique déjà −1 570 sans la chaîne M04 ; la substitution de la chaîne réelle (T2 − T1)
   n'en porte que −500 en moyenne (médiane −526 ; de −1 530 à +316), c'est-à-dire un écart qui change de signe
   selon la graine.
3. Aucune lecture « M04 améliore le service » : T2 − T1 = +0,04 pt de satisfaction en moyenne (de −0,08 à
   +0,33 pt), dans le bruit des 10 graines, et la règle 4 n'est pas satisfaite partout.

## 4. Graine 97004

| Élément | T1 | T2 |
|---|---|---|
| Épisodes de rupture | 7 | **1** |
| Jours de rupture | 9 | 2 |
| Durée moyenne (j) | 1,29 | 2,00 |
| Écart T2 − T1 | — | Δdurée **+0,714 j** (seuil +0,5 j), Δfréquence −0,58 pt, Δsatisfaction +0,06 pt |
| Cycles complets sans rupture (T2) | — | 18 |

- **Règle 4** : échoue sur la seule durée moyenne, calculée sur **un seul épisode** en T2, alors que la fréquence
  et la satisfaction de T2 y sont meilleures que celles de T1. Le protocole gelé ne prévoit pas d'effectif minimal ;
  aucun n'est ajouté après coup. **Le verdict ne change pas.**
- **Règle 6** (descriptive) : 9 graines conformes ; 97004 n'a que 18 cycles, sous l'effectif requis, d'où
  « insuffisamment documentée ».
- Leçon méthodologique (feuille de route, §6) : une durée moyenne sur un ou deux épisodes est un critère fragile ;
  un futur protocole devra fixer **avant** l'exécution un effectif minimal d'épisodes et des critères
  complémentaires (jours totaux, durée maximale, volumes perdus). Ceci n'est pas appliqué à L11-TRANSFERT.

## 5. Modèle M04 réellement utilisé

- **Modèle actif du run : `weekday_mean` sur les 10 graines** de L11-TRANSFERT (et sur les 3 graines de L09-A).
- Émissions de prévision (300 au total, 30 par graine) : `weekday_mean` 253, `naive` 40, `seasonal_naive` 7.
  Par graine : 26 sélections glissantes et 4 sélections par défaut (`naive`, origines sans historique suffisant).
- L09-A : `weekday_mean` 76, `naive` 12, `seasonal_naive` 2.
- **Aucune généralisation** : ces résultats ne disent rien de LightGBM (`global_gbm`), d'ETS, d'un ensemble ni d'un
  autre modèle M04 ; un espace où la sélection retient un autre modèle n'est couvert par aucune campagne.

## 6. Lecture produit

- Le niveau A est une **éligibilité technique** (données, étalonnage, contraintes) : ce n'est pas une
  qualification commerciale. Les messages produit le disent (D-M05-116, `test_m05_cloture_messages.py`).
- Aucune politique n'est recommandée globalement ; aucune entreprise autre que le supermarché synthétique n'a de
  politique recommandable ; aucune validation sur données réelles n'a eu lieu.
- Feuille de route scientifique (non implémentée) : `RAPPORT_CLOTURE_MODULE_05.md` §8.
