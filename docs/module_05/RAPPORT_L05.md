# M05-L05 — Rapport : contraintes fournisseurs et optimisation économique

- **Autorisation** : propriétaire, 27/12/2026. Il valide L04 au SHA `48bbe7c` (CI verte 6/6, run 52093508427,
  consignée dans `RAPPORT_L04.md`) et autorise L05 sur la PR #31.
- **Constat L04 conservé tel quel** : 69 séries A sur 270 **uniquement** pour P = 5 et τ = 90 %. Il n'est extrapolé à
  aucune autre configuration.
- **Branche** : `feature/module-05-inventory-optimization`, PR brouillon #31. Rien n'est fusionné ni déployé.
- **Données** : fixtures synthétiques seulement (graine de développement 50550 pour le test de propriété). Aucune
  donnée privée ou réelle, aucun jeu final M04 ou M05.

## 1. SHA

| Étape | SHA |
|---|---|
| Départ (L04) | `48bbe7c` |
| Code, tests, contrat, rapport | `27f4661` — CI verte 6/6 (run 52096963635), consignée en L06 |

## 2. Livré

- `src/inventory/constraints.py` :
  - contraintes du fournisseur connues à t ;
  - statut de chaque champ (connue, absence déclarée, inconnue) ;
  - quantités admissibles en fractions exactes ;
  - proposition, variantes conditionnelles, contrôle de surstock, explication.
- `src/inventory/economics.py` : coûts connus à t, EOQ ou refus motivé, coût annuel de cycle.
- Catalogue central : 6 motifs C et 6 motifs B, ajoutés après les motifs existants (priorités et empreintes L03-L04
  inchangées).
- `docs/module_05/CONTRAT_CONTRAINTES_ET_COUTS.md`, décisions D-M05-40 à 47, registre STK.
- `tests/module05/test_m05_l05_constraints.py` : 29 tests.

## 3. Exemples calculés à la main (tous testés)

Fixture L04 : besoin théorique 13 avec (s, S) et un écart de 10 ; besoin 67 avec un niveau maximal de 85 ;
disponible 18 ; délai 5 j.

| Cas | Calcul | Résultat |
|---|---|---|
| Besoin 67, multiples de 12 | voisins 60 (déficit 7) et 72 (excédent 5) | 72 par défaut ; 60 si arrondi inférieur déclaré ; 72 au plus proche |
| Minimum 50 > besoin 13, multiple 12 | ⌈50/12⌉ × 12 = 60 | 60, excédent 47, « minimum imposé » |
| Minimum 100, plafond 107, multiple 12 | 96 < 100, 108 > 107 | C, conflit, décision humaine |
| Plafond 10 < multiple 12 | aucun admissible | C |
| Minimum 100 > plafond 90 | ligne rejetée à l'import (L01) | contraintes inconnues, B (rien d'inventé) |
| Besoin 67, plafond 50, multiple 12 | 48 | 48, déficit 19, B |
| Besoin nul, minimum 50 | aucune commande déclenchée | 0, minimum non appliqué |
| Besoin inconnu (bornes 0 … 13), multiple 12 | — | aucune quantité, plage admissible [0 ; 24] |
| (s, Q), Q = 24, multiple 10 | 24 non admissible | C, Q inchangé, variantes conditionnelles 20 et 30 |
| (s, Q), Q = 24, multiple 12 | admissible | 24, A, commandable |
| kg, besoin 13,3, multiple 0,5 | 13,0 et 13,5 | 13,5 (excédent 0,2) |
| Conditionnement 6, multiple 4 | PPCM 12 | 24 |
| Contraintes en cartons, série en unités | aucune conversion | C |
| Capacité 30 u, stock à l'arrivée 3 | q ≤ 27 | 24 |
| Capacité 20 u (plafond par commande 100) | q ≤ 17 | 12, déficit 1, B |
| Deux fournisseurs sans règle | — | C ; F2 déclaré : multiple 10 → 20 |
| Fréquence fournisseur 14 j, (R, S) avec R = 7 | — | B |
| Livraison du fournisseur fermée le 15/12 | — | B |

**EOQ calculée à la main :**

```text
D  = 21 u / 7 j × 365          = 1 095 u/an
K  = 50 €
H  = 0,20 × 4 €                = 0,80 €/u/an
EOQ = √(2 × 1 095 × 50 / 0,8)  = √136 875 = 369,97
```

| Lot (multiple de 12) | Calcul | CT(q) |
|---|---|---|
| 360 | 1 095/360 × 50 + 180 × 0,8 | 296,08 € |
| 372 | 147,18 + 148,80 | **295,98 €** (meilleur lot admissible) |
| EOQ | √(2 · D · K · H) | 295,97 € |

La proposition reste 24 : la politique n'est pas modifiée, et l'écart est publié comme **simulé**. La même demande
exprimée sur 365 jours (1 095) donne la même EOQ.

**Refus testés :**
- coût de commande inconnu ou nul ; taux de possession inconnu ; coût d'achat inconnu ; coût négatif ;
- devises différentes (USD et EUR) ;
- demande tirée des ventes observées ; période nulle ; unité de demande différente ;
- demande intermittente ; tendance ; Z1 ; historique court ; produit périssable.

Si la péremption est inconnue, l'EOQ est calculée avec un avertissement.

**Surstock** : (s, Q) avec Q = 24 et 60 u attendus le 20/12, après la fenêtre.

```text
stock : 18 → 3 (fin du 14/12) ; 3 + 24 = 27 le 15/12 ; 12 en fin de 19/12 ; 12 + 60 = 72 le 20/12
```

Le pic de 72 dépasse s + Q = 45 : `surstock_possible`, excédent 27. Si la réception est le 30/12, hors projection,
l'avertissement est `surstock_non_evaluable`.

## 4. Admissibilité vérifiée à 100 %

Test de propriété (graine 50550) : 3 000 scénarios aléatoires, avec un pas absent, entier ou fractionnaire, un
minimum et un plafond présents ou absents, et un besoin fractionnaire.

| Vérification | Résultat |
|---|---|
| Voisins publiés admissibles (sur plus de 3 000 vérifiés) | 100 % |
| Voisin inférieur ≤ besoin ≤ voisin supérieur | 100 % |
| Aucun admissible plus proche entre un voisin et le besoin | 100 % |
| Ensemble vide | aucun voisin publié |

Chaque proposition des tests de bout en bout respecte aussi toutes les contraintes de son scénario.

## 5. Niveaux A/B/C

| Contexte | Résultat |
|---|---|
| Z1 | C : aucune quantité, aucun voisin, aucune EOQ |
| Historique court (ML-45) | B, EOQ refusée |
| Stock déclaré | B, non commandable même avec toutes les contraintes connues ; l'EOQ calculée ne change pas le niveau |
| Contraintes inconnues | B, quantité publiée comme simulation, non commandable |
| Conflit de contraintes, unité de commande, fournisseur indéterminé, Q incompatible | C |
| A | `orderable = true` seulement si une commande est déclenchée et que toutes les contraintes sont connues ou déclarées absentes ; candidat, politique non validée |

Le niveau final n'est jamais meilleur que celui de la politique L04. ML-45, ML-46, Z1, REEL-BIAIS et les réserves L03
passent par la qualification et ne sont jamais contournés.

**Organisations isolées** : les contraintes et les coûts d'une autre organisation pour le même produit sont ignorés.

**Pas de fuite temporelle** : une contrainte connue après t, ou effective après t, est invisible.

**Reproductibilité** : mêmes entrées, même empreinte ; une autre déclaration donne une autre empreinte. Le JSON est
strict.

En cours de lot, deux défauts du code L05 ont été trouvés et corrigés avant le commit :
- calendrier fournisseur filtré à tort par date d'effet ;
- devise absente publiée comme `pd.NA` (non sérialisable), et portée « fournisseur » attribuée à un coût commun.

## 6. Limites opérationnelles

- Le contrat L01 v1.0 ne sait pas dire « contrainte absente » : l'absence se déclare dans le scénario
  (`none_declared`). Extension du contrat et saisie par l'interface : L09.
- Aucune table de capacité de stockage dans le contrat : capacité déclarée par scénario seulement.
- Aucun coût de péremption dans le contrat : toujours inconnu, donc EOQ refusée pour un produit périssable.
- Les dates de commande autorisées ne sont décrites que par la fréquence (`review_period_days`) : aucun calendrier de
  commande dédié.
- L'EOQ suppose une demande stable et ne modélise ni la rupture ni les remises : c'est une comparaison, pas une
  optimisation universelle.
- Les économies sont simulées dans le modèle, jamais obtenues.
- Le surstock est évalué au scénario central, en ventes perdues, sur l'horizon projeté seulement.
- Le moteur n'est branché ni à l'API ni à l'interface (L09).

## 7. Préparation de L06 (pistes conservées, aucune expérimentation lancée)

Les pistes de L03 et L04 sont conservées sans changement (`RAPPORT_L04.md` §7) :
- regroupements plus fins selon la dynamique des ventes ;
- variabilité et corrélation estimées sur le passé seulement ;
- faisabilité des effectifs minimaux ;
- qualification indépendante des mélanges de délais.

**Précision demandée sur les effectifs.** À P = 12 et τ = 95 %, n_min = 100 fenêtres. Avec des origines
hebdomadaires, des fenêtres disjointes de 12 jours donnent environ une fenêtre toutes les deux semaines, soit environ
26 par an et par série. Il faut donc **environ quatre années de fenêtres hebdomadaires disjointes pour chaque bloc
individuel qui exige 100 fenêtres** (par exemple le bloc d'étalonnage, et le bloc de contrôle s'il en exige autant),
et non environ quatre années pour l'ensemble du protocole. Deux blocs successifs de cette taille représentent environ
huit années d'historique par série.

Les hypothèses de L06 seront pré-enregistrées et testées sur de nouvelles graines. Les résultats L03 à L05 ne servent
pas de preuve indépendante.

## 8. Tests et ressources

```text
& $PY -X utf8 -m pytest -o addopts="" -q tests/module05 tests/module04/test_m04_l00_defects.py tests/module04/test_m04_l02_protocol.py
215 passed
& $PY -m flake8 --max-line-length=120 src/inventory tests/module05                                 → 0
& $PY -m flake8 src tests --count --select=E9,F63,F7,F82 ...                                         → 0
```

La suite complète est laissée à la CI.

Ressources :
- environ 1 min de calcul local ;
- aucun Docker, aucune installation, aucune dépendance nouvelle (`fractions` est dans la bibliothèque standard) ;
- aucun entraînement M04 ;
- aucun processus laissé actif.

Recette graphique : non réalisée (aucune interface en L05).

## 9. Défauts

| Défaut | État après L05 |
|---|---|
| STK-01 | contraintes et coûts livrés. **Ouvert** : validation des politiques (L07-L08), import par l'interface et statut « contrainte absente » (L09) |
| STK-06 | quantité proposée conforme aux contraintes, sinon conflit publié. **Ouvert** : interface et API (L09) ; l'existant reste confiné |
| STK-02, 03, 04, 08 | inchangés depuis L04 |
| STK-05, 09, 10 | confinés (L01), non résolus |

**Aucun défaut n'est déclaré entièrement résolu.**

## 10. Verdict

**GO technique pour L06**, sous réserve de la CI verte sur le SHA final.

| Volet | État |
|---|---|
| Contraintes | appliquées exactement ou conflit publié |
| EOQ | calculée seulement quand ses hypothèses sont satisfaites, en comparaison |
| Économie | aucune économie réelle annoncée |
| Validation scientifique des politiques | **non réalisée** : simulation L07, sélection L08 |

Le verdict M04 et les réserves L03-L04 restent inchangés.

L06 n'est pas commencé. Rien n'est fusionné ni déployé.

**Résultat CI (consigné en L06)** : `27f4661`, run 52096963635, 6/6 réussis (GitGuardian, test Linux 3.11 en 12 min 7 s, windows-import-worker 3.11 et 3.14, windows-qa-script, windows-training). L05 validé par le propriétaire au SHA `27f4661`.
