# STK-22 — Diagnostic de l'hétérogénéité d'étalonnage (M05-L10-BIS, 28/12/2026)

Statut : **diagnostiqué ; ouvert (P2), limite produit documentée**. Aucun seuil assoupli, aucune méthode adoptée,
aucune réouverture de la sélection. Les pistes du §6 relèvent d'un protocole futur distinct.

## 1. Rappel de la règle (D-M05-28, `protection._cover`)

Dans un groupe d'étalonnage (en production : classe « demande » du profil M04), on compte les séries dont la
couverture de contrôle est inférieure à τ − 0,10. Le groupe est « hétérogène » si ce compte dépasse l'attendu
binomial + 2 écarts-types. Le verdict s'applique **au groupe entier** : toutes ses séries deviennent C
`etalonnage_heterogene`. Les tables par série exigent 50 fenêtres (`n_min(0.9)`) : elles ne sont jamais
mesurables au banc ; la portée est le groupe ou le global.

## 2. Outils et données

- `tests/performance/diag_m05_stk22.py artefacts` : espionne `protection.control` pendant un vrai `compute` à
  1 000 références (banc L10, graine 20261229) → `benchmark/l10bis/stk22_artefacts_1000.json`.
- `tests/performance/diag_m05_stk22.py synthetique` : populations Poisson / binomiale négative générées
  (`SeedSequence([20261227, scénario, réplique])`, 20 répliques, durée 10 jours, 20 fenêtres d'étalonnage et 36 de
  contrôle par série, τ = 0,90) → `benchmark/l10bis/stk22_synthetique.json`. Aucune graine de sélection ni finale.

## 3. Artefacts réels à 1 000 références

| Groupe | Séries | Couverture | Sous τ − 10 | Attendu | Limite | Verdict |
|---|---|---|---|---|---|---|
| régulier | 900 | 0,901 | 79 | 35,9 | 47,6 | hétérogène |
| intermittent | 99 | 0,928 | 0 | 6,8 | 11,8 | qualifié |
| global | 1 000 | 0,898 | 137 | 42,7 | 55,5 | hétérogène |

- **Contrefactuel** (attendu recalculé à la couverture observée du groupe) : limite 45,8 pour 79 observés →
  toujours hétérogène. L'hypothèse « simple décalage uniforme de la couverture » est **réfutée**.
- **Par quartile de volume** (groupe régulier) : Q1 0,827 (66 séries sous le seuil), Q2 0,895 (12), Q3 0,930 (1),
  Q4 0,952 (0). Les séries de faible volume sont sous-couvertes et les fortes sur-couvertes par le même quantile de
  groupe : hétérogénéité **réelle**, liée au volume.
- Motifs primaires des 1 000 décisions : `etalonnage_heterogene` 900, `commande_en_retard_date_inconnue` 37,
  `profil_intermittent_REEL_BIAIS` 32, `prevision_nulle_revue_humaine` 16, `reprise_apres_absence` 13,
  `z1_revue_humaine` 2.

## 4. Populations synthétiques (20 répliques par cas)

| Cas | Population | Résultat |
|---|---|---|
| A homogène | Poisson λ = 6, 100 et 1 000 séries | 0 % hétérogène aux deux tailles |
| A2 homogène | Poisson λ = 12 | 5 % aux deux tailles |
| B / D volumes et croissance | λ uniforme 2 à 12 ; 50 → 2 000 séries | 50 % (50), 85 % (100), 100 % (200 à 2 000) |
| C distributions (200 séries) | Poisson 15 % ; binomiale négative k = 3 : 10 % ; λ 2 à 12 : 100 % | |
| E minorité atypique | 5 % de séries surdispersées | 100 % des groupes déclassés : 950 séries stables en C |
| F avant / après ajout | mêmes 100 séries, puis 900 ajoutées | qualifié 15 % → 0 % ; 3 répliques sur 20 où les 100 séries existantes perdent leur qualification |
| G plusieurs espaces | 1 espace de 1 000 contre 10 espaces de 100 | 0 fois qualifié contre 1,2 espace sur 10 en moyenne |
| H indépendance | λ = 6, 1 000 séries | écart-type observé du compte 6,87 contre 4,79 binomial (× 1,43) |

## 5. Qualification

| Constat | Nature |
|---|---|
| Règle appliquée telle qu'écrite (D-M05-28) : verdict du moteur cohérent avec le compte et la limite recalculés indépendamment | **pas un défaut d'implémentation** |
| Populations homogènes qualifiées à 100 comme à 1 000 (A, A2) | comportement prévu |
| Groupes formés sur la seule classe de demande, volumes très différents (B/D, réel Q1-Q4) | **inadéquation statistique** du regroupement : hétérogénéité réelle |
| Puissance du test qui croît avec N (B/D 50 → 2 000) | comportement prévu d'un test, conséquence produit défavorable |
| Déclassement collectif (E, F) | **limite produit** : une minorité, ou l'ajout de références, déclasse des séries stables |
| Compte surdispersé par rapport au binomial (H) | hypothèse d'indépendance **optimiste** (corrélation entre fenêtres d'une série) |
| Banc synthétique L10 : volumes λ 2 à 12 par construction | **représentativité** : la proportion réelle d'espaces concernés est inconnue |

Conséquence : sur un espace de plusieurs centaines de références de volumes variés, la plupart des séries
régulières sont C ; le produit reste en diagnostic et simulation (aucune A), ce qui est prudent mais peu utile.

## 6. Pistes pour un protocole futur distinct (rien n'est adopté)

1. Groupes par classe de volume (quantiles de la demande moyenne à l'origine) en plus de la classe de demande.
2. Limite du test ajustée à la surdispersion mesurée (variance empirique entre séries, pas binomiale).
3. Exclusion par série (C pour les seules séries sous le seuil) au lieu d'un déclassement collectif, avec contrôle
   du risque de sélection.

Chacune modifie la méthode statistique : sélection pré-enregistrée sur des graines de développement neuves,
critères fixés avant mesure, puis validation indépendante. Hors L10-BIS et hors L11.
