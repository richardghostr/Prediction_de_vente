# M05-L06 — Rapport : robustesse statistique et profils commerciaux difficiles

- **Autorisation** : propriétaire, 27/12/2026. L05 validé au SHA `27f4661` (CI verte 6/6, run 52096963635,
  consignée dans `RAPPORT_L05.md`). L06 autorisé sur la PR brouillon #31.
- **Références conservées telles quelles** : P = 5, τ 90 % : 69 A sur 270 ; P = 5, τ 95 % : 0 A ; P = 12 : 0 A ;
  protection individuelle à 95 % sur 12 jours : environ 4 ans par bloc, 8 ans pour deux blocs. Le rejeu L04 au code
  final L06 redonne exactement les mêmes issues (§6).
- **Protections M04** inchangées : ML-45, ML-46, REEL-BIAIS, REEL-Z1. Aucun modèle M04 modifié ni réentraîné. Le
  verdict historique M04 est inchangé.
- **Données** : synthétiques seulement. Graines de développement réservées à L06 et jamais utilisées auparavant :
  - ajustement : 50560, 50561, 50567 ;
  - vérification : 50570, 50571, 50575 ;
  - faisabilité : 50565 ;
  - Z1 : 50566 ;
  - tests : 50562.

  Aucune graine de sélection ou finale, aucune donnée réelle ou privée. L07 n'est pas commencé.

## 1. SHA et ordre des commits

| Étape | SHA |
|---|---|
| Départ (L05) | `27f4661` |
| 1. Protocole pré-enregistré, avant toute mesure, et CI L05 consignée | `e7ac934` |
| 2. Corrections L06-A démontrées, méthodes candidates, addendum avant vérification | `c7d097b` |
| 3. Mesures de vérification (exécutées une fois, au code `c7d097b`) et décisions | `0c42f95` |
| 4. Documentation finale | `bcc47ed` |

**CI de L06 (consignée en L07)** : SHA `bcc47ed`, run GitHub Actions 52103821674, **6/6 verts** (`test` 10 min 4 s,
GitGuardian, `windows-import-worker` 3.11 et 3.14, `windows-qa-script`, `windows-training`).

## 2. L06-A — revue ciblée de L05

Les tests de reproduction ont été écrits avant toute correction (`tests/module05/test_m05_l06_feasibility.py`,
11 tests). Avant correction : 10 en échec, 1 réussi.

| Situation | Constat avant correction | Correction |
|---|---|---|
| Quantité sous le plafond fournisseur mais au-delà de la capacité réelle | La capacité n'était vérifiée que le jour d'arrivée. Avec 60 u attendues le 20/12 et une capacité de 70, 24 u étaient proposées en A, alors que le stock atteindrait 72 u | Le stock est vérifié chaque jour de la projection à partir de l'arrivée : q ≤ min_d (capacité − A_d + R_d), où R_d = ventes perdues évitées. Borne exacte 22 → 12 proposé (déficit 1), B |
| Capacité déjà dépassée par les réceptions prévues (capacité 50 < 60 attendues) | A, 24 u proposées | C `capacite_stockage_depassee` (décision humaine), distinct d'un conflit de contraintes |
| Capacité inconnue, quantité commandable | « Commandable » avec un simple avertissement | `orderable` = conformité aux contraintes connues seulement. Faisabilité logistique `non_verifiable` (capacité), écrite dans l'explication |
| Calendrier fournisseur absent | Aucun signal | Avertissement `calendrier_fournisseur_inconnu`, faisabilité `non_verifiable`. Un calendrier incomplet est traité de même |
| Réception hors projection | — | `capacite_au_dela_de_la_projection` : non vérifiable au-delà du dernier jour projeté |
| Commande ouverte en retard sans date | Déjà correct : aucune quantité commandable | Test ajouté, aucune correction |
| Coûts et contraintes connus ou effectifs après t | Déjà correct : ignorés | Test ajouté, aucune correction |

Trois statuts sont désormais publiés séparément dans `feasibility` (D-M05-48) :

- **conformité** aux contraintes connues : `conforme`, `incomplete` ou `conflit` ;
- **faisabilité logistique** :
  - `demontree`, jusqu'à une date ;
  - `non_verifiable`, avec la liste de ce qui manque ;
  - `decision_humaine` ;
  - `sans_objet`.

Une faisabilité n'est démontrée qu'avec une capacité déclarée, vérifiée sur la projection, et un calendrier
fournisseur connu à l'arrivée.

## 3. Méthodes candidates et décisions (critères pré-enregistrés, graines de vérification)

### 3.1 Regroupements (L06-C) : M1 et M2 rejetées, référence M0 maintenue

Les trois familles comparées :

- **M0** : référence L03 inchangée ;
- **M1** : groupes homogènes explicables, `src/inventory/grouping.py`. Groupe = type de Syntetos-Boylan × classe de
  dispersion des rapports, calculés sur l'étalonnage seulement ;
- **M2** : mutualisation partielle, avec un quantile rétréci vers celui du groupe M1.

La population est identique pour les trois. La qualification est figée à D_q = T − 365 ; la vérification porte sur
l'année suivante, jamais lue pour qualifier.

| Graine | Configuration | Méthode | A / B / C | Couverture vérif. des A | É.-t. entre séries | Séries < τ − 10 / limite | Largeur relative | Pinball relative | Critères |
|---|---|---|---|---|---|---|---|---|---|
| 50570 | τ 90 % P=5 | M0 | 111 / 73 / 156 | 0,914 | 0,045 | 2 / 5,443 | 0,312 | 0,045 | ok |
| 50570 | τ 90 % P=5 | M1 | 131 / 77 / 132 | 0,914 | 0,044 | 2 / 6,137 | 0,297 | 0,043 | ok |
| 50570 | τ 90 % P=5 | M2 | 131 / 77 / 132 | 0,913 | 0,044 | 2 / 6,137 | 0,297 | 0,043 | ok |
| 50570 | τ 90 % P=12 | M0 | 0 / 0 / 340 | — | — | — | — | — | sans A |
| 50570 | τ 90 % P=12 | M1 | 162 / 82 / 96 | 0,918 | 0,057 | 6 / 20,884 | 0,235 | 0,033 | ok |
| 50570 | τ 90 % P=12 | M2 | 162 / 82 / 96 | 0,914 | 0,055 | 5 / 20,884 | 0,237 | 0,033 | ok |
| 50570 | τ 95 % P=5 | M0 | 0 / 42 / 298 | — | — | — | — | — | sans A |
| 50570 | τ 95 % P=5 | M1 | 38 / 42 / 260 | 0,950 | 0,030 | 0 / 0,758 | 1,145 | 0,081 | ok |
| 50570 | τ 95 % P=5 | M2 | 40 / 44 / 256 | 0,950 | 0,034 | 1 / 0,780 | 1,195 | 0,082 | **échec C3** |
| 50570 | τ 95 % P=12 | M0 | 0 / 0 / 340 | — | — | — | — | — | sans A |
| 50570 | τ 95 % P=12 | M1 | 143 / 82 / 115 | 0,966 | 0,042 | 2 / 8,324 | 0,289 | 0,018 | **échec C2, C4** |
| 50570 | τ 95 % P=12 | M2 | 143 / 82 / 115 | 0,966 | 0,043 | 4 / 8,324 | 0,293 | 0,018 | ok |
| 50571 | τ 90 % P=5 | M0 | 107 / 74 / 159 | 0,914 | 0,049 | 3 / 5,301 | 0,313 | 0,046 | ok |
| 50571 | τ 90 % P=5 | M1 | 107 / 76 / 157 | 0,914 | 0,049 | 3 / 5,301 | 0,313 | 0,046 | ok |
| 50571 | τ 90 % P=5 | M2 | 127 / 82 / 131 | 0,913 | 0,046 | 3 / 6,000 | 0,298 | 0,044 | ok |
| 50571 | τ 90 % P=12 | M0 | 0 / 41 / 299 | — | — | — | — | — | sans A |
| 50571 | τ 90 % P=12 | M1 | 159 / 87 / 94 | 0,924 | 0,062 | 8 / 20,563 | 0,245 | 0,034 | **échec C2, C4** |
| 50571 | τ 90 % P=12 | M2 | 159 / 87 / 94 | 0,922 | 0,058 | 5 / 20,563 | 0,244 | 0,034 | ok |
| 50571 | τ 95 % P=5 | M0 | 0 / 40 / 300 | — | — | — | — | — | sans A |
| 50571 | τ 95 % P=5 | M1 | 40 / 41 / 259 | 0,951 | 0,036 | 1 / 0,780 | 1,158 | 0,081 | **échec C3** |
| 50571 | τ 95 % P=5 | M2 | 159 / 86 / 95 | 0,955 | 0,032 | 0 / 1,777 | 0,416 | 0,027 | ok |
| 50571 | τ 95 % P=12 | M0 | 0 / 41 / 299 | — | — | — | — | — | sans A |
| 50571 | τ 95 % P=12 | M1 | 145 / 87 / 108 | 0,967 | 0,044 | 2 / 8,412 | 0,327 | 0,020 | **échec C2, C4** |
| 50571 | τ 95 % P=12 | M2 | 145 / 87 / 108 | 0,967 | 0,043 | 2 / 8,412 | 0,332 | 0,020 | **échec C2, C4** |

Le critère C6 exige C1 à C5 sur les deux graines, dans chaque configuration où la méthode produit au moins 5 A.

**Décision (D-M05-49)** : **M1 et M2 sont rejetées**, sans réinterprétation. Les échecs observés :

- M1 :
  - τ 90 %, P = 12 : profil saisonnier à 0,826 (6 séries, 50571) ;
  - τ 95 %, P = 12 : rupture de niveau après qualification à 0,898 et 0,892 ;
  - τ 95 %, P = 5 : une série sous τ − 10 quand l'attendu binomial + 2 é.-t. vaut 0,78.
- M2 :
  - τ 95 %, P = 12 (50571) : rupture après qualification à 0,896 ;
  - τ 95 %, P = 5 (50570) : une série sous τ − 10.
- C5 est vérifié pour toutes les méthodes et configurations : les motifs hors étalonnage sont identiques à M0, aucun
  contournement.

**Résultat exploratoire, non adopté** : à τ 90 %, M2 satisfait C1 à C5 sur les deux graines, pour P = 5 et pour
P = 12. Cela n'est pas une adoption partielle : le protocole juge la méthode entière. Ce résultat n'est utilisable
qu'après un nouveau protocole pré-enregistré, sur des graines neuves. M2 est transmise à L07 comme candidate.

Les A ajoutés par les deux méthodes sont instables entre graines à τ 95 % (M2, P = 5 : 40 A puis 159 A). Le
nombre de A varie donc avec l'échantillon, pas seulement avec la fiabilité.

### 3.2 Changement de régime (L06-F) : R1 rejetée, R1b adoptée comme durcissement

| Règle | Graine | Détection « rupture avant D_q » | Fausses alertes (profils stables) |
|---|---|---|---|
| R1 (pré-enregistrée, bruit de Poisson) | 50570 | 100 % | **9,2 %** (« commandes rares » : 9/20) |
| R1 | 50571 | 100 % | **10,8 %** (« commandes rares » : 11/20) |
| R1b (exploratoire : dispersion propre de la série) | 50570 | 100 % | 1,7 % |
| R1b | 50571 | 100 % | 1,7 % |

Critères : détection ≥ 80 % et fausses alertes ≤ 5 %.

- R1 est **rejetée**.
- R1b a été conçue après lecture de R1 sur les graines d'ajustement, puis jugée sur les graines indépendantes, qu'elle
  n'avait jamais vues. Elle satisfait les critères. Elle est **adoptée comme durcissement** (D-M05-50) et reste
  étiquetée « exploratoire vérifiée ».

Fonctionnement : `history_flags` publie `regime_change` (True, False, ou None si non évaluable). True donne le motif
B `changement_de_regime_recent`. La règle ne crée jamais de A et n'en retire jamais au profit d'un C.

Effet mesuré :

| Configuration | Effet de R1b |
|---|---|
| Référence M0, τ 90 %, P = 5 | 111 → 101 A (50570), 107 → 101 A (50571) ; les 10 et 6 séries passées en B sont toutes du profil « rupture avant » |
| Autres configurations M0 | Aucun A ; effet nul |
| Rejeu L03/L04 | Inchangé (§6) |

Limite : une rupture **après** la qualification (profil « rupture après ») n'est pas détectable à D_q. Les A de ce
profil sont couverts à 0,856–0,903 en vérification ; il faut un suivi après décision (STK-11, L10).

### 3.3 Délais variables (L06-G) : G1 adoptée

G1 contrôle le **mélange** directement : la consommation sur la durée **réalisée** est comparée au quantile du mélange
calculé avant observation. Les tables sont étalonnées par famille ; il y a 340 commandes par bloc.

| τ | Scénario | Contrôle (n, couverture) | Vérification 50575 |
|---|---|---|---|
| 90 % | constant | 340, 0,932 | 0,897 |
| 90 % | faible variabilité | 340, 0,932 | 0,900 |
| 90 % | forte variabilité | 340, 0,921 | 0,918 |
| 90 % | retards exceptionnels | 340, 0,894 | 0,903 |
| 90 % | délai dépendant de la demande | 340, 0,897 | 0,891 |
| 95 % | constant | 340, 0,979 | 0,944 |
| 95 % | faible variabilité | 340, 0,965 | 0,947 |
| 95 % | forte variabilité | 340, 0,965 | 0,959 |
| 95 % | retards exceptionnels | 340, 0,962 | 0,941 |
| 95 % | délai dépendant de la demande | 340, 0,915 | 0,935 |

Tous les scénarios qualifiés au contrôle sont couverts à au moins τ − 5 en vérification. G1 est **adoptée**
(D-M05-51) :

- `protection.control_mixture` ;
- `protect(mixture_control=…)` retire le motif B `melange_delais_non_controle` seulement si le contrôle est qualifié,
  au même niveau τ, et terminé avant la date de décision (nouvelle clé `decision_date` de `protection_period`) ;
- une qualification séparée de chaque durée ne suffit jamais.

Aucun appelant ne fournit encore ces cas : sans contrôle, le motif B reste. L'effet sur les niveaux est donc nul
jusqu'au simulateur L07.

Observations à garder :

- Sur la graine d'ajustement 50567, le scénario « dépendant de la demande » était couvert à 0,868 et 0,876 à τ 90 %.
  Il est qualifié, car il reste dans la tolérance, mais il est systématiquement plus bas. Le contrôle de couverture
  mesure la dépendance, il ne l'explique pas.
- Biais des commandes non reçues (12 dernières commandes, 4 000 dates de décision) : en forte variabilité, le délai
  moyen observé est de 6,43 j contre 6,50 j vrai ; avec retards exceptionnels, la part des délais longs est de 9,1 %
  observée contre 9,9 % vraie. Le biais est faible mais toujours vers l'optimisme. Il est publié, sans correction
  inventée.

### 3.4 Historiques courts et effectifs (L06-D) : aucune promesse non mesurable

Fenêtres disjointes disponibles, avec des origines hebdomadaires et 28 jours d'amorçage. Le détail est dans
`benchmark/l06/faisabilite.json`.

| Historique | P = 5 (τ 90 / 95 : n_min 50 / 100) | P = 12 | P = 28 |
|---|---|---|---|
| 90 j | 9 | 4 | 2 |
| 180 j | 22 | 11 | 5 |
| 365 j | 48 | 24 | 12 |
| 730 j | 100 | 50 | 25 |
| 1 095 j | 152 | 76 | 38 |
| 1 460 j | 204 | 102 | 51 |

Conséquences :

- Sous un an d'historique, **aucune** table propre n'est mesurable, même pour un seul bloc.
- Une table propre étalonnée puis contrôlée (deux blocs) exige :
  - à τ 90 % : 730 j à P = 5, 1 460 j à P = 12 ;
  - à τ 95 % : 1 460 j à P = 5, plus de 4 ans à P = 12, cohérent avec la référence.
- Monte-Carlo (graine 50565, rapports lognormaux σ = 0,3, borne optimiste) :
  - avec 50 fenêtres d'étalonnage et 52 de contrôle à τ 90 %, 26 % des séries réellement sous τ − 5 passent le
    contrôle (« faux A »), et 7,6 % des séries bien étalonnées sont rejetées ;
  - avec 400 fenêtres d'étalonnage, les faux A disparaissent.
- La tolérance ±5 avec environ 50 fenêtres ne distingue pas τ − 6 de τ. C'est une limite connue du critère L00,
  publiée et non modifiée.
- Mutualisation de k séries : avec des séries homogènes, la couverture par série reste à τ. Avec une hétérogénéité
  d'échelle de σ_h = 0,2, 14 à 15 % des séries sont sous τ − 10 à τ 90 %, **quel que soit k**. Mutualiser ne corrige
  pas l'hétérogénéité ; seule la dispersion bloquante de L03 la protège.

ML-45 n'est pas contourné : les historiques courts restent B ou C.

### 3.5 Z1, intermittents et stock minimal déclaré (L06-E)

`src/inventory/scenarios.py` (D-M05-52) :

- la qualification Z1 reste C ;
- si le responsable **déclare** un stock minimal m, un scénario distinct est publié :
  - niveau B `simulation_conditionnelle` ;
  - quantité = max(0, m − position connue), sans lecture de la prévision ;
  - jamais commandable ;
- sans déclaration, ou avec une position inconnue, une unité différente ou une déclaration postérieure à t : C, revue
  humaine, aucune quantité ;
- m = 0 = arrêt décidé par l'humain.

Diagnostic de développement : révision quotidienne, délai 5 j, ventes perdues, année suivant D_q, 20 séries par
profil, 2 tirages dérivés de 50566. Écart entre tirages : 2,5 % sur les unités perdues à la reprise, au plus 7 % sur les petits effectifs (intermittent, m = 1).

| Profil | m = 0 (arrêt Z1 de fait) | m = 2 | m = 5 |
|---|---|---|---|
| Z1 puis reprise (5/j) : unités perdues dans les 30 j de reprise | 2 966 / 3 040 | 2 726 / 2 800 | 2 366 / 2 440 |
| Inactif réel : stock moyen immobilisé par série | 0 | 2 | 5 |
| Intermittent (pièce détachée) : service en quantités | 0 % | 71,5 % | 97,1 % / 98,7 % |
| Faible volume : service en quantités | 0 % | 57,1 % | 95,6 % / 95,2 % |

Lecture :

- Un minimum déclaré ne compense qu'une petite part d'une reprise forte (−20 % d'unités perdues à m = 5). La reprise
  exige une requalification humaine, que Z1 impose déjà.
- Sur un produit réellement inactif, le coût est exactement m unités immobilisées.

Ces chiffres sont des diagnostics, non une validation (L07-L08).

### 3.6 Péremption (L06-H, préparation)

`src/inventory/perishability.py` (D-M05-53) est une vérification préparatoire, sans optimisation revendiquée :

- écoulement premier expiré premier sorti sur la prévision centrale ;
- quantité du lot commandé consommable avant expiration ;
- unités existantes susceptibles d'expirer ;
- durée de vie, dates de lots ou prévision jusqu'à expiration manquantes → `non_verifiable`, jamais « sans risque » ;
- la capacité d'écoulement avant expiration est distinguée de la capacité physique L05 ;
- aucune gestion d'entrepôt.

## 4. Profils non qualifiés (référence M0, après L06)

| Profil | Niveau | Raison principale |
|---|---|---|
| Intermittent, pièces détachées, commandes rares | B ou C | REEL-BIAIS ; scénario sur minimum déclaré possible (B) |
| Faible volume | C ou B | Étalonnage de groupe hétérogène, ou intermittent |
| Censure forte | C | `censure_excessive` |
| Z1, inactif, reprise | C | Z1 et reprise : revue humaine ; scénario sur minimum déclaré possible |
| Historique court | B ou C | ML-45 |
| Saisonnier avec tendance | B | ML-46 |
| Rupture de niveau récente | B | R1b (nouveau) |
| Rupture après qualification | non détectable à la décision | Suivi après décision (L10) |
| Fermeture prolongée puis réouverture | A possible à P = 5, τ 90 % | La fermeture déclarée n'est jamais lue comme vente nulle |

Toute configuration autre que τ 90 %, P = 5 reste sans A dans la référence.

## 5. Évolution exacte A/B/C

- Méthodes de regroupement : aucune adoptée → aucune nouvelle source de A.
- R1b : seul changement de niveau. Il dégrade des A en B pour les ruptures récentes (§3.2) et ne laisse aucun rejeu
  historique modifié (§6).
- G1 : effet nul tant qu'aucun contrôle du mélange n'est fourni.
- L06-A : la qualification ne change pas. Les **propositions** L05 peuvent passer de A à B (capacité plafonnée sur la
  projection) ou à C (`capacite_stockage_depassee`).
- Aucune promotion B→A, aucun contournement de Z1.

## 6. Non-régression

| Contrôle | Résultat |
|---|---|
| Rejeu L04 (données L03, graine 50510) au code L06 | Issues par politique et profil **identiques** à `m05_l04_developpement.json` ; 0 contournement |
| Fuite temporelle | Groupes, R1b, G1, contraintes et coûts : les ventes et lignes postérieures à t ou à la fin d'étalonnage ne changent rien (tests) |
| Ordre des lignes | Groupes indépendants de l'ordre. Un test a révélé une dépendance au dernier chiffre de l'écart-type, corrigée par un tri |
| Isolation des organisations, unités, jours inconnus | Tests L05 conservés ; minimum déclaré et capacité : unité différente → C |
| Priorité des C, aucun B→A, Z1 | Le scénario ne modifie jamais la qualification ; R1b donne B seulement |
| Empreintes | Scénario, péremption, contrôle du mélange : empreintes publiées et reproductibles |
| Artefacts M04 | Aucun fichier de `src/forecasting`, `src/models`, `src/evaluation` ni `docs/module_04` modifié par L06 (`git diff 27f4661 -- …` vide) |

## 7. Conséquences pour le simulateur L07

1. Brancher G1 : le simulateur doit produire, à chaque origine passée, les durées réalisées des commandes reçues et le
   quantile du mélange calculé avant observation. Les commandes ouvertes sont publiées à part (biais optimiste).
2. Mesurer la tolérance ±5 avec environ 50 fenêtres (faux A d'environ 26 % en théorie) sur des politiques
   complètes : service en quantités, ruptures, stock moyen. Ne pas le déduire de la couverture.
3. Évaluer M2 à τ 90 % sous un nouveau protocole pré-enregistré et sur des graines neuves, ou l'abandonner.
4. Simuler la rupture **après** décision (profil non détectable à t) pour dimensionner le suivi L10.
5. Tester les scénarios sur minimum déclaré face aux reprises Z1 réelles de forme différente (paliers, rampes).
6. Utiliser les statuts de faisabilité L06-A : une commande « conforme » mais à capacité non vérifiable ne doit pas
   être comptée comme exécutable.

## 8. Tests et ressources

| Élément | Valeur |
|---|---|
| Tests L06 | `test_m05_l06_feasibility.py` (11), `test_m05_l06_methods.py` (24) |
| Ensemble ciblé au SHA `0c42f95` | `tests/module05` + `test_m04_l00_defects.py` + `test_m04_l02_protocol.py` : **250 réussis**, 0 échec (39 s) |
| Lint | `flake8 src tests --select=E9,F63,F7,F82` : 0 ; `flake8 --max-line-length=120 src/inventory tests/module05 tests/performance/experiment_m05_l06.py` : 0 |
| Calcul local | Environ 13 min sur un budget de 45 : 5 passes principales de 118 à 154 s (50560 deux fois, 50561, 50570, 50571), pic Python 695 Mio, une à la fois ; délais 3 × 12 s ; faisabilité 1 s ; Z1 1 s ; rejeu L04 environ 25 s |
| Garde-fou RAM | 1,5 Gio libre exigé avant chaque passe |
| Suite complète | Par la CI GitHub (6 jobs) au SHA final |
| Recette graphique | Non réalisée (facultative) |

Commandes :

```text
python -X utf8 tests/performance/experiment_m05_l06.py principal --seed 50570 --out …/principal_50570.json
python -X utf8 tests/performance/experiment_m05_l06.py faisabilite | z1 | delais --seed 50575
python -X utf8 -m pytest -o addopts="" -q tests/module05 tests/module04/test_m04_l00_defects.py tests/module04/test_m04_l02_protocol.py
```

Mesures non réalisées, faute de pertinence ou de budget, et déclarées comme telles :

- historiques de 90 à 1 095 jours dans le banc principal : faisabilité analytique et Monte-Carlo seulement ;
- P = 7, 14 et 28 dans le banc principal : faisabilité seulement ;
- délais à τ 95 % sur une seconde graine de vérification.

## 9. Défauts

- **STK-13** (nouveau, P2) : capacité vérifiée le seul jour d'arrivée. Corrigé en L06-A.
- **STK-03** : scénario sur minimum déclaré livré ; `stock_90` existant inchangé (L09).
- **STK-12** : faisabilité mesurée, limite assumée.

Voir `REGISTRE_DEFAUTS_STOCK.md`.

## 10. Verdict

L06 livré dans son périmètre :

- **Améliorations adoptées** :
  - statuts de faisabilité et capacité vérifiée sur la projection (L06-A) ;
  - R1b, changement de régime, en durcissement ;
  - G1, contrôle direct du mélange de délais ;
  - scénario B sur minimum déclaré ;
  - vérification préparatoire de péremption.
- **Méthodes rejetées** : M1, M2, R1.
- **Résultats exploratoires** : M2 à τ 90 %, transmise à L07 sous un nouveau protocole.

Aucun gain de A n'est revendiqué : la référence M0 reste la seule source de A. Rien n'est fusionné ni déployé.
L07 n'est pas commencé.
