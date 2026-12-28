# M05-L06 — Protocole pré-enregistré : robustesse statistique et profils difficiles

Rédigé et commité **avant toute nouvelle mesure** (27/12/2026). Toute méthode modifiée après consultation d'un
résultat est marquée **exploratoire** et n'est jugée que sur les graines de vérification indépendantes. Aucun
résultat défavorable n'est réinterprété.

## 1. Références historiques conservées (non rejouées comme preuves)

| Configuration (développement L03, graine 50510) | Niveaux A |
|---|---|
| P = 5, τ = 90 % | 69 A sur 270 |
| P = 5, τ = 95 % | 0 A |
| P = 12, τ = 90 % et 95 % | 0 A |

Faisabilité : une table propre à P = 12 et τ = 95 % demande environ quatre ans de fenêtres hebdomadaires disjointes
**par bloc** de 100 fenêtres, soit environ huit ans pour deux blocs successifs.

Fait établi en préparant ce protocole (lecture du code L03, sans mesure) : le **contrôle** d'une table propre exige
aussi n_min(τ) fenêtres (verdict `non_mesurable` sinon). À P = 5, avec environ 52 fenêtres de contrôle par an, une
table propre n'est mesurable qu'à τ = 90 % (n_min = 50), jamais à 95 % (n_min = 100). Cela explique la répartition
ci-dessus.

Le verdict M04 et les protections ML-45, ML-46, REEL-BIAIS et REEL-Z1 restent inchangés. Aucun modèle M04 n'est
modifié ni réentraîné.

## 2. Graines

| Usage | Graines |
|---|---|
| Ajustement et exploration | 50560, 50561 |
| Vérification indépendante | 50570, 50571, exécutées **une seule fois**, après avoir figé les méthodes |
| Monte-Carlo de faisabilité (L06-D) | 50565 |
| Scénarios Z1 et stock minimal (L06-E) | 50566 |
| Délais variables (L06-G) | 50567 (ajustement), 50575 (vérification) |

Toutes ces graines appartiennent à la plage de développement 50501-50599 et n'ont jamais été utilisées : L00-L05 ont
utilisé 50501-50503, 50510-50512, 50540 et 50550.

Sont interdits :
- les graines de sélection 52001-52020 et les graines finales 95001-95010 de M05 ;
- les graines M04 91001-91005 et 33201 ;
- L15 et les parties finales réelles de M04.

## 3. Données synthétiques et blocs chronologiques

Le générateur `tests/performance/experiment_m05_l06.py` produit 16 profils de 20 séries sur 1 460 jours se terminant
à T − 1. La prévision de développement est celle de L03 : moyenne des 28 derniers jours observés × facteurs de jour de
semaine, sans fuite, émise chaque semaine, horizon 21 jours.

Les profils générés servent **uniquement à l'évaluation**. Aucune méthode ne lit l'étiquette du générateur.

| Bloc | Période | Rôle |
|---|---|---|
| Étalonnage | origines et fins de fenêtre < T − 730 | tables de rapports, caractéristiques de regroupement |
| Contrôle (qualification) | origine ≥ T − 730, fin < D_q = T − 365 | verdicts L03, niveaux A/B/C à D_q |
| Vérification indépendante | origine ≥ D_q, fin < T | couverture réelle des séries A, jamais lue pour qualifier |

Profils générés :

| Famille | Profils |
|---|---|
| Repris de L03 | régulier, corrélé (chocs hebdomadaires), saisonnier, saisonnier avec tendance, faible volume, commandes rares, censure forte, historique court (150 j avant D_q) |
| Nouveaux | croissance durable, baisse durable, rupture de niveau avant D_q (×2, 6 semaines avant), rupture de niveau après D_q (×2, dans la vérification), promotions exceptionnelles inconnues de la prévision, fermeture prolongée puis réouverture, intermittent de type pièce détachée, Z1 avec reprise dans la vérification, inactif réel (arrêt définitif) |

Les jours fermés et en rupture sont censurés : les fenêtres qui les contiennent sont exclues. Une fermeture n'est
jamais une vente nulle.

## 4. Hypothèses et méthodes candidates (L06-C)

**H1.** La classe de demande M04 mélange des séries de comportements différents. Des groupes fondés sur des
caractéristiques mesurées **avant le contrôle** donnent des quantiles de groupe fiables par série, ce que le groupe M04
ne fait pas.

| Méthode | Description |
|---|---|
| M0 — référence L03 | groupes = classe de demande M04 à la fin de l'étalonnage ; portée série → groupe → global, inchangée |
| M1 — groupes homogènes explicables | groupe = type de Syntetos-Boylan × classe de dispersion des écarts cumulés (définitions ci-dessous) ; même moteur L03 (`calibrate`, `control`, `select_scope`) |
| M2 — mutualisation partielle | quantile de chaque série rétréci vers celui de son groupe M1 (formule ci-dessous) ; qualification au niveau du groupe M1 |

**Définitions de M1** (calculées sur l'étalonnage seulement) :
- type de Syntetos-Boylan, calculé sur les jours observés hors rupture et hors fermeture :
  - ADI = nombre de jours / nombre de jours avec vente ;
  - CV² des tailles non nulles ;
  - classes : lisse (ADI ≤ 1,32, CV² ≤ 0,49), erratique (ADI ≤ 1,32, CV² > 0,49), intermittent (ADI > 1,32,
    CV² ≤ 0,49), grumeleux (ADI > 1,32, CV² > 0,49) ;
- dispersion : coefficient de variation des rapports cumulés réel / prévu de la série, sur les fenêtres disjointes de
  durée P de l'étalonnage. Classes : < 0,20 ; 0,20 à 0,40 ; 0,40 à 0,80 ; ≥ 0,80 ; « indéterminée » si moins de
  10 fenêtres.

Ces bornes sont fixées ici, avant mesure. Un groupe de moins de 5 séries n'a pas de table : la règle L03 s'applique
(portée globale, donc B au mieux).

**Définition de M2** :

```text
q_s = (n_s · q̂_s + n0 · q̂_g) / (n_s + n0)
```

- q̂_s : statistique d'ordre prudente de la série ; si n_s < 10, q_s = q̂_g ;
- q̂_g : quantile du groupe M1 ;
- n0 = n_min(τ) ;
- **qualification du groupe** : couverture de contrôle des q_s dans la tolérance de ±5 points, critère discret, groupe
  d'au moins 5 séries, aucune série au-delà de 50 % des fenêtres, dispersion par série bloquante (règle binomiale
  D-M05-28).

## 5. Autres hypothèses

**H2 (L06-D, faisabilité).** Pour un historique donné, l'effectif de fenêtres disjointes limite la qualification
individuelle. La mutualisation de k séries homogènes multiplie l'effectif sans fenêtres chevauchantes.

Mesures, analytiques et Monte-Carlo, sans le moteur :
- historiques : 90, 180, 365, 730, 1 095 et 1 460 jours ;
- durées : P = 5, 7, 12, 14 et 28 ;
- niveaux : τ = 90 % et 95 % ;
- quantités mesurées : fenêtres disjointes par bloc ; part des historiques où n_min est atteint dans un bloc puis dans
  deux ; erreur de couverture réelle du quantile estimé ; probabilité qu'une série bien étalonnée échoue au contrôle ;
  probabilité qu'une série mal étalonnée (couverture réelle τ − 10 points) le réussisse, c'est-à-dire un **faux A**.

Les fenêtres chevauchantes ne sont jamais comptées comme indépendantes.

**H3 (L06-E, Z1 et intermittents).** Arrêter le réapprovisionnement sur une prévision Z1 fait manquer des ventes à la
reprise. Un stock minimal **déclaré** par le responsable limite ces ventes manquées, au prix d'un excédent sur les
produits réellement inactifs.

Diagnostic de simulation : stock minimal m ∈ {0, 1, 2, 5}, délai 5 j, révision quotidienne. Mesures : unités non
satisfaites à la reprise, excédent moyen, fréquence des jours sous-couverts, stabilité entre deux tirages.

Le scénario est publié en **B** (simulation conditionnelle sur déclaration). La qualification de la série reste **C**,
et aucune quantité tirée de la prévision n'est publiée en C.

**H4 (L06-F, changement de régime).** Un changement de niveau récent rend l'étalonnage historique non représentatif.

Règle R1, pré-enregistrée comme durcissement seulement, calculée à la décision avec le passé :
- m28 = moyenne des 28 derniers jours observés ; mb = moyenne des jours observés de [D − 364, D − 28) ;
- alerte si m28 / mb ∉ [2/3 ; 3/2] **et** |m28 − mb| / √(mb / 28) > 3 (bruit de Poisson) ;
- mb = 0 avec m28 > 0 : alerte ; moins de 56 jours observés : non évaluable (sans alerte).

Une alerte donne le motif B `changement_de_regime_recent`.

**H5 (L06-G, délais variables).** Un mélange de délais peut être qualifié directement si le contrôle compare la
consommation cumulée sur la durée **réalisée** au quantile du mélange calculé avant l'observation.

Scénarios de délai :
- constant (5 j) ;
- faiblement variable (4 à 6 j) ;
- fortement variable (3 à 10 j) ;
- retards exceptionnels (5 j, ou 15 j avec une probabilité de 0,1) ;
- dépendant de la demande (+4 j quand le choc hebdomadaire de la série corrélée dépasse sa médiane).

Le biais d'exclusion des commandes non reçues est mesuré : délais terminés seulement, comparés aux délais vrais.

Règle G1 : le mélange est qualifié si la couverture de contrôle par durée réalisée est dans la tolérance de ±5 points,
avec n ≥ n_min(τ) et le critère discret. Une durée bien qualifiée isolément ne qualifie jamais le mélange.

**H6 (L06-H, périssables).** Conditions de décision seulement, sans mesure de performance :
- quantité consommable avant expiration ;
- stock susceptible d'expirer ;
- capacité d'écoulement distincte de la capacité physique ;
- information manquante = non vérifiable.

## 6. Critères d'adoption et de rejet (fixés ici)

### Méthode de regroupement M1 ou M2 (comparée à M0, à population identique)

Évaluées sur les **graines de vérification** 50570 et 50571, pour P ∈ {5, 12} et τ ∈ {90 %, 95 %} :

| Critère | Condition |
|---|---|
| C1 | couverture de vérification de l'ensemble des séries A ≥ τ − 5 points |
| C2 | pour chaque profil généré comptant au moins 5 séries A : couverture de vérification ≥ τ − 5 points |
| C3 | nombre de séries A sous τ − 10 points en vérification ≤ attendu binomial + 2 écarts-types (règle D-M05-28, avec l'effectif de vérification de chaque série) |
| C4 | les séries **nouvellement A** (A pour la méthode, B ou C pour M0) satisfont C1 et C2 à elles seules |
| C5 | aucun motif de qualification contourné : la méthode ne change que la table de protection, et tous les motifs C de M0 non liés à l'étalonnage restent présents |
| C6 | C1 à C5 vrais sur les deux graines de vérification, dans chaque configuration où la méthode produit au moins 5 séries A |

Une méthode est **adoptée** si C1 à C6 sont satisfaits. Elle est **rejetée** sinon, et le résultat est publié tel
quel. Une méthode qui augmente le nombre de A en dégradant leur fiabilité échoue à C1, C2, C3 ou C4.

Il n'y a aucun objectif de pourcentage de niveau A. La tolérance de ±5 points reste la référence. Toute statistique
complémentaire est publiée séparément.

### Règle R1

Adoptée, comme durcissement, si sur les graines de vérification :
- elle alerte sur au moins 80 % des séries « rupture de niveau avant D_q » ;
- elle alerte sur au plus 5 % des séries des profils stables (régulier, corrélé, saisonnier, faible volume, commandes
  rares, intermittent).

Sinon, elle est rejetée.

### Règle G1

Adoptée, ce qui retire le motif B `melange_delais_non_controle` pour un mélange qualifié, si, sur la graine de
vérification 50575 :
- chaque scénario qualifié au contrôle a une couverture de vérification ≥ τ − 5 points ;
- aucun scénario qualifié n'a de dépendance non mesurée (le scénario dépendant de la demande est évalué séparément).

Sinon, le motif B est conservé.

## 7. Non-régression (tests)

Les tests couvrent :
- l'absence de fuite et un futur modifié sans effet ;
- l'indépendance de l'ordre des lignes ; la reproductibilité ; l'isolation des organisations ;
- les unités ; les jours inconnus ; la priorité des C ; aucun B promu en A ; Z1 non contournable ;
- les empreintes ; le refus des entrées incohérentes ;
- l'absence de modification des artefacts M04 (les fichiers `src/models`, `src/forecasting` et `docs/module_04`
  restent intacts).

Une méthode adoptée n'entre dans `src/` qu'avec ses tests.

## 8. Ressources

| Ressource | Règle |
|---|---|
| Calcul local | 45 minutes au plus |
| Traitements lourds | un seul à la fois, un processus par graine ou par sous-commande |
| Mémoire | arrêt si moins de 1,5 Go de RAM libre avant un lancement ; protections mémoire jamais réduites |
| Environnement | venv unique, aucun Docker, aucune dépendance nouvelle, aucun entraînement M04 |

Ordre, du plus informatif au moins informatif : L06-D (faisabilité, peu coûteux), L06-C/F (expérience principale),
L06-G, puis L06-E. Une mesure non réalisée faute de budget est déclarée comme telle.

## 9. L06-A — revue ciblée de L05 (avant les expériences)

Situations revues :
- capacité inconnue avec une quantité commandable ;
- calendrier fournisseur inconnu ou incomplet ;
- commande tardive provoquant un surstock ;
- quantité sous le plafond fournisseur mais au-delà de la capacité réellement disponible ;
- contraintes et coûts modifiés après la décision.

Toute incohérence démontrée reçoit son test de reproduction **avant** la correction.

Statuts publiés séparément :
- conformité aux contraintes connues ;
- faisabilité logistique démontrée ;
- faisabilité non vérifiable ;
- décision humaine nécessaire.

## 10. Addendum avant vérification (27/12/2026, commité avant toute exécution des graines 50570, 50571, 50575)

Rédigé après les seules graines d'ajustement 50560 et 50561 (principal) et 50567 (délais). Résultats d'ajustement
conservés dans `docs/module_05/benchmark/l06/` ; ils ne servent jamais de preuve d'adoption.

1. **Départage M1 / M2.** Le protocole ne départageait pas deux méthodes qui satisfont toutes deux C1 à C6. Règle
   fixée ici, avant vérification :
   - si M1 satisfait C1 à C6, M1 est retenue (moteur L03 inchangé, une table par groupe, explication directe) ;
   - M2, même si elle satisfait aussi les critères, est publiée « satisfait les critères, non adoptée » et transmise
     à L07 pour comparaison ;
   - M2 n'est adoptée que si M1 échoue et que M2 satisfait C1 à C6.
2. **M1 en code produit.** M1 est implémentée dans `src/inventory/grouping.py`. L'expérience appelle ce code (groupes
   identiques à la version de l'ajustement, contrôlé sur 50560). Le tri des rapports avant l'écart-type supprime une
   dépendance de l'ordre des lignes au dernier chiffre.
3. **R1b, exploratoire.** Conçue après lecture de R1 sur 50560 et 50561 :
   - constat d'ajustement : 15 % de fausses alertes de R1 sur les profils stables, dont 14 sur 20 en « commandes
     rares » ;
   - définition de R1b : même rapport m28 / mb et mêmes bornes [2/3 ; 3/2], mais l'écart est rapporté à l'écart-type
     des moyennes de 28 jours de la série sur [D − 364, D − 28), au lieu du bruit de Poisson ;
   - au moins 6 blocs d'au moins 14 jours observés, sinon la règle est non évaluable ;
   - R1b est jugée sur les graines de vérification avec les critères de R1 (détection ≥ 80 %, fausses alertes
     ≤ 5 %) et reste marquée exploratoire.

   R1, pré-enregistrée, est jugée telle quelle.
4. **Délais (plan d'expérience corrigé).** Les tables du mélange étaient étalonnées sur les séries régulières et
   corrélées confondues : surcouverture artificielle de 1,0. Elles sont désormais étalonnées par famille. Le biais
   des commandes non reçues est mesuré sur les 12 dernières commandes de 4 000 dates de décision. La règle G1 est
   inchangée.
5. **Z1.** Les deux tirages sont dérivés de la graine 50566 (`SeedSequence(50566).spawn(2)`). Ce diagnostic de
   développement n'est pas une validation.
6. **L06-A.** Défauts démontrés par des tests écrits avant correction :
   - capacité vérifiée seulement le jour d'arrivée ;
   - capacité déjà dépassée par les réceptions prévues, publiée en A ;
   - absence de statut de faisabilité ;
   - calendrier fournisseur absent non signalé.

   Corrections : D-M05-48.
