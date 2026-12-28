# M05-L03 — Rapport : stocks de sécurité, durée de protection et niveaux de décision

- **Autorisation** : propriétaire, 27/12/2026. Il valide L02 au SHA `47d476d` sous réserve de CI verte, et autorise
  L03 seulement.
- **Prérequis vérifié avant de commencer** : run 52041239255 sur `47d476d`, `success`, 6 tâches sur 6.
- **Branche** : `feature/module-05-inventory-optimization`, PR brouillon #31.

## 1. SHA

| Étape | SHA |
|---|---|
| Départ (L02) | `47d476d` |
| Code, tests, seuils et protocole publiés **avant** la mesure | `3204afd` |
| Mesure, durcissements, rapport | `b0899dc` — CI verte 6/6 (run 52078551256), consignée en L04 |

## 2. Livré

- `src/inventory/protection.py` :
  - durée de protection : révision continue ou périodique, convention du délai déclarée, délai variable mesuré ou
    déclaré, ordre du jour d'arrivée, calendrier de livraison ;
  - fenêtres cumulées disjointes ;
  - étalonnage direct des totaux ;
  - contrôle chronologique ;
  - choix de la portée ;
  - stock de sécurité théorique ;
  - faits d'historique : Z1, reprise, censure, âge.
- `src/inventory/eligibility.py` : niveaux A, B et C, avec un catalogue de motifs (niveau, message, information
  manquante, action) et une empreinte d'audit.
- `position.py` : correction de l'empreinte (D-M05-31). Deux scénarios différents avaient la même empreinte.
- `CONTRAT_PROTECTION.md` : définitions, seuils (§5) et protocole (§7) publiés avant la mesure ; durcissements après
  la mesure (§8).
- `tests/performance/experiment_m05_l03.py` et deux fichiers de résultats :
  - `benchmark/m05_l03_developpement_regle_initiale.json` (règle pré-enregistrée) ;
  - `benchmark/m05_l03_developpement.json` (règle durcie).
- Décisions D-M05-26 à 31 et registre STK mis à jour.

Ce lot ne contient aucune quantité à commander, aucune politique, aucune route et aucune interface. Le `stock_90`
existant n'est pas modifié.

## 3. Seuils

Les seuils sont fixés avant la mesure (commit `3204afd`) et détaillés dans `CONTRAT_PROTECTION.md` §5 :

| Seuil | Valeur |
|---|---|
| Tolérance de couverture | ±5 points |
| Effectif minimal | n_min(τ) = ⌈5 / (1 − τ)⌉ fenêtres disjointes, et 2 origines |
| Groupe | au moins 5 séries ; aucune série au-delà de 50 % des fenêtres |
| Fraîcheur du relevé | 1 jour |
| Censure | plus de 5 % des jours : C ; entre 0 et 5 % : B |
| Historique court | moins de 182 jours : B ; « insuffisant » (M04) : C |
| Z1 et reprise | 56 jours : C |
| Distributions discrètes | critère C5-D |
| Délais mesurés | au moins 10 lignes reçues |

**Aucun seuil n'a été assoupli après la mesure.** Deux règles ont été **durcies** (D-M05-28) ; voir le §4 pour le
constat qui les motive.

## 4. Résultats de développement

**Conditions :**
- 9 profils générés × 30 séries, 3 ans quotidiens ;
- graines de développement 50510 et 50511 ;
- prévision simple de développement, émise à chaque origine avec le passé seulement ; ce n'est **pas** le modèle M04 ;
- étalonnage avant le 10/12/2025, contrôle sur l'année suivante, décision le 10/12/2026 ;
- 514 332 lignes de prévision ;
- durée : 42,4 s pour la règle initiale, 21,6 s pour la règle durcie ; un seul processus.

### 4.1 Couverture de contrôle par groupe M04

La couverture est inclusive. La largeur relative vaut (quantile − prévision) / prévision.

| τ, P | Groupe | n fenêtres | Couverture | Largeur | Séries < τ − 10 pts (attendu / limite) | Verdict durci |
|---|---|---|---|---|---|---|
| 90 %, 5 | intermittent | 2 337 | 90,8 % | 1,27 | 0 / 60 (1,7 / 4,3) | qualifié |
| 90 %, 5 | régulier | 8 521 | 90,6 % | 0,26 | 31 / 180 (3,0 / 6,4) | **hétérogène** |
| 90 %, 12 | intermittent | 1 213 | 91,6 % | 1,03 | 3 / 60 (4,5 / 8,6) | qualifié |
| 90 %, 12 | régulier | 4 284 | 90,2 % | 0,20 | 28 / 180 (9,0 / 14,9) | **hétérogène** |
| 95 %, 5 | intermittent | 2 337 | 95,9 % | 2,36 | 2 / 60 (0,7 / 2,5) | qualifié |
| 95 %, 5 | régulier | 8 521 | 95,0 % | 0,40 | 30 / 180 (0,9 / 2,8) | **hétérogène** |
| 95 %, 12 | intermittent | 1 213 | 95,7 % | 1,49 | 6 / 60 (3,5 / 7,1) | qualifié |
| 95 %, 12 | régulier | 4 284 | 95,1 % | 0,33 | 28 / 180 (6,8 / 11,9) | **hétérogène** |

Le **global** est hétérogène dans les quatre cas.

**Portée série :**
- à 90 % pour `P` = 5, 139 séries sur 229 ont une table propre qualifiée ;
- à `P` = 12, ou à 95 %, aucune : l'effectif par série reste sous n_min(τ), soit moins de 50 ou de 100 fenêtres
  disjointes.

### 4.2 Diagnostic : couverture de chaque profil généré sous le quantile de son groupe (τ = 95 %, P = 12)

Ce diagnostic n'est possible qu'en synthétique : le profil généré est inconnu en réalité.

| Profil généré | Classe M04 | Couverture |
|---|---|---|
| régulier | régulier | 100 % |
| corrélé (chocs hebdomadaires) | régulier | **80,4 %** |
| saisonnier | régulier | 98,5 % |
| saisonnier avec tendance | régulier | 99,6 % |
| censure forte | régulier | 100 % |
| Z1 et reprise | régulier | 93,2 % |
| faible volume | intermittent | 98,3 % |
| commandes rares | intermittent | 91,0 % |

La classe de demande M04 ne suffit pas à former un groupe homogène. La corrélation entre les jours d'une semaine
n'apparaît pas dans la classification Syntetos-Boylan. La règle initiale donnait pourtant le niveau A aux 30 séries
corrélées.

### 4.3 Référence : somme des quantiles journaliers (`P` = 12, groupe « régulier »)

Ce n'est jamais une méthode du moteur.

| τ | Profil | Somme journalière : couverture / largeur | Direct du groupe : couverture / largeur |
|---|---|---|---|
| 90 % | régulier | 100 % / 0,50 | 99,2 % / 0,20 |
| 90 % | corrélé | 87,7 % / 0,50 | 72,8 % / 0,20 |
| 95 % | régulier | 100 % / 0,73 | 100 % / 0,33 |
| 95 % | corrélé | 92,4 % / 0,73 | 80,4 % / 0,33 |

**Lecture :**
- la somme des quantiles journaliers est 2,2 à 2,5 fois plus large, et sur-protège les séries indépendantes ;
- elle reste sous la cible pour les séries corrélées.

Aucune des deux ne convient à un groupe hétérogène.

### 4.4 Délai variable mesuré (`P` de 10 à 14, quantile du mélange)

| τ = 95 % | Règle initiale | Règle durcie |
|---|---|---|
| régulier, saisonnier, saisonnier avec tendance | 99,6 %, 97,9 %, 98,5 % | sans quantile (groupe hétérogène) |
| corrélé | 82,6 % | sans quantile |
| faible volume | 97,2 % | 97,7 % |
| commandes rares | 85,5 % | 85,5 % : le motif B `melange_delais_non_controle` est ajouté |

### 4.5 Exclusions publiées (`P` = 12)

- 1 608 fenêtres censurées ;
- 17 287 fenêtres retirées pour chevauchement ;
- au contrôle, 497 fenêtres à prévision nulle, dont 95 avec des ventes (reprises).

Aucune série n'est exclue en silence : chaque série reçoit un niveau.

### 4.6 Niveaux A, B et C à la décision (τ = 95 %, P = 12, données opérationnelles standard)

| Règle | A | B | C |
|---|---|---|---|
| initiale (pré-enregistrée) | 73 | 119 | 78 |
| **durcie (D-M05-28)** | **0** | **38** | **232** |

Par profil, avec la règle durcie :

| Profil | A / B / C | Motif principal |
|---|---|---|
| régulier, corrélé, saisonnier, saisonnier avec tendance | 0 / 0 / 30 chacun | `etalonnage_heterogene` |
| historique court | 0 / 0 / 30 | `etalonnage_heterogene` (global seul, hétérogène) |
| faible volume | 0 / 30 / 0 | `profil_intermittent_REEL_BIAIS` |
| commandes rares | 0 / 8 / 22 | Z1 9, reprise 9, prévision nulle 4, REEL-BIAIS 8 |
| Z1 et reprise | 0 / 0 / 30 | Z1 15, reprise 15 |
| censure forte | 0 / 0 / 30 | `censure_excessive` 26, `etalonnage_heterogene` 4 |

À τ = 90 % : 0 A, 38 B, 232 C avec la règle durcie, et 0 A, 192 B, 78 C avec la règle initiale.

## 5. Tests

Exécution locale dans le worktree QA, avec le venv unique :

```
python -X utf8 -m pytest -o addopts="" -q tests/module05/test_m05_l03_protection.py      → 34 passed
python -X utf8 -m pytest -o addopts="" -q tests/module05                                   → 101 passed
python -m flake8 --max-line-length 120 src/inventory tests/module05 tests/performance/experiment_m05_l03.py → 0
python -m flake8 src tests --count --select=E9,F63,F7,F82                                  → 0
```

Ces tests couvrent :
- délai fixe, variable et en jours de livraison ;
- révision continue et périodique ;
- quantile cumulé direct (jamais une somme) ;
- jours fermés et jours inconnus ;
- censure ; prévision nulle ;
- effectif insuffisant ; groupes trop petits ou dominés ;
- absence de fuite (fenêtres postérieures ignorées, observations futures modifiées sans effet) ;
- critère discret ;
- dispersion bloquante ;
- Z1, reprise, historique court ou insuffisant ;
- ML-46, REEL-BIAIS ;
- unités incompatibles ; absence de données d'inventaire ;
- priorité des motifs C ;
- un B jamais devenu A ;
- empreinte qui lie les données, la prévision, les paramètres, les seuils et les hypothèses ;
- reproductibilité (graine 50512).

La suite complète est laissée à la CI.

Ressources :
- environ 1 min de mesure et quelques minutes de tests ;
- aucun Docker, aucune installation, aucun entraînement M04 ;
- aucune donnée réelle, privée ou finale ;
- aucun processus laissé actif.

## 6. Défauts

| Défaut | État après L03 |
|---|---|
| STK-02 (table commune) | **traité dans le nouveau moteur** : portées série puis profil homogène, global en B au mieux, dispersion bloquante. **Ouvert pour l'existant** : `stock_90` reste affiché jusqu'à L09 |
| STK-03 (Z1) | **traité dans le nouveau moteur** : Z1, reprise et prévision nulle = C, avec une action. **Ouvert** : stock minimal déclaré et simulé (L06), existant (L09) |
| STK-04 (censure) | **traité dans le nouveau moteur** : exclusions comptées, seuil de 5 %. **Ouvert** : estimation de la demande non censurée (L07-L08), existant |
| STK-08 (7 jours) | **traité dans le nouveau moteur** : durée L ou R + L, jamais 7 d'office. **Ouvert** : quantités (L04), existant |
| STK-01, 07 | inchangés depuis L02 (politiques en L04-L05) |
| STK-05, 06, 09, 10 | confinés (L01), non résolus |

**Aucun défaut n'est déclaré entièrement résolu.** Le nouveau moteur n'est branché ni à l'interface ni à l'API (L09).

## 7. Profils en abstention et limites

**Profils en abstention** (C) sur le développement :
- tous les profils du groupe M04 « régulier » (régulier, corrélé, saisonnier, saisonnier avec tendance), faute de
  groupe homogène ;
- historique court ;
- Z1 et reprise ;
- censure forte ;
- la plupart des commandes rares.

Les profils intermittents étalonnés sont en **B**.

**Limites :**
- La classe de demande M04 est un critère d'homogénéité insuffisant. Des groupes plus fins, ou un étalonnage par
  série sur des historiques plus longs, relèvent de L06. C'est ce qui pourra rouvrir le niveau A.
- La sur-protection par série n'est pas bloquante. Elle est publiée.
- Le mélange de délais n'a pas de contrôle propre : motif B.
- La prévision de développement n'est pas celle de M04. Aucun résultat n'est transposé à M04, dont le verdict
  scientifique négatif reste inchangé (L11 7/9, ML-45, ML-46, REEL-BIAIS, REEL-Z1).
- Le taux de service obtenu et la satisfaction des quantités ne sont pas mesurés (L07-L08).

## 8. Verdict

**GO technique pour L04**, sous réserve de la CI verte sur le SHA final et avec la réserve suivante : **aucun niveau A
n'est obtenu sur le développement**.

En L04, les politiques seront donc reproduites sur des cas d'école, et leurs quantités resteront conditionnelles (B)
tant qu'aucun étalonnage homogène n'est qualifié.

L04 n'est pas commencé. Rien n'est fusionné ni déployé.

**Résultat CI (consigné en L04)** : `b0899dc`, run 52078551256, 6/6 réussis (GitGuardian, test Linux 3.11, windows-import-worker 3.11 et 3.14, windows-qa-script, windows-training). L03 validé par le propriétaire au SHA `b0899dc`.
