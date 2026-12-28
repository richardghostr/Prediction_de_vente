# M05-L04 — Rapport : politiques de réapprovisionnement

- **Autorisation** : propriétaire, 27/12/2026. Il valide L03 au SHA `b0899dc` (CI verte 6/6, run 52078551256,
  consignée dans `RAPPORT_L03.md`) et autorise L04 sur la PR #31. Le constat « 0 niveau A » est maintenu ; aucun
  seuil ne doit être assoupli.
- **Branche** : `feature/module-05-inventory-optimization`, PR brouillon #31. Rien n'est fusionné ni déployé.
- **Données** : synthétiques seulement (graines de développement 50540 pour les tests ; 50510 pour le rejeu des
  données L03). Aucune donnée privée ou réelle, aucun jeu final M04 ou M05.

## 1. SHA

| Étape | SHA |
|---|---|
| Départ (L03) | `b0899dc` |
| Code, tests, contrat, rejeu, rapport | `48bbe7c` — CI verte 6/6 (run 52093508427), consignée en L05 |

## 2. Livré

- `src/inventory/policies/` :
  - `base.py` : admissibilité de la qualification, positions, risque avant réception, assemblage, explication ;
  - `rules.py` : couverture en jours, (s, Q), (s, S), (R, S) ;
  - `__init__.py` : `evaluate(politique, entrées, paramètres)`.
- Intégration L03 (D-M05-38) :
  - `protection_period` publie `arrivals` ;
  - le catalogue central reçoit 10 motifs C, placés après les motifs existants, sans effet sur les empreintes L03.
- `docs/module_05/CONTRAT_POLITIQUES.md` : entrées, admissibilité, positions, sémantique de chaque politique, issues,
  risque, publication.
- `tests/module05/test_m05_l04_policies.py` : 32 tests, valeurs calculées à la main.
- `tests/performance/experiment_m05_l04.py` et `docs/module_05/benchmark/m05_l04_developpement.json` : rejeu des
  données de développement L03 dans les quatre politiques.
- Décisions D-M05-32 à 39. Registre STK mis à jour.

## 3. Exactitude mathématique des politiques (cas d'école)

Fixture commune : décision le 10/12, consommation prévue 3 u/jour, physique 20 et disponible 18 (2 u réservées),
délai 5 j calendaires.

| Cas | Calcul à la main | Résultat testé |
|---|---|---|
| (s, Q), s = 15 × 1,4 = 21 > 18 | commander Q = 24 | 24, déclenché |
| (s, Q), s = 18 = position | déclenché (≤) | 24 |
| (s, Q), s = 15 < 18 | rien | 0, « aucune commande nécessaire » |
| (s, Q), Q = 2 | 18 + 2 ≤ 21 | 2 (jamais 2 × Q), avertissement |
| (s, S), s = 21, écart 10 | S = 31 ; 31 − 18 | 13 (et non 31) |
| (s, S), niveau max 40 | 40 − 18 | 22 |
| (s, S), s = 15, S = 25 | non déclenché | 0, même si S > position |
| (R, S), R = 7, P = 12, S = 36 × 1,25 = 45 | 45 − 18 | 27 |
| (R, S), disponible 45 | cible atteinte | 0 |
| (R, S), ancre 04/12 | pas une date de révision | aucune quantité, prochaine le 11/12 |
| Couverture 10 j, fermé les 12 et 13/12 | 8 × 3 = 24 ; 24 − 18 | 6 |
| Couverture 7 j | 5 × 3 = 15 ≤ 18 | 0 |
| Retard malgré une position positive : disponible 6, 30 attendus le 14/12 | position 36 > 21 ; manque 3 le 12 et 3 le 13 | aucune commande, rupture avant réception signalée (6 u, 12/12) |
| Réception au-delà de la fenêtre : 30 attendus le 20/12 | (s, Q) fenêtre 5 j : position 18 (globale 48) ; (R, S) fenêtre 12 j : 48 ≥ 45 | 24 avec avertissement ; 0 |
| Commande partielle (20, 8 reçus), ligne annulée, réservations | 18 + 12 + 0 | position 30, réservé 2 |
| Reste inconnu (borne haute 20) | position 18 … 38 | quantité `None`, bornes [0 ; 13] en (s, S), [0 ; 24] en (s, Q), [0 ; 12] en couverture |
| Délais 3 ou 5 j (scénarios) | {9 ; 12,6 ; 15 ; 21}, quantile 95 % = 21 | s = 21, B, deux dates de réception |

Admissibilité testée :
- qualification absente, d'une autre série, d'une autre date, d'une autre durée ou d'un autre niveau ;
- qualification incohérente (autre projection, autre qualification), altérée (niveau forcé à A, protection
  modifiée), périmée (autres seuils) ;
- R différent de la période qualifiée ;
- révision incompatible avec la politique ; paramètres invalides ; unités incompatibles.

Tous ces cas donnent C, sans seuil, sans cible et sans quantité.

Reproductibilité et absence de fuite :
- mêmes entrées, même résultat et mêmes empreintes ;
- une prévision émise après t, un relevé et une commande connus après t ne changent ni la position, ni le seuil, ni
  la quantité ;
- JSON strict ;
- aucune lecture de `stock_90`, aucun import du service web, aucune écriture (contrôle sur le code).

## 4. Respect des niveaux A/B/C

- **Scénarios L03 rejoués** dans les quatre politiques : 12 situations B ou C de L03 (censure partielle ou excessive,
  historique court ou insuffisant, ML-46, intermittent, sporadique, commandes ouvertes inconnues, horizon non évalué,
  relevé ancien, stock inconnu, consommation inconnue). Le niveau de la politique est toujours celui de la
  qualification. Un C ne publie aucune quantité ; un B publie ses hypothèses.
- Z1 et reprise : C, avec un motif principal, l'information manquante et l'action attendue.
- Historique court sans quantile : C pour toutes les politiques, y compris la couverture, qui n'utilise pas le
  quantile.
- Stock déclaré : B, quantité conditionnelle. La même qualification forcée en A est refusée (`qualification_alteree`).

**Contrôle positif A** (`test_positive_control_genuinely_admissible_at_level_a`) :
- 8 séries Poisson indépendantes (moyenne 8, 160 semaines, graine 50540), prévision = moyenne des 28 derniers jours ;
- étalonnage, contrôle, portée, profil M04 et historique réels L03, sans aucune table fabriquée ;
- résultat : **7 séries sur 8 obtiennent A** par leur table propre, et (s, S) publie une quantité candidate vérifiée
  par recalcul ;
- P0, tirée de la même loi, a une table propre couverte à **80,4 % sur 51 fenêtres** : C (`couverture_insuffisante`),
  bien que son profil soit qualifié (91,4 %). La règle L03 est appliquée sans assouplissement. C'est un constat sur
  la faisabilité du contrôle par série (§7).

## 5. Couverture A/B/C sur le développement (rejeu des données L03)

Données de développement L03 (graine 50510, 270 séries, 9 profils générés), mêmes seuils (empreinte `636718c50f56b95a`).

Paramètres déclarés identiques pour toutes les séries :
- (s, Q) et (s, S) : révision continue, délai 5 j (P = 5) ; Q et l'écart S − s valent 7 jours de prévision
  centrale ;
- (R, S) : R = 7, délai 5 (P = 12) ;
- couverture : 12 jours.

Commande : `python -X utf8 tests/performance/experiment_m05_l04.py --out docs/module_05/benchmark/m05_l04_developpement.json`
(24,4 s).

| τ | Politique | A | B (commande / rien) | C |
|---|---|---|---|---|
| 90 % | (s, Q), (s, S) (P = 5) | **69** | 51 / 27 | 123 |
| 90 % | (R, S) (P = 12) | 0 | 31 / 7 | 232 |
| 90 % | couverture (qualification P = 12) | 0 | 8 / 30 | 232 |
| 95 % | (s, Q), (s, S) (P = 5) | 0 | 16 / 22 | 232 |
| 95 % | (R, S) (P = 12) | 0 | 34 / 4 | 232 |
| 95 % | couverture | 0 | 8 / 30 | 232 |

**Contournements** (niveau meilleur que la qualification, ou quantité publiée en C) : **0** sur 2 160 calculs.

**Le constat L03 de 0 A est maintenu** pour la configuration mesurée en L03 (P = 12, τ = 90 et 95 %) : (R, S) et
couverture y restent sans A.

**Constat nouveau, non provoqué par un changement de seuil.** À τ = 90 % et P = 5, configuration pour laquelle L03
n'avait pas publié de répartition A/B/C, 69 séries sont A :

| Profil généré | Séries A |
|---|---|
| régulier | 28 |
| corrélé | 29 |
| saisonnier | 8 |
| saisonnier avec tendance | 4 |

Elles le sont par leur **table propre**, contrôlée sur environ 51 fenêtres. L03 avait déjà publié 139 séries sur 229
qualifiées à leur portée propre dans cette configuration.

Lecture prudente :
- ces A sont des **candidats**, pas une validation ;
- les données sont celles de L03 : ce n'est pas une preuve indépendante ;
- le contrôle par série sur 51 fenêtres est bruité dans les deux sens. Une série bien étalonnée tombe sous la
  tolérance dans environ 13 % des cas (calcul binomial, §7), et une série mal étalonnée peut passer ;
- le profil corrélé, défaillant sous le quantile de groupe (80,4 %), est ici qualifié série par série. Seule la
  simulation L07 sur de nouvelles graines dira si c'est fiable.

## 6. Limites opérationnelles

- Quantités **théoriques** : aucun minimum, multiple, conditionnement, plafond ni coût (L05). Le champ
  `supplier_constraints.applied` vaut `false`, et l'explication le dit.
- Le risque avant réception est lu au scénario central L02. Il n'est pas probabiliste jour par jour.
- Une réception datée après la fenêtre n'est pas comptée (prudence). Cela peut conduire à commander en plus d'une
  commande tardive : le cas est publié avec un avertissement.
- Délai variable : la position est comptée sur la plus courte durée, et le mélange reste B (non contrôlé en propre).
- (s, Q) commande exactement Q, même si c'est insuffisant (avertissement). Aucun multiple n'est calculé d'office.
- Le moteur n'est branché ni à l'API ni à l'interface (L09). L'existant (`stock_90`) reste confiné.

## 7. Préparation de L06 (pistes consignées, aucune campagne lancée)

Ces hypothèses seront pré-enregistrées et testées en L06 sur de **nouvelles** graines de développement. Les résultats
L03 et L04 ne serviront pas de preuve indépendante.

1. **Regroupements plus fins** selon la dynamique des ventes : la classe de demande M04 mélange les profils réguliers
   et corrélés (D-M05-28). Pistes de critères mesurés sur le passé : variance des totaux sur P rapportée à la somme
   des variances journalières, autocorrélation, coefficient de variation.
2. **Variabilité et corrélation estimées sur le passé seulement** : estimation sur le bloc d'étalonnage, sans lire le
   contrôle, pour affecter une série à un groupe homogène avant le contrôle.
3. **Faisabilité des effectifs minimaux** selon la durée de protection (calcul, sans mesure nouvelle) :
   - n_min(τ) = ⌈5 / (1 − τ)⌉ : 50 fenêtres à τ = 90 %, 100 à τ = 95 % ;
   - fenêtres disjointes, origines hebdomadaires : environ 52 fenêtres par an et par série à P = 5, environ 26 à
     P = 12 ;
   - une table propre à τ = 95 % et P = 12 demande donc environ 4 ans de fenêtres disjointes **pour chaque bloc**
     qui exige 100 fenêtres (étalonnage, et contrôle s'il en exige autant), et non pour l'ensemble du protocole
     (précision demandée en L05) ;
   - au contrôle, une série parfaitement étalonnée est sous τ − 5 points avec une probabilité de :

     | Fenêtres de contrôle | τ = 90 % | τ = 95 % |
     |---|---|---|
     | 51 | 0,133 | 0,041 |
     | 26 | 0,259 | 0,139 |

   - l'exemple P0 du contrôle positif en est une illustration.

   Piste : un critère par série fondé sur un intervalle binomial, ou des groupes homogènes plus fins. Toute règle
   nouvelle sera fixée avant mesure. Elle ne sera jamais un assouplissement décidé après observation.
4. **Qualification indépendante des mélanges de délais** : contrôle propre du quantile de mélange sur des origines
   où le délai réalisé est connu, au lieu du motif B actuel.

## 8. Tests et ressources

```text
& $PY -X utf8 -m pytest -o addopts="" -q tests/module05 tests/module04/test_m04_l00_defects.py tests/module04/test_m04_l02_protocol.py
186 passed in 34.26s
& $PY -m flake8 --max-line-length=120 src/inventory tests/module05            → 0
& $PY -m flake8 src tests --count --select=E9,F63,F7,F82 ...                    → 0
```

La suite complète est laissée à la CI.

Ressources :
- environ 1 min de calcul (rejeu 24,4 s, tests ciblés 34 s) ;
- aucun Docker, aucune installation, aucun entraînement M04 ;
- aucun processus laissé actif.

Recette graphique : non réalisée (aucune interface en L04).

## 9. Défauts

| Défaut | État après L04 |
|---|---|
| STK-06 (stock conseillé = quantité) | **traité dans le nouveau moteur** : quantité = max(0, cible − position), jamais la cible (testé). **Ouvert** : contraintes (L05), interface et API (L09) |
| STK-08 (7 jours) | quantités L04 sur la durée P de la politique. **Ouvert** : `stock_90` existant (L09) |
| STK-01 | politiques livrées. **Ouvert** : contraintes et coûts (L05), validation (L07-L08), import par l'interface (L09) |
| STK-02, 03, 04 | inchangés depuis L03 |
| STK-05, 09, 10 | confinés (L01), non résolus |

**Aucun défaut n'est déclaré entièrement résolu.**

## 10. Verdict

**GO technique pour L05**, sous réserve de la CI verte sur le SHA final.

| Volet | État |
|---|---|
| Exactitude mathématique | démontrée sur des cas d'école |
| Respect A/B/C | 0 contournement, contrôle positif réel |
| Validation scientifique des politiques | **non réalisée** : simulation L07, sélection L08 |

Réserves :
- 0 A à P = 12 ;
- A à P = 5 et τ = 90 % seulement, par séries, sur un contrôle bruité (§5) ;
- verdict scientifique M04 inchangé (L11 7/9 NO GO, ML-45, ML-46, REEL-BIAIS, REEL-Z1) ;
- réserves L03 inchangées.

L05 et L06 ne sont pas commencés. Rien n'est fusionné ni déployé.

**Résultat CI (consigné en L05)** : `48bbe7c`, run 52093508427, 6/6 réussis (GitGuardian, test Linux 3.11 en 11 min 18 s, windows-import-worker 3.11 et 3.14, windows-qa-script, windows-training). L04 validé par le propriétaire au SHA `48bbe7c`. Le constat de 69 séries A sur 270 vaut **uniquement** pour P = 5 et τ = 90 % ; il n'est extrapolé à aucune autre configuration.
