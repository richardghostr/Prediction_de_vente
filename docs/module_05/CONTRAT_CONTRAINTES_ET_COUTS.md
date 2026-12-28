# M05-L05 — Contrat des contraintes fournisseurs et des coûts

Code : `src/inventory/constraints.py` (contraintes, quantité admissible, proposition, surstock) et
`src/inventory/economics.py` (coûts, EOQ). Tests : `tests/module05/test_m05_l05_constraints.py`. Décisions D-M05-40
à 47.

Le moteur ne dépend pas de FastAPI. Il est déterministe et n'écrit rien : aucune commande n'est passée. **Aucune
politique n'est sélectionnée** : la sélection reste en L08.

## 1. Quatre quantités, toujours séparées

| Quantité | Champ | Source |
|---|---|---|
| Quantité théorique de la politique | `theoretical.quantity` (ou `bounds`) | L04, jamais modifiée |
| Quantités admissibles voisines | `admissible.down`, `admissible.up` | contraintes connues à t |
| Quantité économique théorique | `economic.eoq`, `economic.best_admissible_lot` | coûts déclarés, comparaison seulement |
| Quantité proposée pour le scénario | `proposed.quantity` | voisin admissible choisi par la règle d'arrondi |

L'écart entre la quantité théorique et la quantité proposée est publié dans `proposed.excess` et `proposed.deficit`,
avec sa justification (avertissements, motifs). La politique n'est jamais modifiée pour obtenir une quantité
économiquement intéressante : l'EOQ est publiée à côté de la proposition, sans la remplacer.

## 2. Contraintes (table `order_constraint` du contrat L01)

Les contraintes sont lues **telles que connues à t** : date de connaissance et date d'effet ≤ t, organisation de
l'espace seulement, dernière version par fournisseur et produit. Un calendrier de livraison décrit des jours futurs :
seule sa date de connaissance est filtrée.

| Champ | Rôle |
|---|---|
| `pack_size` (conditionnement), `order_multiple` (multiple) | pas des quantités admissibles = PPCM exact des deux |
| `min_order_quantity` | minimum, appliqué **seulement si une commande est déclenchée** |
| `max_order_quantity` | plafond **par commande** |
| `unit` | unité de commande, identique à l'unité de la série, sinon C (aucune conversion) |
| `review_period_days` | fréquence de commande ; ≠ R de (R, S) : B ; révision continue : avertissement |

Chaque champ a un statut :
- `connue` : valeur renseignée ;
- `aucune_declaree` : absence de contrainte déclarée par l'utilisateur dans `Declarations.none_declared`, jamais
  déduite d'une case vide ;
- `inconnue` : sinon.

Une contrainte inconnue donne B : la quantité n'est pas commandable telle quelle.

Une ligne dont le minimum dépasse le plafond est rejetée dès l'import (L01). Elle n'est jamais utilisée et la
contrainte reste inconnue.

**Fournisseur** : un seul fournisseur connu est retenu. S'il y en a plusieurs sans `Declarations.supplier_id`, le
résultat est C (`fournisseur_non_determine`) : aucun choix d'office.

**Capacité de stockage** : déclarée seulement (`storage_capacity`, `storage_capacity_unit`). Ce n'est pas un plafond
par commande. Le contrôle est : stock projeté à l'arrivée (L02, réceptions du jour comprises) + q ≤ capacité.
- capacité non déclarée : non vérifiée (avertissement) ;
- capacité déclarée mais stock à l'arrivée non projeté : B ;
- capacité dans une autre unité : C.

**Calendrier de livraison du fournisseur** (`calendar`, `kind = livraison`, `supplier_id`) :
- réception prévue un jour fermé : B ;
- jour inconnu : avertissement.

## 3. Résolution

Toute quantité admissible q vérifie, en fractions exactes (unités fractionnaires légitimes) :
- q > 0 ;
- q est un multiple du pas ;
- q ≥ minimum ;
- q ≤ min(plafond par commande, capacité − stock à l'arrivée).

| Situation | Résultat |
|---|---|
| Quantité théorique 0 | proposé 0, minimum non appliqué |
| Besoin N > 0 | voisins : plus grand admissible ≤ N, plus petit admissible ≥ N |
| Règle d'arrondi `superieur` (défaut) | voisin supérieur : la quantité théorique est le minimum pour atteindre la cible qualifiée |
| Règle `inferieur` ou `plus_proche` déclarée | voisin correspondant ; déficit publié (avertissement) |
| Voisin de la règle absent | l'autre voisin, motif B (`regle_arrondi_non_applicable` ou `quantite_plafonnee_deficit`) |
| Aucun admissible (minimum, multiple et plafond incompatibles) | C, `contraintes_incompatibles` ou `aucune_quantite_admissible`, décision humaine |
| Quantité incertaine (bornes L04) | aucune quantité proposée ; plage admissible publiée |
| (s, Q) : Q admissible | Q, inchangé |
| (s, Q) : Q non admissible | C, `quantite_fixe_incompatible`. Q n'est jamais modifié ; les variantes admissibles inférieure et supérieure sont publiées comme **conditionnelles**, pour une décision humaine |
| Sans multiple ni conditionnement (déclarés absents), besoin non entier | quantité telle quelle, avertissement |

Aucune contrainte dure n'est dépassée. Un dépassement serait un conflit publié, jamais une correction silencieuse.

## 4. Coûts (table `cost` du contrat L01)

| Nature | Champ |
|---|---|
| Achat | `achat_unitaire` (devise) |
| Commande | `commande_fixe` (devise) |
| Possession | `possession_taux_annuel` (taux, sans devise) |
| Rupture | `rupture_unitaire` (devise) : publiée, **non utilisée** par l'EOQ |
| Péremption ou gaspillage | absente du contrat L01 : toujours `inconnu` |

Les coûts sont lus tels que connus à t, pour l'organisation. Un coût propre au fournisseur prime sur le coût commun
au produit. Un coût inconnu reste inconnu : aucun coût fictif, aucun taux implicite, aucune conversion de devise.

## 5. EOQ

```text
EOQ  = √(2 · D · K / H)
D    = demande déclarée × 365 / période (en jours)
H    = taux de possession annuel × coût d'achat unitaire
CT(q) = D/q · K + q/2 · H                    (coût annuel de cycle)
```

`demand.source` vaut `prevision` ou `declaree`. Les ventes observées sont refusées, car une vente n'est pas une
demande (censure, ruptures). La demande doit être dans l'unité de la série. K et le coût d'achat doivent être dans la
même devise.

**Refus** (motif publié) :
- demande non qualifiée ou période invalide ;
- coût inconnu, nul, négatif ou sans devise ; devises différentes ;
- demande intermittente ou sporadique ; tendance (dont ML-46) ; Z1 ou reprise ; historique court ou insuffisant
  (ML-45) ;
- produit périssable sans coût de péremption.

Si la péremption est inconnue, l'EOQ est calculée avec un avertissement.

**Hypothèses de la fonction de coût** :
- coût d'achat constant (pas de remise par quantité) ;
- stock de sécurité identique quelle que soit la taille du lot ;
- rupture non modélisée.

L'EOQ n'est **pas une optimisation universelle**. Les voisins admissibles de l'EOQ sont comparés par CT. L'écart de
la quantité proposée au meilleur lot admissible est une **économie simulée** dans ce modèle, jamais une économie
obtenue.

## 6. Surstock dû aux réceptions tardives

Le contrôle porte sur la projection L02, au scénario central, en mode ventes perdues, avec réceptions avant ventes :
- la quantité proposée est ajoutée le jour de son arrivée ;
- le pic de stock est comparé au niveau de référence de la politique (S ; s + Q ; ou cible de couverture) ;
- s'il le dépasse alors qu'une réception est prévue après la fenêtre, l'avertissement `surstock_possible` est publié
  avec l'excédent.

Si une réception tombe au-delà de l'horizon projeté, ou dans un autre mode, l'avertissement est
`surstock_non_evaluable`.

## 7. Niveaux et « commandable »

- Le niveau final n'est **jamais meilleur** que celui de la politique L04, qui vient lui-même de la qualification L03.
  Une EOQ calculée n'améliore jamais un niveau.
- **C** : aucune quantité proposée, aucun voisin. Seule exception : les variantes conditionnelles d'un conflit Q, qui
  sont destinées à une décision humaine.
- **B** : quantité de simulation, hypothèses publiées, `orderable = false`.
- **A** : `orderable = true` seulement si une commande est déclenchée et que toutes les contraintes sont connues ou
  déclarées absentes. C'est un **candidat** : la politique n'est pas validée (L07-L08).

## 8. Publication

Chaque proposition publie :
- la quantité théorique, les contraintes avec leur statut, les déclarations et les quantités admissibles ;
- la proposition, l'EOQ et le contrôle de surstock ;
- les motifs, les hypothèses, les avertissements et une explication en phrases ;
- les empreintes : résultat de la politique, contraintes, déclarations, demande, économie et proposition.

Le JSON est strict.

## 9. Conformité et faisabilité logistique (L06-A, D-M05-48)

- Capacité de stockage déclarée : vérifiée **chaque jour de la projection à partir de l'arrivée**. Sans commande,
  A_d = stock vendable + réceptions du jour ; avec q (ventes perdues, réceptions avant ventes),
  A_d(q) = A_d + max(0, q − R_d), R_d = ventes perdues évitées depuis l'arrivée. Borne q ≤ min_d (capacité − A_d + R_d),
  publiée avec le jour limitant (`admissible.capacity_check`) ; autre mode : borne prudente (R_d = 0, avertissement).
- Réceptions prévues dépassant déjà la capacité : C `capacite_stockage_depassee`, décision humaine.
- Calendrier fournisseur absent ou sans le jour d'arrivée : `calendrier_fournisseur_inconnu`, jamais supposé ouvert.
- `feasibility.compliance.status` : `conforme`, `incomplete` (champ inconnu, fournisseur non déterminé), `conflit`.
- `feasibility.logistics.status` : `demontree` (capacité vérifiée et calendrier connu, jusqu'à `verified_through`),
  `non_verifiable` (`unverified` : `capacite_stockage`, `calendrier_fournisseur`,
  `capacite_au_dela_de_la_projection`, `quantite_non_determinee`), `decision_humaine`, `sans_objet` (aucune commande).
- « Commandable » reste la conformité aux contraintes connues (A, commande déclenchée, contraintes connues ou
  déclarées absentes) ; l'explication dit toujours si la faisabilité logistique est non vérifiable.

## 10. Nature de l'unité et pas de commande (L08-A-BIS, STK-14)

`Declarations.unit_kind` : `denombrable`, `divisible` ou non renseignée. C'est une déclaration métier, jamais déduite
des données.

| Pas fournisseur (colis, multiple) | Nature de l'unité | Règle | Publication |
|---|---|---|---|
| déclaré | toute | pas = ppcm (colis, multiple), appliqué | `step.source = declare` |
| déclaré, fractionnaire | dénombrable | conflit | C `pas_incompatible_unite` |
| absent | dénombrable | commande à l'unité (pas 1) | avertissement `pas_unite_denombrable`, `step.source = pas_unite_denombrable` |
| absent | divisible | quantité telle quelle | `step.source = aucun_unite_divisible` |
| absent | inconnue, besoin non entier | quantité publiée sans modification, non commandable | B `pas_de_commande_inconnu` + question L09 |
| absent | inconnue, besoin entier | inchangé depuis L05 | — |

- Une quantité fixe (s, Q) n'est jamais modifiée. Si elle est incompatible : C `quantite_fixe_incompatible`, avec
  les variantes encadrantes proposées à la décision humaine.
- La question L09 est préparée, sans interface. Elle demande si le produit se commande à l'unité ou au poids, et quel
  est le pas du fournisseur.
- Publication séparée `quantity_contract` : besoin théorique, pas et son origine, quantités admissibles (inférieure,
  supérieure, minimum, maximum après capacité), proposition, règle, excédent, déficit, commandabilité, niveau, motif,
  question.
- Représentation exacte : `Fraction` sur la représentation décimale déclarée. Par exemple, multiple 0,1 et besoin
  13,3 donnent exactement 13,3.
- **Règle d'exécutabilité unique** `constraints.executable(res, integer_units=…)`, partagée par la chaîne et le
  simulateur. Une commande est exécutable si : niveau A, statut « commande », commandable, logistique démontrée,
  quantité déterminée, et entière quand l'exécutant ne manipule que des unités entières. « Aucune commande » A est
  exécutable (quantité 0).
