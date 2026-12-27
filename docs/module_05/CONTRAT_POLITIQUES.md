# M05-L04 — Contrat des politiques de réapprovisionnement

Code : `src/inventory/policies/` (`base.py` socle commun, `rules.py` politiques, `__init__.py` `evaluate`). Tests :
`tests/module05/test_m05_l04_policies.py`. Décisions D-M05-32 à 39.

Le moteur ne dépend pas de FastAPI. Il est déterministe et n'écrit rien : aucune commande ni aucun stock n'est modifié.
Il publie une **quantité théorique**, qui n'est pas une recommandation validée. **Aucune politique n'est choisie par
défaut** : l'appelant nomme la politique. La sélection se fera en L08.

## 1. Entrées

`Inputs(series_key, store_id, product_id, t, projection, period, protection, decision, series_unit, thresholds)` :

| Entrée | Source | Rôle |
|---|---|---|
| `projection` | `position.project` (L02) | disponible, en-cours, réceptions datées, manque projeté au scénario central |
| `period` | `protection.protection_period` (L03) | durées de protection, révision, arrivées de la commande passée à `t` (`arrivals`, ajouté en L04) |
| `protection` | `protection.protect` (L03) | quantile qualifié de la consommation cumulée, prévision centrale, stock de sécurité |
| `decision` | `eligibility.qualify` (L03) | **seule source du niveau A/B/C** |
| `series_unit` | unité de la série | contrôle des unités des paramètres |

## 2. Admissibilité de la qualification (avant tout calcul)

Chacun de ces cas donne **C**, sans aucune quantité :

| Code | Condition |
|---|---|
| `qualification_absente` | qualification, projection, protection ou durée absente |
| `qualification_alteree` | empreinte de la qualification ou de la protection recalculée différente ; niveau incohérent avec les motifs ; niveau d'un motif différent du catalogue |
| `qualification_autre_serie` | série de la qualification ou de la protection différente, ou série absente de la projection |
| `qualification_autre_date` | projection établie à une autre date de décision |
| `qualification_incoherente` | la qualification ne cite pas la projection ou la protection fournies (empreintes, ligne de projection) |
| `qualification_autre_duree` | durées ou révision de la protection ≠ durées fournies ; niveau de service de la politique ≠ niveau qualifié ; R de la politique ≠ R qualifié |
| `qualification_perimee` | qualification établie avec d'autres seuils |

Le niveau final n'est **jamais meilleur** que celui de la qualification. Un B ne devient jamais A, et un C ne publie ni
seuil, ni cible, ni quantité, ni stock de sécurité.

Les politiques ajoutent leurs propres motifs C (catalogue central `eligibility.CATALOG`) :
- `parametre_politique_invalide` ;
- `revue_incompatible_avec_la_politique` ;
- `unite_incompatible` ;
- `horizon_projection_insuffisant`.

La couverture en jours ajoute le motif B `horizon_non_evalue` quand la couverture dépasse l'horizon évalué.

## 3. Positions

| Grandeur | Définition |
|---|---|
| Stock physique | physique au début de `t` (L02), `None` s'il est inconnu |
| Stock disponible | vendable au début de `t`, réservations déduites une fois (L02) |
| Réservé ou indisponible | physique − disponible |
| Commandes en attente | mode « commandes en attente » seulement ; 0 en mode « ventes perdues » |
| **Position de la politique** | disponible − commandes en attente + réceptions **datées dans la fenêtre** [t, t + W − 1] |
| Borne haute | + commandes en retard sans date, prévues un jour interdit ou à reste inconnu |
| Position globale (L02) | disponible + tout l'en-cours connu − attente, publiée à côté et jamais utilisée à la place |

La fenêtre W vaut :
- la plus courte durée de protection pour (s, Q), (s, S) et (R, S) ;
- la couverture pour la couverture en jours.

Une réception datée après la fenêtre n'est pas comptée. Elle est publiée (`receipts_after_window`) avec un
avertissement. Une ligne annulée compte 0 ; une ligne partiellement reçue compte son reste (L02). Rien n'est compté
deux fois : une réception antérieure au relevé est dans le relevé (L02).

## 4. Politiques

Notation : P = durée de protection ; q_τ(P) = quantile qualifié L03 de la consommation cumulée sur P, égal à la
prévision centrale + le stock de sécurité empirique.

| Politique (`code`) | Révision | Seuil | Cible | Déclenchement | Quantité théorique |
|---|---|---|---|---|---|
| Couverture en jours (`couverture_jours`) | à chaque calcul | — | somme de la prévision centrale sur `cover_days` (jours fermés à 0) | cible > position | max(0, cible − position) |
| Point de commande (`point_de_commande_sQ`) | continue | s = q_τ(L) | — | position ≤ s | **Q déclaré**, jamais ajusté (avertissement si position + Q ≤ s) |
| Min-max (`min_max_sS`) | continue | s = q_τ(L) | S = s + `gap` ou `max_level` (> s) | position ≤ s | max(0, S − position) |
| Révision périodique (`revision_periodique_RS`) | aux dates `review_anchor + k·R` | — | S = q_τ(R + L) | date de révision | max(0, S − position) |

Le stock cible n'est **jamais** présenté comme une quantité à acheter. Hors d'une date de révision, l'issue est
`hors_date_de_revision`, avec la prochaine date. Ce n'est pas « aucune commande nécessaire ».

Le stock de sécurité empirique et la protection par quantile sont la même grandeur qualifiée par L03 : le quantile,
décomposé en prévision centrale + stock de sécurité. Aucune seconde méthode n'est introduite sans qualification (L06).

## 5. Issues

| Issue | Sens |
|---|---|
| `commande_theorique` | quantité > 0 calculée |
| `aucune_commande_necessaire` | quantité 0 calculée : position au-dessus du seuil, ou cible atteinte |
| `quantite_incertaine` | les bornes de la position (en-cours incertain) encadrent la décision : `quantity = None`, `quantity_bounds = [bas, haut]` |
| `hors_date_de_revision` | (R, S) un jour sans révision : aucune quantité |
| `indeterminee` | abstention (C) ou entrée manquante : `quantity = None` |

Une quantité inconnue n'est **jamais** 0.

## 6. Risque avant réception

La projection L02 (scénario central) est lue du jour `t` jusqu'à la veille de l'arrivée la plus tardive de la commande
passée à `t`. Un manque projeté donne l'avertissement `rupture_projetee_avant_reception`, avec la date et la quantité :
cette commande ne peut pas l'éviter. Le quantile n'est pas appliqué jour par jour, et une position positive ne prouve
pas l'absence de rupture. Si la consommation ou l'arrivée est inconnue, le risque est publié comme non mesuré.

## 7. Publication

Chaque résultat publie :
- la politique et sa version (`policy`, `policy_version`) ;
- les paramètres, l'unité et la protection (révision, durées, source du délai, niveau nominal, portée du quantile) ;
- l'horizon (jours projetés, jours nécessaires, horizon évalué de la prévision) ;
- la position détaillée ;
- le seuil, la cible, la quantité fixe, la quantité ou ses bornes ;
- le déclenchement et sa date, les dates de réception attendues, la prochaine révision ;
- les motifs A/B/C, le motif principal, les informations manquantes et les actions attendues ;
- les hypothèses (motifs B), les informations, les avertissements et une explication en phrases ;
- les empreintes : données (`inputs_digest` L02), prévision (versions, consommation, prévision centrale), projection,
  protection, qualification, paramètres, seuils et résultat.

Le JSON est strict (aucun `NaN`).

`supplier_constraints.applied = false` : la quantité est **théorique**, calculée avant les minimums, multiples,
conditionnements, plafonds et coûts (L05). Elle n'est pas directement commandable.

## 8. Ce que ce contrat ne dit pas

- Aucune politique n'est validée ni comparée (simulation L07, sélection L08).
- Un résultat A est un **candidat** à une future recommandation, rien de plus.
- Le taux de service obtenu et la satisfaction des quantités ne sont pas mesurés (L07-L08).
- Aucune contrainte fournisseur ni optimisation économique n'est appliquée (L05).
