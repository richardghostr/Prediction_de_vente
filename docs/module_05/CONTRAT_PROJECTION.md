# M05-L02 — Contrat de projection des stocks

Code : `src/inventory/position.py`. Tests calculés à la main : `tests/module05/test_m05_l02_projection.py`.
Moteur sans FastAPI, déterministe, qui ne lit que ce qui était **connu à la date de décision `t`**
(`temporal.as_known_at`, contrat `horizon.inventory`, `CONTRAT_INVENTAIRE.md`).

**Ce que ce moteur ne fait pas.** Il ne calcule ni stock de sécurité, ni quantile étalonné, ni quantité à commander,
ni politique. Il ne rend aucune nouvelle route et ne change pas l'interface. Il projette ce qui arriverait avec la
consommation fournie : une prévision émise au plus tard à `t`, ou un scénario explicite. Il publie aussi ses motifs
d'incertitude. La qualification A/B/C (D-M05-02) se fait en L03. **Une projection n'est pas la validation d'une
politique.**

## 1. Appel

```python
project(t, horizon_days, consumption, organization_id, *, snapshots, order_lines, receipts, calendars,
        intraday, mode="ventes_perdues", max_age_days=None, declared_stock=None,
        delivery_postponement=None, reference_units=None) -> Projection(days, series, pins, assumptions, anomalies)
```

La décision est prise au **début du jour `t`**. La projection couvre les jours `t` à `t + horizon_days − 1`.

La consommation se donne par série et par jour. Une quantité vide est **inconnue**, jamais zéro. Chaque ligne indique
sa date d'émission (`issued_at`), sa version et sa source.

## 2. Base : quel stock au départ

On prend, par série, le relevé physique le plus récent connu à `t`, parmi les mesures `final`, `physique` et `initial`.

**Moment d'un relevé :**
- `initial` : début de journée ;
- `final` : fin de journée ;
- `physique`, `disponible` et `reserve` : le contrat ne précise pas le moment. La **fin de journée est supposée**, et
  l'hypothèse `moment_releve_suppose_fin_de_journee` est publiée par série.

**Relevés écartés :**
- un relevé daté après `t`, ou daté de `t` sans être `initial`, n'est **pas** un stock courant ; il est compté dans
  `pins.future_snapshots_ignored` ;
- une correction rétroactive connue après `t` est invisible à `t`.

**Stock vendable de départ :**
1. le `disponible` mesuré au **même instant** que le physique ;
2. à défaut, physique − `reserve` mesuré au même instant ;
3. à défaut, le physique, avec le motif `reservations_inconnues`.

Deux mesures ne sont jamais additionnées. Deux mesures physiques contradictoires au même instant donnent
`releves_contradictoires`.

**Réservations.** Elles sont déduites **une seule fois**, à la base, et supposées maintenues sur l'horizon. Une
réservation déjà déduite du disponible n'est pas déduite une seconde fois.

**Cas particuliers :**
- un disponible négatif déclaré garde son signe, avec le motif `disponible_negatif_declare` ;
- un physique négatif est rejeté dès le contrat L01.

**Jours entre le relevé et `t`.** Ils sont projetés avec les réceptions et la consommation connues à `t`. Le motif
`jours_comblés_depuis_le_releve` est publié. L'âge du relevé (`age_days`) est toujours publié.

## 3. Entrées de marchandise

| Catégorie | Source | Traitement |
|---|---|---|
| confirmée (`receipts_confirmed`) | réception réelle connue à `t`, **postérieure** à l'instant du relevé | ajoutée le jour constaté ; une réception déjà comprise dans le relevé n'est jamais ajoutée |
| prévue (`receipts_planned`) | reste **connu** d'une ligne ouverte, à sa date prévue ≥ `t` | reste = commandé − reçu connu − annulé : une réception partielle diminue le reste, jamais de double compte |
| en retard (`late_unscheduled`) | date prévue < `t` ou absente | **aucune nouvelle date inventée** : comptée dans la position, pas dans les jours |
| jour interdit (`forbidden_day_unscheduled`) | date prévue = jour de livraison fermé | non planifiée, sauf règle déclarée `jour_ouvert_suivant` (hypothèse publiée) |
| incertaine (`on_order_uncertain_max`) | annulation inconnue : le reste est inconnu | seulement dans la borne haute `inventory_position_max` |

Une réception réelle constatée un jour de livraison fermé est **conservée**, et signalée dans
`anomalies` (`reception_hors_calendrier`).

## 4. Journée projetée

Pour chaque jour `d`, avec `R` = réceptions confirmées + prévues :

| Mode | besoin(d) | manque |
|---|---|---|
| `ventes_perdues` | consommation(d) | perdu |
| `commandes_en_attente` | consommation(d) + attente(d − 1) | mis en attente |

Le manque n'est **jamais une vente**.

**Quantité servie selon l'ordre dans la journée :**
- `receptions_avant_ventes` : `servi = min(besoin, max(0, vendable_debut + R))` ;
- `ventes_avant_receptions` : `servi = min(besoin, max(0, vendable_debut))`. En mode attente, la réception arrivée
  plus tard dans la journée peut servir l'attente.

**Stocks en fin de journée (conservation exacte) :**
- `vendable_fin = vendable_debut + R − servi` ;
- `physique_fin = physique_debut + R − servi`.

Le contrôle `conservation_errors` vérifie aussi `fin(d) = debut(d + 1)` et que le physique ne devient jamais
négatif.

**Ordre dans la journée (`intraday`) : obligatoire.** Il n'est jamais inventé. La valeur `conditionnel` calcule les
deux ordres et publie `shortfall_max` et `served_min` (ventes d'abord).

**Ruptures :**
- `stockout` vaut `totale` (rien servi) ou `partielle` (servi < besoin) ;
- `temporary_stockout` : manque puis réception le même jour (ordre « ventes d'abord ») ;
- une **rupture constatée** (`observed_end_of_day_zero`, relevé final ≤ 0) n'a **pas d'heure connue** ;
- une rupture projetée est un **risque**, jamais une demande observée.

## 5. Inconnu

| Situation | Résultat |
|---|---|
| stock inconnu, sans hypothèse | série `non_chiffrable`, aucune projection numérique |
| stock inconnu avec `declared_stock` | série `conditionnelle`, motif `hypothese_stock_declaree` |
| consommation inconnue un jour | ce jour et les suivants sont inconnus (`NaN`) : jamais remplacés par 0 |
| prévision émise après `t` | écartée (`prevision_emise_apres_decision_ecartee`, `pins.forecast_rows_after_decision`) |
| unités incompatibles (relevés, consommation, référence) | `non_chiffrable`, motif `unite_incompatible` |
| seuil de fraîcheur non fourni | âge publié, motif `fraicheur_non_qualifiee` |
| relevé plus vieux que `max_age_days` | série `conditionnelle`, motif `releve_trop_ancien` |

Les seuils définitifs de fraîcheur et de censure appartiennent à L03.

## 6. Calendriers

Les calendriers d'ouverture et de livraison sont **distincts**.

- **Jour d'ouverture fermé** : consommation ramenée à 0, avec le motif `consommation_jour_ferme_ignoree` si la
  prévision en portait.
- **Jour d'ouverture absent** : ni ouvert ni fermé. La consommation fournie est conservée, avec le motif
  `calendrier_ouverture_inconnu`.
- **Livraison inconnue** : la réception est planifiée à sa date, avec le motif `calendrier_livraison_inconnu`.

Après une longue fermeture, le stock nécessaire à la réouverture se lit dans les jours projetés. Aucune consommation
n'est simulée pendant la fermeture.

## 7. Résumé par série

Champs publiés par série :
- `status` : `chiffrée`, `conditionnelle` ou `non_chiffrable` ;
- `base_measure`, `base_date`, `age_days` ;
- `sellable_at_t` : disponible immédiat ;
- `on_order_known` ;
- `inventory_position` = vendable à `t` + restes connus des commandes ouvertes (retards compris) − attente ;
- `inventory_position_max` = la position + les restes incertains ;
- `projected_shortfall` ;
- `first_risk_date` ;
- `reasons` et `assumptions`, triés.

La position de stock est **distincte** du disponible immédiat.

## 8. Épinglage et reproductibilité

`pins` contient :
- `decision_date`, `horizon_days`, `mode`, `intraday` ;
- `forecast_versions` (versions de prévision utilisées) ;
- `forecast_rows_after_decision`, `future_snapshots_ignored` ;
- `inventory_batches` : lots d'inventaire connus à `t`, soit la version des données opérationnelles ;
- `digest` : empreinte de tout ce qui précède.

Mêmes entrées, même résultat (test `conservation_holds_and_projection_is_reproducible`, graine 50503).

## 9. Motifs transmis à L03

`stock_inconnu`, `releves_contradictoires`, `reservations_inconnues`, `physique_inconnu`,
`disponible_negatif_declare`, `hypothese_stock_declaree`, `fraicheur_non_qualifiee`, `releve_trop_ancien`,
`jours_comblés_depuis_le_releve`, `prevision_emise_apres_decision_ecartee`, `consommation_inconnue`,
`reste_a_recevoir_inconnu`, `commande_en_retard_date_inconnue`, `date_reception_inconnue`,
`livraison_jour_interdit_date_incertaine`, `livraison_jour_interdit_sans_jour_ouvert`,
`calendrier_livraison_inconnu`, `calendrier_ouverture_inconnu`, `consommation_jour_ferme_ignoree`,
`unite_incompatible`.

## 10. Limites connues

- Les réservations sont supposées constantes. Aucune table de réservations datées n'existe dans le contrat v1.0.
- La consommation est une **valeur centrale** fournie. L'incertitude de la demande (quantiles et trajectoires) arrive
  en L03 (D-M05-04).
- Le moment d'un relevé `physique` ou `disponible` est supposé. Une colonne d'heure de relevé pourra lever cette
  hypothèse.
- Une seule règle de report est reconnue : `jour_ouvert_suivant`.
- Les espaces qui n'ont que des ventes (sans données d'inventaire) donnent des séries `non_chiffrable` : la
  projection ne lit jamais l'ancienne colonne de stock non qualifiée (D-M05-16).
