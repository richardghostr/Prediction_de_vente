# Contrat d'interface des prévisions — `previsions-interface/1` (M06-L07)

Lectures de **présentation** de l'univers Prévoir, publiées par `src/serve/forecast_view.py`. Elles relisent les
sorties M04 existantes (`service.base_forecast`, `forecast_table`, `series_detail`, `_total_chart`, journal des
émissions, `run.json`) ; elles n'entraînent rien, ne recalculent aucun modèle, ne changent aucun seuil, et n'écrivent
rien. Aucune route d'écriture n'est ajoutée : l'entraînement reste `POST …/train` (avec l'autorisation liée à la
version), la simulation reste `POST …/simulate`, le plan reste `POST …/plan`.

## 1. Routes (toutes : `_require_workspace_read`, cloisonnées par espace)

| Route | Paramètres | Réponse |
|---|---|---|
| `GET /api/spaces/{space}/forecasts/overview` | `horizon` 1-56, `store` (facultatif ; 404 si inconnu) | §2 |
| `GET /api/spaces/{space}/forecasts/card` | `store`, `product`, `horizon` | §3 ; 404 si la série est inconnue |
| `GET /api/spaces/{space}/forecasts/issued` | `limit` 1-100 | §4 |

Ajouts **en fin** à des réponses existantes : `GET …/forecasts` publie `rows[].methods` (méthodes de prévision de la
série) et `abstained` (séries sans prévision). Aucun champ existant n'est modifié ; l'export CSV est inchangé.

Mise en cache : clé (espace, état, empreinte du plan, horizon, magasin) dans le cache de service existant ; le cache
navigateur (`api.js`, `CACHEABLE`) suit les mêmes invalidations que les autres lectures.

## 2. Vue d'ensemble (`overview`)

- `context` : `horizon`, `start`, `end` (dates réelles), `evaluated_horizon`, `qualification` (lue dans le run),
  `horizons` (§5), `data_end`, `freshness` (référence serveur), `model` (§6), `dataset` (version du run, version
  courante, `aligned`), `plan` (§7), `units`, `store`.
- `kpis.by_unit[]` : `forecast`, `previous` (même durée juste avant), `delta_pct` (**null si la référence n'est pas
  > 0**), `last_year` (si 364 jours d'historique), `series`. Jamais de total entre unités.
- `kpis.revenue.by_currency[]` : `known` (séries dont tous les jours ont un prix), `series_unpriced` ; `partial`.
  Jamais de total entre devises ; une série sans prix ne compte jamais pour 0.
- `kpis.series` : `forecast`, `abstained`, `fallback`, `zero_rule`. `kpis.totals.partial` si des séries manquent.
- `kpis.error` : erreur du **test** (période jamais vue, J+1 à J+`evaluated_horizon`, scénario sans plan) avec sa
  phrase `meaning`. Jamais convertie en « précision », en probabilité ni en garantie.
- `charts[unit]` : total publié par M04 (`history`, `forecast` [date, valeur, bas, haut]) ; fourchette **seulement**
  si M04 l'a étalonnée sur l'agrégat entreprise, sinon `band_motif`. Pour un magasin : aucune fourchette (motif
  « entreprise »), les fourchettes de produits ne s'additionnent pas. `last_year` aligné à 364 jours si disponible.
- `events[]` : jours de promotion déclarés dans le plan sur la période (nombre de séries) ; `closed_days[]`.
- `review.groups[]` : groupes **nommés** (`abstention`, `repli`, `z1`, `evolution`, `promotion`), chacun avec son
  ordre déclaré (`code` ou `variation_relative`) et `count` ; 50 éléments au plus par groupe. **Aucun score de
  risque.** Seuil d'affichage « forte évolution » : ±50 % (convention d'affichage, pas un niveau de risque).
- `abstained[]` : clé et motif ; une série en abstention n'est **jamais** affichée comme une prévision de 0.

## 3. Fiche (`card`)

`detail` (= `series_detail` + `method` par jour), `abstained`, `absence_motif`, `methods[]` (méthode, libellé, jours),
`zero_rule` (`applied`, `enabled`, phrase « ne prouve pas l'arrêt »), `history` (première et dernière date,
dernière vente, fin avant la fin des données), `quality` sur 56 jours (observés, ruptures, fermés, inconnus, jours sans
ligne), `plan` (§7), `model` (§6), `horizons` (§5), `links.inventory`, `not_an_order`, `comparable` (mêmes jours,
52 semaines plus tôt, seulement si observés). Une fiche ne propose **aucune quantité à commander**.

## 4. Émissions (`issued`)

Métadonnées du journal M04-L13 du run actif (identifiant, date d'émission, origine, horizon, scénario, version des
données, modèle), `total`, `unreadable`. Jamais une prévision recalculée ; la comparaison aux ventes (réels initiaux
et corrigés) reste publiée par `GET …/tracking`.

## 5. Horizons

Accès rapides 7, 14, 28, 56 jours ; 90 jours est listé **« non servi »** (la route de prévision accepte 1 à 56 jours).
Le statut de chaque horizon est **lu dans le run** (`predict.horizon_qualification`) : une qualification propre à
l'horizon ; sinon « évalué » seulement jusqu'à l'horizon d'entraînement ; au-delà « non évalué », et si une mesure
plus longue existe elle est citée comme telle (« mesure à 90 jours : … »). Un horizon court évalué ne qualifie jamais un
horizon plus long. Si l'horizon d'entraînement lui-même n'est pas qualifié (effectif insuffisant), l'interface
considère qu'**aucune échéance n'est mesurée** (`measuredThrough = 0`) : zone « non évaluée » dès l'origine.

## 6. Modèle

`selected`, `label`, `run_id`, `created_at`, `stage`, `active` (artefact de production présent), `trained_through`,
`evaluated_horizon`, `latest_run`, `latest_differs` (un entraînement plus récent n'est pas activé).

## 7. Plan et capacités

`model_reads_plan` (registre : `uses_known_future`, null si le modèle est illisible), `planned_columns`,
`carried_columns`, `promotions_learnable` (l'historique contient des promotions : `plannable`), `promotions_used`
(= lit le plan **et** promotions planifiées **et** apprenables), `price_in_plan_used: false` et `price_note` (le prix
est toujours prolongé, D-M04-21), `catalog[]` (pour chaque modèle du registre : promotions lues, « si un membre les
lit » pour l'ensemble, prix d'un plan jamais lu).

## 8. Règles de présentation (vérifiées par `tests/web/fc_logic.test.mjs`)

Synthèse décisionnelle : 3 phrases au plus, champs publiés seuls, même arrondi que les indicateurs. Méthode affichée :
la moins favorable des méthodes de la série (abstention, repli, Z1, non déclarée, fermeture, modèle). Filtres
proposés seulement pour les valeurs présentes. Variation « non calculable » sans référence > 0. Tableau équivalent du
graphique sur les mêmes valeurs ; absence écrite « non disponible ».
