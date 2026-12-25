# Module 04 — Contrat des caractéristiques du modèle global

Version **2** — empreinte SHA-256 `d9a9692c7b7a155166bde4f100d322a91cd4e6d7402719f11a4610838f5100d8`.

Document généré depuis `src/features/contract.py` (`contract.markdown()`) ; un test vérifie qu'il est à jour.
o = origine (dernier jour connu), t = o + h le jour prévu. « Observé » = jour admissible pour l'apprentissage
(masque L01) : un jour inconnu, fermé, en rupture, invalide ou exclu n'est jamais une vente nulle.
`{c}` = variable connue d'avance de la configuration (ex. `on_promo`) ; `{event}` = drapeau de calendrier.
Les modèles entraînés avant L04 gardent la version 1 (même noms ; agrégats et ratios d'avant L04).

| Nom | Définition | Type | Provenance | Disponibilité | Absence |
|---|---|---|---|---|---|
| `l0` | vente du jour o − 0 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `l1` | vente du jour o − 1 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `l2` | vente du jour o − 2 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `l3` | vente du jour o − 3 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `l4` | vente du jour o − 4 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `l5` | vente du jour o − 5 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `l6` | vente du jour o − 6 | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `m7` | moyenne des ventes observées sur [o − 6, o] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `m14` | moyenne des ventes observées sur [o − 13, o] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `m28` | moyenne des ventes observées sur [o − 27, o] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `m56` | moyenne des ventes observées sur [o − 55, o] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `m112` | moyenne des ventes observées sur [o − 111, o] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `m364` | moyenne des ventes observées sur [o − 363, o] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `sd28` | écart-type (population) des ventes observées sur 28 jours | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `zero28` | part des jours observés à vente nulle sur 28 jours | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `trend` | m7 / m56 | float32 | historique de la série | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `nz_mean56` | moyenne des ventes des jours vendus sur 56 jours (m56 / part des jours vendus) | float32 | historique de la série | jours ≤ o | NaN si aucun jour vendu ou observé |
| `share_prod` | m28 / prod_m28 (poids de la série dans son produit) | float32 | historique de la série | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `since_sale` | jours depuis la dernière vente (plafond 400) | float32 | historique de la série | jours ≤ o | 400 si aucune vente depuis le début des données |
| `age` | nombre de jours observés jusqu'à o | float32 | historique de la série | jours ≤ o | 0 si aucun |
| `prod_m28` | vente moyenne par série-jour observée du produit sur 28 jours | float32 | agrégat produit (tous magasins de l'espace) | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `store_m28` | vente moyenne par série-jour observée du magasin sur 28 jours | float32 | agrégat magasin (toutes séries du magasin) | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `prod_trend` | niveau du produit sur 7 jours / sur 28 jours (par série-jour observée) | float32 | agrégat produit (tous magasins de l'espace) | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `store` | code du magasin appris à l'entraînement | code (float32), catégoriel si ≤ 200 magasins | identifiant | jours ≤ o | −1 si magasin inconnu |
| `product` | code du produit appris à l'entraînement | code (float32), catégoriel si ≤ 200 produits | identifiant | jours ≤ o | −1 si produit inconnu |
| `price_o_rel` | prix au jour o / médiane des prix connus sur [o − 55, o] | float32 | variable reportée (valeur à l'origine) | valeur au jour o | NaN sans prix connu ; NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `{c}_hist28` | moyenne de la variable sur [o − 27, o] (jours renseignés) | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `{c}_next` | somme de la variable sur [o + 1, o + H] | float32 | variable planifiable (plan disponible à l'origine) | plan dont known_since ≤ o ; sans plan : 0 déclaré (scénario sans_plan) | NaN si tous les jours sont inconnus |
| `h` | horizon h = t − o | float32 | conception (horizon) | connu d'avance (calendrier du jour t) | jamais absent |
| `wd1` | vente du même jour de semaine que t, 1e semaine observable avant o (jour t − 7·(⌈h/7⌉ + 1 − 1) ≤ o) | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `wd2` | vente du même jour de semaine que t, 2e semaine observable avant o (jour t − 7·(⌈h/7⌉ + 2 − 1) ≤ o) | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `wd3` | vente du même jour de semaine que t, 3e semaine observable avant o (jour t − 7·(⌈h/7⌉ + 3 − 1) ≤ o) | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `wd4` | vente du même jour de semaine que t, 4e semaine observable avant o (jour t − 7·(⌈h/7⌉ + 4 − 1) ≤ o) | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `wd8` | vente du même jour de semaine que t, 8e semaine observable avant o (jour t − 7·(⌈h/7⌉ + 8 − 1) ≤ o) | float32 | historique de la série | jours ≤ o | NaN si le jour n'est pas observé |
| `wd_mean4` | moyenne de wd1 … wd4 renseignés | float32 | historique de la série | jours ≤ o | NaN si aucun |
| `store_dow_ratio` | profil de jour de semaine du magasin : moyenne par série-jour observée des 8 mêmes jours de semaine que t observables avant o, rapportée à store_m28 | float32 | agrégat magasin (toutes séries du magasin) | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `tot_dow_ratio` | même profil pour l'espace, rapporté à sa moyenne par série-jour observée sur 56 jours | float32 | agrégat de l'espace (toutes séries) | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `dow` | jour de semaine de t | float32 | calendrier | connu d'avance (calendrier du jour t) | jamais absent |
| `dom` | jour du mois de t | float32 | calendrier | connu d'avance (calendrier du jour t) | jamais absent |
| `month` | mois de t | float32 | calendrier | connu d'avance (calendrier du jour t) | jamais absent |
| `month_end` | t est le dernier jour du mois | float32 | calendrier | connu d'avance (calendrier du jour t) | jamais absent |
| `{event}` | drapeau férié ou événement du jour t (calendar_events) | float32 | calendrier | connu d'avance (calendrier du jour t) | jamais absent |
| `ly7` | moyenne des ventes observées sur [t − 367, t − 361] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `ly28` | moyenne des ventes observées sur [t − 378, t − 351] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `ly_o28` | moyenne des ventes observées sur [o − 391, o − 364] | float32 | historique de la série | jours ≤ o | NaN si aucun jour observé dans la fenêtre |
| `ly_ratio_tot` | évolution de l'espace l'an dernier entre l'origine et t (par série-jour observée, bornée à [0,1 ; 10]) | float32 | agrégat de l'espace (toutes séries) | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `ly_ratio_store` | même évolution pour le magasin | float32 | agrégat magasin (toutes séries du magasin) | jours ≤ o | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `{c}_t` | valeur de la variable planifiable au jour t | float32 | variable planifiable (plan disponible à l'origine) | plan dont known_since ≤ o ; sans plan : 0 déclaré (scénario sans_plan) | NaN si inconnue |
| `price_t_rel` | prix au jour t / prix au jour o (modèles antérieurs à L02 seulement) | float32 | variable planifiable (plan disponible à l'origine) | plan dont known_since ≤ o ; sans plan : 0 déclaré (scénario sans_plan) | NaN si le dénominateur est nul ou indéfini (jamais d'epsilon) |
| `level` | niveau récent de la série (m56, sinon m28, m7), plancher 0,1 : mise à l'échelle | float32 | historique de la série | jours ≤ o | 1 si aucun niveau connu |
