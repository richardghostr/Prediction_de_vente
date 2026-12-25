# Module 04 — Rapport L12 (robustesse métier)

Date : 26/12/2026. Protocole pré-enregistré : `PROTOCOLE_L12.md` (commit `5bf93a6`, avant mesure).
Résultats bruts : `benchmark/l12_robustesse.json`. Lecture métier : `ROBUSTESSE_METIER.md`.

Données : uniquement des données de développement.
- 8 scénarios du générateur distinct `m04_scenarios.py`, graines 30301 à 30308.
- Les 6 entreprises de 730 jours de L11-BIS : A = 30101 à 30103, B = 30201 à 30203.

Le premier jeu final n'a été ni relu ni utilisé. Les profils du générateur ne servent qu'à ventiler les
mesures : le moteur ne les lit jamais.

## 1. Synthèse

| Sujet | Décision | Preuve |
|---|---|---|
| Z1 séries nulles bien observées | **adoptée, implémentée** (D-M04-83) : faux positifs 67 % → 0 % sur A, aucune autre ligne touchée, confirmée sur B et « alimentaire » | `test_m04_l12_zero_rule.py` ; banc |
| H1 deux composantes (probabilité × taille) | **rejetée** : gain < 3 % sur A (MAE intermittent +1,1 %, faible volume ±0 %) | banc |
| Démarrage à froid | ML-49 (unités) corrigé ; cas métier testés ; niveau relatif au magasin **non adopté** (12 lignes de repli « même produit », non mesurable) | `test_m04_l12_defects.py`, `test_m04_l12_cold_start.py` |
| Exceptions par classe (C2) | **rejetée** (L11-BIS, règle 4 sur A, dégradations sur B) | `RAPPORT_L11_BIS.md` §4 |
| Ruptures de régime | aucune adaptation adoptée : aucune variante ne bat la sélection actuelle de 5 % sans en dégrader une autre | banc, scénario « interruptions » |
| Promotions | aucun modèle secondaire : conditions non réunies ; indisponibilité motivée vérifiée (D-M04-59) | `test_web_api.py` |

## 2. Campagne multi-scénarios (test-dev, configuration livrée)

Valeurs : weekly_WAPE puis MAE, pour le modèle retenu et pour la meilleure baseline du même run.
`—` = weekly_WAPE indéfinie (ventes nulles ou trop peu de semaines).

| Scénario | Séries | Retenu | Type de série | Retenu | Meilleure baseline | Cov. 80 | Cov. 95 | Remarque |
|---|---|---|---|---|---|---|---|---|
| alimentaire (365 j) | 16 | ETS | surdispersée | 0,169 / 11,6 | weekday_mean 0,186 / 13,0 | 0,874 | non étalonnée (140 < 200) | 95 % : effectif insuffisant, publié |
| | | | reprise après dormance | 0,583 / 2,02 | seasonal_naive 0,466 / 1,90 | | | reprise mal anticipée, sans surestimation |
| | | | toujours nulle | — / 0,00 | — / 0,00 | | | ETS prévoit déjà 0 |
| saisonnier (730 j) | 10 | LightGBM | saison forte | 0,158 / 4,12 | ETS 0,195 / 4,33 | 0,803 | 0,946 | |
| pièces détachées (365 j) | 16 | LightGBM | très faible rotation | 1,597 / 0,251 | weekday_mean 1,310 / 0,194 | 0,956 | 0,970 | erreur hebdomadaire > 100 % pour tous : prévoir le jour n'a pas de sens |
| e-commerce (365 j) | 10 | ETS | croissance et pics | 0,200 / 20,0 | weekday_mean 0,206 / 21,8 | **0,746** | non étalonnée | sous-couverture sur les pics |
| promotions fréquentes (365 j) | 10 | ETS | promotion fréquente | 0,187 / 9,48 | weekday_mean 0,201 / 10,6 | 0,811 | non étalonnée | ETS n'utilise pas le plan (simulation indisponible) |
| réseau et lancements (365 j) | 27 | ETS | réseau établi | 0,184 / 5,10 | weekday_mean 0,193 / 5,60 | 0,800 | 0,968 | |
| | | | magasin récent | 0,171 / 15,0 | weekday_mean 0,170 / 11,9 | | | |
| | | | lancement (même produit) | — / 3,86 | weekday_mean — / 3,68 | | | |
| | | | sans comparable | — / 3,00 | — / 3,00 | | | 12 lignes en abstention motivée (0,9 %) |
| activité récente (160 j) | 12 | weekday_mean | historique court | 0,182 / 6,90 | ETS 0,193 / 6,51 | abst. | abst. | ML-45 : 1 origine d'étalonnage |
| interruptions (365 j) | 12 | weekday_mean | hausse durable | 0,174 / 18,9 | ETS 0,160 / 17,6 | 0,863 | non étalonnée | |
| | | | baisse durable | 0,164 / 4,76 | ETS 0,169 / 4,58 | | | |
| | | | fermeture temporaire | 0,186 / 8,40 | ETS 0,187 / 7,85 | | | jours fermés inconnus, jamais des zéros |
| | | | variation progressive | 0,181 / 9,84 | ETS 0,162 / 8,97 | | | |

Pour « réseau et lancements », les replis au test-dev sont : 1 008 lignes du modèle, 249 sur l'historique propre
de la série, 12 sur le même produit dans d'autres magasins et 12 abstentions. Aucune abstention dans les autres
scénarios.

Temps et ressources : 12 à 46 s par scénario, RSS de l'arbre 234 à 259 Mio. Banc complet : 238 s
(journal 282), analyse : journal 283.

Le générateur utilise 8 scénarios au lieu des « environ 10 » demandés. Les 10 profils du générateur historique,
mesurés dans les 6 entreprises de 730 jours de L11-BIS, complètent la couverture.

## 3. Z1 — séries nulles bien observées

Règle fixée avant mesure. Si les 56 derniers jours sont tous observés et nuls, la prévision vaut 0, avec la
méthode tracée `zero_observe`. La règle cesse dès qu'une vente est observée.

| Données | Faux positifs (séries toujours nulles) avant → après | Lignes des autres profils touchées | MAE séries nulles |
|---|---|---|---|
| A s30101 (LightGBM) | 100 % → 0 % | 0 / 3 276 | 0,024 → 0 |
| A s30102 (LightGBM) | 100 % → 0 % | 0 | 0,016 → 0 |
| A s30103 (ETS) | 0 % → 0 % | 0 | 0 → 0 |
| B s30201, s30203 (ensemble) | 100 % → 0 % | 0 | 0,007 et 0,013 → 0 |
| B s30202 (ETS) | 0 % → 0 % | 0 | 0 → 0 |
| alimentaire | 0 % → 0 % (ETS) | 98 lignes « reprise » en dormance, prévision inchangée (déjà 0) | inchangée |
| pièces détachées (descriptif) | — | 63 / 896 lignes (7 %) de séries à très faible rotation après 56 jours sans vente | 0,251 → 0,245 |

**Application des règles.**
- Faux positifs ≤ 5 % sur A : 0 %. Satisfait.
- Moins de 1 % des lignes des autres profils, MAE non dégradée : 0 ligne. Satisfait.
- Délai de reprise ≤ 1 origine : satisfait par construction (règle réévaluée à chaque origine, testée).
- Confirmation sur B et « alimentaire » : satisfaite.

**Décision : Z1 est adoptée.**

**Implémentation.**
- `src/forecasting/zero_rule.py`. La règle est portée par le modèle (`make_model`) et déclarée dans `run.json`
  (`zero_rule`).
- Elle est appliquée au même endroit en validation, à l'étalonnage, au test et au suivi (`backtest`), ainsi qu'en
  production (`predict.forecast`).
- Un modèle entraîné avant L12 ne la porte pas et n'est jamais modifié.
- Elle peut être désactivée par `forecasting.zero_rule: false`.

**Requalification dans le moteur** (`55de8cc`, 8 scénarios relancés, `benchmark/l12_robustesse_apres_z1.json`,
journaux 286 et 287). Le moteur reproduit exactement l'estimation hors moteur :
- pièces détachées : 63 lignes `zero_observe`, MAE 0,251 → 0,245, weekly_WAPE 1,597 → 1,566 ;
- alimentaire : 266 lignes (168 toujours nulles et 98 en dormance), métriques inchangées ;
- aucun modèle retenu ne change ;
- les 6 autres scénarios sont identiques.

**Prudence publiée.** Sur des pièces détachées, une série restée 56 jours sans vente reçoit 0 pour la semaine
suivante. La fiche le dit : « Prévision nulle pour N jour(s)-série … règle Z1 ».

La règle ne s'applique jamais :
- à un jour inconnu ;
- à un historique de moins de 56 jours ;
- à un produit sans historique.

Ces trois cas sont testés.

## 4. H1 — deux composantes pour les ventes rares

La prévision vaut p(jour de semaine) × taille moyenne d'une vente, avec un rétrécissement de poids 4 jours et
12 semaines d'historique. Le tableau donne la moyenne des 3 graines A ; entre parenthèses, l'écart relatif au
modèle retenu.

| Type | H1 MAE | Retenu MAE | H1 weekly_WAPE | Retenu weekly_WAPE | Brier de p |
|---|---|---|---|---|---|
| intermittent | 1,510 (+1,1 %) | 1,493 | 0,703 (−0,4 %) | 0,706 | 0,18 à 0,21 |
| faible volume | 0,675 (±0,0 %) | 0,675 | 0,409 (+0,3 %) | 0,407 | 0,25 à 0,26 |
| pièces détachées (vérification) | 0,255 | 0,251 | 1,673 | 1,597 | 0,043 |

Le seuil d'adoption (MAE **et** weekly_WAPE meilleures de 3 % sur A) n'est pas atteint : **H1 est rejetée**.

La calibration de p par quintiles sur les pièces détachées sous-estime les jours à probabilité très faible
(prévu 0,4 %, observé 3 %) et surestime les plus probables (prévu 14 %, observé 7 %). La probabilité de vente du
jour n'est donc pas assez fiable pour être affichée.

## 5. Démarrage à froid

**Audit de `fallback.py` (ML-49).**
- Avant L12, la médiane « même produit, autres magasins » ne contrôlait pas les unités.
- Le défaut a été reproduit (`8e250c1`) puis corrigé (`758ba77`).
- Le même produit n'est plus emprunté qu'à des séries de la même unité déclarée.
- Une unité inconnue n'emprunte jamais une unité déclarée : abstention motivée.
- Un espace sans unités n'est pas modifié.

**Limite déclarée : la validation ne porte pas d'unités.** L'apprentissage et le backtest n'attachent pas
`labels.json` à l'historique (seule la production le fait, `service.py`). Les mesures de validation et de test
des replis « même produit » supposent donc des unités compatibles. Le seul cas mêlé du banc (« réseau », un
produit en pièce dans un magasin) reste exposé au test-dev.

**Cas métier testés** (`test_m04_l12_cold_start.py`, 7 tests) :
- jamais d'emprunt à un autre produit du magasin ;
- médiane du même produit dans les autres magasins ;
- seule l'information disponible à l'origine est lue ;
- un jour inconnu n'est jamais une vente nulle ;
- un zéro justifié reste zéro ;
- unités incompatibles : abstention motivée ;
- un magasin récent utilise ses propres jours dès qu'il en a 7, jamais le volume d'un magasin établi.

Les données d'une autre organisation ne sont jamais lues : un espace appartient à une seule organisation et le
repli ne lit que l'historique de l'espace (D-M04-58, testé).

**Niveau relatif au magasin : étudié, non adopté.** Le critère était une baisse de 10 % de la MAE des lignes
« même produit » sur « réseau et lancements ». Le test-dev n'en compte que 12 lignes : ce n'est pas mesurable, et
rien ne justifie de l'implémenter. Sur ces lignes, les ventes des magasins ne sont jamais réparties entre
produits.

## 6. Ruptures, fermetures, changements de régime

**Scénario « interruptions ».** Les jours de fermeture sont **inconnus** et comptés comme tels, jamais comme des
ventes nulles. La sélection a retenu `weekday_mean` sur la validation. ETS fait mieux au test-dev sur hausse
durable (−8 %) et variation progressive (−10 %), mais moins bien sur baisse durable (+3 %).

ETS est déjà un candidat de la sélection. Une « adaptation » qui le choisirait après avoir lu le test-dev serait
un choix a posteriori, interdit. L'adaptation par pondération récente (B1) est rejetée en L11-BIS (−23 %).

**Aucune adaptation n'est adoptée.** Aucune anomalie n'est supprimée automatiquement.

## 7. Promotions

L'existant ne réunit pas les conditions d'un modèle secondaire de simulation :
- aucune validation séparée de l'effet promotionnel n'est possible sans plan historique connu à l'origine ;
- l'effet causal n'est pas identifiable sur des promotions simultanées aux pics.

L'indisponibilité est affichée avec son motif. Quand le modèle retenu n'utilise pas les variables planifiées,
`plan_used = false` et l'interface affiche « ce n'est pas une mesure de l'effet de la promotion » (D-M04-59,
`series.js`, test `test_web_api`). Dans le scénario « promotions fréquentes », c'est ETS qui est retenu, donc la
simulation y est indisponible.

## 8. Tests et CI

Tests ajoutés :
- `test_m04_l12_defects.py` (3 tests, ML-49, xfail stricts au `8e250c1`, non-régressions ensuite) ;
- `test_m04_l12_cold_start.py` (7 tests) ;
- `test_m04_l12_zero_rule.py` (7 tests, dont la concordance entre la règle du moteur et celle du banc).

La suite complète et la CI sont citées dans le commit de clôture du lot (`PLAN_CONSOLIDATION_FINALE.md`).

## 9. Décisions du propriétaire

1. Z1 est active par défaut sur les nouveaux runs. Elle peut être désactivée par espace
   (`forecasting.zero_rule: false`), notamment pour un commerce de pièces détachées où une prévision nulle après
   56 jours sans vente serait jugée trop prudente.
2. Rattacher les unités à la validation (et pas seulement à la production) : chantier distinct, hors L12.
