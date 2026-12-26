# Module 04 — Protocole de la consolidation complémentaire (pré-enregistré)

Ce protocole répond à la demande du propriétaire du 26 décembre 2026, « Consolidation complémentaire M04 avant
clôture définitive ». Il est commité **avant toute mesure** des lots K1 à K6.

Branche : `feature/module-04-consolidation-complementaire`, issue de `d239c39`. La PR #28 n'est pas fusionnée :
elle reste en brouillon, dans l'état validé.

Invariants :

- le verdict L11 reste 7/9, NO GO ; le critère C5 historique et son verdict restent inchangés ;
- les jeux finaux restent scellés, et `HORIZON_M04_L15_AUTORISE` reste désactivée ;
- aucune fusion ni nouvelle validation finale sans autorisation ;
- aucun Docker local, aucun nouveau venv, un seul traitement lourd à la fois ;
- aucun réentraînement automatique ;
- le module 05 n'est pas commencé.

## 0. Pistes écartées sans hypothèse nouvelle

Elles ne sont **pas** rejouées :

| Piste | Raison |
|---|---|
| Combinaison 1/weekly_WAPE (C1) | Rejetée en L11-BIS (D-M04-82). |
| Routage par classe (C2) | Rejeté en L11-BIS (D-M04-82). |
| Tendance amortie sur la moyenne par jour de semaine (B1) | Rejetée en L11-BIS (D-M04-82). |
| H1 (probabilité × taille) | Rejetée en L12 (D-M04-84). |
| Niveau relatif au magasin | Rejeté en L12 (D-M04-84). |
| Adaptation aux ruptures de régime par choix de modèle | Rejetée en L12 (D-M04-84). |
| `partage` (V1) | Rejeté en L11-BIS : il réduit la sélection à 2 origines. |
| Abaisser `MIN_ORIGINS`, `n_min(τ)`, la purge, ou réutiliser la sélection pour l'étalonnage | Interdit. |

## 1. Graines de développement nouvelles

Elles ne sont jamais utilisées ailleurs : contrôle `grep` au `d239c39`, et test
`test_final_seeds_unreachable_from_dev_scripts`.

| Lot | Ajustement | Vérification (consultée une fois) |
|---|---|---|
| K3 intervalles courts | 32101, 32102, 32103 | 32201, 32202, 32203 |
| K4 saisonnalité | 32301, 32302, 32303 | 32401, 32402, 32403 |
| K2 surveillance (simulation) | 32501 + tirage (200 tirages) | 32601 + tirage (200 tirages) |

Les graines A et B de L11-BIS (30101 à 30203) sont déjà consultées. Elles ne servent qu'à l'exploration de K3
(§4.2), jamais à une décision.

## 2. K1 — Conservation du journal des prévisions émises

Il s'agit d'ingénierie : aucune hypothèse statistique.

**Mécanisme.** Archivage explicite, jamais automatique, des émissions dont l'origine est antérieure à une date
donnée. Pour chaque mois d'origine, une archive `journal/archive/<AAAA-MM>.zip` est créée.

- Elle est compressée en deflate et contient **les fichiers d'origine octet pour octet**.
- Son manifeste donne, pour chaque fichier, l'empreinte SHA-256 et la taille.
- Les fichiers libres ne sont retirés qu'**après** relecture complète de l'archive et vérification de toutes les
  empreintes. Un échec laisse tout en place.
- Le mode simulation est le mode par défaut.

**Lecture.** `journal.scan` et `load_rows` lisent les émissions libres et archivées de façon transparente. Le suivi
et l'évaluation des anciennes prévisions sont donc inchangés.

**Aucune suppression de contenu.** Il n'y a pas de purge. Une émission n'est jamais réécrite : une émission
archivée ne peut pas être réémise différemment, car l'identifiant existe déjà.

**Isolation.** Une archive vit dans le dossier du run, donc de l'espace et de l'organisation. Aucun chemin hors du
dossier `journal/` n'est accepté, y compris un nom d'archive ou un membre de zip avec `..`.

**Critères de livraison (tests) :**

- suivi identique avant et après archivage ;
- empreintes vérifiées ;
- échec simulé au milieu de l'écriture : aucun fichier perdu ;
- archive corrompue : signalée et comptée, jamais ignorée en silence ;
- idempotence ;
- refus des chemins sortants.

**Mesure.** Taux de compression sur le journal synthétique du banc L14 : un an, 1 000 séries. Le résultat est
publié, quel qu'il soit.

## 3. K2 — Surveillance : hausses durables et dégradations

**Constat de méthode.** Le banc L13 (`experiment_m04_l13_alerts.py`) ne lit le statut qu'une fois, après 9
semaines. Or la prévision (moyenne sur 8 semaines) absorbe alors la hausse. Le **délai** de détection n'est pas
mesuré, et le taux de détection dépend de la date de lecture.

**Évaluation corrigée.** Le statut est calculé **chaque semaine**, comme à chaque consultation du produit, pendant
12 semaines après la mise en service. On mesure :

- le taux de détection à 4 et à 8 semaines ;
- le délai médian de détection ;
- les faux positifs, c'est-à-dire au moins une alerte en 12 semaines sur un scénario stable ;
- le taux d'alertes par semaine.

**Scénarios, avec 4 et 30 séries :**

- stable ;
- erratique ;
- hausse ×1,5 et baisse ×0,6 à partir de la semaine 1 ;
- hausse ×1,3 progressive ;
- historique court : 4 semaines de référence au lieu de 8 ;
- ventes intermittentes : 25 % de jours vendus, taille Poisson(3) + 1.

La prévision simulée est la moyenne glissante sur 8 semaines, comme `weekday_mean`. Le niveau de référence est
celui de L13.

**Règle candidate unique, R-DURABLE, explicable.** On calcule l'écart relatif hebdomadaire
`e = (réel − prévu) / prévu`. Si les **3 dernières semaines** mesurables sont toutes au-delà de l'étendue des écarts
des semaines de référence (test), et du **même côté**, le statut passe à `watch` avec le motif « vos ventes sont
durablement au-dessus (ou au-dessous) de la prévision depuis 3 semaines ».

- La règle ne vaut que si la prévision des 3 semaines vaut au moins `n_min(0,9)` = 50 unités, sinon : non évaluée.
- Elle s'ajoute aux règles L13, dont les seuils restent inchangés.
- Ses paramètres (3 semaines, étendue de référence, 50 unités) sont fixés ici et ne seront pas ajustés.

**Adoption.** Elle est jugée sur les tirages d'ajustement, puis confirmée sur les tirages de vérification. Les
quatre conditions doivent être remplies :

1. faux positifs sur « stable » ≤ 5 % en 12 semaines, à 4 et à 30 séries ;
2. faux positifs sur « intermittent » (même ventes, sans changement) ≤ 10 % ;
3. détection de la hausse ×1,5 dans les 8 semaines ≥ 80 % à 30 séries, sans recul par rapport à la règle actuelle
   à 4 séries ;
4. aucune hausse des faux positifs de la règle actuelle sur « erratique » de plus de 5 points.

Sinon, la règle n'est pas adoptée et le résultat est publié tel quel.

## 4. K3 — ML-45 : historique court et distributions discrètes

### 4.1 Critère complémentaire C5-D, qui ne remplace pas C5

Pour une variable discrète, q est un quantile τ si et seulement si F(q⁻) ≤ τ ≤ F(q), c'est-à-dire
P(Y < q) ≤ τ ≤ P(Y ≤ q). Ce critère suit la définition des quantiles et l'évaluation des prévisions de comptage :
Czado, Gneiting et Held (2009), *Predictive model assessment for count data*, Biometrics 65, transformée PIT
randomisée.

Une fourchette **exacte** sur des ventes souvent nulles couvre au-delà de son niveau nominal sous la règle
inclusive (`RAPPORT_MISSION_ML45_UNITES.md` §2.4). C5-D juge donc chaque **borne** :

- pour τ ∈ {0,025 ; 0,1 ; 0,9 ; 0,975}, on vérifie P̂(Y < q_τ) ≤ τ + m et P̂(Y ≤ q_τ) ≥ τ − m ;
- la marge est m = 2·√(τ(1−τ)/n) + 0,01 ;
- le terme binomial à 2 σ s'ajoute à 1 point pour la dépendance entre lignes d'une même origine ;
- le critère se lit au cumul **et** par classe de fréquence des zéros : 0, et plus de 30 % ;
- une classe de moins de n_min(τ) lignes est publiée et non jugée ;
- la pinball 10/50/90 et la largeur sont publiées à côté.

C5 historique (couverture 80 % inclusive dans [75 % ; 85 %]) reste calculé et publié, et son verdict L11 ne change
pas.

### 4.2 Exploration, sans décision

C5-D est calculé sur les 12 runs du diagnostic ML-45 (graines A et B, `anterieur`, 160 et 180 jours). Cette lecture
sert seulement à vérifier que le critère est calculable. Elle ne décide de rien, car ces graines sont déjà
consultées.

### 4.3 Hypothèse H-K3 : étalonnage à plusieurs origines

L'étalonnage `anterieur` existe et est testé : il ajoute 2 origines antérieures à la validation, sans réutiliser la
sélection. Son comportement sur faibles volumes et près de zéro est le suivant :

- la borne basse est tronquée à 0 ;
- les tables sont mutualisées pour tout l'espace, par tranche de niveau prévu ;
- un niveau sous n_min(τ) reste en abstention.

**Hypothèse.** Avec `anterieur`, les fourchettes des historiques de 160 et 180 jours satisfont C5-D.

**Mesure.** Graines d'ajustement 32101 à 32103 ; en cas de succès, vérification sur 32201 à 32203, consultée une
fois.

**Critère de largeur.** La largeur relative 80 % ne doit pas dépasser 1,25 × celle des historiques de 365 jours
`bloc`, sur les mêmes graines d'ajustement (descriptif, 3 runs).

**Non-régression longue.** `anterieur` ne s'applique qu'avec moins de 2 origines par défaut : les historiques de 365
jours et plus sont inchangés par construction, comme le vérifie un test existant.

**Décision.** Si C5-D (cumul et classes jugées) et le critère de largeur sont satisfaits sur les deux groupes, à 160
et à 180 jours, la stratégie par défaut des historiques courts devient `anterieur` dans la branche.

- Effectifs minimaux et `MIN_ORIGINS` inchangés.
- L'abstention reste la règle quand un niveau manque d'effectif.
- Fusion soumise au propriétaire.

Sinon, l'abstention est conservée et ML-45 reste ouvert.

### 4.4 Variante conditionnelle V-ZERO

Elle n'est mesurée que si H-K3 échoue sur la classe « zéros > 30 % » **seule**, en étant satisfaite sur la classe
« sans zéro ».

- Les tables d'étalonnage sont ajustées séparément pour les séries à plus de 30 % de zéros sur leur historique
  d'étalonnage, et pour les autres.
- Une table sous n_min(τ) retombe sur la table mutualisée, avec un motif. C'est une mutualisation au sein de
  l'espace, stratifiée par la masse à zéro.
- Mêmes graines et mêmes critères.

Sans cette condition, V-ZERO n'est pas mesurée.

## 5. K4 — ML-46 : saisonnalité annuelle

**Constat (audit du code).** `global_gbm.YEARLY_MIN_DAYS` = 730 jours d'**apprentissage**. Sur une entreprise de
730 jours, l'apprentissage couvre environ 548 jours : les variables « an dernier » ne sont jamais construites, alors
que le profil `saison_tendance` porte une saison annuelle. Aucun lot précédent n'a testé ce point.

**Hypothèse H-S1.** Construire les variables « an dernier » dès 365 + 56 jours d'apprentissage, soit 421 jours. Une
ligne sans an dernier connu garde une valeur manquante, gérée par LightGBM, jamais inventée.

**Mesure.** Entreprises de 730 jours, graines 32301 à 32303, puis vérification sur 32401 à 32403. On compare l'état
actuel (730) et H-S1 (421), à configuration égale par ailleurs.

**Règle d'adoption** (celle de L11-BIS §2 pour ML-46), sur le test de développement :

1. ratio `saison_tendance` / meilleure baseline ≤ 1,05 en moyenne ;
2. aucun autre profil dégradé de plus de 2 % (relatif) ;
3. weekly_WAPE global non dégradé ;
4. rejet si le gain global est inférieur à 1 % et pas meilleur sur toutes les graines.

S'y ajoute une confirmation sur données réelles (K5, Online Retail II, 2 ans) : aucune dégradation du weekly_WAPE
global de plus de 2 %. Sinon, H-S1 n'est pas adoptée.

**Ventes rares.** Aucune nouvelle méthode ponctuelle n'est essayée, faute d'hypothèse nouvelle (D-M04-84). Leur
qualité probabiliste est traitée par C5-D par classe de zéros (K3).

## 6. K5 — Données commerciales réelles publiques

### 6.1 Jeux retenus

Ils sont sans donnée personnelle identifiable, après retrait des colonnes concernées.

| Jeu | Source | Licence | Comportement | Écart au contrat Horizon |
|---|---|---|---|---|
| **Online Retail II** | UCI Machine Learning Repository, DOI 10.24432/C5CG6D (Chen, 2012) | CC BY 4.0 (attribution) | Vente en ligne (Royaume-Uni), cadeaux, clientèle surtout professionnelle, déc. 2009 à déc. 2011, saison de Noël | Transactions et non ventes journalières. Annulations (facture « C ») et quantités négatives. Identifiant client pseudonyme, **jamais lu ni conservé**. Pas de magasin, donc magasin unique implicite. |
| **Iowa Liquor Sales** | data.iowa.gov, jeu `m3tr-qhgy` (Iowa Alcoholic Beverages Division) | CC0 1.0 (domaine public), à reconfirmer sur la page du jeu au téléchargement | Magasin × produit × jour, plusieurs magasins | Ce sont les **achats des magasins auprès de l'État** (commandes, livraisons), et non les ventes aux consommateurs : jours de commande, zéros structurels. Noms et adresses des magasins retirés ; seul le numéro est gardé. |

Les jeux ne sont **jamais versionnés**. Ils sont stockés hors du dépôt, dans
`%LOCALAPPDATA%\Horizon-QA\datasets-publics\<jeu>\`, avec un manifeste : URL, licence, date, SHA-256 du brut,
filtres appliqués.

### 6.2 Échantillons représentatifs (ressources de la machine)

**Online Retail II.**

- Ventes brutes : quantités positives hors annulations. Les annulations et les retours sont comptés et publiés, et
  ne deviennent jamais une demande.
- Agrégation au jour et au produit, sur un magasin unique.
- 60 produits : les 60 codes les plus souvent vendus sur la **période de développement seulement**. Les codes
  techniques (frais de port, ajustements, `POST`, `M`, `D`, `BANK CHARGES`…) sont exclus et comptés.
- Prix : prix unitaire moyen du jour, observé ; le scénario est sans plan.
- Jours sans facture : 0 si la boutique a facturé ce jour-là, inconnu sinon (boutique fermée).

**Iowa Liquor Sales.**

- 12 magasins tirés avec une graine fixe parmi ceux actifs sur toute la période du 01/01/2023 au 30/06/2025.
- Pour chacun, les 10 produits les plus achetés sur la période de développement.
- Quantité : `sale_bottles` ; prix : `state_bottle_retail`.
- Un jour sans facture vaut 0 ; la décision est documentée, et ce choix est lui-même une hypothèse de demande.

### 6.3 Jeu indépendant réservé à la validation finale (scellé)

| Jeu | Jeu final scellé | Période de développement |
|---|---|---|
| Online Retail II | les 13 dernières semaines (du 10/09/2011 au 09/12/2011) | antérieure à cette date |
| Iowa | les 13 dernières semaines de la période et 4 magasins supplémentaires, disjoints des 12 de développement, tirés avec la même graine | antérieure, sur les 12 magasins |

- Le script de préparation écrit la partie finale dans `sealed/`. Il publie son empreinte et ne la relit jamais.
- Les scripts de développement n'ont aucun chemin vers `sealed/`, ce que vérifie un test.
- La lecture de cette partie exige une autorisation datée du propriétaire et une variable dédiée,
  `HORIZON_M04_REEL_FINAL_AUTORISE`.

### 6.4 Étapes et mesures (développement seulement)

1. **Audit et contrôle qualité** : volumes, dates, doublons, valeurs négatives, codes techniques, jours inconnus,
   fréquence des zéros, unités et devise (GBP, USD).
2. **Ingestion par le module 03** : lecture par le lecteur unifié, mapping, rapport qualité et normalisation
   (`src/ingestion`) dans un espace QA isolé. Toute question bloquante est publiée. Aucune décision destructrice
   n'est prise d'office.
3. **Séparation temporelle stricte** par `plan_splits`, sur la seule période de développement.
4. **Moteurs.** L00 et M04 avec le runner L11, en sous-processus borné à 2 Gio, l'un après l'autre. Baselines
   `naive`, `seasonal_naive` et `weekday_mean`.
5. **Mesures** :
   - weekly_WAPE par horizon (h1-7, h8-14, h15-28) et par classe de profil calculée par le moteur ;
   - biais ;
   - couverture 80 % et 95 %, et C5-D ;
   - pinball ;
   - temps et RSS.
6. **Lecture.** Le résultat est descriptif, sans critère de réussite. Il est publié tel quel, favorable ou non.
   Il sert à la confirmation de H-S1 (§5) et à la proposition de validation finale.

## 7. Ordre, arrêt et livraison

**Ordre** : K1, K2, K3, K4, K5, puis K6 (rapport). Un seul traitement lourd à la fois, un push par lot cohérent. La
suite complète tourne en CI.

**Arrêt.** Chaque hypothèse est mesurée une fois sur l'ajustement et confirmée une fois sur la vérification. Aucun
paramètre n'est réajusté après lecture.

**Rapport K6** : `RAPPORT_CONSOLIDATION_COMPLEMENTAIRE.md`. Il présente :

- les améliorations démontrées et les résultats défavorables ;
- les résultats réels ;
- les limites restantes ;
- une proposition de validation finale, non ouverte.

## 3-bis. K2 — Amendement daté du 26/12/2026, enregistré avant la mesure de H-K2b

**Résultat de §3, groupe d'ajustement** (`benchmark/k2_surveillance_ajustement.json`, journal 302) :
R-DURABLE est **rejetée**. Ses faux positifs propres sur « stable » valent 5,5 % à 4 séries et 8,0 % à 30 séries,
au-delà de la limite de 5 %. Le groupe de vérification n'est pas consulté.

La lecture semaine par semaine montre en revanche deux faits :

- la hausse ×1,5 est détectée par la règle actuelle dans 100 % des tirages, avec un délai médian de 2 semaines.
  Le « 5,5 % » de SUIVI-HAUSSE venait de la lecture unique après 9 semaines ;
- la règle actuelle alerte sans changement sur les ventes intermittentes dans 99 % et 65,5 % des tirages. Le
  diagnostic par motif attribue ces alertes à la règle de biais (171 et 114 tirages sur 200). C'est le défaut
  ML-54, reproduit en xfail strict.

**Hypothèse H-K2b : seuil de biais qualifié par le bruit.**

- La règle de biais alerte si |b − b_réf| > max(10 % ; Z·√(φ̂ / F₄)), avec Z = 2,5.
- F₄ est la prévision cumulée des 4 dernières semaines.
- φ̂ est la dispersion de Pearson des totaux hebdomadaires de la référence : φ̂ = Σ_w (A_w − F_w)² / Σ_w F_w, sur
  les semaines de test de prévision positive, avec un plancher de 1.

**Justification.**

- Sans changement, A₄ ≈ F₄ avec une variance ≈ φ·F₄ (quasi-Poisson), donc l'écart-type de b ≈ √(φ / F₄).
- La dispersion lue sur la référence inclut l'erreur propre du modèle, ce qui correspond à la promesse du test.
- Le plancher de 1 évite qu'une référence peu dispersée par hasard rende la règle trop sensible.
- Z = 2,5 correspond à un bilatéral d'environ 1,2 % par lecture.
- L'écart minimal de 10 % est conservé. Les autres règles et seuils de L13 sont inchangés.
- Une référence sans réels ni prévisions hebdomadaires (rapport antérieur) garde la règle d'avant, et le motif
  est publié.

**Comparaison.** On compare la règle actuelle (`tracking.py` au `d239c39`) et la règle corrigée, sur les mêmes
tirages et les mêmes scénarios qu'au §3. La référence garde `bias_pct` = 0, comme en L13 et au §3.

**Adoption.** La règle corrigée est jugée sur les tirages d'ajustement, puis confirmée une fois sur les tirages de
vérification. Toutes les conditions suivantes doivent être remplies, à 4 et à 30 séries :

| Condition | Exigence |
|---|---|
| a | faux positifs sur « intermittent » (au moins une alerte en 12 semaines) au moins divisés par deux |
| b | faux positifs sur « stable » et « court_stable » en hausse d'au plus 1 point |
| c | détection à 8 semaines de « hausse », « baisse » et « court_hausse » au plus 2 points sous la règle actuelle |
| d | détection à 8 semaines de « hausse_progressive » au plus 5 points sous la règle actuelle |

« intermittent_hausse » est publié avec la discrimination, c'est-à-dire la détection moins les faux positifs
d'« intermittent ».

**Échec.** ML-54 reste ouvert et le résultat est publié.

## 6-bis. K5 — Amendement daté du 26/12/2026 (Iowa), enregistré avant tout téléchargement

**Constat.** Le portail data.iowa.gov a migré vers l'Iowa Data Hub, et l'API Socrata `m3tr-qhgy` répond 404.

**Sources.** Les jeux annuels sont publiés sur `https://idh-be.iowa.gov/api/v1/datasets/<id>/rows.csv` (zip) :

| Année | Identifiant |
|---|---|
| 2024 | 1261 |
| 2025 | 1262 |

La licence publiée au catalogue data.gov est **CC BY 4.0**, avec attribution : State of Iowa, Alcoholic Beverages
Division. Elle est à reconfirmer dans les métadonnées au téléchargement. Elle remplace la mention CC0 du §6.1.

**Lecture préalable.** Seul un extrait de 1,5 Ko de 2025, en-tête et 6 lignes d'un magasin, a été lu pour connaître
les colonnes. La colonne `state_bottle_retail` y est vide.

**Période.** Du 01/01/2024 au 31/12/2025.

- Développement : jusqu'au 30/09/2025.
- Jeu final scellé : du 01/10/2025 au 31/12/2025 pour les magasins de développement, et toute la période pour 4
  magasins disjoints.

**Magasins.** Ils sont choisis sur la seule période de développement, parmi ceux qui ont au moins une facture sur
au moins 80 % des semaines. 16 magasins sont tirés avec la graine 32801 : les 12 premiers servent au développement,
les 4 derniers au jeu final.

**Produits.** Les 10 produits les plus achetés (`sales_bottles`) de chaque magasin, sur la période de
développement.

**Prix.** `sales_dollars / sales_bottles` du jour, pondéré par les bouteilles, puisque `state_bottle_retail` est
vide.

**Jour sans achat.** Entre la première et la dernière date, il vaut 0. Ce sont des commandes : un jour sans
commande est un 0 réel d'achat, pas un jour inconnu. Ce n'est pas la demande des consommateurs, ce que la lecture
des résultats rappelle.

**Online Retail II.** Pas de changement. Source :
`https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip`.
