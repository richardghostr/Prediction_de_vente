# Module 04 — Rapport de la consolidation complémentaire (K1 à K6)

Date : 26/12/2026. Branche `feature/module-04-consolidation-complementaire`, partie de `d239c39` (PR #28 non
fusionnée), PR brouillon #29 vers `main`. Protocole pré-enregistré : `PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md`
(`7a9eadd`), amendements datés §3-bis (K2) et §6-bis (K5), tous deux enregistrés avant la mesure concernée.

**Rien n'est fusionné. Aucune validation finale n'est ouverte.** Les deux jeux finaux synthétiques (L11, consommé ;
L15, préparé) et les parties scellées des jeux réels sont restés fermés ; `HORIZON_M04_L15_AUTORISE` et
`HORIZON_M04_REEL_FINAL_AUTORISE` ne sont jamais positionnées. Le module 05 n'est pas commencé.

Statuts employés : **documenté** (écrit), **implémenté** (code), **testé** (test exécuté), **observé** (mesure
de banc citée avec son journal).

## 1. Synthèse

| Lot | Sujet | Résultat | Statut |
|---|---|---|---|
| K1 | Conservation du journal des prévisions émises | Archivage mensuel vérifié, ×2,45 sur la taille, aucune perte d'évaluabilité | implémenté, testé, observé |
| K2 | Surveillance : hausses durables, faux positifs | R-DURABLE **rejetée** ; H-K2b **adoptée** (ML-54 résolu) : faux positifs intermittents 99 % → 37 % | implémenté, testé, observé |
| K3 | ML-45 : historique court, valeurs discrètes | Critère complémentaire C5-D publié ; H-K3 **rejetée** ; V-ZERO non mesurée ; abstention conservée | implémenté, testé, observé |
| K4 | ML-46 : saisonnalité annuelle (H-S1) | **Rejetée** par la règle r4 (gain 0,54 %, une graine inchangée) | observé |
| K5 | Données commerciales réelles publiques | Deux jeux, ingestion M03, M04 et L00 mesurés ; **ML-55 constaté** | observé, testé |
| K6 | Rapport, registres | ce document | documenté |

Améliorations démontrées : **K1** et **H-K2b**. Résultats défavorables publiés : R-DURABLE, H-K3, H-S1, biais sur
les achats intermittents réels, ML-55.

## 2. K1 — Conservation du journal

**Besoin.** Le journal (`src/evaluation/journal.py`, D-M04-85) n'est jamais réécrit et grandit sans limite
(JOURNAL-TAILLE).

**Implémenté** (`3ef933e`) : `journal.archive(run_dir, before, execute=False)`.
- Simulation par défaut. Le plan donne les émissions, les archives et les octets.
- Une archive par mois d'origine, `journal/archive/<AAAA-MM>[-k].zip` (deflate niveau 9), avec un manifeste :
  schéma, SHA-256 et taille de chaque membre.
- Une archive existante n'est jamais réécrite (suffixe `-k`).
- L'écriture est atomique : fichier temporaire, relecture complète vérifiée, puis `os.replace`. Les fichiers
  libres ne sont retirés qu'après cette vérification.
- Les réels figés (`.actuals.csv`) restent libres.
- Lecture transparente : `scan` et `load_rows` lisent l'archive et vérifient l'empreinte du membre. Un membre
  altéré est refusé (« membre altéré ») et une archive illisible est comptée, jamais ignorée.
- `record` refuse de réémettre une émission déjà archivée.

**Isolement et données personnelles.** L'archivage opère dans le dossier du run d'un espace, donc d'une seule
organisation. Il ne supprime aucune donnée : il déplace les mêmes octets dans une archive vérifiée. Aucun
déclenchement automatique n'existe.

**Testé.** 11 tests `test_m04_k1_journal_archive.py` :
- simulation ;
- suivi identique avant et après ;
- octets d'origine conservés ;
- pas de réémission ;
- idempotence ;
- panne pendant l'écriture sans perte ;
- archive corrompue comptée ;
- membre altéré détecté ;
- noms de chemin refusés.

Ces tests passent avec ceux de L13 et L14 (journal 310 : 54 réussis).

**Observé** (`benchmark/k1_journal_archive.json`, journal 301). Banc : 1 000 séries, 52 émissions de 90 jours avec
fourchettes.

| Mesure | Avant | Après |
|---|---|---|
| Taille | 704,2 Mo | 287,0 Mo (×2,45) |
| Octets par ligne | 150,5 | 61,3 |
| Lecture complète | 13,2 s | 15,0 s |

L'écriture du banc a pris 63 s et l'archivage 60,9 s. Le ratio est modeste parce que les nombres sont écrits en
pleine précision ; c'est le prix de l'évaluabilité exacte.

**Limite.** Aucun outil de console n'appelle `archive` : il faut un appel explicite. Proposition au §8.

## 3. K2 — Surveillance des prévisions

Banc semaine par semaine (`experiment_m04_k2_monitoring.py`), 200 tirages par scénario, 12 semaines, 4 et 30
séries. Graines : ajustement 32501 + tirage, vérification 32601 + tirage.

**Constat préalable.** La « hausse ×1,5 détectée à 5,5 % » de L13 (SUIVI-HAUSSE) était un artefact de lecture
unique. Lue chaque semaine, la règle actuelle détecte une hausse ×1,5 dans 100 % des tirages, avec un délai médian
de 2 semaines. Le vrai défaut est ailleurs : les faux positifs.

| Cas | Règle actuelle |
|---|---|
| Stable | 16 à 20 % |
| Historique court | 40 % (4 séries) |
| Intermittent stable | 99 % (4 séries), 65,5 % (30 séries) |

**R-DURABLE** (règle de niveau durable) a été **rejetée** sur l'ajustement (journal 302) : ses faux positifs propres
dépassent 5 % (5,5 % à 4 séries, 8,0 % à 30).

**H-K2b adoptée** (amendement §3-bis, journaux 303 et 304 ; `cca2607`). Le seuil de biais passe de 10 % fixe à
max(10 % ; 2,5·√(φ̂/F₄)) :
- φ̂ est la dispersion de Pearson des totaux hebdomadaires de la référence (plancher 1) ;
- F₄ est la prévision cumulée des 4 semaines.

Le seuil suit donc le bruit attendu ; il est expliqué en mots dans le guide, et aucun réentraînement automatique
n'existe.

| Faux positifs (12 semaines) | Ajustement actuel → H-K2b | Vérification actuel → H-K2b |
|---|---|---|
| Intermittent stable, 4 séries | 99 % → 37 % | 100 % → 38,5 % |
| Intermittent stable, 30 séries | 65,5 % → 28 % | 64,5 % → 28 % |
| Stable, 4 séries | 17 % → 16,5 % | 20,5 % → 19,5 % |
| Court stable, 4 séries | 40 % → 38 % | 40,5 % → 39,5 % |

Inchangé : la détection des hausses et des baisses ×1,5, à 100 % avec un délai médian de 2 semaines. Hausse
progressive à 4 séries : 99,5 % → 97,5 % (délai 4 → 5 semaines).

**Limite publiée.** Pour une hausse sur des ventes intermittentes à **4 séries**, la détection tombe de 100 % à
23 % (ajustement) et 26 % (vérification). L'écart entre détection et fausse alerte devient négatif (−0,18) : à ce
volume, une hausse ne se distingue plus du bruit. À 30 séries, elle reste à 97 % et l'écart passe de 0,355 à 0,685.

ML-54 est **résolu**. Le test d'égalité complète de la référence (`tests/unit/test_tracking.py`) a été mis à jour
avec la valeur exacte du nouveau champ (`a0d5d76`, CI de nouveau verte).

## 4. K3 — ML-45 : historiques courts et distributions discrètes

**C5-D**, critère complémentaire, implémenté dans `uncertainty.discrete_check` et testé (6 tests). Il suit la
définition d'un quantile discret, P(Y < q) ≤ τ ≤ P(Y ≤ q) (Czado, Gneiting et Held, 2009) :
- marge 2·√(τ(1−τ)/n) + 0,01 ;
- jugé au cumul et par classe de zéros ;
- abstention sous n_min.

**C5 historique et son verdict L11 sont inchangés.**

**H-K3 rejetée** (journaux 306 et 307, `benchmark/k3_ajustement.json`). Étalonnage `anterieur` à plusieurs
origines, graines 32101 à 32103 :

| Historique | C5-D au cumul | Classe sans zéro | Largeur relative 80 % (plafond 0,907) |
|---|---|---|---|
| 160 jours | satisfait | **échec** : bornes 2,5 % et 97,5 % jamais franchies (queues trop larges) | 0,90, satisfaite |
| 180 jours | satisfait | **échec** (mêmes bornes, et q0,9 trop haut) | **0,96**, dépassée |

- La condition de V-ZERO (échec sur la seule classe « plus de 30 % de zéros ») n'est pas remplie : V-ZERO n'est
  pas mesurée.
- La vérification (32201 à 32203) n'est pas ouverte.
- L'abstention est conservée et **ML-45 reste ouvert**.

**Constat annexe.** La référence 365 jours `bloc` échoue elle aussi à C5-D sur la classe « plus de 30 % de zéros »,
à q0,9 (P(Y ≤ q) = 0,938, au-dessus de τ + m). C5-D est plus exigeant que C5 sur des ventes intermittentes : il
signale une borne haute prudente, jamais une sous-couverture.

## 5. K4 — ML-46 : saisonnalité annuelle (H-S1)

Constat de code : `global_gbm.YEARLY_MIN_DAYS` = 730 jours d'apprentissage. Une entreprise de 730 jours n'apprend
que sur environ 548 jours, et les variables « an dernier » ne sont jamais construites.

H-S1 les active dès 421 jours. Banc `experiment_m04_k4_yearly.py` (export `git archive` où seule la constante
change), graines 32301 à 32303, journaux 308 et 311.

| Mesure (prévision livrée, h1-7) | Actuel | H-S1 |
|---|---|---|
| weekly_WAPE global | 0,0883 | 0,0878 (gain 0,54 %) |
| `saison_tendance` / meilleure baseline | 0,961 | 0,921 |
| Pire autre profil | — | `ruptures_stock` +1,2 % |
| Graines meilleures | — | 2 sur 3 (32303 identique : ETS retenu dans les deux codes) |
| LightGBM seul | 0,0886 / 0,0931 / 0,0856 | 0,0869 / 0,0909 / 0,0846 |
| Temps d'entraînement | 207 à 379 s | 267 à 401 s (jusqu'à ×1,9) |

r1 à r3 sont satisfaites, mais la règle **r4 rejette** : le gain est inférieur à 1 % et pas meilleur sur toutes les
graines. H-S1 n'est pas adoptée, aucun paramètre n'est réajusté et la vérification n'est pas ouverte. La
confirmation sur données réelles n'a plus d'objet et n'est pas mesurée. **ML-46 reste ouvert.**

## 6. K5 — Données commerciales réelles publiques

### 6.1 Jeux, licences, provenance

| Jeu | Source | Licence (reconfirmée le 26/12/2026) | Brut (SHA-256 au manifeste) |
|---|---|---|---|
| Online Retail II | UCI, DOI 10.24432/C5CG6D (Chen, 2012) | CC BY 4.0 (page UCI) | 45,6 Mo, `572e3627…` |
| Iowa Liquor Sales 2024 et 2025 | Iowa Data Hub (jeux 1261 et 1262), State of Iowa, Department of Revenue | CC BY 4.0 (catalog.data.gov, pages 2024 et 2025) ; l'entrée parente du catalogue indique CC0 ; les métadonnées du Data Hub ne précisent rien | 551,6 Mo `a2c6e53a…` ; 536,0 Mo `d1dd4641…` |

Les fichiers sont stockés hors du dépôt, dans `%LOCALAPPDATA%\Horizon-QA\datasets-publics\`, avec le marqueur
`.horizon-owner.json`. **Rien n'est versionné.**

Colonnes jamais chargées :
- Online Retail II : identifiant client, description ;
- Iowa : nom et adresse des magasins.

### 6.2 Audit et ingestion par le module 03

**Online Retail II** (journal 313, `realdata_m04_k5.py`). Audit du brut :
- 1 067 371 lignes ;
- 19 165 lignes d'annulation ;
- 22 520 quantités négatives ;
- 6 025 prix nuls ou négatifs ;
- 5 986 lignes de codes techniques.

Recouvrement des deux feuilles du 01/12 au 09/12/2010. Il est retiré par **soustraction exacte** (ligne, rang
d'occurrence) : 22 523 lignes. Une première règle, corrigée dans `c04213d` avant toute mesure, retirait aussi des
doublons internes (27 472 lignes).

Extrait de développement :
- 60 produits, choisis sur la seule période de développement ;
- 104 243 lignes, lues par le lecteur unifié (aucune ambiguïté) ;
- `normalize` : aucune décision bloquante ; défauts appliqués : ventes brutes, 1 646 retours à part, 120 prix
  inconnus ;
- 38 586 jours-série.

Les jours sans facture de la boutique (7 241) sont inconnus selon le protocole §6.2. Ce sont presque tous les
samedis.

**Iowa** (journaux 314 et 315). Audit du brut :
- 5 081 595 lignes ;
- 5 383 lignes à bouteilles négatives ;
- 2 353 magasins et 6 464 produits ;
- 959 magasins actifs au moins 80 % des semaines de développement.

16 magasins sont tirés (graine 32801) : 12 pour le développement, 4 pour le jeu scellé. L'extrait de développement
compte 10 produits par magasin, soit 120 séries sur 637 jours.

Le module 03 pose une question bloquante, `returns.net_only` (17 jours nets négatifs). Seule l'option « net » est
admise ; elle est décidée explicitement et publiée. Les 17 jours restent inconnus, jamais ramenés à zéro. 93,3 % des
jours connus sont nuls : ce sont des commandes hebdomadaires des magasins, **pas la demande des consommateurs**.

**Parties scellées** (écrites une fois, empreinte publiée, jamais relues ; test `test_m04_k5_sealed.py`) :
- Online Retail II : du 10/09 au 09/12/2011, 17 182 lignes ;
- Iowa : du 01/10 au 31/12/2025 sur les 12 magasins, plus toute la période pour 4 magasins disjoints.

### 6.3 Résultats (développement seulement, descriptifs)

Séparation par `plan_splits` (profil « moyen » : validation et test de 56 jours chacun, 8 origines hebdomadaires,
h1-7). Le prix est observé seulement les jours de vente : il est déclaré `carried_forward`, et aucun prix futur
n'entre dans une prévision. Pays des jours fériés : GB et US. M04 (graine 42) et L00 sont lancés l'un après
l'autre (runner L11).

**weekly_WAPE.** La semaine stricte du runner L11 (7 jours connus) est indéfinie sur Online Retail II, faute de
semaine complète (voir ML-55). Le tableau donne donc la définition du **moteur** (`metrics.weekly_sums`, jours
connus de chaque semaine de 7 jours, critère de sélection) ; sur Iowa, les deux définitions coïncident.

| Mesure | Online Retail II (60 séries) | Iowa (120 séries) |
|---|---|---|
| Modèle retenu M04 / L00 | ensemble / lightgbm | lightgbm / lightgbm |
| weekly_WAPE M04 | **0,449** | **0,912** |
| weekly_WAPE L00 | 0,451 (M04 −0,4 %) | 0,953 (M04 −4,3 %) |
| Meilleure baseline | weekday_mean 0,508 (M04 −11,5 %) | weekday_mean 1,278 (M04 −28,7 %) |
| Biais M04 / L00 | −11,5 % / −21,6 % | **−36,6 %** / −31,2 % |
| Couverture 80 % inclusive (C5 : 75 à 85 %) | 81,1 % ✓ | 97,9 % ✗ |
| Couverture 95 % | 95,9 % | 99,2 % |
| C5-D au cumul | échec à q0,9 (P(Y ≤ q) = 0,83) ; L00 aussi (0,85) | satisfait aux 4 niveaux (q0,9 = 0, quantile exact sous 94 % de zéros) |
| Pinball 10/50/90 M04 / L00 | 13,06 / 13,13 | 0,880 / 0,855 |
| Volume prévu sur des jours fermés (M04) | **14,2 %** (L00 18,9 %) | 0 % (aucun jour de fermeture) |
| Temps M04 / L00 | 96 s / 48 s | 115 s / 64 s |
| Pic mémoire de l'arbre M04 / L00 | 3,4 / 2,1 Gio | 3,4 / 2,2 Gio |

Le pic mémoire est la mesure la plus prudente : somme des pics propres des processus.

**Par horizon** (validation du modèle retenu, `run.json` → `horizons`) :
- Online Retail II : J1-7 0,563, J8-14 0,626, J15-28 0,636, avec un biais de +7 à +27 % ;
- Iowa : J1-7 0,882, J8-14 0,952, J15-28 1,036, avec un biais de −24 à −46 %.

**Par classe de profil calculée par le moteur** :
- Online Retail II : 60 séries « erratique ».
- Iowa :
  - intermittent, 90 séries : M04 0,850, L00 0,873 ;
  - sporadique volumineux, 25 séries : 1,196 et 1,254 ;
  - indéterminé, 5 séries : 1,022 et 1,368.

**Comparaison à L00 et à M04 synthétique.** Sur ces deux jeux réels, M04 est au moins aussi bon que L00 en
weekly_WAPE (−0,4 % et −4,3 %) et nettement meilleur que les baselines. Les niveaux d'erreur sont bien plus hauts
que sur les données synthétiques (0,09 en K4). C'est attendu : ventes B2B erratiques d'un côté, commandes
hebdomadaires de l'autre.

**Lecture défavorable.**
- Sur Iowa, le biais est fortement négatif (−37 %) : il faudrait une quantité de sécurité pour réapprovisionner, et
  une fourchette à 80 % sur-couverte ne le compense pas pour l'usage. Le niveau naturel de ces données est la
  semaine.
- Sur Online Retail II, la borne haute q0,9 est trop basse, alors que C5 est satisfait : les deux critères ne
  disent pas la même chose, et C5-D est le plus informatif ici.

### 6.4 Incompatibilités documentées

| Jeu | Écart au contrat Horizon | Traitement |
|---|---|---|
| Online Retail II | Transactions, pas ventes journalières | Agrégation par le module 03 (75 810 lignes sommées) |
| Online Retail II | Annulations et quantités négatives | Retours à part, cible brute (défaut M03) |
| Online Retail II | Clientèle surtout B2B, un seul magasin | Magasin implicite `__single__` |
| Online Retail II | Fermeture le samedi | Jours inconnus ; **ML-55** |
| Iowa | Achats des magasins auprès de l'État, pas ventes aux consommateurs | Publié comme tel |
| Iowa | `state_bottle_retail` vide | Prix = montant / bouteilles |
| Iowa | Jours nets négatifs | Décision `net` explicite |
| Les deux | Prix observé seulement les jours de vente | `carried_forward`, jamais un prix futur |

### 6.5 ML-55, constaté sur données réelles

Un magasin fermé un jour par semaine n'a aucune vente connue ce jour-là. L'option « closed » du module 03 laisse
aussi la quantité vide. Il en résulte deux effets :

1. **Jour fermé prévu comme un jour ouvert.** Les modèles prévoient ces jours par repli : M04 prévoit environ
   35 unités par série un samedi où la boutique est fermée. 14,2 % du volume prévu tombe sur des jours fermés, ce
   qui gonfle le total hebdomadaire prévu. Les métriques ne le voient pas, puisque les jours fermés sont exclus des
   erreurs.
2. **Semaine jamais mesurable.** `uncertainty.weekly` exige 7 jours connus. La table d'étalonnage hebdomadaire est
   donc vide, avec le motif trompeur « 0 origine(s) d'étalonnage ». La fourchette hebdomadaire et la couverture du
   stock conseillé du suivi sont indisponibles.

Le weekly_WAPE de sélection reste calculé correctement. **Testé** : 2 xfail stricts et 1 non-régression
(`test_m04_k5_closed_days.py`). **Ouvert, sans correction** : la correction touche tous les modèles, l'étalonnage
et le suivi. Proposition au §8.

## 7. Limites restantes

| Id | Limite | État |
|---|---|---|
| ML-45 | Fourchettes en abstention sur historique court | ouvert. H-K3 rejetée : queues trop larges sur la classe sans zéro, largeur à 180 jours |
| ML-46 | `saison_tendance` proche de 1,05 × la meilleure baseline | ouvert. H-S1 rejetée (r4) ; gain réel sur LightGBM seul, absorbé par la sélection |
| ML-55 | Fermeture hebdomadaire | ouvert (P2), constaté sur données réelles |
| SUIVI-INTERM-4 | Hausse sur ventes intermittentes à 4 séries non distinguable du bruit | publié (K2) |
| REEL-BIAIS | Biais −37 % sur achats intermittents réels (Iowa), −11,5 % sur Online Retail II | publié (K5), aucune hypothèse testée |
| GEN-REEL | Généralisation : deux jeux publics mesurés en développement seulement | partiel ; jeu final réel scellé non ouvert |
| JOURNAL-TAILLE | Taille du journal | atténué (K1, ×2,45), sans déclenchement automatique |
| SEC-06 / SEC-07 | Charge réelle, HTTPS et domaine | inchangés, bloquants pour une exposition publique |

## 8. Proposition de validation finale (non ouverte)

Elle attend une autorisation datée du propriétaire.

1. **Avant toute validation** (recommandé) : corriger ML-55. Hypothèse à pré-enregistrer :
   - un jour de semaine où le magasin n'a aucune vente connue sur au moins 8 semaines est prévu à 0, méthode
     `fermeture`, levée dès qu'une vente y est observée ;
   - la semaine est mesurable quand ses seuls jours inconnus sont des fermetures du magasin.

   Mesure : synthétique avec fermeture, puis Online Retail II en développement. Non-régression par construction
   pour les entreprises sans fermeture. Sans cette correction, la validation finale d'Online Retail II mesurerait
   un défaut connu.
2. **Validation synthétique L15** (`PROTOCOLE_L15.md`, runner préparé, jamais exécuté) : nouvelles graines
   finales, 9 critères gelés, C5 historique inchangé, C5-D publié à côté. Une seule ouverture.
3. **Validation réelle scellée**, une seule lecture, avec `HORIZON_M04_REEL_FINAL_AUTORISE` :
   - Online Retail II : 13 dernières semaines ;
   - Iowa : dernier trimestre 2025 et 4 magasins disjoints.

   Lecture descriptive pré-enregistrée :
   - M04 ≤ L00 en weekly_WAPE (moteur) ;
   - M04 meilleur que la meilleure baseline ;
   - biais et couverture publiés ;
   - ressources.

   Aucun seuil ne serait ajusté après lecture.
4. Outil de console d'archivage du journal (simulation par défaut), à décider.

## 9. Preuves

**Journaux** de `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\` :

| Journaux | Contenu |
|---|---|
| 301 | K1 |
| 302 à 304 | K2 |
| 305 à 307 | K3 |
| 308 et 311 | K4 |
| 309 | téléchargements |
| 310 | tests du suivi, 54 réussis |
| 312 à 320 | K5 |

**Benchmarks** (`docs/module_04/benchmark/`) :
- `k1_journal_archive.json` ;
- `k2_surveillance_ajustement.json`, `k2_hk2b_ajustement.json`, `k2_hk2b_verification.json` ;
- `k3_exploration_ab.json`, `k3_ajustement.json` ;
- `k4_hs1_ajustement.json` ;
- `k5_online_retail_ii.json`, `k5_iowa_liquor.json`.

**Tests ciblés** exécutés localement (Python 3.14) :
- journal 310 : 54 réussis ;
- `test_m04_k5_closed_days.py` et `test_m04_l00_defects.py` : 14 réussis, 2 xfail.

**Suite complète et CI.** La suite complète tourne en CI (Linux 3.11 et Windows). Elle est verte sur `a0d5d76`,
`a828348` et `b1fdcb3` ; les commits suivants sont consignés dans la PR #29. Lint bloquant
`flake8 --select=E9,F63,F7,F82` : 0.

**Non réalisé.** Recette graphique manuelle (facultative) ; validation finale.

**Nettoyage différé.** Dossiers QA `%TEMP%\horizon-qa-ml45diag`, `-k1`, `-k1-essai`, `-k3`, `-k4`, `-k5`. Ils
portent le marqueur et attendent `horizon-clean.bat`, qui refuse de tourner tant que l'instance Horizon du
propriétaire est active. Ils ne sont jamais supprimés à la main.
