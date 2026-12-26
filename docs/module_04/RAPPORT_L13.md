# Module 04 — Rapport L13 (surveillance des prévisions émises)

Date : 26/12/2026. Branche `feature/module-04-data-science`.

Commits :
- `ec9adc7` : reproduction en xfail strict.
- `43fc3d1` : correction.
- `09160df` : simulation des alertes.

Contrat : `CONTRAT_SURVEILLANCE.md`. Lecture métier : `GUIDE_LECTURE_PERFORMANCE.md`.
Données : synthétiques uniquement (tests et simulation, graines 31301 et suivantes). Aucune donnée réelle,
aucune graine finale.

## 1. Synthèse

| Sujet | Résultat | Preuve |
|---|---|---|
| Prévisions émises conservées | **corrigé** (ML-50) : journal à écriture unique ; le suivi compare l'émission aux réels initiaux | `test_m04_l13_monitoring.py` |
| Réels initiaux et corrigés | **implémenté** : réel initial figé avec sa version ; réel corrigé publié à part | idem |
| Alertes sur petits effectifs | **corrigé** (ML-51) : semaines indéfinies exclues et comptées ; couverture évaluée seulement à partir de 50 valeurs | idem, `test_tracking.py` |
| Fausses alertes | sans changement : 6,5 % contre 13 % avant (« stable », 4 séries) ; 3,5 % à 30 séries | `benchmark/l13_alertes.json` |
| Réentraînement automatique | **aucun** : le statut et les motifs sont publiés ; la décision revient à l'utilisateur | code (`tracking.status`) |
| Fiche de fiabilité | carte « monitoring » (émissions, règle Z1, sources, motifs) ; pas de score de confiance ni de 1 − WAPE | `explain.monitoring`, test |
| Explication des variations | faits enregistrés (version, modèle, Z1, repli, abstention), sans LLM | `explain.py` |
| Navigateur (Edge headless, ordinateur et mobile) | reporté dans la recette E2E de L14 (§6) | `RAPPORT_L14.md` |

## 2. Défauts reproduits avant correction

| Défaut | Reproduction sur le code d'avant (`3b5319f`) |
|---|---|
| ML-50 | Le suivi rejoue le modèle sur le panel **actuel**. Après correction des ventes antérieures à l'origine, la « prévision passée » valait 1 579,7 alors que 289,9 avait été émis. |
| ML-51 | Une semaine sans vente (WAPE indéfinie) était lue comme une mesure. Résultat : « à surveiller » au lieu de « dégradée » quand cette semaine masquait la dérive. |
| ML-51 (suite) | Alerte « stock conseillé » déclenchée sur moins de 50 valeurs : « à surveiller » au lieu de « stable ». |

Les 3 tests ont été écrits en xfail strict au commit `ec9adc7`. Leur échec a été vérifié sur l'ancien
code. Ils sont devenus des tests ordinaires au commit `43fc3d1` (registre : RÉSOLU L13). Quatre tests de
non-régression ont été ajoutés :
- émission jamais réécrite ;
- réels initiaux et corrigés distincts ;
- alerte maintenue quand l'effectif suffit ;
- fiche de surveillance.

Le test existant `test_tracking.py::test_status_rule` a été mis à jour : sa semaine d'alerte de couverture
porte désormais un effectif (`n = 20`, 4 semaines, 80 valeurs). Une assertion nouvelle vérifie l'absence
d'alerte quand l'effectif vaut 5 ou n'est pas connu. L'assertion d'origine est conservée, avec un effectif
explicite : le test a été renforcé, pas affaibli.

## 3. Simulation des alertes (protocole fixé avant l'exécution)

La règle d'évaluation est inscrite dans le JSON (`protocol`). Elle porte sur 200 tirages par scénario et
par taille, avec une prévision `weekday_mean` à 8 semaines. La simulation compare l'ancienne règle,
chargée depuis `3b5319f`, à la nouvelle. Les seuils sont les mêmes dans les deux versions.

| Séries | Scénario | Alertes avant | Alertes après | « Dégradée » | Alertes de couverture |
|---|---|---|---|---|---|
| 4 | stable (toute alerte est fausse) | 13,0 % | **6,5 %** | 6,0 % → 6,0 % | 6,5 % → 0 % |
| 4 | erratique | 57,5 % | 46,0 % | 39,5 % → 39,5 % | 14 % → 0 % |
| 4 | hausse × 1,5 | 30,5 % | 14,5 % | 1,5 % → 1,5 % | 23,5 % → 0 % |
| 4 | baisse × 0,6 | 83,0 % | 83,0 % | 61 % → 61 % | 0 % |
| 30 | stable | 3,5 % | 3,5 % | 0,5 % | 0 % |
| 30 | erratique | 99,0 % | 99,0 % | 98,5 % | 0 % |
| 30 | hausse × 1,5 | 5,5 % | 5,5 % | 0 % | 5,5 % → 5,5 % |
| 30 | baisse × 0,6 | 99,5 % | 99,5 % | 99,5 % | 0 % |

Lecture :
- **Sur 4 séries, sans changement réel**, les fausses alertes sont divisées par deux. Les alertes de
  couverture reposaient sur au plus 16 valeurs, sous le minimum de 50 exigé ailleurs pour le quantile 90 %.
- **Compromis assumé** : avec 4 séries, la couverture ne sert plus à détecter une hausse (30,5 % → 14,5 %
  d'alertes). Le statut « dégradée » n'est pas touché. À 30 séries, rien ne change.
- **Limite existante, non corrigée** : une hausse durable de 50 % est mal détectée (5,5 % à 30 séries),
  parce que la prévision relit les ventes récentes. Aucun seuil n'a été ajusté après observation (principe
  de la mission). La limite est publiée dans le guide de lecture (§6) et reportée au registre des risques
  de L14.

## 4. Conception du journal

Les détails sont dans `CONTRAT_SURVEILLANCE.md`.
- **Moment de l'émission.** Une émission est écrite quand le service calcule la prévision de base. Cela
  inclut le fil de préchauffage, s'il est actif : une prévision préchauffée est une prévision prête à être
  montrée.
- **Clé du cache.** Elle intègre le nombre d'émissions (`|j{n}`), pour que le suivi se recalcule quand une
  émission arrive.
- **Avant le journal.** Les semaines antérieures au journal, ou à la première consultation, restent
  rejouées et marquées `rejeu`. Les runs antérieurs à L13 sont entièrement rejoués.
- **Unités.** Elles sont copiées par série depuis la prévision servie (`unit`). Sans unité tracée, rien
  n'est inventé.
- **Taille.** Chaque émission occupe une ligne par série × jour (90 jours × séries). La mesure de
  croissance est faite en L14.

## 5. Interface

Page Fiabilité (`models.js`) :
- notes « sources » : nombre de semaines émises et rejouées ;
- notes « non évalué » ;
- colonne « Prévision » (émise ou rejouée), avec les ventes corrigées quand il y en a.

Fiche explicative (`explain.py`) :
- section `monitoring` ;
- carte métier « Suivi depuis la mise en service » ;
- la méthode `zero_observe` (Z1) est décrite comme une règle et ne compte pas comme un repli.

La syntaxe JS est vérifiée par `node --check`.

## 6. Ce qui n'a pas été fait en L13

- **Vérification dans le navigateur** (Edge headless, ordinateur et mobile) de la carte de suivi alimentée
  par des ventes postérieures : reportée à la recette E2E de L14, qui importe des semaines après
  l'entraînement. La recette graphique manuelle n'a pas été réalisée ; elle est facultative.
- **Statut par produit.** Le statut reste global.
- **Purge du journal.** Aucune n'est prévue : le journal grandit avec les consultations ; la mesure est
  faite en L14.

## 7. Tests

La commande, le SHA et les résultats sont dans `RAPPORT_L14.md` §Tests (campagne commune L13-L14). Le lint
bloquant donne 0.
