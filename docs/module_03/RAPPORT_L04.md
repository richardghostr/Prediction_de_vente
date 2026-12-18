# Module 03 — Rapport du lot L04 : qualité des données, normalisation et contrôle avant publication

> Public : responsables du projet Horizon et relecteurs de la PR #19. Branche
> `feature/module-03-data-engineering`, PR #19 (brouillon, **non fusionnée**). Date : 18/12/2026.
> Références : [QUALITE_DONNEES.md](QUALITE_DONNEES.md), [POLITIQUES_TRANSFORMATION.md](POLITIQUES_TRANSFORMATION.md),
> [QUARANTAINE.md](QUARANTAINE.md), [BENCHMARK_MAPPING_INDEPENDANT.md](BENCHMARK_MAPPING_INDEPENDANT.md),
> décisions D32 à D38 ([DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md)).

## 1. SHA

- Initial : `5425935` (fin de L03).
- Final : celui du commit de documentation qui porte ce rapport (voir la PR #19 ; la CI y est vérifiée).

## 2. Commits

| Sous-lot | Commit | Objet |
|---|---|---|
| L04-A | `a6fb540` | jour/mois jamais lu d'office (D32), vocabulaire de confiance sans pourcentage |
| L04-A | `e5fc10b`, `a00cb03`, `698cf7b` | benchmark indépendant du mapping : jeux figés, banc, résultats (final exécuté une seule fois) |
| L04-A | `4575952` | le lecteur ne voit plus l'assistant d'import ; recettes HTTP et navigateur versionnées |
| L04-B | `78714e6` | moteur qualité, QualityReport, quarantaine, invariants ; ING-01, 07, 08, 10, 25 |
| L04-C | `1c81dbe` | décisions dans l'API et l'assistant ; ING-19 ; aucun magasin inventé à l'assemblage |
| L04-D | `4abec37` | unités et devises ; ING-24 (partie qualité) ; entreprises Y à AN |
| L04-E | (ce commit) | performance de l'agrégation, benchmark 1k → 500k, recettes L04, documentation |

## 3. Consolidation de L03 (L04-A)

- **Ordre jour/mois** : la succession des lignes n'est plus qu'un indice ; question tant que les deux lectures
  restent valides ; 8 tris de fichier testés ; aucune sélection arbitraire (D32).
- **Vocabulaire de confiance** : « Forte correspondance », « Correspondance probable », « Vérification
  nécessaire », « Plusieurs possibilités », « Incompatible » ; jamais de pourcentage ni de probabilité.
- **37 contrôles HTTP** rejoués automatiquement (`tests/e2e/http_recette.py`), MappingSpec compris.
- **Correctif** : le rôle lecteur ne voyait pas l'import refusé côté interface (assistant masqué depuis
  `4575952`).

## 4. Benchmark indépendant du mapping

Jeux développement (20 tables), calibration (20) et final (30) **figés avant exécution** (empreintes dans
`MANIFEST.json`) ; le final ne peut être exécuté qu'une fois et ne l'a été qu'une fois. Résultats publiés
séparément : M1 = 1,000 (142/142), M2 = 0,934, M3 = 1,000, M4 = 0, M5 = 1,000, M6 = 0 ; seuils S1 à S5
atteints. Limites : 12 en-têtes sur 46 du final figurent déjà dans le vocabulaire ; abstention nulle sur les
colonnes sans concept (« Caisse » rapprochée de `transaction_id`). Aucun réglage du moteur après le final.

## 5. Recette navigateur

Edge headless piloté par CDP depuis Node (aucune dépendance navigateur dans le runtime, profil neuf à chaque
exécution, comptes et fichiers synthétiques, serveur isolé sur le port 8017). **26/26** contrôles, aucune
exception JavaScript ni erreur console. Les 6 contrôles L04 : « l'information manque » recommandé, diagnostic
affiché avant publication, comptes sans pourcentage de confiance, décision prise dans l'interface, import
publié après décision, rapport publié avec la décision. Preuves : captures et textes (journal 98).

## 6. Architecture qualité

Observation → diagnostic → proposition → décision → transformation → vérification → publication, dans
`src/ingestion/quality/` (rapport, politique, quarantaine, règles) et `ingest.normalize` ; publication dans la
transaction ING-05 (`data_quality.json`, `quarantine.csv`, `quality_policy`). Décisions validées contre le
rapport **recalculé par le serveur**. Détail : [QUALITE_DONNEES.md](QUALITE_DONNEES.md) §1.

## 7. Règles

35 règles (33 lignes du tableau de [QUALITE_DONNEES.md](QUALITE_DONNEES.md) §3, `missing_*` et `similar_*`
valant chacune pour le produit et le magasin) : 3 BLOCKER (plus de 20 % de dates illisibles, unités mêlées,
données non quotidiennes), 6 ERROR (quarantaine), 13 WARNING à options, 13 INFO (`missing.absent_days` passe
en WARNING quand les jours absents sont comptés zéro).

## 8. Défauts

| Défaut | État | Preuve |
|---|---|---|
| ING-01 | **résolu** : aucune fusion d'identifiants sans décision ; groupes seulement proposés | 9 XPASS stricts, marqueurs retirés ; entreprises J, Y |
| ING-07 | **résolu** : brut + retours séparés, plus de seuil ; net sur décision | XPASS ; entreprises G, Z, AN |
| ING-08 | **résolu** : jour absent inconnu par défaut, `day_status` | XPASS ; entreprises I, AA |
| ING-10 | **résolu** : dates isolées gardées jusqu'à décision | XPASS (sonde P08) ; entreprise F |
| ING-25 | **résolu** : `__single__` réservé | XPASS ; `business::test_b_implicit_store_*` |
| ING-19 | **traité** : prix reporté vers l'avant seulement, catalogue non recopié | `test_catalog_price_is_not_copied_onto_history`, entreprise AD |
| ING-27 | **traité** : « TEST » seulement dans une colonne de statut ou de référence | `test_b_test_marker_only_drops_lines_where_it_describes_the_order` |
| ING-24 (qualité) | **traité** : un vocabulaire oui/non, une normalisation des noms de colonnes | `test_b_single_yes_no_vocabulary_and_column_name_normalization` |
| ING-06, 11, 12, 20 | **restants** (L05, L07) | 7 xfail stricts |

## 9. Exemple de rapport (entreprise AI, après décision)

```json
{"schema_version": "1.0", "engine_version": "1.0.0",
 "counts": {"received": 150, "accepted": 146, "quarantined": 4, "excluded": 0},
 "decisions": {"quarantine.rows:94e939c872": "exclude"}, "pending": [], "publishable": true,
 "day_status": {"observed": 146, "unknown": 4},
 "anomalies": [{"id": "temporal.unreadable_date:85f291ecb8", "rule_id": "temporal.unreadable_date",
   "severity": "ERROR", "nature": "technical", "category": "temporal",
   "description": "2 ligne(s) à date illisible.", "consequence": "Impossible de placer ces ventes dans le temps.",
   "action": "Quarantaine.", "rows": 2, "column": "date", "examples": ["32/13/2024", "=1+1"]}, "…"]}
```

## 10. Exemple de quarantaine (même import)

```
ligne;motifs;date;magasin;produit;qte
11;temporal.unreadable_date;32/13/2024;M1;P1;5
21;identifiers.missing_product_id;2024-01-21;M1;;4
31;identifiers.reserved_value;2024-01-31;M1;__single__;3
41;temporal.unreadable_date;'=1+1;M1;"'=HYPERLINK(""http://exemple.invalid"")";2
```

Les cellules qui commencent par `=` sont préfixées d'une apostrophe : un tableur ne les exécute pas.

## 11. Preuves de conservation

- Invariant de comptage vérifié à chaque import (`Counts.check`) et dans chaque test d'entreprise
  (`_check_strict_json`) et à chaque palier du benchmark (500 000 lignes comprises).
- Invariant de quantité : somme des lignes acceptées des jours valides = somme publiée, sinon `QualityError`.
- Références indépendantes : les totaux attendus sont calculés par les générateurs (`m03_quality_synth`),
  jamais par le code testé (ex. AE : toutes les ventes identiques légitimes conservées ; AF : doublons
  techniques comptés une fois ; AG : extrêmes ni retirés ni écrêtés).

## 12. Entreprises synthétiques Y à AN

| Entreprise | Cas | Résultat vérifié |
|---|---|---|
| Y | Unicode, zéros initiaux | 6 codes distincts, 2 groupes proposés, totaux par code exacts |
| Z | brut, retours, annulations | brut, retours et annulations égaux aux références |
| AA | jours absents, zéros écrits | statuts `observed` / `explicit_zero` / `unknown` exacts |
| AB | fermé le dimanche | proposé (`unknown`), puis `closed` sur décision, quantité vide |
| AC | ruptures | jours `stockout` exacts |
| AD | prix manquants, promotions | provenance exacte, aucun remplissage arrière |
| AE | ventes identiques légitimes | aucune exclusion |
| AF | doublons techniques | comptés une fois ; réversible (`keep`) |
| AG | extrêmes légitimes | signalés (INFO), conservés |
| AH | devises et unités | jamais converties ; unités mêlées refusées ; devises mêlées : prix inconnus |
| AI | quarantaine | décision exigée, export protégé |
| AJ | import interrompu | état précédent intact (données, rapport, quarantaine, métadonnées) |
| AK | historique insuffisant | refus expliqué, rien publié |
| AL | vente au poids | décimales conservées au gramme près |
| AM | NA et NULL identifiants | codes conservés, aucune quarantaine |
| AN | ventes nettes seulement | décision exigée ; jours négatifs `invalid`, jamais ramenés à zéro |

## 13. Tests avant / après

| Point | Réussis | Échecs | Ignorés | xfail | XPASS |
|---|---|---|---|---|---|
| Fin L03 (`5425935`) | 978 | 0 | 9 | 24 | 0 |
| Après L04-A | 987 | 0 | 9 | 24 | 0 |
| Après L04-B/C | 1 011 | 0 | 9 | 7 | 0 |
| **Final L04** | **1 049** | **0** | **9** | **7** | **0** |

Aucun nouveau skip, aucun xfail générique, aucune assertion métier supprimée. Assertions modifiées par
décision : magasin implicite `__single__` au lieu de « MAGASIN » (D38), jours absents inconnus au lieu de zéro
(D34). `test_queue_worker_stop_file` a échoué une fois sous charge (exécution parallèle de deux suites) et
passe isolément et dans la suite finale.

## 14. Évolution des xfail

24 → 7. Retirés après XPASS strict constaté : ING-01 (sondes et 6 cas paramétrés, non latins, entreprise J),
ING-07 (sonde P06, métier, entreprise G), ING-08 (sonde P07, métier, entreprise I), ING-10 (sonde P08),
ING-25 (métier). Restants : ING-06 (×4, L07), ING-11, ING-12, ING-20 (L05). Les défauts corrigés sont passés
dans `RESOLVED_DEFECTS` et marqués « RÉSOLU » dans la matrice (vérifié par `test_m03_traceability.py`).

## 15. Résultats HTTP

Serveur isolé (port 8017, `WORKSPACES_DIR` et comptes synthétiques neufs) : **48/48**, dont 11 contrôles L04 :
422 `quality_decisions_required` et rien publié ; comptes cohérents ; aucun score ; décision forgée refusée
(422 `invalid_quality_decision`) ; option non proposée refusée ; publication après décision ; rapport lisible ;
export de quarantaine protégé ; lecteur : lecture du rapport oui, export de quarantaine non (403) ; autre
organisation : aucun accès (journal 97). L'instance de l'utilisateur (port 8000) n'a jamais été touchée.

## 16. Entraînement synthétique

Historique de 420 jours, 2 magasins × 3 produits, jours absents, retours, prix manquants, promotions,
fermeture du dimanche confirmée : import L04 en 0,3 s (2 080 lignes, 0 quarantaine ; `observed` 2 017,
`closed` 354, `unknown` 139, `explicit_zero` 4), pipeline complet en 17,5 s sans erreur. Les jours inconnus
et fermés arrivent au pipeline comme quantités vides (« laissées vides ») ; modèle retenu `weekday_mean`
(WAPE de test 0,291 ; ETS 0,273) (journal 95). Le pipeline ML n'exploite pas encore `day_status` (module 04).

## 17. Benchmarks et mémoire

`tests/performance/benchmark_quality.py` (`ingest.normalize`, données texte comme après lecture, tickets
multiples, retours, jours absents) ; résultats `tests/performance/results/quality_normalize.json` :

| Lignes | Temps | Lignes/s | Pic tracemalloc |
|---|---|---|---|
| 1 000 | 0,35 s | 2 886 | 2,1 Mio |
| 10 000 | 0,43 s | 23 259 | 9,8 Mio |
| 100 000 | 2,8 s | 35 518 | 94,7 Mio |
| 500 000 | 15,0 s | 33 332 | 433,8 Mio |
| 1 000 000 | **non exécuté** | — | garde-fou : 1,57 Gio libres < 0,75 + 1,21 Gio estimés |

Optimisation faite dans le lot : l'agrégation au jour utilisait `sum(min_count=1)` par groupe en Python
(5 500 lignes/s à 10 000) ; remplacée par des sommes vectorisées équivalentes (vide → NaN), ×6,6.
Extrapolation linéaire pour 1 M : environ 30 s et 0,9 Gio, **non mesurée**.

## 18. Limites

- 1 M de lignes non mesuré sur cette machine (mémoire libre insuffisante).
- `tracemalloc` ne mesure que les allocations Python et NumPy, pas la mémoire totale du processus.
- Le pipeline ML ignore encore `day_status`, `price_source` et `quantity_returned` (module 04).
- Une seule quarantaine par espace (la dernière) ; historique par version de jeu de données en L06.
- Interface : étape de diagnostic ajoutée sans refonte (prévue au module 06) ; les exports et clés de série
  montrent `__single__` (identifiant réel), l'affichage le masque.
- Détection des colonnes d'unité et de devise par nom **et** contenu : une colonne nommée autrement n'est pas
  vue.
- Anomalies sans décision attendue (INFO, ERROR de quarantaine) gardent l'état `open` dans le rapport.

## 19. Risques

- **Comportement par défaut changé** : un nouvel import laisse les jours absents inconnus (avant : zéro).
  Les anciens espaces gardent leur configuration (`missing_days = zero`), sans réécriture.
- **Clé du magasin implicite** : `__single__ / produit` pour les nouveaux imports mono-magasin ; une exclusion
  enregistrée sur « MAGASIN / produit » ne s'applique plus après réimport. Le réimport réinitialise déjà la
  configuration (ING-06, L07) : pas de régression nouvelle, mais à traiter avec ING-06.
- **Imports bloqués** : un fichier avec une seule ligne illisible demande désormais une décision au lieu
  d'être importé en silence ; l'assistant l'explique (« Question 3 »).
- Un fichier « net » (une valeur par jour avec des négatifs) demande une confirmation explicite.

## 20. Conséquences pour L05

- ING-11, ING-12, ING-20 (assemblage : cardinalités, conservation entre fichiers, zéros initiaux Excel/CSV)
  peuvent s'appuyer sur le QualityReport, la quarantaine et les invariants de conservation de L04.
- L'assemblage n'invente plus de magasin : les lignes sans magasin y arrivent en quarantaine ; L05 doit
  proposer leur rattachement (par fichier) au lieu de les écarter.
- Les conventions de lecture et le rapport par fichier (D31) sont prêts à être portés par fichier dans le
  rapport de qualité (`file`, `sheet` sont déjà dans chaque anomalie).
