# Module 03 — Rapport du lot L01 (contrat canonique)

- **Branche.** `feature/module-03-data-engineering` (worktree `Horizon-QA/worktrees/module03-dev`).
- **Base.** `82d857d` (L00 `7bee348`, puis correctif L00 `82d857d`).
- **Environnement.** Windows 11, Python 3.14.1, pandas 2.3.3, venv QA isolé.
- **Statut.** Terminé. Le contrat n'est **pas raccordé** au pipeline : aucun comportement d'import, de
  stockage, de workspace ni de modèle n'est modifié.

## 1. Livrables

| Fichier | Rôle |
|---|---|
| `src/ingestion/__init__.py` | paquet, sans import de FastAPI |
| `src/ingestion/contract.py` | contrat `horizon.sales` 1.0.0 : énumérations, 19 champs de ligne, `DatasetMetadata`, `ImportMetadata`, `TransformationRecord`, SemVer, JSON strict |
| `src/ingestion/validation.py` | validation vectorisée ; violations agrégées par code (sévérité, champ, nombre, au plus 5 exemples) ; niveau de qualité |
| `src/ingestion/ids.py` | `new_import_id`, `canonical_fingerprint` (indépendante de l'ordre des lignes et des colonnes et du type de stockage), `dataset_version_id` |
| `src/ingestion/document.py` | document JSON (`to_json`, `from_json`), passage tableau ↔ lignes sans coercition silencieuse, JSON Schema draft 2020-12 |
| `src/ingestion/schemas/horizon.sales-1.0.0.schema.json` | instantané figé du schéma ; un test échoue s'il diverge du code |
| `src/ingestion/legacy.py` | adaptateur **en lecture seule** de la sortie actuelle de `normalize` ; refuse toute ambiguïté non tranchée et liste les pertes d'information |
| `tests/module03/test_m03_contract.py` | 72 tests (types, statuts, règles de cohérence, JSON, schéma, versions, empreintes, propriétés à graine fixe) |
| `tests/module03/test_m03_contract_legacy.py` | 14 tests (adaptateur, entreprises synthétiques E, F, G, non-mutation) |
| `tests/performance/benchmark_contract.py` | benchmark par paliers, avec garde-fou mémoire |
| `docs/module_03/CONTRAT_CANONIQUE.md` | spécification de référence (12 sections, exemples valides et invalides vérifiés par les tests) |

Documents mis à jour :

- `ARCHITECTURE_CIBLE.md` : renvoi vers le contrat ;
- `PLAN_IMPLEMENTATION.md` : L01 terminé, avec les écarts ;
- `MATRICE_TRACABILITE.md` : §2 bis ;
- `PLAN_VALIDATION.md` : référence L01 ;
- `CLAUDE.md`.

## 2. Choix et justifications

- **D15 — Forme du contrat.** Dataclasses figées et énumérations de la bibliothèque standard. Pas de modèle
  pydantic par ligne : il serait trop coûteux à 1 M de lignes.
- **D16 — Validation vectorisée.** Les règles s'appliquent colonne par colonne sur le tableau pandas. Le
  rapport agrège les violations : le volume du rapport ne croît pas avec le nombre de lignes.
- **D17 — Aucune dépendance nouvelle.** Pas de `jsonschema`, de pandera ni de PyArrow. Le schéma JSON est
  produit et figé par instantané ; les règles inter-champs vivent dans `validation.py`.
- **D02 et D03 appliquées.**
  - Quantités brute, retournée, nette et annulée sont distinctes.
  - Le statut d'observation sépare `explicit_zero`, `missing`, `imputed`, `closed`, `stockout`, `censored`
    et `invalid`.
- **D04.** Magasin implicite : `entity_id = "__single__"` uniquement si le jeu le déclare (`entity_level`).
  Le préfixe `__` est réservé.
- **Versionnement.** Une version mineure supérieure à celle connue est refusée. Les champs d'extension
  doivent porter le préfixe `x_`.
- **JSON strict.** `allow_nan=False`, clés triées ; `NaN` et `Infinity` sont refusés à la lecture.
- **Compatibilité.** L'adaptateur `legacy` refuse de deviner. Une sémantique de quantité, une devise ou un
  magasin implicite inconnus produisent une `LegacyConversionError` qui liste les questions à poser.

**Écarts au plan, reportés.**

- La génération de `ingest.FIELDS` depuis le contrat modifierait le code d'import : elle est reportée à L03.
- La validation de la sortie de `normalize` passe **par l'adaptateur**, sans modifier `normalize`.

## 3. Tests du contrat (§11 de la mission)

- **Couverture.**
  - Champs obligatoires et types.
  - Clés primaires et doublons.
  - Identifiants : zéros initiaux, préfixe réservé, espaces.
  - Dates : naïves, au jour, hors bornes.
  - Valeurs non finies et précision excessive.
  - Cohérence des quantités : brute − retours = nette, à tolérance près.
  - Statuts et contraintes associées.
  - Métadonnées et compatibilité de versions.
  - Aller-retour JSON exact.
  - Schéma figé.
  - Empreinte stable par permutation et par type de stockage ; `dataset_version_id` sensible aux
    métadonnées sémantiques.
- **Tests de propriétés** à graine fixe : permutations, aller-retours, perturbations ponctuelles détectées.
- **Résultat.** `tests/module03` : **215 réussis, 64 xfail stricts, 0 xpass** (avec `test_phase1_flow`).
  Le contrat seul : 86 réussis.
- **Lint.**
  - `flake8 --max-line-length=120` sur `src/ingestion`, `tests/module03` et le benchmark : 0.
  - Lint CI (`E9,F63,F7,F82`) : 0.
  - Grammaire Python 3.11 vérifiée avec `ast.parse(feature_version=(3, 11))`.

## 4. Suite complète avant et après

Commande : `pytest tests` (venv QA, `-o addopts=""`).

| Mesure | Référence `3006a97` | Après L01, avant le correctif (`logs/50`) | Après correctif + L01 (`logs/51`) |
|---|---|---|---|
| Réussis | 360 | 569 | **573** |
| Échoués | 4 (WIN-SUITE-01) | 5 | **4** (les mêmes) |
| Ignorés | 5 | 5 | 5 |
| XFAIL stricts | 0 | 64 | 64 |
| XPASS | 0 | 0 | **0** |

- **Durée.** 332 s (`rc=1`, dû aux seuls échecs WIN-SUITE-01). Avertissements : 19, contre 19 dans la référence.
- **Comparaison nominative** (`--collect-only` sur `a7fd387` et sur l'arbre final) :
  - les 369 identifiants de la référence sont **tous présents** ;
  - les 277 nouveaux identifiants sont **tous sous `tests/module03`** ;
  - 646 = 573 + 4 + 5 + 64.
- **Échecs.** Ce sont exactement les 4 échecs WIN-SUITE-01 (`test_config_paths` ×2, `test_job_concurrency` ×2).
  Ils sont antérieurs au module 03 et propres à Windows (BILAN_TRANSITION_MODULE_02 §4). Aucun nouvel échec.
- **Ignorés.** Ce sont les 5 tests de la référence : `tests/module03` n'en contient aucun, ce qu'un garde-fou
  statique vérifie.
- **Bilan.** Les 360 tests réussis de la référence réussissent toujours. **Aucune régression.**

### Régression découverte et corrigée

La première suite complète (`logs/50-l01-full-suite.log`) a révélé un 5e échec,
`test_phase1_flow::test_ensemble_through_full_pipeline`. Il **ne venait pas de L01**, mais du lot L00 :
`tests/module03/conftest.py` masquait `tests/conftest.py`. Le point de contrôle de L00, qui portait sur
un ensemble ciblé, ne pouvait pas le voir.

La correction fait l'objet d'un commit dédié (`82d857d`), décrit dans [RAPPORT_L00.md](RAPPORT_L00.md) §7.
Les garde-fous ont été revérifiés :

- un xfail générique fait échouer un test : `logs/12-guard-generic-static.log` ;
- un XPASS fait échouer la suite : `logs/13-guard-xpass-l01.log`.

## 5. Performance (`logs/41-l01-benchmark.json`)

Poste local, sans autre job lourd. Pics mesurés par `tracemalloc` (allocations Python et numpy), **pas** en
RSS.

| Lignes | Validation | Pic validation | Empreinte | Pic empreinte |
|---|---|---|---|---|
| 9 855 | 0,035 s | — | 0,066 s | — |
| 99 645 | 0,242 s | 18 Mio | 0,636 s | 27 Mio |
| 299 665 | 0,879 s | 55 Mio | 1,74 s | 81 Mio |
| 999 735 | 3,136 s | 195 Mio | 5,662 s | 270 Mio |

- Le tableau en mémoire occupe 197 Mio au palier de 1 M de lignes. Tous les jeux générés sont valides.
- La croissance est linéaire. L'empreinte, qui hache le texte des identifiants, est le poste le plus
  coûteux.
- Ces chiffres ne valent **pas** capacité nominale de bout en bout (D11) : lecture, normalisation et
  stockage ne sont pas mesurés ici. Cette mesure relève de L08.

## 6. Compatibilité

- **M01 et M02.**
  - Aucun fichier de `src/` hors du nouveau paquet `src/ingestion/` n'est modifié.
  - API, protections de sécurité, limites d'import M02, file de jobs et workspaces : inchangés.
  - Les tests de sécurité, d'import et de pipeline font partie de la suite complète du §4.
- **Données.** Toutes les données sont synthétiques. Aucun workspace réel n'est lu ni écrit ; les tests
  isolent `WORKSPACES_DIR` dans `tmp_path`.
- **Python 3.11** (cible Docker et CI) : la grammaire est vérifiée, mais la recette n'a pas été exécutée
  sous 3.11 sur ce poste.

## 7. Limites et risques

- Le contrat n'est consommé par aucun chemin de production : son raccordement relève de L02 et L03. Le
  risque d'écart entre le contrat et l'import réel reste ouvert jusque-là.
- Pas de validation par un validateur JSON Schema externe (D17). Le schéma est cohérent avec le code par
  construction et par instantané, mais n'est pas vérifié par un outil tiers.
- Les limites de l'empreinte sont documentées dans `CONTRAT_CANONIQUE.md` §12 : float64 au-delà de 2⁵³,
  colonne vide en dtype `float` contre `object`.
- Le fuseau horaire des entités et les tables de dimensions ne sont pas contractualisés (L05).
- **ING-05 (P0)** reste ouvert : un échec en cours d'`ingest` peut laisser des données et métadonnées
  incohérentes. L01 n'y touche pas. Le correctif relève de L06.

## 8. Journaux

Dossier : `C:\Users\richa\AppData\Local\Horizon-QA\module03-dev\logs\`.

| Fichier | Contenu |
|---|---|
| `40-l01-benchmark.json` | premier générateur (doublons de clé), invalidé |
| `41-l01-benchmark.json` | benchmark retenu |
| `50-l01-full-suite.log` | suite complète avant le correctif L00 |
| `51-l01-full-suite-after-fix.log` | suite complète finale |
| `12-guard-generic-static.log`, `13-guard-xpass-l01.log` | garde-fous |
