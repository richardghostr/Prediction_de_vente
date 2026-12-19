# Module 03 — Rapport du lot L00 (socle de non-régression)

## Cadre de la mesure

| Élément | Valeur |
|---|---|
| Date | 17 décembre 2026 |
| Branche | `feature/module-03-data-engineering` (worktree isolé `%LOCALAPPDATA%\Horizon-QA\worktrees\module03-dev`) |
| Base | `a7fd387` (documentation) sur `3006a97` (code) |
| Environnement | Windows 11, Python 3.14.1, venv QA `module03-audit-3006a97\venv314` ; flake8 ajouté **au venv QA uniquement** |

**Périmètre du lot :**

- aucun fichier applicatif modifié (`git diff a7fd387 -- src` vide) ;
- aucune dépendance du projet modifiée ;
- aucune donnée réelle lue.

## 1. Livrables

| Fichier | Rôle |
|---|---|
| `tests/module03/m03_defects.py` | registre des 20 défauts suivis : sévérité, cause, condition de suppression, lot ; marqueur `known_defect` |
| ~~`tests/module03/conftest.py`~~ → `tests/module03/m03_fixtures.py` (voir §7) | espaces de travail isolés par test (`WORKSPACES_DIR` = `tmp_path`) ; le refus des xfail non conformes est désormais assuré par `test_m03_traceability.py` |
| `tests/module03/m03_synth.py` | générateurs déterministes des entreprises A-J (oracles calculés par le générateur) et utilitaires CSV, XLSX, ZIP |
| `tests/module03/test_m03_probes.py` | les **24 sondes** de l'audit, réécrites pour un clone propre, et un contrôle d'inventaire |
| `tests/module03/test_m03_parsing.py` | identifiants, nombres, dates |
| `tests/module03/test_m03_files.py` | encodages, séparateurs, XLSX, ZIP, fichiers vides ou mal formés, aperçu et import |
| `tests/module03/test_m03_business.py` | montant et quantité, retours, annulations, jours absents, zéros, ruptures, doublons, agrégé, mono-magasin |
| `tests/module03/test_m03_integrity.py` | conservation, réimport, pannes injectées à chaque étape, isolation, configuration personnalisée |
| `tests/module03/test_m03_companies.py` | entreprises A-J : déterminisme, temps de génération, oracles, comportement actuel |
| `tests/module03/test_m03_traceability.py` | cohérence entre matrice, registre et tests |
| [MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md) | défaut → règle → scénario → test → attendu → actuel → lot |
| [DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md) | arbitrages D01-D13, conventions L00 (D14), reclassement P0 (D18) |

## 2. Conception

- **Trois catégories de tests.**
  - **A**, caractérisation (`test_a_*`) : la docstring nomme la décision et le lot qui changera le
    comportement.
  - **B**, non-régression (`test_b_*` et sondes conformes).
  - **C**, défaut connu (`test_c_*` et sondes en défaut) : assertion du comportement *attendu*, sous
    `known_defect`.
- **xfail ciblés.**
  - Chaque `known_defect` est un `xfail(strict=True, raises=AssertionError)`.
  - Une autre exception (`KeyError`, `DataValidationError` non attendue…) fait échouer le test normalement.
    Le test `test_c_custom_model_settings_survive_upgrade` a ainsi été corrigé pendant le lot, car il levait
    `KeyError` au lieu d'atteindre son assertion.
- **Garde-fous vérifiés par exécution.**

  | Essai (fichier temporaire supprimé ensuite) | Résultat | Log |
  |---|---|---|
  | test `known_defect` qui réussit | `XPASS(strict)` → échec, rc 1 | `logs/10-guard-xpass.log` |
  | `@pytest.mark.xfail(reason="générique")` | `UsageError` à la collecte, rc 4 (mécanisme remplacé, voir §7 : test en échec, rc 1, `logs/12-guard-generic-static.log`) | `logs/11-guard-generic.log` |

- **Oracles indépendants.**
  - Totaux et comptes viennent des générateurs (`m03_synth.Company.expected`) ou de valeurs écrites à la main.
  - Un oracle `pandas.read_csv` minimal est utilisé pour le lecteur.
  - Aucune référence n'est produite par la fonction testée.
- **Reproductibilité.**
  - Données écrites dans `tmp_path`, graines fixes.
  - Empreinte SHA-256 identique entre deux générations (octets CSV, cellules XLSX, ZIP horodaté à date fixe).
  - Les 10 entreprises sont générées en bien moins de 30 s (mesure : < 1 s).

## 3. Réévaluation des défauts critiques

Reproductions synthétiques : `logs/00-reeval-p0.json` (script `experiments/reeval_p0.py` du dossier QA),
puis tests intégrés.

**Critère P0 retenu :** l'utilisateur est informé d'une chose (échec, ancienne période), alors que
l'entraînement lit autre chose, ou bien une décision de l'utilisateur est perdue, **dans un parcours
atteignable** et sans signal.

| Défaut | Chemins affectés | Protections existantes | Conséquence démontrée | Décision |
|---|---|---|---|---|
| ING-05 | `ingest.ingest` ; route `/import` → worker borné → `_import_workspace` | `_require_training_idle` (409 pendant un entraînement) ; empreintes `checksums.json` vérifiées par `load_sales` ; worker borné (300 s, 2 Gio) | Panne à `quality_report` ou `update_meta` (état final de l'import) : l'utilisateur reçoit une **erreur** et `workspace.json` affiche toujours `start = 2024-01-01`. Pourtant, `load_sales` lit les **nouvelles** données (`start = 2025-02-04`, Σ 12 040 au lieu de 516) et l'exclusion `S2 / P1` validée est perdue. Une panne dès `load_config` ou `import_sources` perd aussi l'exclusion (Σ 516 → 1 204), sur les anciennes dates. Les empreintes ne protègent pas : elles sont recalculées avec les nouvelles données. | **P0** (D18). Le déclencheur réaliste est le plafond mémoire ou le délai du worker, conçus pour se déclencher sur les gros fichiers. Il n'a pas été reproduit par un vrai arrêt du processus, seulement par injection. Le message 504 « les fichiers sources sont conservés » aggrave la confusion. |
| ING-01 | `clean.clean_lines` → `unify_codes` (import d'un fichier seul et assemblage) | note « … réunis : « 123 » → « 00123 » » visible dans le rapport d'import | Fusion confirmée. **Aggravation :** tout code sans caractère ASCII (chinois, cyrillique, grec) a une clé vide, donc **tous** ces produits deviennent un seul produit. | P1 maintenu : la note et les statistiques (`n_products`) rendent l'effet visible. Une priorité haute est recommandée en L04. |
| ING-02 | `colmatch` et `assemble` (multi-fichiers sans question), `web._suggest` | correspondance affichée « Quantité ← « Sales » » avec niveau de confiance ; validation par l'utilisateur avant import | Dans l'assemblage, « Sales » est retenu (confiance 0,88) **sans question** et les quantités sont décimales (576,9…). | P1 maintenu : la correspondance est montrée avant l'import. |
| ING-06 | `ingest.build_config`, `upgrade_config` | avertissement de l'interface : « Déposez l'historique complet… il remplacera l'actuel » ; historique de moins de 140 jours refusé | Le remplacement est annoncé. En revanche, exclusions, périodes non fiables et réglages personnalisés disparaissent sans annonce. Un dépôt de la seule période suivante remplace tout l'historique (entreprise H). | P1 maintenu : le remplacement est annoncé, mais la perte des décisions ne l'est pas. Le confinement passe par D07 et L07. |

**Conséquence pour la suite.** Aucune correction applicative n'est faite dans L00/L01 (périmètre autorisé).
Deux options pour ING-05, à décider :

1. **Recommandé :** démarrer **L06** (publication atomique) immédiatement après L01, en parallèle de L02. Le
   plan l'autorise : L06 ne dépend que de L01.
2. Un correctif de confinement minimal et séparé : écrire dans un dossier de travail puis remplacer d'un
   bloc, avant L06. Cela demande une autorisation explicite.

## 4. Point de contrôle

Commandes exécutées depuis le worktree avec `venv314\Scripts\python.exe -X utf8 -m pytest -o addopts="" -q`.

| Ensemble | Base `a7fd387` (code `3006a97`) | Après L00 | Écart |
|---|---|---|---|
| Nouveaux tests `tests/module03` (188) | — | **124 réussis, 64 xfail, 0 xpass** | + 188 |
| `test_assemble` (18), `test_clean` (9), `test_colmatch` (10), `test_workspace_ingest` (18) | 55 réussis | 55 réussis | 0 |
| `test_import_limits` (17) | 14 réussis, 3 ignorés | 14 réussis, 3 ignorés | 0 |
| `test_import_http_security` (6), `test_security_authorization` (16), `test_security_middleware` (3), `test_security_migration` (3), `test_security_recovery` (1) | 29 réussis | 29 réussis | 0 |
| `test_pipeline::test_periodic_cycle_pipeline_generates_report_and_forecast` | 1 réussi | 1 réussi | 0 |
| **Total de l'ensemble** | **99 réussis, 3 ignorés** (55 s) | **223 réussis, 3 ignorés, 64 xfail** (56 s) | aucune régression |

**Comptes séparés de l'exécution après L00** (`logs/22-l00-checkpoint-final.log`) :

| Mesure | Valeur |
|---|---|
| Réussites | 223 |
| Échecs | 0 |
| Ignorés | 3, tous Linux uniquement : Job Object, `RLIMIT_AS`, signal de mort du parent |
| XFAIL | 64 |
| XPASS | 0 |
| Erreurs de collecte | 0 |
| Avertissements | 3, tous antérieurs : `httpx`/starlette déprécié, `FutureWarning` `assemble.py:868` (ING-28), `eval_set` XGBoost déprécié |

**Autres contrôles :**

- **Lint CI** (`flake8 src tests --select=E9,F63,F7,F82`) : 0.
- **flake8 complet sur `tests/module03`** (`--max-line-length=120`) : 0 après correction d'une indentation.
- **`git diff --check`** : propre.
- **Base de référence** de l'ensemble : `logs/21-baseline-same-set-a7fd387.log`.

**Les 64 XFAIL par défaut :**

| Défaut | Nombre |
|---|---|
| ING-01 | 9 |
| ING-02 | 3 |
| ING-03 | 3 |
| ING-04 | 1 |
| ING-05 | 7 |
| ING-06 | 4 |
| ING-07 | 3 |
| ING-08 | 3 |
| ING-09 | 7 |
| ING-10 | 1 |
| ING-11 | 1 |
| ING-12 | 1 |
| ING-13 | 1 |
| ING-20 | 1 |
| ING-21 | 2 |
| ING-22 | 4 |
| ING-25 | 1 |
| ING-30 | 10 |
| ING-31 | 1 |
| ING-32 | 1 |

Les 24 sondes reproduisent exactement l'audit : 7 conformes et 17 défauts (14 sur P01-P13, 3 sur C01-C08).

## 5. Critères de passage à L01

| Critère | État |
|---|---|
| Aucune régression nouvelle inexpliquée | ✅ 99 → 99 sur l'ensemble existant |
| Défauts connus traçables individuellement | ✅ registre, matrice et test de cohérence |
| Tests reproductibles depuis un clone propre | ✅ aucune dépendance aux fichiers de l'audit ; graines fixes ; `tmp_path` |
| Données réelles préservées | ✅ `WORKSPACES_DIR` redirigé par test ; test `test_b_real_workspaces_dir_is_never_used` ; checkout principal non modifié |
| Protections de sécurité intactes | ✅ aucun fichier `src/` modifié ; tests M02 au vert ; limites du lecteur vérifiées |

**Décision : passage automatique à L01 autorisé.**

## 6. Limites

- Les pannes de ING-05 sont **injectées** (exception Python). Un vrai arrêt du worker par le Job Object ou
  `RLIMIT_AS` n'a pas été provoqué. Les écritures interrompues *au milieu* d'un fichier n'ont donc pas été
  observées : elles ne peuvent qu'aggraver le constat.
- L'isolation entre organisations est testée au niveau du stockage (octets et mémoire par espace).
  L'autorisation HTTP inter-organisations reste couverte par `test_import_http_security` (M02), non modifié.
- Entreprise E : palier minuscule seulement. Les paliers de volume relèvent de L08.
- Suite complète non rejouée à ce point de contrôle, faute de changement applicatif. Elle est rejouée après
  L01.

## 7. Correctif après coup (découvert pendant le contrôle final de L01)

- **Constat.** La suite complète lancée après L01 (`logs/50-l01-full-suite.log`) a révélé un **5e échec**
  absent de la référence : `tests/integration/test_phase1_flow.py::test_ensemble_through_full_pipeline`,
  avec `ImportError: cannot import name 'write_config' from 'conftest'
  (…\tests\module03\conftest.py)`.
- **Cause.** Le dossier `tests` n'a pas de `__init__.py`. `tests/module03/conftest.py` était donc importé sous
  le nom de module `conftest` et remplaçait `tests/conftest.py` pour les tests qui font
  `from conftest import …`. Le point de contrôle L00 ne contenait pas ce test : la régression n'y était pas
  visible. **Le §5 ci-dessus (« aucune régression ») était donc faux pour la suite complète.**
- **Correction** (commit dédié, avant L01) :
  - suppression de `tests/module03/conftest.py` ;
  - fixtures déplacées dans `m03_fixtures.py`, importées explicitement par les tests ;
  - garde-fou des xfail déplacé dans `test_m03_traceability.py` (analyse statique : aucun `xfail`, `skip`
    ou `skipif` direct) ;
  - nouveau test `test_module03_has_no_conftest` pour empêcher le retour de ce piège.
- **Vérification.**
  - `tests/module03` et `test_phase1_flow` : 215 réussis, 64 xfail.
  - Les garde-fous sont revérifiés : `logs/12-guard-generic-static.log` (xfail générique → échec) et
    `logs/13-guard-xpass-l01.log` (XPASS → échec).
  - Suite complète rejouée après L01 : voir [RAPPORT_L01.md](RAPPORT_L01.md) §4.
- **Leçon retenue.** Le point de contrôle d'un lot qui ajoute des fichiers de configuration pytest doit
  inclure la suite complète.
