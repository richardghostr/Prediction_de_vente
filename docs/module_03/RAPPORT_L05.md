# Module 03 — Rapport du lot L05 : assemblage multi-fichiers, cardinalités, rapprochements, conservation

> Public : responsables du projet Horizon et relecteurs de la PR #19. Branche
> `feature/module-03-data-engineering`, PR #19 (brouillon, **non fusionnée**). Date : 18/12/2026.
> Références : [ASSEMBLAGE_MULTI_FICHIERS.md](ASSEMBLAGE_MULTI_FICHIERS.md), décisions D39 à D46
> ([DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md)), [MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md) §2 quater.

## 1. SHA

- Initial : `ab5d2b0` (fin de L04).
- Final : celui du commit de documentation qui porte ce rapport (voir la PR #19 ; la CI y est vérifiée).

## 2. Commits

| Sous-lots | Commit | Objet |
|---|---|---|
| L05-A à E | `84bdec2` | registre des sources, `AssemblyPlan`, cardinalités, conflits, conservation, identifiants, jointures temporelles, publication ING-05, réimport provisoire ; entreprises AO à BF, propriétés |
| L05-F | `b96c16e` | interface des décisions et du bilan, `GET /spaces/{space}/assembly`, recettes HTTP et navigateur, ING-24 (assemblage), benchmark 1k → 500k |
| L05-F | (ce commit) | raison des rattachements non utilisés, recette navigateur fiabilisée, documentation |

**Écart au découpage demandé.** Les sous-lots A à E sont livrés dans **un seul commit** : le cœur
(`assemble`, `ingest`, `web`) a été réécrit d'un bloc et chaque étape intermédiaire cassait la suite ;
un commit par sous-lot aurait laissé des commits rouges. Le détail par sous-lot est donné ci-dessous.

## 3. Constats de la revue indépendante (1 à 9)

Chaque constat a été **reproduit avant correction** (script de reproduction hors dépôt), puis vérifié après.

| # | Avant | Après |
|---|---|---|
| 1 | recouvrement : le fichier le plus récent gagnait, 930 → 785 unités perdues en silence | question bloquante `sales_overlap` ; « tout garder » donne 930 ; aucune option par défaut |
| 2 | catalogue à clé dupliquée classé « autre » et ignoré en silence | reste un catalogue ; conflit `reference_duplicate`, aucun nom choisi d'office |
| 3 | liste de magasins à clé dupliquée : idem | idem (référentiel des magasins) |
| 4 | stock 10 et 90 le même jour → 90 (dernière ligne) | inconnu par défaut ; somme sur décision `stock_duplicate` |
| 5 | identifiants remplacés par « Yaourt (A1) » | identifiant conservé ; libellé publié à part (`labels.json`) |
| 6 | 2 lignes illisibles retirées par l'assemblage avant le contrôle qualité | transmises au contrôle qualité L04 avec `_source`/`_record` (quarantaine) |
| 7 | `nord/ventes.csv` et `sud/ventes.csv` tous deux « ventes.csv » ; magasin tiré du nom de fichier ; 500 unités perdues | chemins complets ; `store_attribution` (défaut : magasin inconnu) ; aucun magasin créé sans réponse |
| 8 | `_assembly_blocking` renvoyait `[]` si le rapport était absent ou corrompu | `plan.verify` : `assembly_report_missing` / `invalid` / `stale` / `confirmation_required`, legacy compris |
| 9 | 9007199254740993 → …992 (arrondi flottant) | entiers ≥ 2^53 laissés inconnus, jamais arrondis ; sommes exactes |

Constats supplémentaires trouvés pendant L05 et corrigés : `unify_codes` réunissait 123/00123, ABC001/ABC-001,
ETE/ÉTÉ (**régression d'ING-01 en multi-fichiers**) ; prix sans date → plantage `MergeError` ; périodes de prix
superposées arbitrées en silence ; unités et devises perdues dans la table assemblée ; la lecture legacy
sautait le contrôle d'assemblage ; une relation non utilisée ne disait pas pourquoi.

## 4. Défauts

| Défaut | État |
|---|---|
| ING-11 (recouvrements) | **RÉSOLU** (XPASS strict constaté, marqueur retiré) |
| ING-12 (fichier par magasin) | **RÉSOLU** |
| ING-20 (rapprochement d'identifiants) | **RÉSOLU** : rapprochement proposé (`id_link`), jamais appliqué d'office |
| ING-24 (partie assemblage) | **traité** : chaque fichier lu comme un import seul (séparateur, oui/non, nombres) ; seuls les chemins legacy gardent leur propre code (retour arrière) |
| ING-01 en multi-fichiers | **vérifié** (entreprise AS) après correction de la régression |
| ING-33 en multi-fichiers | **vérifié** (entreprise W, inchangé) |
| ING-06 (réimport) | **PARTIEL** : traitement provisoire (§17) ; complet en L07 |

## 5. Architecture

`src/ingestion/assembly/` : `conflicts.py` (Conflict, Registry), `cardinality.py`, `links.py`,
`conservation.py` (Report), `plan.py` (AssemblyPlan). `assemble.assemble` orchestre ; `web._run_assembly`
écrit table, registre des lignes mises de côté et rapport (en dernier, atomiquement) ;
`web._assembly_checked` vérifie le plan à l'import ; `ingest.ingest` publie `assembly.json`,
`assembly_set_aside.csv`, `labels.json` dans la transaction ING-05. Détail :
[ASSEMBLAGE_MULTI_FICHIERS.md](ASSEMBLAGE_MULTI_FICHIERS.md).

## 6. Cardinalités

Mesurées avant chaque jointure (clés distinctes, doublons, lignes estimées) ; seules des jointures `m:1`
sont exécutées (`validate="m:1"`) ; un n-n accidentel est refusé avant la jointure (entreprise AQ, propriétés
sur 12 graines) ; plafond de 5 M de lignes estimées.

## 7. Conflits

`sales_overlap` et `promo_conflict` bloquants ; `store_attribution`, `id_link`, `reference_duplicate`,
`stock_duplicate`, `price_conflict` non bloquants avec un défaut **neutre** (inconnu, séparé, code seul)
affiché comme tel. Options fermées, validées par le serveur (422 sinon) ; décisions périmées signalées.

## 8. Chevauchements

Détectés par jour × magasin × produit entre fichiers ; quantités de chaque fichier montrées avant décision.
Le plus récent n'est jamais l'autorité ; deux ventes identiques ne sont pas des doublons par défaut
(« mêmes ventes exportées plusieurs fois » n'est proposé que si les lignes sont identiques, AV) ; les lignes
retirées sur décision vont au registre avec leur motif.

## 9. Identifiants

Codes exacts (`00123`, `ABC-001`, `ÉTÉ`), grands entiers non arrondis, libellés à part, rapprochements
proposés seulement. Vérifié de bout en bout : recette navigateur (« 00123 ») et entraînement (`000101`…).

## 10. Exemple de rapport de conservation (recette navigateur, « Tout garder »)

| Étape | Lignes | Quantités | Mises de côté | Contrôle |
|---|---|---|---|---|
| Lignes lues dans les fichiers de ventes | 182 | 1 650 | 0 | — |
| Ventes réunies, après vos décisions | 182 | 1 650 | 0 | équilibré |
| Table assemblée | 182 | 1 650 | 0 | équilibré |

Entraînement (« mêmes ventes exportées deux fois ») : 2 127 lignes lues, 2 050 gardées, 77 mises de côté
(motif : doublon exact décidé) ; quantités 20 073 → 19 494, égal au total attendu calculé par le générateur.

## 11. Entreprises synthétiques

AO à BB (assemblage) et BC à BF (publication, par l'API) ; liste dans
[ASSEMBLAGE_MULTI_FICHIERS.md](ASSEMBLAGE_MULTI_FICHIERS.md) §10. Les scénarios A à AN des lots précédents
sont rejoués sans modification d'assertion métier (tests adaptés pour répondre à la nouvelle question :
`mapping_companies::test_w` répond `split_stores` ; dans `tests/unit/test_assemble.py`, le recouvrement est décidé
et les jointures vérifient que le code reste l'identifiant).

## 12. Tests avant / après

| | Réussis | Échecs | Ignorés | xfail |
|---|---|---|---|---|
| Référence `ab5d2b0` (journal 102, instable isolé relancé) | 1 049 | 0 | 9 | 7 |
| Fin de L05 (journal 106) | 1 127 | 0 | 9 | 2 |

Nouveaux fichiers : `test_m03_assembly_companies.py` (18 fonctions), `test_m03_assembly_properties.py` (graines 0-11),
`test_m03_assembly_api.py` (18 cas, dont 6 dommages BC). Lint de la CI : 0.

## 13. xfail

7 → 2. Retirés après XPASS strict constaté : ING-11 (p09, p10), ING-12 (p11), ING-20 (c04 réécrit pour
vérifier la proposition puis la décision), `integrity::test_c_reimport_keeps_unreliable_periods`. Restants :
`custom_model_settings` et `company_h`, tous deux ING-06 (L07).

## 14. Recettes

- **HTTP** (serveur isolé, port 8017, comptes neufs) : **61/61**, dont 13 contrôles L05 (question bloquante
  sans défaut, quantités par fichier, identifiant conservé, import refusé tant que la question est ouverte,
  option forgée refusée, lecteur 403, autre organisation 404, rapport corrompu refusé, publication,
  rapport lu par le lecteur, invisible pour l'autre organisation).
- **Navigateur** (Edge headless piloté par CDP depuis Node, profil neuf) : **36/36**, aucune exception
  JavaScript ni erreur console. Scénario L05 : trois fichiers déposés ensemble, question « Des fichiers de
  ventes se recouvrent » affichée sans option cochée, impossible de continuer sans réponse, « Tout garder »
  choisi, bilan équilibré, publication, rapport publié avec 1 650 unités. Captures 12 à 14.
- Premier passage : 1 contrôle en échec dû au script (il cliquait avant le retour du réassemblage) ; script
  corrigé et recette rejouée intégralement sur des comptes neufs.

## 15. Entraînement après assemblage

5 fichiers (deux exports de Lyon recouvrant août à l'identique, Nantes, catalogue, prix datés) → question
`sales_overlap` → décision `dedupe_identical` → import (jours fériés FR) → pipeline complet en 15 s.
6 séries, modèle retenu `weekday_mean` (weekly WAPE de validation 0,139 contre 0,216 pour LightGBM).
La grille de prix sans colonne magasin n'a **pas** été appliquée (deux magasins : rattachement non démontré),
avec un avertissement et désormais la raison dans `relations`.

## 16. Benchmarks et mémoire

`tests/performance/benchmark_assembly.py` (un processus par palier ; 2 fichiers de ventes, catalogue, prix
datés) ; `tests/performance/results/assembly.json` :

| Lignes | Entrée | Lecture | Assemblage | Pic mémoire du processus | Conservation |
|---|---|---|---|---|---|
| 1 000 | < 0,1 Mio | 0,02 s | 0,11 s | 79 Mio | exacte |
| 10 220 | 0,3 Mio | 0,06 s | 0,18 s | 86 Mio | exacte |
| 100 010 | 2,9 Mio | 0,34 s | 1,02 s | 159 Mio | exacte |
| 500 050 | 14,5 Mio | 1,59 s | 4,62 s | 490 Mio | exacte |

Environ 1 Kio par ligne au pic ; le million de lignes (objectif L08) tiendrait autour de 1 Gio : à mesurer en L08.

## 17. Réimport provisoire

`settings_guard.carry_over` : exclusions et périodes non fiables reprises si la clé est identique ou si la
correspondance est démontrée (magasin unique → magasin unique ; « libellé (code) » ou libellé unique → code) ;
sinon 409 `reimport_risk` avec la liste des réglages ; périodes générales toujours conservées ; rien n'est
réinitialisé en silence (BF). ING-06 reste ouvert pour L07.

## 18. CI

Vérifiée sur le SHA exact du dernier commit (voir la PR #19).

## 19. Limites et risques

- Commit unique pour A à E (§2).
- Les retraits par règle que faisait `clean_lines` à l'assemblage sont désormais délégués au contrôle
  qualité L04 : une ligne illisible part en quarantaine (décision demandée) au lieu d'être retirée.
- Les diagnostics des référentiels mis à l'écart (clés contradictoires) sont résumés (10 exemples), pas
  exportables ligne à ligne.
- Les empreintes du plan reposent sur le SHA-256 des fichiers et de la table ; une modification de
  contenu est toujours détectée, mais le plan ne dit pas *quelle* ligne a changé.
- Une grille de prix, de stock ou de promotions sans colonne magasin n'est pas appliquée à plusieurs
  magasins ; une décision « s'applique à tous les magasins » serait utile (L07 ou ultérieur).
- Risque : la mémoire au-delà de 500 000 lignes n'est pas mesurée (L08).

## 20. Recommandations pour L06

- Brancher `assembly.json` et `assembly_set_aside.csv` sur le stockage versionné : une version de données
  doit référencer son plan d'assemblage et ses sources (empreintes déjà calculées).
- Conserver les originaux d'un assemblage dans la zone brute immuable (aujourd'hui dans le dépôt en attente).
- Lier `run.json` à la version et donc au plan ; retour arrière d'un assemblage = retour à la version.
