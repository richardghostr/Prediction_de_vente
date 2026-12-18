# Module 03 — Assemblage multi-fichiers (L05)

> Public : développeurs et relecteurs d'Horizon. Décisions : D39 à D46
> ([DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md)). Rapport du lot : [RAPPORT_L05.md](RAPPORT_L05.md).

Une entreprise dépose souvent plusieurs fichiers : exports de caisse successifs, un fichier par magasin,
catalogue, prix, promotions, stocks. L'assemblage les réunit en **une table de ventes** sans perdre, inventer
ni dupliquer de ventes, et sans décider à la place de l'utilisateur quand les fichiers se contredisent.

## 1. Chaîne

```
fichiers ─► lecture (read_tables, une lecture par fichier, ING-33)
         ─► rôles (ventes, catalogue, magasins, prix, promotions, stock, autre)
         ─► combinaison des ventes  ── conflits : recouvrement, magasin, rapprochement d'identifiants
         ─► rattachements m:1       ── cardinalités mesurées avant la jointure
         ─► bilan de conservation   ── chaque étape équilibrée, sinon rien n'est publié
         ─► AssemblyPlan (empreintes)  ─► réponse à l'interface
import  ─► plan.verify (serveur)  ─► contrôle qualité L04  ─► publication ING-05
```

Code : `src/workspace/assemble.py` (orchestration) et `src/ingestion/assembly/` :

| Module | Rôle |
|---|---|
| `conflicts.py` | `Conflict`, `Registry` des décisions (clés et valeurs validées, options fermées) |
| `cardinality.py` | statistiques de clés, cardinalité observée, garde avant jointure, rattachement `m:1` |
| `links.py` | rapprochements d'identifiants **proposés** (zéros, tirets, casse, accents) |
| `conservation.py` | sommes exactes, quantités par unité, montants par devise, bilan par étape |
| `plan.py` | `AssemblyPlan` : construction, empreinte, vérification au moment de l'import |

## 2. Sources et provenance

Chaque ligne de vente garde `_source` (fichier) et `_record` (numéro de ligne dans le fichier). Ces colonnes
ne sont jamais publiées comme des informations métier ; elles servent au registre des lignes mises de côté
et au rapport qualité (une ligne en quarantaine dit de quel fichier elle vient). Deux fichiers de même nom
dans deux dossiers (`nord/ventes.csv`, `sud/ventes.csv`) gardent leur chemin complet.

## 3. Conflits et décisions

| Type | Bloquant | Défaut sans réponse | Options |
|---|---|---|---|
| `sales_overlap` | oui | — | tout garder · mêmes ventes exportées plusieurs fois (si identiques) · préférer un fichier · un fichier par magasin (sans colonne magasin) · refuser |
| `store_attribution` | non | magasin inconnu | magasin existant · nouveau magasin · inconnu · exclure |
| `id_link` | non | garder séparés | rapprocher · garder séparés |
| `reference_duplicate` | non | afficher le code (aucun nom retenu) | code · tous les noms connus |
| `stock_duplicate` | non | inconnu | inconnu · additionner (plusieurs emplacements) |
| `price_conflict` | non | inconnu | inconnu · début le plus récent · le plus bas · le plus haut |
| `promo_conflict` | oui | — | en promotion · hors promotion |

Règles communes :
- l'identifiant d'un conflit dépend de son contenu (`type:sha256[:10]`), il change si les fichiers changent ;
- une valeur hors des options proposées est refusée (422) ; une décision devenue sans objet est signalée
  (`stale_decisions`) et ignorée ;
- un conflit bloquant sans réponse, ou avec la réponse « refuser », empêche l'import (`confirmation_required`) ;
  une simple confirmation ne le lève pas ;
- l'interface ne coche jamais d'option ; un défaut neutre est affiché « Sans réponse : … (rien n'est choisi à
  votre place) ».

## 4. Cardinalités

Avant chaque rattachement : clés distinctes et doublons de chaque côté, lignes estimées après jointure.
Seuls les rattachements `m:1` sont exécutés (`validate="m:1"`) ; un référentiel à clés en double reste un
référentiel et ouvre un conflit ; au-delà de 5 M de lignes estimées, refus (`CardinalityError`). Chaque
relation est décrite dans `relations` : statut (`used`, `not_used`, `not_applied`, `not_applicable`),
clés, taux de ventes rattachées, doublons stricts et contradictoires, cardinalité attendue et observée.

## 5. Identifiants

Codes conservés tels qu'écrits : `00123` ≠ `123`, `ABC-001` ≠ `ABC001`, `ÉTÉ` ≠ `ETE`, entiers ≥ 2^53 non
arrondis. Un flottant Excel entier (`123.0`) est le seul cas réécrit (`123`). Les libellés vont dans
`labels.json` (au plus 100 000 par dimension) et ne remplacent jamais un code. Les rapprochements de forme
sont proposés par `links.propose` (couples non ambigus seulement ; groupes ambigus signalés).

## 6. Jointures temporelles

- Prix : rattachement vers l'arrière (`merge_asof`, jamais un prix futur) ; prix sans date = prix actuels,
  non appliqués à l'historique ; périodes superposées → `price_conflict`.
- Stock : relevé du jour seulement, jamais deviné entre deux inventaires.
- Promotions : superpositions comptées ; contradiction 0/1 le même jour → conflit bloquant.

## 7. Bilan de conservation

Étapes : `read` → `combined` → `stock` / `prices` / `promotions` (sans effet sur les lignes) → `output`.
Pour chaque étape : lignes, quantités par unité, montants par devise, lignes mises de côté par raison, et
contrôle `in = out + mis de côté`. Sommes exactes par entiers mis à l'échelle (6 décimales), sinon
`approximate` (fsum), sinon `not_computable` sans valeur. Un bilan incomplet lève `ConservationError` :
aucune publication. Exemple (entreprise AU, « tout garder ») :

```json
{"complete": true,
 "summary": {"rows_in": 183, "rows_out": 183, "rows_set_aside": 0,
             "quantity_in": {"non précisée": {"sum": "...", "status": "exact"}},
             "quantity_out": {"non précisée": {"sum": "...", "status": "exact"}}}}
```

(Valeurs exactes de la recette dans [RAPPORT_L05.md](RAPPORT_L05.md) §10.)

## 8. Plan et publication

L'`AssemblyPlan` lie sources (SHA-256), réponses, décisions, conflits et sortie (SHA-256, lignes, colonnes).
À l'import, `plan.verify` refuse un rapport absent, corrompu, périmé (fichiers ou sortie modifiés), d'un
autre espace ou d'une autre organisation, ou dont un conflit bloquant reste ouvert — lecture legacy comprise.
Publiés dans la transaction ING-05 : `assembly.json`, `assembly_set_aside.csv` (cellules protégées contre
les formules), `labels.json`. Lecture : `GET /api/spaces/{space}/assembly` (lecteur autorisé, organisation
vérifiée ; les libellés sont comptés, pas listés).

## 9. Réimport (provisoire, ING-06 complet en L07)

`settings_guard.carry_over` reprend exclusions et périodes non fiables quand la clé de série est identique
ou que la correspondance est démontrée (magasin unique → magasin unique ; « libellé (code) » ou libellé
unique → code). Sinon : 409 `reimport_risk` avec la liste des réglages concernés. Rien n'est réinitialisé
en silence.

## 10. Entreprises synthétiques (AO à BF)

AO jointures n-1 valides · AP catalogue à clé dupliquée · AQ n-n accidentel · AR deux produits de même
libellé · AS zéros initiaux CSV/Excel · AT 10 fichiers sans chevauchement · AU chevauchement partiel
contradictoire · AV transactions identiques légitimes · AW deux magasins sans colonne magasin · AX catalogue
et prix contradictoires · AY promotions superposées · AZ stocks par emplacement · BA devises et unités ·
BB lignes invalides · BC rapport absent/corrompu/périmé · BD plan d'un autre espace · BE interruption de
publication · BF réimport d'un ancien espace. Fichiers : `tests/module03/m03_assembly_synth.py` ; tests :
`test_m03_assembly_companies.py`, `test_m03_assembly_properties.py`, `test_m03_assembly_api.py`.

## 11. Performance

`tests/performance/benchmark_assembly.py` (un processus par palier, garde-fou mémoire) ; résultats dans
`tests/performance/results/assembly.json` et [RAPPORT_L05.md](RAPPORT_L05.md) §16.
