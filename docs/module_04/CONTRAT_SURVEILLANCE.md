# Module 04 — Contrat de surveillance des prévisions (L13)

Version 1 (schéma du journal `journal.SCHEMA = 1`), 26/12/2026. Code : `src/evaluation/journal.py`,
`src/evaluation/tracking.py`, `src/serve/service.py` (`_journal_record`, `_compute_tracking`),
`src/serve/explain.py` (`monitoring`). Défauts couverts : ML-50 et ML-51 (`REGISTRE_DEFAUTS_ML.md`).

## 1. Principe

Une prévision surveillée est une prévision **émise** : celle que le service a calculée pour l'utilisateur
(tableau de bord, prévisions, export). Elle n'est jamais recalculée après coup. Les informations arrivées
plus tard ne modifient jamais une émission :
- des ventes corrigées ;
- une nouvelle version de données ;
- un plan promotionnel modifié.

Quand aucune émission n'existe pour une semaine, par exemple avant L13 ou avant la première consultation,
la semaine est **rejouée** avec le protocole du test. Elle est alors marquée `source = "rejeu"`, jamais
présentée comme une émission.

## 2. Émission

Clé : `issue_id = sha256(run_id | dataset_version_id | origine | horizon | scénario)[:20]`.
Scénario : `sans_plan`, ou `plan:<empreinte du plan>`.

Fichiers, dans `<run>/journal/` :

| Fichier | Contenu |
|---|---|
| `<issue_id>.csv` | une ligne par série × jour : date cible, colonnes de série (produit, magasin…), `h` (horizon en jours), `pred`, `unit` si tracée, `fallback_method` si présente, `mediane`, `bas_80`, `haut_80`, `bas_95`, `haut_95` (vides si non étalonnés, jamais 0) |
| `<issue_id>.json` | voir le tableau des métadonnées ci-dessous |
| `<issue_id>.actuals.csv` | réels initiaux figés (§3) |
| `archive/<AAAA-MM>[-k].zip` | K1 (D-M04-92) : émissions d'origine antérieure à une date, archivées par `journal.archive(run_dir, before, execute=True)` (simulation par défaut) ; manifeste `manifest.json` (schéma, SHA-256 et taille de chaque membre) ; jamais réécrite ; lue de façon transparente et vérifiée ; les réels figés restent libres |

Métadonnées enregistrées dans `<issue_id>.json` :

| Champ | Contenu |
|---|---|
| `schema` | version du schéma du journal |
| `issue_id` | identifiant de l'émission (clé ci-dessus) |
| `issued_at` | date et heure d'émission |
| `origin` | origine de la prévision |
| `horizon` | horizon en jours |
| `scenario` | `sans_plan` ou `plan:<empreinte du plan>` |
| `run_id`, `model` | run et modèle retenu |
| `trained_through` | dernier jour appris par le modèle |
| `dataset_version_id`, `dataset_status` | version des données et son état |
| `evaluated_horizon` | horizon évalué |
| `abstained_series` | séries en abstention |
| `units` | état des unités |
| `n_rows` | nombre de lignes de l'émission |
| `date_col`, `series_cols` | colonnes de date et de série |
| `intervals` | « étalonnés (validation) » ou « non étalonnés » |

Règles :
1. **Écriture unique.** Une émission existante n'est jamais réécrite (`record` renvoie `written: false`).
   Une correction de données crée une nouvelle version, donc une nouvelle émission.
2. **Écriture atomique.** Chaque fichier passe par un temporaire suivi de `os.replace`. Les lignes sont
   écrites d'abord, les métadonnées ensuite : sans métadonnées, l'émission n'existe pas.
3. **Jamais bloquante.** Si l'écriture échoue, la prévision reste servie. L'échec est publié avec son motif
   dans `info.journal`, sous le statut « non journalisé », et inscrit dans le journal du serveur.
4. **Espace de démonstration de référence** : il n'est pas journalisé. Le motif est publié.
5. **Aucune information postérieure.** Les lignes sont copiées depuis le calcul du service au moment de
   l'émission.

## 3. Réels initiaux et réels corrigés

- Le premier réel connu d'une ligne devient le **réel initial**. Il est enregistré dans
  `<issue_id>.actuals.csv` avec la version de données qui l'a fourni (`version_initial`).
- Si une valeur différente est lue plus tard, elle est publiée comme **réel corrigé**, à côté du réel
  initial et jamais à sa place.
- Les indicateurs du journal sont calculés sur les réels initiaux. Pour une semaine qui contient des
  corrections, deux valeurs sont publiées en plus : `corrected_rows` et `weekly_WAPE_corrected`.

## 4. Semaines suivies

- Une émission entre dans le suivi dès que ses 7 premiers jours sont passés.
- Pour chaque origine, la première émission remplace la semaine rejouée (`tracking.merge_weeks`).
- Un journal illisible n'efface pas le suivi. Il est compté dans `journal_unreadable` et les semaines
  concernées restent rejouées.
- Le suivi publie :
  - `sources` : nombre de semaines par source ;
  - `issued` : nombre d'émissions ;
  - `undefined_weeks` : semaines à erreur indéfinie ;
  - `not_evaluated` : motifs de non-évaluation.

## 5. Règle de dégradation

Seuils du module 01 (`tracking.py`), inchangés sauf le seuil de biais, qualifié par le bruit depuis K2 (D-M04-93) :

| Constante | Valeur | Rôle |
|---|---|---|
| `RECENT` | 4 | semaines prises en compte |
| `DEGRADED_RATIO` | 1,25 | écart toléré à la moyenne du test |
| `BIAS_GAP` | 10 points | écart de biais toléré, plancher |
| `BIAS_Z` | 2,5 | K2 (ML-54, D-M04-93) : seuil de biais = max(`BIAS_GAP` ; `BIAS_Z`·√(φ̂/F₄)), φ̂ = `reference.bias_dispersion` (dispersion de Pearson des totaux hebdomadaires de la référence, plancher 1), F₄ = prévision des 4 semaines ; référence sans totaux : `BIAS_GAP` seul |
| `MIN_COVERAGE` | 0,75 | couverture minimale du stock conseillé |

Garde-fous L13 (ML-51), sans modification de seuil :
- **Semaine à erreur indéfinie** (aucune vente ou WAPE non finie) : exclue de la règle et comptée. Elle
  n'est jamais lue comme une erreur nulle ou infinie. Si aucune semaine n'est mesurable, le statut est
  `unknown`.
- **Couverture du stock conseillé** : elle est pondérée par l'effectif. L'alerte n'est évaluée que si les
  4 dernières semaines totalisent au moins `uncertainty.n_min(0,9) = 50` valeurs. Sinon, le motif est
  « couverture du stock conseillé non évaluée : effectif insuffisant (N valeur(s), au moins 50) ».
- **Aucun réentraînement automatique.** Une alerte produit un statut et des motifs en français courant ;
  la décision de réentraîner revient à l'utilisateur.

## 6. Exposition

| Surface | Contenu |
|---|---|
| `GET …/tracking` | semaines (champ `source` : `journal` ou `rejeu` ; réels corrigés), statut, motifs, `not_evaluated` |
| `GET …/explain` | `monitoring` : émissions, règle Z1, statut, sources, semaines indéfinies, motif ; carte métier « monitoring » |
| Page Fiabilité | carte de suivi, colonne « Prévision » (émise ou rejouée), ventes corrigées, notes « non évalué » |

Interdits :
- un score de confiance arbitraire ;
- 1 − WAPE présenté comme une « précision » ;
- une probabilité inventée ;
- une explication produite par un LLM. Les motifs sont des phrases fixes.

## 6-bis. Consolidation métier (26/12/2026)

- **Jours fermés** (D-M04-99) : dans le suivi, un jour fermé confirmé compte pour un réel nul dans le total et
  la semaine, avec sa prévision effective, et il est exclu de l'erreur quotidienne. Chaque semaine publie
  `closed_days`. Le suivi reçoit le calendrier courant de l'espace.
- **Archivage** (D-M04-100) : `python -m src.evaluation.journal_cli archive --space <espace> --before
  AAAA-MM-JJ [--run <run>] [--execute] [--json]`. La simulation est le mode par défaut. Les émissions archivées
  restent lues par le suivi. Il n'y a ni purge ni déclenchement automatique.
- **Statut « signal insuffisant »** (D-M04-102) : non adopté. La règle H-K2b est inchangée.

## 7. Compatibilité

Les runs antérieurs à L13 n'ont pas de dossier `journal/` : leur suivi est entièrement rejoué, marqué comme
tel, et les clés publiées restent présentes. Le schéma 1 est le seul lu. Un autre schéma est compté comme
illisible, jamais interprété.
