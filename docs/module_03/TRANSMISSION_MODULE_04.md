# Transmission au module 04 (Data Science et Machine Learning)

Ce document décrit ce que le module 03 publie et comment le module 04 doit le lire. Il ne modifie ni les
modèles ni les stratégies de prévision : il fixe le point de départ. Les références de code sont celles du
SHA de clôture de M03-L10.

## 0. Reprendre le projet sans historique de conversation

- **Point de départ** : dernier commit de `main`. Les modules 01 à 03 sont fusionnés. L'état de toutes les
  réserves est dans `docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md`, avec ses verdicts et la checklist avant
  mise en production (§12).
- **Règles de travail** : `CLAUDE.md` à la racine. Il fixe les données réelles intouchables, le travail sur une
  branche dédiée, la PR et la CI, l'absence de déploiement, une tâche lourde à la fois et l'interdiction du
  Docker local sans accord.
- **Lancement** : `.\horizon-setup.bat`, puis `.\horizon-start.bat -Light`, `.\horizon-status.bat` et
  `.\horizon-stop.bat` (`docs/DEMARRAGE_LOCAL_WINDOWS.md`). Recette Docker : étiquette `qa-docker` sur une PR
  (`docs/CI_CD.md`).
- **Tests de référence** : suite complète Windows de 1 413 réussis, 0 échec, 9 ignorés sur `63216ac` (PR #26), plus 7 tests
  ciblés ajoutés par la micro-consolidation, soit 1 420 attendus. Commande dans `CLAUDE.md`,
  « Commandes ». Tout échec est une régression.
- **Ce qui est prêt** : le contrat de données décrit ci-dessous (§1 à §6). **À traiter en M04** : §7.
- **Non autorisé sans accord explicite du propriétaire** : commencer le module 04, toute exposition publique, et
  toute opération sur `workspaces/`, `models/` ou `reports/`.

## 1. Où lire les données : la version active

- Une seule source de vérité par espace : la **version de données active**, désignée par
  `<espace>/datasets/current.json` (`dataset_version_id`, `manifest_sha256`). La lire par
  `src.workspace.versions.read_current()` ; vérifier sa cohérence par `versions.require_consistent()` (refus si le
  manifeste est altéré ou si les vues de travail ne correspondent plus).
- Contenu d'une version (`datasets/<dsv-…>/`) : `manifest.json` (identité, empreintes, résumé, sources, audit),
  `sales_daily.csv.gz` (table quotidienne complète), `splits/` (train, validation, test), `metadata/`
  (rapports de qualité, assemblage, réglages au moment de la publication).
- Vues de travail utilisées par l'entraînement actuel : `data/original/{train,validation,test}.csv`, réécrites
  atomiquement à chaque publication ou restauration et vérifiées par `checksums.json`.
- Une version est **immuable** : aucune écriture dans `datasets/<dsv-…>/` ni dans `raw/` (blobs en lecture seule).

## 2. Empreintes et lignée

- `dataset_version_id` dérive de l'identité canonique (contrat, données normalisées, découpages, granularité) :
  deux imports de mêmes données donnent la même version (réimport identique sans nouvelle version).
- `run.json` d'un entraînement enregistre `dataset_version_id`, l'empreinte du manifeste et celle de la
  configuration. Le module 04 doit **conserver ce lien** pour tout nouveau modèle et ne jamais attribuer après
  coup une version à un modèle ancien qui n'en a pas (`model_status` = `unknown`).
- Une version « historique » (`kind: historical`) décrit les données d'un espace antérieur à L06 ; son lien
  avec les fichiers d'origine n'est pas démontré (`lineage_note`).

## 3. Granularité, identifiants, quantités

| Colonne | Sens | Règle à respecter |
|---|---|---|
| `date` | jour (granularité quotidienne) | les agrégations hebdomadaires ou mensuelles se font dans le module 04, jamais à la source |
| `store_id`, `product_id` | identifiants **texte exacts** | jamais convertis en nombre (zéros initiaux `007`, entiers > 2^53, Unicode) ; `__single__` = magasin implicite (D01) |
| `quantity` | ventes brutes du jour | conservation vérifiée à la publication (total lu = total publié) |
| `quantity_returned` | retours, séparés des ventes (D02) | ne pas les soustraire sans décision explicite de la cible |
| `price`, `price_source` | prix et provenance : `observed`, `carried_forward`, `catalog`, `derived`, `unknown` | un prix `catalog` ou `carried_forward` n'est pas une observation ; aucun prix venu du futur (ING-19) |
| `on_promo` | promotion connue ce jour | absente = inconnue, pas « sans promotion » |
| `stock` | stock quand il est fourni | stock ≤ 0 marque le jour `stockout` |
| `day_status` | statut d'observation du jour (D03) | voir § 4 |

Les colonnes optionnelles n'existent que si l'entreprise les a fournies.

## 4. Jours inconnus, zéros observés, valeurs imputées

`day_status` (valeurs publiées : `src/ingestion/quality/rules/missing.py`, `DAY_STATUSES` ; correspondance avec
l'énumération du contrat `ObservationStatus` : `unknown` ↔ `missing`) :

| Statut | Signification | Conséquence pour l'apprentissage |
|---|---|---|
| `observed` | au moins une vente non nulle fournie | cible fiable |
| `explicit_zero` | l'entreprise a fourni une quantité nulle | vrai zéro |
| `imputed` | jour absent du fichier, compté comme 0 **sur décision de l'utilisateur** (`missing_days = zero`) | zéro supposé : à pondérer ou exclure selon la stratégie |
| `unknown` (contrat : `missing`) | jour absent, laissé inconnu | ne jamais traiter comme 0 |
| `invalid` | valeur source rejetée | inconnue |
| `closed` | fermeture confirmée par l'utilisateur | pas de demande ; quantité vide |
| `stockout` | stock ≤ 0 un jour observé | demande censurée (ventes ≤ demande) |

`censored` existe dans le contrat mais n'est pas encore produit par l'import.

## 5. Séries exclues, quarantaine, périodes non fiables

- **Exclusions** (choix de l'utilisateur) : `settings.yaml` → `excluded_series` ; lues par
  `cfg.data.excluded_keys()`. Elles survivent aux réimports et aux mises à jour de configuration (ING-06).
- **Quarantaine** : lignes mises de côté avec leur motif (`quarantine.csv`, `assembly_set_aside.csv`) ; elles ne
  sont pas dans la table publiée et ne doivent pas y être réinjectées par le module 04.
- **Périodes non fiables** : signalées par l'audit qualité et appliquées seulement après décision ; leur
  traitement (exclusion, pondération) reste un choix de modélisation du module 04.

## 6. Autorisation d'entraînement

- Toute nouvelle demande d'entraînement exige une autorisation explicite **de la version active**, pour cette
  organisation et cet espace (`src/workspace/training_consent.py`, D72, D75). Elle est vérifiée à la demande et
  au démarrage effectif ; elle ne se transfère jamais à une nouvelle version.
- Le module 04 ne doit introduire **aucun chemin d'entraînement** qui contourne `training_consent.check` (ni
  script, ni tâche planifiée, ni réentraînement automatique après import).

## 7. Points que le module 04 devra traiter (non faits en M03)

1. Choisir la cible (ventes brutes, nettes de retours) et le traitement des statuts `imputed`, `unknown`,
   `stockout` ; aujourd'hui l'entraînement hérité lit `quantity` des vues de travail.
2. Exploiter `price_source` pour éviter les fuites (prix catalogue, prix reportés).
3. Agrégations de granularité (semaine, mois) et hiérarchies (magasin, produit) dans le module 04.
4. Réentraînement après nouvelle version : toujours sur autorisation explicite ; garder les modèles précédents
   consultables (déjà le cas) et documenter la comparaison entre versions.
5. LightGBM signale `eval_set` comme déprécié (`LGBMDeprecationWarning`) dans l'entraînement actuel : à migrer
   vers `eval_X`/`eval_y` dans le module 04 (constat de la sonde L10, journal 192).
6. Performances : la table normalisée est chargée en mémoire (ING-16 partiel) ; ne pas relever les plafonds de
   volume sans les preuves prévues au registre des risques.

## 8. Limites actuelles

- Lecture XLSX intégralement en mémoire (ING-16 partiel) ; 1 million de lignes CSV mesuré en L08 (43,9 s, worker
  847 Mio), non rejoué en L10 ; XLSX mesuré jusqu'à 100 000 lignes seulement.
- SEC-06 (ressources sous Docker, Linux nominal, charge soutenue) et SEC-07 restent ouverts : aucune exposition
  publique.
- Le contrôle préalable du parcours guidé refait une normalisation complète (coût mesuré, D77).
