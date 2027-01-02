# Décisions d'architecture du lot C00

Date : 02/01/2027. Aucun schéma de base modifié, aucun modèle, seuil ou réglage d'apprentissage modifié.

## D-C00-01 — Fraîcheur : empreinte de la configuration effective (TRV-01)

`src/inventory/effective_config.py` calcule une empreinte des **valeurs interprétées**, par composante, à partir de
`pipeline.yaml`, où `settings.yaml` est appliqué. Elle est versionnée (`VERSION = 1`) et entre dans l'identifiant du
jeu. Seules des empreintes sont publiées, jamais une valeur.

| Composante | Champs inclus | Valeur par défaut |
|---|---|---|
| calendrier d'activité | `calendar.entries` : type, jours, dates, portée, date de connaissance | aucune entrée |
| produits exclus | `data.excluded_series` (clés) | aucun |
| périodes non fiables | `data.unreliable_periods` (dates, portée) | aucune |
| règle Z1 | méthode, nombre de jours, version | active, 56 jours |
| réglages du modèle | `seed`, `forecasting` (sauf Z1), toute autre clé de la configuration | valeurs du fichier |
| colonnes et cible | politique de cible, colonne de stock, variables connues à l'avance et reportées, autres clés de `data` | valeurs de `src/config.py` |

**Exclus**, car sans effet sur le résultat : chemins, version de schéma, révision de configuration, motif (`reason`),
provenance (`source`), note (`note`), ordre des entrées, commentaires. Une clé inconnue est toujours incluse.

Conséquences :

- un jeu publié avant C00 n'a pas d'empreinte : il reste lisible, mais il est annoncé périmé (« cohérence non
  vérifiable »). Un recalcul suffit ;
- configuration illisible : jamais « à jour » ;
- une entrée modifiée pendant le calcul : rien n'est publié (409 `entrees_modifiees`), le jeu précédent reste ;
- le contrôle final et la bascule se font sous le verrou de publication (ventes, inventaire, réglages de stock). Un
  calendrier ou un modèle publié dans cet instant rend le jeu périmé dès sa première lecture ;
- même identifiant mais contenu différent : un identifiant distinct est créé, l'ancien fichier n'est jamais réécrit.

## D-C00-02 — Modèle en service : une règle unique (TRV-02)

`src/models/published.py` est la seule règle : l'entraînement le plus récent par nom dont `model_production.pkl`
existe et dont l'étape n'est pas `validated`. `run.json` passé à `production` est le point de validation.

- Un ancien `run.json` sans étape, accompagné de son modèle, reste accepté.
- Un entraînement publié mais endommagé est **refusé** (409), jamais remplacé en silence par un plus ancien. L'espace
  reste lisible (`model_error` dans le résumé) pour pouvoir relancer une préparation.
- Le modèle est fixé pour toute la requête, journal des prévisions émises compris.
- Un entraînement à l'étape `production` n'est jamais réécrit.

Écarté : un fichier pointeur de modèle actif. Il demanderait une migration et relève de TRV-08 (M07).

## D-C00-03 — Suppression d'un espace (TRV-03)

Ordre : le dossier est renommé, puis **une transaction** retire le rattachement et écrit l'audit (point de décision),
puis le dossier est effacé. Si la transaction échoue, le dossier reprend son nom.

- Au démarrage, un effacement interrompu n'est achevé que si l'audit le prouve ; sinon l'espace est restauré.
- Un identifiant déjà utilisé n'est jamais redonné : l'audit et les vues y restent attachés.
- Les orphelins plus anciens sont **signalés, jamais corrigés** : `python -m src.security.orphans` (lecture seule,
  code 0 : rien ; 1 : anomalies ; 2 : base illisible).

## D-C00-04 — Sauvegarde en ligne 1.1 (TRV-04)

Format `horizon.backup/1.1`. Le format 1.0 reste restaurable et annonce ce qui lui manque (`not_included`).

| Élément | Statut |
|---|---|
| Dossier de chaque espace (ventes, versions, modèles, recommandations, décisions, référentiel, réglages) | indispensable, copié |
| Base d'identité, mémoire des colonnes, file d'entraînement | indispensable, copié |
| Vues d'analyse enregistrées | indispensable, copié (ajout C00) |
| Cache de reconstitution des recommandations (dans le dossier de l'espace) | reconstructible, copié |
| Verrous (`*.lock`), préparations non publiées, fichiers temporaires | exclu volontairement |
| File et tickets d'import, emplacements de worker, anciennes copies de sécurité | exclu volontairement, nommé dans `not_copied` |

- En ligne (`src/workspace/backup.py`) : serveur en marche, avec ses propres verrous. Une création, une suppression ou
  un changement d'organisation pendant la copie la fait refuser : il faut la relancer.
- À froid (`scripts/maintenance/cold_backup.py`) : serveur arrêté, toute l'installation. Refusée si une variable place
  des données durables hors des dossiers copiés.
- La restauration écrit dans un dossier partiel, renommé une fois complet et vérifié.
