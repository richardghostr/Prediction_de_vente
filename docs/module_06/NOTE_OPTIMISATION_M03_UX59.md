# Note d'optimisation UX-59 — lot M03 à ouvrir après la clôture du module 06

Date : 02/01/2027 (M06-L11, §5). Statut : **proposition, non implémentée**. L'ingestion n'est pas modifiée par L11.
Sources : `ETUDE_UX59_L10_BIS.md`, `RESULTATS_UX59_L10_BIS.json` (mesures), `src/analytics/sales.py` (lecture du code
au SHA de L11). Tout chiffre marqué « estimé » est un calcul, pas une mesure.

## 1. Défaut et cause

Première ouverture des analyses de ventes à grand volume : 1,0 s à 1 000 références × 400 jours, 2,2 s à
5 000 × 180 j (mesuré) ; ≈ 4 s attendus à 10 000 (extrapolation linéaire, **non mesuré** : garde-fou mémoire du banc).
Cause mesurée : relecture du CSV compressé de la version publiée (`datasets/<dsv>/sales_daily.csv.gz`) à chaque
préparation. Répartition : lecture CSV typée 77-80 %, préparation vectorisée 18-21 %, décompression ≈ 2 %.

La préparation est refaite quand la clé `(chemin résolu de l'espace, version, empreinte du manifeste)` n'est pas dans
le cache mémoire (2 entrées, `_CACHE_MAX`) : après un redémarrage, une publication, ou l'ouverture d'un 3e espace.

## 2. Proposition : cache dérivé persistant par version

| Aspect | Proposition |
|---|---|
| Contenu | les tableaux de `Data` déjà préparés (`sid`, `day` en int32 ; `q`, `rev`, `ret` en float64 ; indicateurs booléens) et la table `series` |
| Format | tableaux NumPy (`.npz` non compressé ou `.npy` mappés en mémoire), plus un en-tête JSON strict (version du format, version de données, empreinte du manifeste, empreinte du fichier source, version du code de préparation). Aucune dépendance nouvelle (NumPy est déjà installé ; `pyarrow` absent et non autorisé) |
| Emplacement | dans l'espace, **hors** de `datasets/<dsv>/` (immuable) : par exemple `derived/analytics/<dsv>/`. Écriture atomique (temporaire puis `os.replace`) après la première préparation réussie |
| Taille | estimée à ≈ 40-45 octets par ligne, soit ≈ 75 Mo à 1,8 million de lignes (10 000 réf. × 180 j), avant compression. À mesurer |
| Mémoire | la relecture `mmap` éviterait le pic du lecteur CSV (256 Mio à 1 000 réf., 488 Mio à 5 000, mesurés) ; pic attendu plus bas, **à mesurer** |

## 3. Invalidation et compatibilité

- Relu seulement si tout correspond : version de données, empreinte du manifeste, empreinte de `sales_daily.csv.gz`,
  version du format du cache, version du code de préparation. Sinon le cache est ignoré, reconstruit depuis le CSV, et
  le motif est journalisé. Jamais de lecture partielle, jamais de repli silencieux sur un cache d'une autre version.
- Un changement de `_prepare` (nouvelle colonne, nouvelle règle) incrémente la version du code : les anciens caches
  deviennent inutilisables sans migration.
- Un cache illisible ou tronqué : ignoré et reconstruit. Le CSV publié reste la seule source de vérité.
- Ancienne version du code face à un cache plus récent : l'en-tête ne correspond pas, donc le cache est ignoré.

## 4. Séparation des espaces et sécurité

- Un cache par espace, dans son dossier : aucune entrée partagée entre organisations, comme la clé mémoire actuelle.
- L'autorisation reste vérifiée par la route avant toute lecture (aucun changement de `workspace_or_403`).
- Le cache ne contient rien que la version publiée ne contienne déjà ; il suit les droits du dossier de l'espace.

## 5. Sauvegarde, rétention, restauration

- Le cache est une **vue reconstructible** : à exclure des sauvegardes (`backup.py`) et de l'inventaire de rétention, ou
  à inclure explicitement. Décision du propriétaire, à prendre avant l'implémentation.
- Restauration d'une sauvegarde : le cache est absent ou ne correspond plus, donc il est reconstruit à la première
  ouverture. Le comportement reste celui d'aujourd'hui.
- Retour arrière du lot : supprimer le code de lecture du cache. Les dossiers `derived/` sont alors ignorés et peuvent
  être retirés par `horizon-clean.bat` une fois la règle d'appartenance ajoutée.

## 6. Bénéfices attendus (non mesurés)

- Après redémarrage ou éviction, la relecture du CSV (77-80 % du temps mesuré) serait remplacée par une relecture
  binaire. Le gain n'est **pas** annoncé tant qu'il n'est pas mesuré.
- Première ouverture d'une version **nouvelle** : inchangée (il faut préparer au moins une fois). Aucun coût n'est
  déplacé vers la publication, car le préchauffage reste écarté.

## 7. Protocole de non-régression (à geler avant mesure)

1. Équivalence exacte : pour chaque jeu synthétique (graine du banc `perf_m06_l06.py`), `Data` préparé depuis le CSV
   et `Data` relu depuis le cache sont égaux tableau par tableau (`np.array_equal`, types compris), ainsi que les
   libellés, unités et devises.
2. Réponses HTTP identiques des routes d'analyse (ventes, CA observé, estimé, partiel), avec et sans cache.
3. Invalidation : publication d'une version, changement de manifeste, cache tronqué, version de format différente.
   Chaque cas reconstruit et journalise.
4. Isolation : deux organisations, deux espaces. Aucun cache lu d'un autre espace, et les refus 403/404 sont inchangés.
5. Mesures, un palier par processus, avec le garde-fou mémoire conservé : redémarrage à chaud, éviction, publication,
   pic mémoire, taille disque, à 1 000, 5 000, 10 000 et 50 000 références.
6. Suite M03 (`tests/module03`), M06 ciblée et suite complète en CI. Aucune assertion affaiblie.

## 8. Risques

Disque supplémentaire par version conservée ; cache obsolète si l'invalidation est incomplète (d'où l'équivalence
exacte et les empreintes) ; interaction avec la rétention M03 ; écriture concurrente (à faire sous le verrou de
chargement existant `_load_lock`).
