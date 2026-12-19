# Ingestion progressive (M03-L08, ING-16)

Ce document décrit comment un dépôt de ventes est lu, profilé, comparé et publié depuis L08. Les mesures sont
dans [PERFORMANCE_ET_MEMOIRE.md](PERFORMANCE_ET_MEMOIRE.md), la file d'imports dans
[FILE_IMPORTS.md](FILE_IMPORTS.md).

## 1. Ce que « progressif » veut dire ici, et ce que cela ne veut pas dire

**Ce qui est progressif :**

- le fichier source est lu **par lots** de 50 000 lignes (`reader.DEFAULT_BATCH_ROWS`) ;
- chaque lot est versé dans des **colonnes** (`reader.ColumnBuilder`) : pas de liste de DataFrames, pas de
  concaténation finale ;
- les limites de lignes et de cellules (`MAX_IMPORT_ROWS` = 1 000 000, `MAX_IMPORT_CELLS` = 5 000 000) sont
  vérifiées **pendant** la lecture : un fichier trop grand est refusé au lot fautif, pas après tout lire ;
- un fichier qui s'allonge ou change depuis l'aperçu est refusé dès le lot fautif.

**Ce qui ne l'est pas :**

- la table normalisée d'un dépôt reste **entièrement en mémoire** dans le worker d'import. Elle est bornée par
  `MAX_IMPORT_CELLS`, et le worker par son Job Object (2 Gio, 300 s) ;
- la version active est relue entière pour la comparaison (table de la version précédente) ;
- une feuille **XLSX** est encore lue ligne à ligne dans une liste avant de devenir un tableau
  (`assemble.read_excel_path`, inchangé en L08 hors refus du NUL), bornée par la limite de cellules : 228 Mio
  de pic du worker à 100 000 lignes. ING-16 reste donc partiel pour l'XLSX.

Un traitement hors mémoire (fichiers intermédiaires par partition) n'a pas été retenu : aux volumes autorisés,
la mesure montre un pic de 846 Mio pour 1 million de lignes, très en dessous du plafond de 2 Gio. Le coût d'une
écriture/relecture disque par partition n'est pas justifié (voir §6).

## 2. Chaîne de traitement

```
dépôt (CSV, XLSX, ZIP, multi-fichiers)
  │  aperçu : scan_csv (profil : encodage, séparateur, en-têtes, conventions)  ← une lecture
  ▼
import (worker isolé, file d'imports)
  │  read_with_profile : relecture par lots, profil rejoué, empreinte du fichier revérifiée
  │  ColumnBuilder : colonnes d'objets, valeurs répétées partagées (≤ 200 000 distinctes par colonne)
  ▼
normalize : identifiants exacts, nombres, dates, statut du jour, contrôles (ING-34 : caractères de contrôle)
  ▼
canonical_fingerprint (dépôt)  ──►  delta.compare (partitions série × mois)
  ▼
apply (ajout, correction, remplacement)  ──►  _stage_version  ──►  publication atomique
```

## 3. Lecture par lots

- `reader.iter_batches` relit le fichier **avec le profil validé de l'aperçu** : aucune redétection. Si les
  octets ont changé (taille ou SHA-256), la lecture est refusée (`profile.source_changed`).
- `reader._without_nul` refuse un octet nul avec son numéro de ligne (`csv.nul_character`). Python ≥ 3.11 ne le
  refuse plus de lui-même.
- `ColumnBuilder.add` factorise chaque colonne du lot (factorisation exacte, §5) et remplace chaque chaîne par
  une instance partagée : « 2024-01-01 » n'est stockée qu'une fois par colonne. L'égalité est celle de Python :
  « 007 » et « 7 » restent distincts.
- Au-delà de 200 000 valeurs distinctes dans une colonne, le partage s'arrête pour cette colonne (le
  dictionnaire ne grossit plus) ; les valeurs restent exactes.

**Équivalence prouvée par les tests** (`test_m03_l08_streaming.py`) : résultat identique pour toutes les tailles
de lot, identique à la concaténation des lots, même dépôt normalisé, anomalie détectée dans le dernier lot
comme dans le premier.

## 4. Empreintes et comparaison par partitions

**Empreinte canonique** (`ids.canonical_fingerprint`, format `canonical-v2` inchangé) :

- chaque colonne est réduite à des codes entiers et à ses textes distincts ;
- les lignes sont ordonnées par `np.lexsort` sur les codes (stable, équivalent au tri fusion multi-colonnes) ;
- le texte est haché par blocs.

Les octets hachés sont **les mêmes, dans le même ordre**, que dans la référence L07 : les empreintes de toutes
les versions publiées avant L08 restent valides. Test : `test_block_fingerprint_equals_full_reference`.

**Delta par partitions** (`delta.compare`) :

1. partitions série × mois du dépôt et de la version active ;
2. une partition présente d'un seul côté est entièrement « ajoutée » ou « absente du dépôt » ;
3. une partition commune est comparée par son empreinte exacte, **recalculée depuis les tables** ;
4. seules les partitions qui diffèrent passent par la jointure détaillée (`compare_full`, algorithme L07
   conservé comme référence).

Résultat identique à `compare_full` (classes, effectifs, résumé) : `test_partitioned_compare_equals_full_comparison`
sur 6 cas piégés (déséquilibre, série unique de 10 ans, séries nouvelles ou disparues, corrections éparses).

Les empreintes série × mois calculées pour le delta sont réutilisées à la publication (`fp_cache`) au lieu
d'être recalculées.

## 5. Factorisation exacte et caractères interdits (ING-34)

`pandas.factorize` et `groupby` sur des chaînes utilisent des tables de hachage de chaînes C, coupées au premier
caractère NUL : « M1\x00 » et « M1 » recevaient le même code. Constat avant correction : un dépôt de 2 séries
(« M1 » et « M1\x00 ») donnait 1 série publiée, la quantité de l'autre perdue **sans message**.

Défense en deux couches :

1. **Refus explicite à l'entrée** :
   - CSV : octet nul refusé avec sa ligne (aperçu et import) ;
   - XLSX : une cellule ne peut pas contenir de NUL (XML 1.0 interdit `&#0;`) ; un fichier forgé est refusé
     proprement ; une cellule contenant le texte `_x0000_` reste ce texte littéral (openpyxl ne le décode pas dans
     les valeurs), distinct de tout autre identifiant ;
   - ZIP et multi-fichiers : le fichier fautif est **mis de côté avec une note explicite** (nom, ligne, cause),
     selon la règle d'assemblage L05 ; un ZIP dont aucun fichier n'est lisible est refusé ;
   - identifiants (magasin, produit) : tout caractère de contrôle invisible (`\x00`–`\x08`, `\x0b`, `\x0c`,
     `\x0e`–`\x1f`, `\x7f`) est refusé avec un exemple. Les espaces, tabulations et fins de ligne en bord de
     cellule sont retirés comme avant. `\x1f` est aussi le séparateur interne des clés série × mois : le refuser
     supprime toute collision de clé.
2. **Factorisation exacte** (`src/ingestion/exact.py`) dans les fonctions d'ingestion : sans NUL, appel direct
   à pandas (vérification par jointure en C) ; avec NUL, factorisation d'un codage injectif sans NUL.

Unicode et zéros initiaux sont publiés exactement : `007`, `07`, `7`, `Épicerie ü`, `E\u0301picerie` (forme
décomposée, distincte de la forme composée), `Ω-7`, `ｆｕｌｌ`, `東京`, `00042`
(`test_unicode_identifiers_and_leading_zeros_are_published_exactly`).

## 6. Réimport identique : ce qui est optimisé, et ce qui ne l'est pas

**Constat (profil cProfile, 500 000 lignes, log 152)** : dans le benchmark incrémental, le réimport identique
redépose la table active entière (lignes mélangées). Il coûtait presque autant qu'un import initial (14,4 s
contre 15,5 s) parce qu'il refait, à juste titre, la lecture, la normalisation,
l'empreinte du dépôt et la comparaison. Répartition sous profilage (durées gonflées par l'outil) :

| Étape | Durée |
|---|---|
| comparaison (`compare`) | 9,0 s, dont 6,8 s d'empreintes série × mois |
| normalisation | 7,4 s |
| lecture du fichier | 4,2 s |
| empreinte canonique du dépôt | 3,4 s |
| lecture de la version active (2 fois) | 0,9 s |

**Chemin rapide sur l'empreinte du fichier source : refusé.** Depuis D63, la normalisation d'un dépôt dépend de
la première vente de chaque série active ; un fichier déjà vu peut donc produire un autre dépôt normalisé. Après
une correction, l'ancien fichier doit être reconnu (« déjà importé ») **sans annuler la correction** : cela
exige de le relire et de le comparer. Sauter ces étapes sur la foi du SHA-256 du fichier supprimerait des
contrôles d'intégrité.

**Court-circuit retenu (sûr)** : quand l'empreinte canonique **recalculée** du dépôt est égale à l'empreinte
**enregistrée par Horizon** dans le manifeste de la version active, toutes les partitions communes sont
identiques ; les empreintes série × mois ne sont pas recalculées. Conditions vérifiées à chaque fois
(`ingest._recorded_fingerprint`) :

- le manifeste lu a l'empreinte SHA-256 attendue par le pointeur de version active ;
- son identité recalculée redonne l'identifiant de la version (adressage par contenu) ;
- sinon : aucune supposition, comparaison complète.

Aucune empreinte fournie par le client n'intervient. **Gain mesuré** (A/B alterné, 3 + 3 exécutions, 500 000
lignes) : réimport identique 16,60 s → 12,56 s (−24 %), import initial inchangé (17,25 s → 17,33 s), mémoire
inchangée ([PERFORMANCE_ET_MEMOIRE.md](PERFORMANCE_ET_MEMOIRE.md) §6). Le court-circuit ne s'applique qu'au cas « même contenu que
la version active » ; le cas « ancien fichier après une correction » garde la comparaison complète (la version
active diffère). Tests : `test_m03_l08_reimport.py` (7 tests, dont manifeste altéré et identité forgée).

**Non retenu, avec raison :** réutiliser la table active lue avant le verrou (gain mesuré inférieur à 0,5 s,
pour un raisonnement de concurrence supplémentaire).

## 7. Mémoire : ce qui borne quoi

| Borne | Valeur | Où |
|---|---|---|
| Lignes d'un dépôt | 1 000 000 | `MAX_IMPORT_ROWS`, vérifiée pendant la lecture |
| Cellules d'un dépôt | 5 000 000 | `MAX_IMPORT_CELLS`, idem |
| Taille d'un envoi | 256 Mio | `MAX_UPLOAD` |
| Mémoire du worker | 2 Gio | Job Object Windows |
| Durée du worker | 300 s | Job Object Windows |
| Imports lourds simultanés | 1 par défaut | file d'imports |

Aucune de ces limites n'a été relevée pendant L08.
