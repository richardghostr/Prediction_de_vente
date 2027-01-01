# Note préparatoire L09-BIS : référentiel produit descriptif (01/01/2027)

Statut : **préparation seulement, non implémentée**. Aucun code, aucun schéma publié. À autoriser séparément.

## Besoin

Les analyses et l'administration n'ont que des codes produit et magasin. Les utilisateurs demandent des libellés,
catégories, rayons et familles (réserve L08 : D-M06-90). Les ajouter aux fichiers de ventes changerait le contenu,
donc l'identité, des versions M03 : c'est exclu.

## Principe proposé

- Un **référentiel produit descriptif**, versionné **séparément** des ventes (même mécanique que les versions M03 :
  blobs en lecture seule, versions immuables, pointeur courant, lignée), propre à un espace.
- Clé = code produit **tel qu'écrit** (zéros initiaux, casse et Unicode conservés) ; jamais de rapprochement
  automatique ; un code absent du référentiel reste « non classé », jamais rangé d'office.
- Colonnes descriptives seulement (libellé, catégorie, rayon, famille, marque) ; aucune n'entre dans les modèles M04
  ni dans les politiques M05 sans décision scientifique distincte.
- Analyses : regroupement par catégorie calculé à la lecture, sur la version de référentiel en vigueur, affichée avec
  sa date ; les prévisions émises ne sont jamais réécrites.
- Droits : écriture `write` (analyste, administrateur), lecture pour tous ; audit « Référentiel publié ».

## Questions à trancher avant le lot

1. Hiérarchie à plusieurs niveaux ou libre ?
2. Référentiel par espace ou partagé par l'organisation ?
3. Historisation des changements de catégorie (analyses rétroactives ou non) ?
4. Import par l'assistant M03 ou par une chaîne dédiée (comme M05) ?
