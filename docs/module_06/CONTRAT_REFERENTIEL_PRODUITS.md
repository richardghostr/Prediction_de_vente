# Contrat du référentiel produits `horizon.catalog` v1 (M06-L09-BIS, 01/01/2027)

Décisions du propriétaire du 01/01/2027 (questions de `NOTE_L09_BIS.md`) : hiérarchie **flexible et facultative**,
référentiel **propre à chaque espace**, **versionné et immuable**, **chaîne d'import dédiée**. Ce contrat est
descriptif : il ne modifie ni les ventes, ni les versions M03, ni les modèles M04, ni les politiques M05.

## 1. Champs

| Champ | Libellé affiché | Obligatoire | Rôle |
|---|---|---|---|
| `product_id` | Code produit | **oui** | clé de rapprochement avec `product_id` des ventes, comparée **à l'identique** |
| `label` | Libellé commercial | non | affichage, recherche |
| `department` | Département ou univers | non | dimension descriptive |
| `aisle` | Rayon | non | dimension descriptive |
| `family` | Famille | non | dimension descriptive |
| `subfamily` | Sous-famille | non | dimension descriptive |
| `category` | Catégorie | non | dimension descriptive |
| `brand` | Marque | non | dimension **transversale** (jamais un niveau de la hiérarchie) |

Seul `product_id` est obligatoire. Une entreprise qui n'a qu'un code et un libellé est servie ; une colonne non
associée est absente, jamais inventée. Ordre de navigation conventionnel (départ → catégorie) : département, rayon,
famille, sous-famille, catégorie ; il ne suppose **aucune** inclusion stricte (une même famille peut apparaître dans
deux rayons : chaque niveau est un regroupement indépendant).

## 2. Identité des références

- Le code est comparé **octet pour octet** au `product_id` des ventes publiées : zéros initiaux, casse, accents,
  Unicode, caractères spéciaux et espaces internes conservés. Même règle que le contrat canonique M03 : code vide,
  espace de bord ou préfixe `__` **refusés** (ligne rejetée, jamais nettoyée en silence).
- Aucun rapprochement par ressemblance de libellés ni de codes. Un code vendu absent du référentiel est « **non
  classé** » ; un code du référentiel absent des ventes est « **sans vente observée** » et ne crée aucune vente.
- Valeur descriptive vide ou absente = niveau **non renseigné** pour ce produit (affiché « Non renseigné »), jamais
  remplacée par la valeur d'un autre niveau ni par 0.
- **Classification par magasin : non retenue en v1.** Une seule classification par code et par espace. Un fichier
  portant deux classifications différentes pour un même code est **refusé** (doublon contradictoire, publication
  bloquée), ce qui garantit qu'une vente appartient à un seul groupe par dimension (aucun double comptage). Besoin
  de classification régionale : lot séparé (priorité, conflits, preuve de non-double comptage).

## 3. Versions

Stockage dans l'espace, à côté des versions de ventes, jamais à leur place :

```text
<espace>/catalog/manifest.json          versions (ordre de publication) et version active
<espace>/catalog/versions/<cv>.csv      instantané complet d'une version (UTF-8, trié par code), immuable
<espace>/catalog/pending/<dépôt>/       fichier déposé en attente de publication (expire après 24 h)
```

Chaque version est un **instantané complet** (jamais un delta à rejouer). Champs du manifeste par version :
`id` (`cv-<horodatage UTC>-<6 car. de l'empreinte>`), `published_at` (UTC), `author_id`, `intent` (`update` /
`replace` / `reactivate`), `source` (nom du fichier, empreinte SHA-256 du fichier déposé, lignes lues), `fingerprint`
(SHA-256 du contenu canonique), `previous` (version active remplacée), `stats` (nouvelles, modifiées, inchangées,
retirées, références totales), `checks` (problèmes de qualité détectés et décisions), `reactivated_from`.

- Publication par `ImportTransaction` (M03-L06) : verrou de publication de l'espace, journal, retour arrière ; une
  panne avant la validation ne laisse ni version partielle ni manifeste modifié.
- **Réimport identique** (même contenu canonique que la version active) : aucune version créée (« inchangé »).
- **Aperçu périmé** : l'aperçu porte la version active au moment du dépôt ; la publication est refusée (409) si la
  version active a changé depuis.
- **Publications concurrentes** : sérialisées par le verrou ; la seconde voit la version active changée → 409.
- **Réactivation** d'une version antérieure : nouvelle version (`intent: reactivate`, même contenu, nouvel id), avec
  confirmation explicite, droits vérifiés et audit ; l'historique n'est jamais réécrit.
- Aucune version de ventes M03 n'est lue pour écriture ni modifiée ; l'identité des versions M03 est inchangée.

## 4. Intentions d'import

- **Mettre à jour les références fournies** (`update`, par défaut) : les codes du fichier remplacent leur
  classification ; les codes absents du fichier **gardent** la leur. Une cellule **vide** ne retire jamais une
  valeur existante (elle est comptée « cellule vide, valeur conservée » dans l'aperçu) : retirer une valeur passe
  par un remplacement complet, explicite. Une colonne non associée laisse le niveau inchangé pour tous les codes.
- **Remplacer le référentiel complet** (`replace`) : les codes absents du fichier sont retirés. Exige la confirmation
  `confirm_replace` après présentation du nombre de références retirées et de celles qui deviendraient non classées.

## 5. Qualité (jamais de score global)

Chaque problème porte : code, niveau (`bloquant` / `avertissement` / `information`), problème, conséquence, lignes
(5 premières, numéros seulement), correction possible, contrôle suivant. Liste : code vide ; espace de bord ;
préfixe réservé ; doublon identique (fusionné, compté) ; doublon contradictoire (**bloquant**) ; valeurs manquantes
par niveau ; libellé de plus de 200 caractères (**bloquant**, rien n'est tronqué) ; valeur de dimension de plus de
120 caractères (**bloquant**) ; codes probablement privés de leurs zéros initiaux (code numérique du fichier égal,
après suppression des zéros, à un code vendu différent) ; codes vendus absents du référentiel ; codes du référentiel
sans vente observée ; changement massif (plus de 20 % des références existantes reclassées : confirmation
`confirm_massive`) ; deux dimensions associées à la même colonne (**bloquant**) ; deux dimensions identiques sur
toutes les lignes (avertissement) ; fichier illisible, vide ou sans colonne de code (**bloquant**) ; plus de 200 000
lignes (**bloquant**).

## 6. Droits (M02)

Lecture : tout rôle ayant accès à l'espace (`read`). Dépôt, aperçu, publication, réactivation : `write` (analyste,
administrateur). Export : `export`. Isolation d'organisation et d'espace, CSRF, limites de corps inchangées. Audit :
`catalog.publish` / `catalog.reactivate` (version, intention, effectifs ; jamais de contenu du fichier).
