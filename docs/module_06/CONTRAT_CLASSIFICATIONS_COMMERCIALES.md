# Contrat des classifications commerciales dans les analyses (M06-L09-BIS, 01/01/2027)

Complète `CONTRAT_ANALYSES_COMMERCIALES.md` (contrat 1.1 → **1.2**). Les définitions de vente observée, d'inconnu,
de périmètre comparable, d'unité et de devise sont **inchangées** ; seule une clé de regroupement s'ajoute.

## 1. Dimensions

`dimension` accepte, en plus de `store`, `product` et `series` : `department`, `aisle`, `family`, `subfamily`,
`category`, `brand`, **seulement** si la version de référentiel utilisée associe ce niveau à au moins une référence.
Sinon : 422 `dimension_indisponible` avec le motif. Filtres par classification : paramètres répétables
`cat_<dimension>=<valeur>` ; la valeur réservée `__non_classe__` désigne les ventes sans valeur pour ce niveau
(code absent du référentiel ou niveau non renseigné).

## 2. Regroupement

Chaque série (magasin × produit) reçoit **une** valeur par dimension : celle du code produit dans la version de
référentiel utilisée, sinon `__non_classe__` (libellé « Non classé »). Le regroupement somme les vecteurs par série
déjà calculés par le moteur (jours observés, inconnus, CA connu, estimé, inconnu…) : mêmes règles, mêmes statuts,
mêmes unités et devises que la dimension produit. Aucune valeur inconnue ne devient 0 ; aucune somme de
pourcentages ; contributions et écarts recalculés depuis les valeurs sources de chaque groupe.

## 3. Comparabilité temporelle (décision du propriétaire)

Par défaut, **la même version** du référentiel (la version active) classe les deux périodes : un produit qui change
de catégorie entre deux publications ne crée **aucune** croissance ni baisse fictive. Exemple vérifié : un produit à
1 000 EUR sur chaque période, passé de A à B : à classification constante, total et variation inchangés (0), et la
totalité est rangée dans B pour les deux périodes. Consulter une autre version : paramètre `catalog_version` ;
la version utilisée (identifiant, date de publication, version active ou non) figure dans chaque réponse, dans
l'export (ligne de pied) et dans les paramètres d'une vue enregistrée.

## 4. Invariants (tests calculés à la main et génératifs, `tests/unit/test_m06_l09_bis_catalog.py`)

1. Somme des groupes, « Non classé » compris, = total de référence sur le même périmètre (même unité ou devise).
2. Aucun double comptage : une série appartient à exactement un groupe par dimension (codes uniques, §2 du
   contrat du référentiel).
3. Aucune vente perdue faute de libellé ou de classification (« Non classé » toujours présent si non vide).
4. Aucune addition de devises ni d'unités différentes (mêmes masques que le moteur 1.1).
5. Inconnu jamais 0 ; groupe entièrement inconnu → valeur `null`.
6. Aucune somme de pourcentages ; points de contribution = écart du groupe / total de référence × 100.
7. Référence nulle → pourcentage indisponible (motif), jamais une division.
8. Prix observé, estimé et inconnu restent séparés (jours comptés à part, total partiel déclaré).

## 5. Prévisions et stocks (intégration descriptive)

Libellés et classifications affichés à côté du code (toujours consultable). Aucun modèle, aucune caractéristique,
aucune prévision émise, aucun seuil, aucun intervalle, aucune recommandation ni journal de décision ne lit le
référentiel. Aucune fourchette de catégorie n'est construite en additionnant des quantiles.

Implémenté en L09-BIS : la description (libellé, rayon › famille, marque) des lignes de la liste des prévisions et de
la file « Approvisionner » (`catalog_label.js`, lecture par lots de 500 codes au plus, version active), et les liens
de la fiche produit vers la prévision et la situation de stock déjà publiées. **Non implémenté, reporté** : filtrer
la file des stocks ou la liste des prévisions par rayon ou famille ; s'il est ajouté, ce filtre ne devra restreindre
que l'affichage de lignes déjà calculées. Un changement de classification ne
déclenche aucun réentraînement ni recalcul.
