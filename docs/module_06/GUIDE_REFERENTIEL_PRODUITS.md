# Guide : le référentiel produits

Le référentiel produits décrit vos articles : libellé commercial, département ou univers, rayon, famille,
sous-famille, catégorie, marque. Il sert à lire vos ventes par rayon ou par famille. Il ne modifie ni vos ventes,
ni vos prévisions, ni vos recommandations de stock.

Menu : **Données › Référentiel produits**.

## Préparer le fichier

- Format : CSV (séparateur `;` ou `,`), TSV, ou Excel (`.xlsx`). Au plus 64 Mio et 200 000 lignes.
- Une ligne par code produit. **Seule la colonne du code est obligatoire.** Les autres colonnes sont facultatives.
- Le code doit être écrit exactement comme dans vos ventes. Horizon ne corrige rien : `00123` et `123` sont deux
  produits différents. Dans Excel, mettez la colonne des codes au format Texte pour garder les zéros initiaux.
- Un modèle est téléchargeable depuis l'écran d'import (« Télécharger le modèle de fichier »).

## Importer en cinq étapes

1. **Fichier** : déposez le fichier ou choisissez-le.
2. **Colonnes** : Horizon propose une colonne pour chaque champ. Vérifiez et corrigez si besoin. Rien n'est appliqué
   sans votre validation.
3. **Vérification** : chaque problème est décrit avec sa conséquence et la façon de le corriger (code vide, code
   répété avec des valeurs différentes, zéros initiaux probablement perdus, formule, libellé trop long…). Un problème
   bloquant empêche la publication. Corrigez le fichier, puis déposez-le de nouveau.
4. **Aperçu** : vous voyez ce qui va changer : références ajoutées, modifiées, retirées, produits vendus rapprochés,
   produits vendus qui resteront non classés.
5. **Publication** : rien n'est publié avant que vous cliquiez sur « Publier le référentiel ».

Deux intentions :
- **Mise à jour** (par défaut) : ajoute ou modifie les codes du fichier. Une cellule vide ne remplace pas une valeur
  existante. Un code absent du fichier est conservé.
- **Remplacement complet** : le fichier devient le référentiel entier. Les codes absents sont retirés, après votre
  confirmation explicite. Ils restent consultables dans les versions précédentes.

Si quelqu'un a publié entre votre aperçu et votre publication, Horizon refuse de publier et vous demande de refaire
l'aperçu.

## Consulter

- **Liste** : recherche par code, libellé ou marque ; filtres par niveau ; états « Non classés » (vendus mais absents
  du référentiel) et « Jamais vendus ». Les produits vendus absents du référentiel apparaissent toujours, sous
  « Non classé ».
- **Fiche produit** : identité, classification, ventes observées des 28 derniers jours, magasins, historique de la
  classification. Des liens ouvrent la prévision et la situation de stock déjà publiées. Ouvrir la fiche ne lance
  aucun calcul.
- **Historique** : chaque publication crée une version datée et signée. Vous pouvez comparer une version à la
  précédente, l'exporter ou la réactiver. Une réactivation crée une nouvelle version : rien n'est effacé.

## Analyser les ventes par classification

Dans **Analyses des ventes**, onglet **Par classification** : choisissez un niveau (rayon, famille, marque…), puis
cliquez sur une valeur pour descendre au niveau suivant. Le chemin suivi s'affiche au-dessus du tableau.

À savoir :
- La même version du référentiel est appliquée aux deux périodes comparées. La version utilisée est affichée sous le
  titre. Une reclassification ne crée donc aucune variation : si un produit passe du rayon A au rayon B, ses ventes
  sont comptées dans B sur les deux périodes.
- Le chiffre d'affaires observé et le chiffre d'affaires estimé (prix manquant) restent séparés.
- Une contribution décrit un écart. Elle n'en explique pas la cause.
- Une vue enregistrée qui utilise une classification conserve la version du référentiel appliquée : ses regroupements
  ne changent pas après une nouvelle publication. Un export indique la version utilisée sur une ligne dédiée.

## Qui peut faire quoi

| Action | Lecteur | Analyste | Administrateur |
|---|---|---|---|
| Consulter la liste, la fiche, l'historique | oui | oui | oui |
| Exporter | non | oui | oui |
| Importer, publier, réactiver | non | oui | oui |

Chaque publication et chaque réactivation sont enregistrées dans le journal d'activité de l'organisation.
