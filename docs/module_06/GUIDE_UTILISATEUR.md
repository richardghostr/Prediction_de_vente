# Guide d'utilisation d'Horizon

Pour les personnes qui pilotent un commerce, achètent ou analysent les ventes. Aucune connaissance en statistique
n'est nécessaire. Les guides détaillés restent disponibles : fiabilité des prévisions
(`docs/module_04/GUIDE_UTILISATEUR_FIABILITE.md`), stocks (`docs/module_05/GUIDE_UTILISATEUR_STOCKS.md`), référentiel
produits (`GUIDE_REFERENTIEL_PRODUITS.md`).

## 1. Se repérer

La barre latérale regroupe les pages en quatre univers :

| Univers | Pages | Question à laquelle il répond |
|---|---|---|
| Piloter | Synthèse, Analyses des ventes | Comment se présente la semaine ? Mes ventes tiennent-elles ? |
| Prévoir | Prévisions, Événements à venir, Fiabilité des modèles, Préparer les prévisions | Combien vais-je vendre, et avec quelle confiance ? |
| Approvisionner | Situation des stocks, Produits à suivre, Suivi des décisions, Fournisseurs | Que dois-je examiner avant de commander ? |
| Données et modèles | Vue d'ensemble, Importer, Référentiel produits, Qualité, Historique et versions, Compléter un fichier | Mes données sont-elles à jour et complètes ? |

En haut de page, le **périmètre** (tout le réseau ou un magasin) suit la navigation d'une page à l'autre. Le mode
**Simple** montre l'essentiel en phrases ; le mode **Expert** ajoute les détails techniques. Le thème clair ou
sombre se règle dans Mon compte › Préférences. Au clavier, la première tabulation propose « Aller au contenu »
pour passer la navigation.

## 2. Lire un chiffre

- Une prévision est une estimation des ventes, **pas une quantité à commander**.
- Une fourchette (80 %) n'apparaît que si elle a été mesurée pour ce périmètre. Sinon, la page dit pourquoi.
- « — » veut dire « inconnu » ou « non mesuré », jamais zéro.
- Les quantités d'unités différentes (pièces, kilos) ne sont jamais additionnées.
- Les montants de devises différentes ne sont jamais additionnés ni convertis : un montant par devise. Une devise
  absente des données est écrite « devise non précisée », jamais remplacée par l'euro.
- Les hausses et baisses des analyses sont des écarts arithmétiques : elles ne disent pas pourquoi les ventes ont
  changé (« sans cause établie »).
- La prévision affichée est une valeur ponctuelle ; ce n'est pas le milieu de la fourchette.
- Un niveau A, B ou C décrit la confiance dans le calcul d'une proposition de stock. Ce n'est pas une validation
  commerciale. **Horizon ne passe aucune commande.**

### Chiffre d'affaires

Horizon calcule un chiffre d'affaires seulement à partir des prix présents dans vos données. Il ne calcule **aucune
marge** (aucun coût n'est importé).

| Vous lisez | Ce que cela veut dire |
|---|---|
| Un montant seul | Chaque vente du périmètre a un prix connu ce jour-là : c'est le CA **observé** |
| « estimé » ou « dont N jours valorisés à un prix reporté » | Un jour sans prix a été valorisé au dernier prix connu du même produit dans le même magasin |
| « partiel » | Une partie des ventes n'a aucun prix connu (ou des jours sont inconnus) : le montant affiché est un minimum, pas le total |
| « non disponible » / « non calculable (prix inconnu) » | Aucune vente de la ligne n'a de prix : le CA est inconnu, **jamais 0** ; aucune hausse ni baisse n'est calculée |
| « Chiffre d'affaires prévu » | Quantité prévue × dernier prix connu. Sans prix, pas de montant : la page dit combien de jours-séries sont sans prix et donne le montant partiel connu à part |

### Recommandations de stock périmées

Une proposition calculée sur des données ou un relevé dépassés reste visible, **barrée**, avec la date du calcul et
« Recalcul nécessaire » (ou « Consultation seule » pour un lecteur). Elle ne doit pas servir à commander. L'export
l'indique sur chaque ligne (colonne « État du jeu »). Recalculez depuis Situation des stocks.

## 3. Filtrer par rayon, famille ou marque

Dans **Prévisions** et **Produits à suivre**, choisissez un univers, un rayon, une famille, une catégorie ou une
marque. Le filtre porte sur **tous** les produits, pas seulement sur la page affichée. La page indique combien de
séries ou de références sont retenues sur le total.

- « Non classé » regroupe les produits absents du référentiel produits ou sans cette information.
- Avec un filtre, aucune fourchette globale n'est affichée : elle n'est mesurée que pour l'ensemble de l'entreprise.
- L'export des prévisions reprend le filtre (fichier suffixé `_filtre`).
- La **Situation des stocks** n'est pas filtrable par classification : ses totaux sont calculés pour tout le
  périmètre.
- Le filtre est gardé dans l'adresse : le retour arrière, le rechargement et un lien partagé le conservent.

## 4. Si quelque chose ne va pas

| Vous voyez | Ce que cela veut dire | Que faire |
|---|---|---|
| La page de connexion réapparaît | Votre session a expiré ou a été fermée | Reconnectez-vous, puis vérifiez que votre dernière action apparaît |
| L'espace n'est plus proposé, ou un message dit que l'accès a changé | Un administrateur a modifié vos droits | Demandez l'accès à un administrateur |
| Un bouton d'export ou d'import absent | Votre rôle permet de consulter seulement | Demandez le rôle d'analyste si besoin |
| « Aucune série pour ce filtre » | Aucun produit ne correspond : ce n'est pas une prévision nulle | Retirez ou changez le filtre |
| Connexion lente | Les pages affichent d'abord un emplacement gris, puis le contenu | Patientez ; rien n'est perdu |

## 5. Ce qu'Horizon ne fait pas

Horizon ne passe pas de commande, ne garantit aucun niveau de service et ne valide aucune décision commerciale. Les
chiffres d'une simulation ne sont pas des économies réalisées.
