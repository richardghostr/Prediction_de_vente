# Guide utilisateur — Stocks et réapprovisionnement

Rubrique **Stocks** de chaque espace. Elle répond à quatre questions : que me reste-t-il ? quels produits
demandent mon attention ? quand vais-je risquer une rupture ? quelle action envisager ?

> Horizon est une **aide à la décision**. Il ne passe aucune commande et n'envoie rien à vos fournisseurs. Une
> quantité proposée doit toujours être vérifiée par une personne.

## 1. Avant de commencer

1. **Vos ventes** sont importées (rubrique Données) et un **modèle de prévision** est entraîné (rubrique Modèles).
2. **Déclarez vos réglages de commande** (Stocks → Préparation des données) : jour de commande, ce qui se passe
   en rupture (vente perdue ou client qui attend). Horizon ne suppose jamais ces réglages.
3. **Importez vos données de stock** (Stocks → Imports et saisie) : relevés de stock, délais fournisseurs,
   contraintes de commande (conditionnement, minimum, multiple, plafond), commandes en cours, réceptions, lots et
   dates de péremption, coûts. Fichiers CSV ou Excel, une table par fichier.

Un fichier de ventes n'est jamais lu comme un inventaire. Une colonne de stock d'un ancien fichier n'est pas un
relevé tant que vous ne l'avez pas importée comme tel.

## 2. Vue d'ensemble

Chaque indicateur indique **combien de références** il couvre et **à quelle date**. Une donnée absente s'affiche
« indisponible », jamais 0. Cliquez un indicateur pour voir les produits concernés. Les quantités de produits
différents ne sont jamais additionnées (pièces, kilogrammes, litres…), ni les montants de devises différentes.

## 3. Les niveaux

| Niveau | Ce que cela veut dire | Ce que vous faites |
|---|---|---|
| **A** — proposition calculée | Le moteur a calculé une quantité, **sous réserve** de la qualification applicable (expérimentale, profil supermarché) | Vérifiez-la avant toute commande |
| **B** — simulation sous hypothèses | Le calcul repose sur des hypothèses ; la quantité est indicative | Confirmez ou corrigez vous-même |
| **C** — décision humaine | Horizon ne peut pas proposer de quantité | Décidez avec les informations affichées |

Aucun score n'est affiché. Pour un B ou un C, la fiche dit pourquoi, ce qui manque, ce qui est connu et l'action
suivante. **Compléter une information rend un calcul possible ; cela ne garantit jamais une A** : certaines
limites tiennent au moteur ou à l'historique (voir `MATRICE_PROFILS_L09.md`).

## 4. Fiche produit

- **Que me reste-t-il** : stock disponible (avec la date du relevé), réservé, en transit, commandes ouvertes.
- **Graphique** : les points sont vos relevés réels ; la ligne pointillée est le stock **projeté** à partir de la
  prévision. Repères : date de décision, arrivées, première rupture projetée. Aucun historique n'est reconstitué.
- **Quelle action** : besoin théorique, quantités commandables (conditionnement), quantité proposée, excédent ou
  déficit, et les rubriques « pourquoi cette quantité », « pourquoi cette date », « risque avant la réception »,
  « ce qui pourrait changer », « ce que le système ignore ».
- **Vérifier que cette proposition est à jour** : le serveur refuse une recommandation périmée (nouvelles ventes,
  nouveau modèle, nouveau stock, réglages modifiés). Recalculez alors.

## 5. Simulateur

Saisissez une quantité, un délai, un retard, un stock de départ, un conditionnement ou un stock minimal :
Horizon compare la projection de référence et le scénario (stock minimal et final, ventes manquées, jours de
rupture, coût d'achat si coût et devise sont connus). Les hypothèses sont affichées. **Rien n'est enregistré.**
Le gaspillage n'est pas calculé (« non calculable »).

## 6. Fournisseurs

Commandes en attente, partielles, en retard, délais déclarés et observés avec leurs effectifs. Aucune note de
fournisseur. Moins de 5 délais observés : variabilité non décrite.

## 7. Saisie manuelle et corrections

Une saisie est une information nouvelle : elle est datée, attribuée à son auteur et n'efface jamais l'historique.
Une correction d'un relevé passé ne réécrit pas les décisions déjà prises : elle produit un nouveau calcul.
Une case vide reste inconnue (jamais 0).

## 8. Exports

- **Inventaire** : stock par produit, mesure, date du relevé, commandes ouvertes.
- **Recommandations** : niveau, situation, besoin théorique ; la quantité n'est remplie que pour une A. Le fichier
  porte « ce document n'est pas un bon de commande » et signale un jeu périmé.

Les lecteurs consultent ; seuls les analystes et administrateurs importent, saisissent, calculent, simulent et
exportent.
