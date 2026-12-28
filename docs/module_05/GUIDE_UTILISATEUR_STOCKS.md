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

**Le bandeau du haut dit si les propositions servent aujourd'hui** :

| Bandeau | Sens |
|---|---|
| « Décision du jour » | calcul cohérent avec vos données, date de décision d'aujourd'hui (ou d'hier) |
| « Consultation historique » | calcul cohérent mais ancien : à consulter, pas à utiliser pour commander |
| « Recommandations périmées » | une donnée a changé depuis le calcul (ventes, modèle, stock, promotions, réglages) : recalculez |

Il affiche séparément la date de décision, la date des dernières ventes, celle du dernier relevé de stock et l'heure
du calcul. **Une décision du jour est prise au début de la journée** : ce que vous importez pendant la journée est lu
par le calcul du lendemain. Le bandeau indique combien de lignes ont été importées après ce moment et ne sont pas
lues par le calcul affiché, **table par table** : par exemple « Relevés de stock : 2 lignes, la plus récente
connue le 24 août 2025, 01:00 — pas encore utilisées ». L'heure est donnée en temps universel (UTC) : l'espace ne
déclare pas encore de fuseau horaire, et une décision en cours de journée n'est pas encore proposée.

**Promotions** (fiche produit) : six lignes distinctes — annoncées et connues au moment de la décision ; détectées
dans les ventes (jamais : Horizon ne déduit aucune promotion d'un pic) ; utilisées par la prévision (aucune) ;
signalées seulement ; lues par le modèle ; effet sur la quantité (non évalué). Aucune quantité n'est ajustée pour une
promotion.

Le bouton **Recalculer** lance le calcul en arrière-plan : la progression s'affiche par étape, vous pouvez
l'annuler ; tant qu'il n'est pas terminé, le calcul précédent reste affiché. Un double clic ne lance pas deux calculs.

**Vos priorités aujourd'hui** : six règles fixes, dans cet ordre — rupture actuelle, rupture projetée avant la
réception, commande en retard, péremption proche, commande à examiner, informations bloquantes. Chaque produit
n'apparaît qu'une fois (dans la première catégorie qui le concerne ; les autres sont rappelées entre parenthèses).
Aucun score n'est calculé.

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

**Ce que veut dire un A, et ce qu'il ne veut pas dire.** Un A veut dire que les données, l'étalonnage et les
contraintes permettent un calcul. C'est une condition technique, pas une validation commerciale. Les essais
d'Horizon portent seulement sur des données d'essai. Pour les commerces de type supermarché, la vérification
indépendante n'a pas démontré que ces propositions font toujours au moins aussi bien que la méthode de référence.
Pour les autres types de commerce, aucune méthode n'est validée. Il faut distinguer :

- la **quantité calculée** ;
- la **proposition**, qui vaut seulement sous les hypothèses affichées ;
- **votre décision** ;
- la **commande** que vous déclarez avoir passée ;
- les **résultats observés** ensuite ;
- les **gains simulés**, qui ne sont jamais des gains réels.

Détails : `SYNTHESE_VALIDATION.md`.

## 4. Fiche produit

- **Que me reste-t-il** : stock disponible (avec la date du relevé), réservé, en transit, commandes ouvertes.
- **Graphique** : les points sont vos relevés réels ; la ligne pointillée est le stock **projeté** à partir de la
  prévision. Repères : date de décision, arrivées, première rupture projetée. Aucun historique n'est reconstitué.
- **Quelle action** : besoin théorique, quantités commandables (conditionnement), quantité proposée, excédent ou
  déficit, et les rubriques « pourquoi cette quantité », « pourquoi cette date », « risque avant la réception »,
  « ce qui pourrait changer », « ce que le système ignore ».
- **Promotions annoncées** : si vous avez importé une promotion qui tombe pendant la période couverte par la
  commande, la fiche l'affiche (période, date à laquelle elle était connue). **La prévision ne la prend pas en
  compte** : elle suppose des ventes sans promotion, et aucun effet n'est estimé. Une proposition A touchée par une
  promotion devient B : la quantité supplémentaire reste votre décision (le simulateur aide à la chiffrer sous vos
  hypothèses). Une promotion n'est jamais devinée à partir d'un pic de ventes.
- **Qu'avez-vous décidé ?** : voir §9.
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

## 8. Mode simple et mode expert

Le mode simple n'affiche ni code interne, ni nom de méthode, ni référence de document. Le mode expert ajoute les
détails techniques (codes des motifs, modèle, scénario de prévision, profil, quantile des ventes sur 7 jours de
l'ancien affichage des prévisions). Les limites restent visibles dans les deux modes.

## 9. Suivi des décisions

Sur la fiche, **Qu'avez-vous décidé ?** : suivie (vous retenez la quantité proposée), modifiée (indiquez la
quantité retenue), refusée, reportée, ou commande passée hors proposition ; motif et commentaire facultatifs.
« Suivie » **n'est pas une commande** : Horizon ne transmet rien. Pour relier une décision à votre commande réelle,
importez la commande (Imports et saisie) puis confirmez le rapprochement ; Horizon ne rapproche jamais d'office et
signale « à confirmer » quand une ou plusieurs commandes pourraient correspondre. Une réponse se corrige par une
nouvelle réponse : l'ancienne reste visible. Recalculer dans la journée ne crée pas de seconde décision et n'efface
pas votre réponse.

La **chronologie** montre seulement ce qui s'est réellement passé : propositions, réponses, rapprochements,
commandes et réceptions déclarées.

L'onglet **Suivi des décisions** filtre par période, magasin, produit, fournisseur, statut et niveau. Chaque mesure
indique son effectif (« n = 3 sur 8 ») et d'où elle vient ; sans données suffisantes elle est « non évaluée », avec
la raison, jamais 0. Ces mesures décrivent vos décisions et vos données déclarées : elles ne mesurent pas la qualité
du moteur, et une vente n'est pas une demande. **Alertes** : rupture constatée, commande en retard, relevé ancien,
refus fréquents, ruptures fréquentes ; sous l'effectif minimal : « Non évalué — historique insuffisant. ».
**Aucune alerte ne signifie pas une bonne performance**, et aucune alerte ne déclenche d'action automatique.

## 10. Exports

- **Inventaire** : stock par produit, mesure, date du relevé, commandes ouvertes.
- **Recommandations** : niveau, situation, besoin théorique ; la quantité n'est remplie que pour une A. Le fichier
  porte « ce document n'est pas un bon de commande » et signale un jeu périmé.

Les lecteurs consultent ; seuls les analystes et administrateurs importent, saisissent, calculent, simulent et
exportent.
