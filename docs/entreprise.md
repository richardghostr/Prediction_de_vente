# Utiliser l'application avec les données d'une entreprise

Le principe : **chaque entreprise est son propre jeu d'entraînement.** Aucun modèle n'est
transféré d'une entreprise à l'autre. Un modèle appris sur d'autres produits ne connaît ni les
articles, ni les niveaux de vente, ni les prix de l'entreprise : ses prévisions auraient l'air
plausibles mais ne vaudraient rien. Ce qui est livré, c'est le **pipeline**, rejoué sur l'historique
de chaque entreprise :

```
dépôt du fichier → correspondance des colonnes → normalisation → audit qualité → quarantaine
(validée par l'utilisateur) → découpage chronologique automatique → 6 modèles comparés →
sélection → test unique → modèle de production → prévisions sur SES produits
```

## Pas à pas (application)

```bash
uvicorn src.serve.api:app --port 8000      # puis http://localhost:8000
```

1. Sélecteur d'espace (en haut de la barre latérale) → **Nouvel espace entreprise** → nom.
2. **Données** → assistant en 5 étapes, sans connaissance technique :
   1. **Vos fichiers** : déposez un CSV, plusieurs fichiers, un dossier, un ZIP ou un classeur
      Excel (voir « Plusieurs fichiers » ci-dessous) ;
   2. **Vérification** : l'application reformule vos premières lignes en phrases (« le 01/01/2024,
      le magasin Lyon a vendu 80 × « Baguette » à 1,10 l'unité ») ; répondez « Oui, c'est bien
      ça » ou corrigez colonne par colonne ;
   3. **Deux questions** : ce que signifie un jour sans ligne, et le pays de vos magasins
      (France, Équateur ou tout autre pays de la liste : choisit le calendrier des jours fériés) ;
   4. **Récapitulatif** : avant toute publication, l'application montre ce qui va changer (période,
      lignes lues, acceptées, mises de côté, ajout, correction ou remplacement, avant/après par mois).
      Rien n'est publié tant que vous n'avez pas coché « J'ai relu ce récapitulatif » puis cliqué
      **Publier ces ventes**. Si quelqu'un a modifié l'espace entre-temps, un récapitulatif à jour vous
      est présenté ; vous pouvez aussi **Abandonner cet import** (rien n'est publié) ;
   5. **Validation** : les cas douteux trouvés dans vos ventes vous sont soumis sous forme de
      questions (réponse recommandée présélectionnée, « Je ne sais pas » possible), puis
      **Valider et préparer mes prévisions**. Cochez d'abord l'autorisation d'utiliser **cette
      version** de vos ventes pour préparer les prévisions : une autorisation ne vaut que pour la
      version affichée ; un import suivant en demandera une nouvelle (jamais reportée d'office).
      « Plus tard » laisse vos ventes publiées sans rien préparer.

   **Espaces créés avant cette règle.** Vos modèles, rapports et prévisions restent consultables
   tels quels ; rien n'est réécrit et aucune autorisation n'est supposée après coup. La prochaine
   préparation des prévisions vous demandera simplement d'autoriser la version actuelle de vos
   ventes. Si l'espace n'avait encore aucune version enregistrée, cette autorisation l'enregistre
   d'abord (version historique, tracée dans le journal) sans modifier vos ventes ni vos réglages.
   Un registre d'autorisations illisible n'est jamais interprété comme une permission : la
   préparation reste bloquée jusqu'à une nouvelle autorisation, et l'ancien registre est conservé.

   Un import commencé et non terminé est conservé 24 h : en revenant sur **Données**, un bandeau
   propose de le **reprendre là où vous en étiez** ou de l'abandonner. Pendant les contrôles et la
   publication, l'écran indique si votre import attend son tour (et sa position quand elle est
   connue) ou s'il est en cours ; une attente peut être annulée. Aucun pourcentage ni temps restant
   n'est affiché : Horizon ne sait pas les mesurer de façon fiable.
3. La préparation tourne en arrière-plan : le tableau de bord affiche l'avancement, l'heure de fin
   estimée et ce que fait chaque phase. Une notification signale la fin.
4. **Données → Vos choix sur ces données** : vos réponses restent modifiables à tout moment.
5. **Fiabilité** (mode simple) ou **Modèles** (mode expert) : erreur mesurée sur des mois que le
   modèle n'a jamais vus, comparaison des méthodes, justification du choix.
6. **Tableau de bord** et **Prévisions** :
   1. lisez la semaine à venir (fourchette 80 %, alertes, variations) ;
   2. ouvrez une série pour planifier prix et promotions et simuler un scénario ;
   3. exportez le CSV.

Pour intégrer de nouvelles ventes, déposez-les simplement (les nouvelles semaines seules suffisent) :
Horizon les compare à vos ventes actuelles et vous propose d'ajouter, de corriger une période ou de
tout remplacer, puis vous autorisez et relancez la préparation des prévisions.

## Format attendu

Un CSV **quotidien** (séparateur détecté automatiquement). Les noms de colonnes sont libres : la
correspondance est proposée, puis confirmée par l'utilisateur.

| Champ | Obligatoire | Remarques |
|---|---|---|
| Date | oui | `AAAA-MM-JJ` ou `JJ/MM/AAAA` |
| Produit (article, famille, SKU…) | oui | |
| Quantité vendue | oui | décimales acceptées (`2,5` ou `2.5`) ; retours négatifs acceptés |
| Magasin | non | absent : un magasin unique est supposé |
| Prix unitaire | non | sert à la prévision et au calcul du chiffre d'affaires |
| Promotion | non | 0/1, oui/non, vrai/faux, ou une intensité (nombre d'articles en promo…) |
| Stock de fin de journée | non | **recommandé** : voir « Ruptures » |

## Plusieurs fichiers, un dossier, un ZIP ou un classeur Excel

Les exports d'une entreprise sont rarement un seul fichier. On peut déposer en une fois plusieurs
fichiers, un dossier entier, une archive ZIP ou un classeur Excel à plusieurs onglets. Formats :
CSV (séparateur et encodage Windows détectés), `.xlsx`. Les fichiers qui ne sont pas des
tableaux sont ignorés et signalés. L'assemblage (`src/workspace/assemble.py`) suit un modèle
**en étoile** : les ventes au centre, les autres tableaux rattachés.

| Ce que contient le tableau | Reconnu comme | Comment il est utilisé |
|---|---|---|
| date + produit + quantité | **Ventes** | empilées. Si deux fichiers couvrent le même jour, magasin et produit, une seule source est gardée : celle qui va le plus loin dans le temps. Pas de double comptage. |
| date + produit + stock | **Stock** | relié par date + magasin + produit, au jour exact. Rien n'est inventé entre deux inventaires. |
| produit + prix (+ date ou période) | **Prix** | à chaque vente, le dernier prix connu à cette date (jointure « au plus récent »). Un prix présent dans les ventes est prioritaire. |
| produit + date ou période début / fin | **Promotions** | périodes développées en jours. Les promotions postérieures aux ventes deviennent automatiquement le plan des promotions (ci-dessous). |
| produit, sans date, une ligne par produit | **Catalogue** | relié par la colonne dont les valeurs contiennent les produits vendus (inclusion, comme pour trouver une clé étrangère). Les libellés remplacent les codes, le prix complète un prix absent. |
| magasin, sans date, une ligne par magasin | **Magasins** | noms de magasins ; ville et type pas encore utilisés. |
| autre (indicateur externe, calendrier, fichier de soumission…) | **Non utilisé** | expliqué à l'utilisateur. |

**Comment les colonnes sont reconnues** (`src/workspace/colmatch.py`) : chaque entreprise nomme
ses colonnes à sa façon, aucune liste de noms ne peut être complète. Chaque couple (colonne,
information) reçoit un score, puis une affectation globale donne chaque colonne au plus une fois,
les plus sûres d'abord :
- **le nom, mot par mot** (60 %) : « IdProduit », « id_produit », « ID produit » → *id* + *produit* ;
  mots collés séparés (« qtevendue »), abréviations (« désig. »), fautes de frappe (« quantitée »),
  français, anglais, espagnol. C'est la combinaison qui compte : « ID produit » = produit,
  « ID vente » / « N° ticket » = numéro de ticket (reconnu pour ne **pas** être pris pour un
  produit, comme « Customer ID », « Pays » ou un numéro de ligne) ;
- **le contenu** (40 %) : dates lisibles, nombres, entiers, valeurs positives, oui/non, codes courts,
  textes, valeurs distinctes. Un contenu incompatible écarte la colonne, quel que soit son nom ;
- **sans nom parlant** (« A », « Col3 »), le contenu seul peut désigner date, produit et quantité ;
- **la mémoire de l'entreprise** : une colonne corrigée par l'utilisateur (« Mesure » = quantité
  vendue) est retenue dans `mapping_memory.json` de son espace et prime pour ses dépôts suivants.

Chaque choix a une confiance (sûr ≥ 75 %, probable ≥ 50 %, sinon « à vérifier ») : en mode Simple,
seules les colonnes à vérifier sont signalées ; en mode Expert, le score de chacune est affiché.

**Comment le rôle d'un fichier est trouvé :** d'après les informations reconnues (date + produit +
quantité = ventes, etc.) et, en cas d'ambiguïté, d'après le nom du fichier (« stock_semaine.xlsx »).

**Si aucun fichier de ventes n'est reconnu**, le dépôt n'est pas perdu : l'écran explique ce qui a été
trouvé dans chaque fichier et permet de désigner le fichier de ventes et ses colonnes. Les dépôts ni
importés ni corrigés sont effacés du serveur au bout de 24 h (les originaux restent chez le client).

**Cas particuliers gérés :**
- un tableau Excel « une colonne par jour » est remis à plat ;
- les lignes de titre au-dessus des en-têtes sont ignorées ;
- les dates Excel sous forme de nombre sont reconnues ;
- un code `12.0` (Excel) vaut `12`.

**L'utilisateur garde la main :**
- l'écran « Ce que nous avons trouvé dans vos fichiers » liste chaque fichier, son rôle, les
  colonnes lues, les doublons écartés et les taux de rattachement ;
- tout est corrigeable : rôle d'un fichier, colonnes ;
- des fichiers de ventes sans colonne magasin qui couvrent les mêmes jours font l'objet d'une
  question : « Un fichier par magasin ? ». Si les chiffres diffèrent, la réponse recommandée
  est oui, et le nom du fichier devient le magasin.

**Conservation :** les fichiers d'origine sont conservés tels quels dans
`workspaces/<espace>/upload/sources/<date>/`, et la table assemblée dans `upload/assemblage.csv`.

**Contrôle sur données réelles :** le dossier Favorita complet (7 fichiers, 160 Mo, 3 millions de
lignes) est assemblé en 17 s.
- Ventes reconnues : `train.csv`.
- Magasins : `stores.csv`.
- Promotions futures : `test.csv`.
- Ignorés avec explication : pétrole, fréquentation, calendrier, soumission.
- La table obtenue est identique ligne à ligne à `train.csv`.

**Protections :**
- au plus 4 Go par dépôt et 4 Go décompressés par archive, sans limite sur le nombre de fichiers
  (un export « un fichier par jour et par magasin » en compte des milliers ; ils sont lus un par un et
  convertis par familles de mêmes en-têtes : 2 922 fichiers en 7 s) ;
- refus des archives anormalement compressées ;
- aucun fichier extrait sur disque à partir des chemins de l'archive.

## Ce que fait l'import, et pourquoi

| Situation | Traitement | Raison |
|---|---|---|
| Plusieurs lignes pour un même jour et un même produit (tickets) | quantités additionnées, prix moyen pondéré par les quantités | une prévision par produit et par jour |
| Total du jour négatif (retours > ventes) | quantité inconnue | la demande du jour est inconnaissable |
| Jour absent du fichier | **au choix de l'utilisateur** : « aucune vente » (export des seules ventes, cas le plus courant) ou « inconnu » | se tromper de sens fausse tout : des zéros ignorés gonflent la prévision |
| Prix nul ou négatif | prix inconnu | |
| Données hebdomadaires ou mensuelles | refusées | le pipeline est quotidien |
| Historique < 20 semaines | refusé | impossible d'entraîner, valider et tester honnêtement |

Chaque traitement est **compté** et affiché après l'import. Le fichier déposé est conservé tel quel
dans `workspaces/<espace>/upload/`.

### Ruptures de stock

Un jour où le rayon est vide (stock de fin de journée ≤ 0), la vente observée n'est qu'une **borne
basse** de la demande. Si on l'utilisait telle quelle, le modèle apprendrait à sous-prévoir, et la
sous-prévision provoquerait de nouvelles ruptures. Ces jours sont donc **exclus de l'apprentissage et
des métriques**. Sans colonne de stock, ce n'est pas possible : c'est une source de biais connue.

## Découpage automatique selon l'historique

Le test est toujours constitué des **dernières** semaines, la validation des semaines qui précèdent,
l'entraînement de tout le reste. Il n'y a jamais de mélange temporel.

| Historique | Profil | Validation | Test | Ajustements |
|---|---|---|---|---|
| ≥ 2 ans | long | 91 jours | 91 jours | aucun |
| 1 à 2 ans | moyen | 56 jours | 56 jours | aucun |
| 20 semaines à 1 an | court | 28 jours | 28 jours | variables d'historique raccourcies (lags 7 et 14, fenêtre 7) |

Avec moins d'un an d'historique, aucune saisonnalité annuelle ne peut être apprise (Noël, été…).
Le rapport le rend visible : erreur par mois, biais.

## Combien de données faut-il ?

- **Durée** : 2 à 3 ans, pour voir plusieurs fois chaque saison et chaque fête. Un an suffit pour le
  rythme de la semaine et l'effet des promotions.
- **Nombre de produits** : le modèle qui apprend sur tous les produits à la fois (LightGBM global)
  gagne à partir de quelques dizaines de séries. Avec peu de séries, l'ETS ou les
  références simples l'emportent souvent, et la sélection automatique le fait seule.
- **Stock, prix, promotions** : le stock évite le biais des ruptures ; le prix et les promotions
  permettent de simuler un plan commercial.

## Lire les prévisions selon le type de ventes

Chaque produit reçoit un profil, calculé sur l'historique d'apprentissage : régulier, variable,
intermittent, rare et par gros volumes, trop peu de ventes, nouveau. Pour tout profil autre que
« régulier », le jour exact d'une vente est imprévisible : l'application affiche l'erreur et la
fiabilité **à la semaine**, et un **stock conseillé** (quantité qui couvre la demande des 7 prochains
jours 9 fois sur 10, promesse vérifiée sur des mois jamais vus). Le tableau de bord indique la part
des ventes de chaque profil et la fiabilité du total du magasin, souvent bien meilleure que celle
de chaque produit (grossiste : 28 % d'erreur par jour sur le total, contre 96 % produit par produit).

## Promotions à venir (plan)

Les prévisions supposent par défaut vos prix actuels et **aucune promotion**. Pour une enseigne qui
fait des promotions, c'est la plus grosse source d'erreur évitable. Sur les mois de vérification,
le même modèle sans plan donne :
- Favorita : ± 7 % sur une semaine avec les promotions connues, ± 15 % sans elles ; prévisions
  14 % trop basses ;
- démo : ± 11 % contre ± 12 % sur une semaine ; les jours de promotion, 24 % d'erreur au lieu de 17 %.

Page Données, carte « Promotions et prix à venir » : déposez un fichier (CSV ou Excel, ou plusieurs),
une ligne par promotion :

| produit | magasin | debut | fin | promotion |
|---|---|---|---|---|
| P1 | *(vide = tous)* | 03/01/2024 | 05/01/2024 | oui |

- Un modèle de fichier est téléchargeable depuis la carte. Les colonnes sont reconnues comme à
  l'import (une seule date au lieu de début / fin convient aussi).
- Les produits se désignent par leur code ou leur nom, tels que dans vos ventes.
- Les lignes inconnues, passées ou au-delà de 90 jours sont ignorées et signalées.
- Chaque dépôt s'ajoute aux précédents (le plus récent l'emporte) et peut être retiré ; les fichiers
  déposés sont conservés tels quels.
- Un calendrier de promotions joint à l'import des ventes, avec des dates à venir, devient
  automatiquement un plan.

Le tableau de bord, la liste (badge « Promo »), l'export et le détail de chaque produit en tiennent
compte. Une promotion peut aussi modifier les autres jours de la même semaine pour ce produit : le
modèle a appris l'effet d'une semaine avec promotion.

**Prix** : dans un espace entreprise, le prix vient des tickets de caisse et ne peut donc pas être
décidé à l'avance. Le modèle n'a pas pu apprendre l'effet d'un prix fixé par vous : les prix d'un
plan sont ignorés et signalés. Seules les promotions comptent.

## Compléter votre propre fichier

Page **Prévisions › Compléter votre fichier**. Déposez un ou plusieurs fichiers (CSV, Excel `.xlsx`,
ZIP) : une ligne par produit, et une colonne de quantités vide. Vous récupérez **le même fichier**,
au même format, avec cette colonne remplie.

| Colonne de votre fichier | Rôle | Si elle manque |
|---|---|---|
| Produit (code ou nom, comme dans vos ventes) | obligatoire | tableau ignoré |
| Magasin | prévision de ce magasin | total de tous les magasins |
| Date | prévision de ce jour | — |
| Du / Au (début / fin) | somme sur la période | début seul : la durée choisie ; fin seule : du lendemain des ventes à la fin |
| Colonne à remplir (« Quantité prévue », « Prévision », « Qté à commander »…) | remplie | une colonne « Quantité prévue » est ajoutée |

- Sans date ni période : les 7, 14 ou 28 jours qui suivent vos dernières ventes (au choix).
- Codes reconnus comme à l'import : « 42 » = « 0042 », « S1 » = « S01 », casse et espaces ignorés,
  code entre parenthèses (« Pain (P9) »).
- **Rien d'autre n'est modifié** : vos autres colonnes, vos formules, votre mise en forme Excel et
  les valeurs déjà saisies dans la colonne à remplir sont conservées. Une colonne en partie remplie
  n'est complétée que si son nom indique une prévision (sinon ce sont peut-être vos propres données).
- Une colonne « Remarque prévision » explique chaque ligne laissée vide : produit ou magasin
  inconnu, période déjà passée, ou qui va au-delà de 90 jours (une somme partielle serait prise pour
  le total de la période).
- Quantités arrondies à l'unité quand vos ventes sont en unités entières ; en dessous de 1, une
  décimale (0,4 n'est pas arrondi à 0).
- Si votre fichier contient aussi vos propres quantités (« Quantité attendue »), le compte rendu
  compare leur total aux nôtres.
- Au-delà de l'horizon vérifié (7 jours), la prévision est indicative, comme sur la page Prévisions.
- Le fichier déposé est conservé tel quel dans `workspaces/<entreprise>/fills/<id>/original/`.

## Suivre les prévisions après la mise en service

Importez vos nouvelles ventes (historique complet, nouvelles semaines comprises) **sans relancer
l'entraînement** : la page Fiabilité rejoue ce que le modèle en service aurait prévu chaque semaine
depuis son entraînement, et compare avec ce qui a été vendu. Chaque semaine est placée face à la
plage d'erreur mesurée lors des vérifications. Le statut est :
- « stable » ;
- « à surveiller » : 2 semaines de suite hors de la plage, prévisions devenues trop basses ou trop
  hautes, ou stock conseillé insuffisant ;
- « dégradée » : un mois au-dessus de la pire semaine vérifiée, ou 3 semaines de suite.

Le tableau de bord affiche alors une alerte. Une seule mauvaise semaine ne suffit pas : c'est le
bruit normal. Après 8 semaines stables, une mise à jour est simplement conseillée.

## Lignes qui ne sont pas des produits

L'audit repère les codes qui ressemblent à des frais ou à des écritures comptables (frais de port,
remises, ajustements, frais bancaires, « POST », « DOT »… ou des codes très courts sans chiffre quand
presque tous les autres en ont). Rien n'est retiré automatiquement : l'interface pose la question, et
les lignes choisies sont exclues comme une série écartée.

## Prix lu dans les ventes

Si le prix n'est connu qu'à travers les ventes, il est **reporté** : le modèle utilise le dernier
prix constaté et ne simule pas un changement de prix (voir la méthodologie, § 1). Pour simuler une
politique tarifaire, déposez un fichier de prix daté.

## Où sont les données

```
workspaces/<espace>/
  workspace.json   upload/   data/original/   data/sources/   quality.json
  pipeline.yaml    runs/     reports/         jobs/
```

`workspaces/` n'est **jamais versionné** (données clients). En Docker, il est monté depuis l'hôte.
L'emplacement peut être changé par la variable `WORKSPACES_DIR`.

## Supprimer une entreprise et toutes ses données

Menu des espaces (en haut à gauche) → **Supprimer cet espace…**. Pour confirmer, il faut taper le
nom exact de l'entreprise. Tout le dossier `workspaces/<espace>/` est effacé : fichiers déposés,
ventes importées, réglages, modèles, prévisions, rapports, plans de promotions et fichiers
complétés. **C'est définitif**, sans corbeille : exportez d'abord ce que vous voulez garder.

Garde-fous :

- la démonstration ne peut pas être supprimée ;
- la suppression est refusée pendant un entraînement de cette entreprise ;
- les autres entreprises ne sont jamais touchées (seul un dossier placé directement sous
  `workspaces/` peut être effacé) ;
- l'espace est d'abord renommé en `.suppression-…`, puis effacé. Il disparaît donc d'un coup,
  jamais à moitié. Si Windows bloque un fichier (ouvert dans Excel, par exemple), l'application le
  signale ; ce qui reste est effacé au démarrage suivant du serveur.

API : `DELETE /api/spaces/{espace}` avec le corps `{"confirm": "<nom de l'entreprise>"}`.

## Limites actuelles (version locale)

- **Comptes, organisations et droits locaux** (module 02) : chaque utilisateur ne voit que les
  espaces de son organisation, selon son rôle. Cette version reste prévue pour un usage local ;
  une mise en ligne exige encore les validations listées dans le rapport de sécurité (SEC-06,
  SEC-07, Docker, proxy HTTPS).
- **L'API `/predict` ne sert que l'espace Démo** ; les espaces entreprise passent par `/api/spaces/<espace>/...`.
- **Fourchette 80 % et stock conseillé** : quantiles étalonnés sur la validation et vérifiés au test
  (méthodologie, § 10) ; indicatifs au-delà de l'horizon évalué et non recalibrés dans le temps.
- **Plan des promotions** : seules les promotions sont planifiables dans un espace entreprise
  (prix lus dans les tickets). Il n'a d'effet que si le modèle en service les utilise
  (LightGBM, XGBoost) ; sinon la carte et une alerte le disent. Les produits doivent avoir les
  mêmes codes ou noms que dans les ventes.
- **Suivi après la mise en service** : il faut réimporter tout l'historique, y compris les nouvelles
  ventes, pour que le suivi les voie. Il ne réentraîne rien. Sa référence est un seul trimestre de
  test (méthodologie, § 11).
- **Données hebdomadaires ou mensuelles refusées** : tout le pipeline raisonne au jour. Des ventes
  quotidiennes rares (un produit vendu une fois par semaine, à des jours variables) sont acceptées.
- **Calendrier** : France et Équateur détaillés ; pour tout autre pays, les jours fériés nationaux
  de la bibliothèque `holidays` (Black Friday, avant Noël et 31 décembre en plus).
  - Équateur : fériés nationaux officiels avec leurs reports (loi de 2016), fête des mères,
    Black Friday, Cyber Monday, 21-24 décembre, 31 décembre. Contrôlé contre le fichier de
    Favorita 2013-2017 : identique, sauf 4 reports décidés par décret, imprévisibles par règle.
  - Non couverts : fériés locaux et régionaux (par ville), événements propres au client (soldes,
    fête locale), événements imprévisibles (séisme de 2016).
- **Le classement des modèles peut dépendre des dates exactes du test.** Exemple : décaler le test
  d'un jour sur les données de démonstration fait passer l'ETS de 13,6 % à 16,2 % de WAPE. Un seul
  trimestre de test reste une mesure fragile ; plusieurs périodes de test seraient plus robustes.
