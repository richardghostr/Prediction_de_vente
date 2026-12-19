# Application web

```bash
uvicorn src.serve.api:app --port 8000      # puis http://localhost:8000
```

Un seul serveur fournit l'interface (`/`), l'API de l'application (`/api/...`) et l'API de prévision
historique (`/predict`, `/model-info`…). Il n'y a pas d'étape de build : HTML, CSS et modules
JavaScript natifs dans `src/web/`, avec ECharts 5.5.1 embarqué (`assets/vendor`, licence Apache 2.0).
L'application fonctionne donc hors ligne.

## Deux modes : Simple et Expert

Le sélecteur en bas de la barre latérale change le niveau de détail, pas les calculs.

- **Simple** (par défaut) : pour un responsable de magasin, un acheteur, une équipe RH ou
  finance. Tout est formulé sans jargon : « écart habituel », « fourchette probable (8 jours sur 10) »,
  « méthode de bon sens ». La vue Modèles s'appelle **Fiabilité** et répond à une question :
  peut-on se fier aux prévisions ? Les détails techniques restent accessibles dans des blocs
  « Détails techniques » repliés.
- **Expert** : noms des modèles, WAPE / MAE / MASE, découpage train / validation / test, notes
  d'import, comparaison complète des méthodes.

Le choix est mémorisé dans le navigateur.

## Les validations, sous forme de questions

L'utilisateur garde la main sur ce qui change le sens de ses données. Le pipeline ne décide jamais
seul de ce qu'il ne peut pas savoir. Chaque décision est posée comme une question en français
courant, avec :
- un exemple tiré de **ses** ventes ;
- la réponse recommandée présélectionnée ;
- une option « Je ne sais pas », qui applique la recommandation.

| Question posée | Ce qu'elle règle techniquement |
|---|---|
| « Ce que nous avons trouvé dans vos fichiers » (plusieurs fichiers, dossier, ZIP, Excel) | rôle de chaque fichier (ventes, stock, catalogue, prix, promotions, ignoré) et colonnes lues, corrigeables |
| « Un fichier par magasin ? » (si des fichiers sans magasin se recouvrent) | empiler comme magasins distincts, ou dédoublonner |
| « Voici comment nous lisons votre fichier : *le 01/01/2024, le magasin Lyon a vendu 80 × « Baguette » à 1,10 l'unité*. Est-ce bien ça ? » | correspondance des colonnes (formulaire de correction avec exemples si « Non ») |
| « Les jours où un produit n'apparaît pas, qu'est-ce que cela veut dire ? » | jours absents = 0 vente ou valeur manquante |
| « Dans quel pays sont vos magasins ? » (France, Équateur, autre pays dans une liste, ou aucun calendrier) | calendrier des jours fériés et des dates commerciales |
| « Des lignes qui ne sont pas des produits » (si l'audit en trouve) | exclusion des frais de port, remises, écritures comptables… |
| « Des mois où les ventes disparaissent : à votre avis, que s'est-il passé ? » | périodes non enregistrées : écartées ou comptées comme zéro |
| « Des chiffres qui semblent anormaux : on met ces produits de côté ? » | quarantaine des séries corrompues |

Les réponses restent modifiables ensuite dans **Données → Vos choix sur ces données**.
La préparation des prévisions (comparaison, vérification, mise en service) s'affiche avec un
pourcentage et une heure de fin estimée. Un entraînement interrompu après la comparaison des
méthodes peut reprendre sans la refaire : `start_job(config, resume=<run_id>)`.

## Vues

| Vue | Usage quotidien |
|---|---|
| **Tableau de bord** | La période à venir en un coup d'œil : <br>• ventes et chiffre d'affaires prévus, comparés aux derniers jours et à l'an dernier ; <br>• fiabilité du modèle ; <br>• courbe totale avec fourchette 80 % (vue graphique ou tableau) ; <br>• points à surveiller ; <br>• répartition par produit et par magasin (un clic filtre les prévisions) ; <br>• plus fortes hausses et baisses. <br>• « Comment lire vos prévisions » : part des ventes par type de produit (régulier, rare et par gros volumes…) et fiabilité du total du magasin. |
| **Prévisions** | Une ligne par couple magasin × produit : <br>• mini-courbe (28 derniers jours → prévision), quantité prévue, variation, CA, erreur au test, badge de fiabilité ; <br>• recherche, filtres, tri et pagination ; les filtres sont gardés dans l'URL ; <br>• export CSV au format Excel français. <br>• type de ventes (filtre), stock conseillé sur 7 jours (couvre la demande 9 fois sur 10), écart et fiabilité lus à la semaine pour les produits irréguliers. |
| **Détail d'une série** (panneau latéral) | • Historique (4 semaines à 4 mois) et prévision avec fourchette ; <br>• plan jour par jour prix / promotion, raccourcis « promo toute la période » et « prix −10 % » ; <br>• simulation comparée à la prévision de base. <br>• profil de demande expliqué, stock conseillé (médiane et 95 % en mode Expert), fourchette 80 % issue de quantiles vérifiés au test. |
| **Données** | • Assistant d'import guidé en 5 étapes (fichiers, vérification, réponses, récapitulatif, validation), repris après rechargement ; autorisation d'entraînement par version ; <br>• période, séries, découpage chronologique ; <br>• notes d'import ; <br>• périodes non enregistrées (à écarter ou non) ; <br>• quarantaine modifiable. <br>• « Promotions et prix à venir » : dépôt du plan des promotions, ce qui a été compris, retrait ; écart mesuré avec et sans plan. |
| **Modèles** (« Fiabilité » en mode simple) | • Simple : écart habituel sur une semaine, gain par rapport à la méthode de bon sens, biais, écart selon le jour, produits les plus difficiles ; <br>• Expert : lancement et suivi en direct de l'entraînement (étapes, durée, erreur éventuelle) ; <br>• modèle en service et raison du choix ; <br>• erreur selon l'horizon ; <br>• comparaison des méthodes (validation puis test) ; <br>• analyse des erreurs du test ; <br>• historique des entraînements. <br>• « le stock conseillé a suffi N semaines sur 10 » ; Expert : couverture des quantiles au test et erreur par profil de demande. <br>• « Suivi depuis la mise en service » : erreur de chaque semaine vendue depuis l'entraînement, comparée à la plage du test, statut stable / à surveiller / dégradée (règle : méthodologie § 11) et alerte au tableau de bord. |

L'horizon (7, 14 ou 28 jours) se choisit dans la barre du haut. Au-delà de l'horizon évalué
(7 jours), la prévision est signalée comme **indicative**.

## Raccourcis clavier

| Touche | Action |
|---|---|
| `Ctrl K` ou `/` | rechercher une série, une vue, un espace, une action |
| `1` `2` `3` `4` | Tableau de bord · Prévisions · Données · Modèles |
| `H` | horizon suivant |
| `T` | thème clair / sombre |
| `Échap` | fermer le panneau |

## Fourchette 80 %

Elle est **empirique** : pour le modèle retenu, on prend les erreurs réellement observées sur la
période de test (à défaut, sur la validation).

- **Par série** : on ajoute à la prévision les quantiles 10 % et 90 % de l'erreur (réel − prévu).
- **Pour le total** : on multiplie la prévision par les quantiles 10 % et 90 % du rapport réel / prévu
  des totaux journaliers.

Limites :
- la couverture de 80 % est vérifiée sur la période qui a servi à la calculer ; sur l'avenir, elle
  n'est pas garantie ;
- la fourchette ne s'élargit pas avec l'horizon, elle est donc indicative au-delà de 7 jours.

## Choix de conception

- **Couleurs des données** : palette validée pour les daltonismes courants. Le bleu désigne le réel,
  l'orange la prévision, l'aqua un scénario simulé. Ces couleurs ne servent jamais aux états.
- **États** : bon, attention, critique. Toujours une icône et un libellé, jamais la couleur seule.
- **Lisibilité** : un seul axe par graphique, et des textes toujours dans les couleurs d'encre.
- **Thèmes** : clair et sombre, chacun avec ses propres teintes ; le thème suit le système et peut
  être forcé.
- **Écrans** : l'application s'adapte au mobile (menu latéral escamotable, tableaux défilants).
- **Mise en service d'un modèle** : seul un entraînement mené jusqu'à la production remplace le
  modèle en service. Un run interrompu ou seulement validé ne le remplace pas.
- **Espace Démo** : lecture seule (import, quarantaine, périodes : 403).

## API de l'application

Toutes les routes ont la forme `/api/spaces/{espace}/...`, où `espace` vaut `demo` ou le slug d'une
entreprise.

| Méthode | Route | Rôle |
|---|---|---|
| GET / POST | `/api/spaces` | lister / créer un espace |
| GET | `/{espace}` | résumé (données, modèle en service, tâche en cours) |
| POST | `/{espace}/upload` puis `/import` | dépôt du CSV (aperçu et correspondance proposée), puis import |
| GET, PUT | `/quality`, `/exclusions`, `/unreliable` | santé des données, quarantaine, périodes non enregistrées |
| POST, GET | `/train`, `/job` | lancer l'entraînement (202, ou 409 si une tâche tourne déjà), suivre la tâche |
| GET | `/dashboard`, `/forecasts`, `/forecasts.csv` | `?horizon=1..56` |
| GET, POST | `/series`, `/simulate` | détail d'une série, scénario prix / promotion |
| GET | `/performance?run=` | comparaison des modèles et analyse du test |
| GET, POST, DELETE | `/plan`, `/plan/{source}` | plan des promotions : état, dépôt de fichiers, retrait |
| GET | `/plan/modele.csv` | modèle de fichier de plan |
| GET | `/tracking` | suivi du modèle en service sur les ventes arrivées après son entraînement (`computing` pendant le calcul) |
