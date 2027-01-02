# M06 — Matrice de clôture des défauts UX (UX-01 à UX-139)

Date : 02/01/2027 (M06-L11). **Dérivée** de `REGISTRE_DEFAUTS_UX.md`, qui reste la source : chaque ligne reprend le
dernier statut écrit pour le défaut, la gravité et le lot où il a été ouvert. Elle est générée par un script de
lecture du registre : une ligne du registre modifiée rend la matrice à régénérer, jamais à corriger à la main.

Statuts permis (mission L11 §10) : résolu, partiellement résolu, accepté sous réserve, reporté, non vérifié,
toujours ouvert. « Gravité » : priorité écrite au registre (« non classée » quand le lot ne l'a pas notée). « Commit » : SHA cité par le registre, sinon « voir lot » (le rapport du lot porte les commits).
« Preuve » : section du registre qui porte le dernier statut, où se trouvent captures, mesures et commandes.

## 1. Bilan

| Statut | Nombre | Défauts |
|---|---|---|
| résolu | 135 | tous les autres |
| partiellement résolu | 1 | UX-26 (réinitialisation du mot de passe : PASSWORD-RESET, M02, reporté par le propriétaire) |
| accepté sous réserve | 2 | UX-101 (tas JS et cache arrière / avant, non bloquant, V-PERF-01c non tenu), UX-117 (moteur du navigateur) |
| reporté | 1 | UX-59 (lot M03 séparé, `NOTE_OPTIMISATION_M03_UX59.md`) |
| non vérifié | 0 | — |
| toujours ouvert | 0 | — |

Aucun P0 n'a été observé de L00 à L11. Aucun P1 ouvert. Les P1 trouvés en L11 (UX-129, UX-133) sont résolus et
testés ; pour UX-133, le test a été écrit avant la correction et vu en échec. UX-134 (P2) est une régression de
L11 trouvée par l'audit d'accessibilité complet et corrigée avant le SHA final ; UX-135 (P3), suite d'UX-133, a été trouvé par le scénario dirigeant ;
UX-136 (P2), régression d'UX-130, par la CI (`ui-a11y`, Linux) ;
UX-137 (P2) et UX-139 (P3), régressions de L10-BIS, par la recette globale rejouée en L11 ; UX-138 (P2), débordement
à 320 px de la fiche de stock, par l'audit automatique sur `8d9d308`.

Un statut « résolu » veut dire corrigé et testé sur des **données synthétiques**, dans **un seul moteur de
navigateur** (Edge), sans test avec de vrais utilisateurs ni lecteur d'écran réel (voir
`MATRICE_VALIDATION_MODULE_06.md` §3).

## 2. Matrice

Régénération : `python -X utf8 tests/validation/matrice_cloture_ux_m06.py docs/module_06/REGISTRE_DEFAUTS_UX.md <fichier>`.

| ID | Description (courte) | Gravité | Origine | Commit | Test | Preuve | Statut | Réserve | Propriétaire |
|---|---|---|---|---|---|---|---|---|---|
| UX-01 | Texte « 8 fois sur 10 » et légende « Fourchette 80 % » affichés même quand aucune fourchette n'existe. La page… | P1 | L00 | voir lot | `test_m06_bands.py`, `bands.test.mjs` | registre § L01 | **résolu** | — | — |
| UX-02 | « Exporter CSV » et les exports Stocks sont visibles par le lecteur. Le clic donne un 403 JSON brut | P1 | L00 | voir lot | recette du lot | registre § L01 | **résolu** | — | — |
| UX-03 | Unité brute « piece », singulier et pluriel mal gérés (« 461 piece », « piece prévu(e)s »), « u. » dans la fic… | P2 | L00 | voir lot | `format.test.mjs` | registre § L01 | **résolu** | — | — |
| UX-04 | Les barres « Par produit » et « Par magasin » mettent des kg et des pièces sur un même axe | P1 | L00 | voir lot | recette du lot | registre § L01 | **résolu** | — | — |
| UX-05 | 2 indicateurs sur 4 vides (« — » : chiffre d'affaires sans prix, an dernier). La carte « Ventes totales » est… | P2 | L00 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-06 | Deux chiffres « Fiabilité » qui se contredisent (± 10 % par semaine et ± 27 % par jour) sans indication de gra… | P2 | L00 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-07 | Exception anglaise brute « TrainingAuthorizationRevoked: Training authorization context is unavailable » en mo… | P1 | L00 | voir lot | `errors.test.mjs` | registre § L01 | **résolu** | — | — |
| UX-08 | Même page nommée « Modèles » (expert, palette) et « Fiabilité » (simple) | P2 | L00 | voir lot | `nav.test.mjs` | registre § L02 | **résolu** | — | — |
| UX-09 | Promotions et prix à venir rangés sous Données, « Compléter votre fichier » sous Prévisions | P2 | L00 | voir lot | recette du lot | registre § L02 | **résolu** | — | — |
| UX-10 | Bandeau d'aperçu très long. Deux messages « Calcul annulé » contradictoires (état laissé par la recette). Prio… | P2 | L00 | voir lot | recette du lot | registre § L00 | **résolu** | — | — |
| UX-11 | Débordement horizontal de page : 22 px à 320 px (Stocks, Modèles), 5 px (tableau de bord) ; 109 px à 375 px en… | P2 | L00 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-12 | Graphiques ECharts sans nom accessible (aucun des graphiques mesurés n'est nommé). Éléments interactifs sans n… | P2 | L00 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-13 | Cibles inférieures à 24 px : Stocks 15, Données 8, onglet Suivi 3 | P2 | L00 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-14 | Aucun lien d'évitement. Les badges 1-5 de la navigation ressemblent à des compteurs | P3 | L00 | voir lot | recette du lot | registre § L02 | **résolu** | — | — |
| UX-15 | Logo « H » différent de l'icône de l'application. L'écran passe en sombre selon le système, avant le choix de… | P3 | L00 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-16 | Titres tronqués (« Tableau de b… »), tableau « Comment lire » rogné, « ± 10 % » coupé en fin de ligne | P3 | L00 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-17 | Noms d'espaces tronqués ou ambigus | P3 | L00 | voir lot | recette du lot | registre § L02 | **résolu** | — | — |
| UX-18 | « il y a 493 jours » : date relative calculée avec l'horloge du navigateur alors que le serveur fixe une autre… | P2 | L00 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-19 | Le dialogue annonce « 1 · 2 · 3 · 4 » alors que la touche 5 (Stocks) existe | P3 | L00 | voir lot | `nav.test.mjs` | registre § L02 | **résolu** | — | — |
| UX-20 | Aucun filtre partagé (magasin, rayon, période) entre les vues ; contexte perdu à chaque changement de vue | P2 | L00 | voir lot | recette du lot | registre § L02 | **résolu** | — | — |
| UX-21 | ECharts (1,03 Mo) chargé sur chaque page, même sans graphique | P2 | L00 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-22 | Environ 135 `addEventListener` pour 2 `removeEventListener`. Nœuds DOM en hausse (4 977 → 10 060) au fil des n… | P3 | L00 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-23 | Six onglets ; actions dispersées (suivi, préparation, imports) | P2 | L00 | voir lot | `recette_m06_l05.mjs` | registre § L00 | **résolu** | — | — |
| UX-24 | Un texte à contraste faible mesuré sur presque chaque page ; 21 dans la palette de commandes | P2 | L00 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-25 | La bascule change libellés et colonnes sans dire ce qui change | P2 | L00 | voir lot | recette du lot | registre § L02 | **résolu** | — | — |
| UX-26 | Pas de profil ni de changement de mot de passe (PASSWORD-RESET, M02) | P2 | L00 | voir lot | — | registre § L09 | **partiellement résolu** | partiellement résolu : Mon compte (profil réel, préférences, changement authentifié M02, s… | propriétaire (PASSWORD-RESET, M02) |
| UX-27 | `empty({ text: e.message })` insérait un message d'erreur brut comme HTML (CSP : aucune exécution possible) | P2 | L01 | a57609c | recette du lot | registre § L01 | **résolu** | — | — |
| UX-28 | écouteur `job` sur `document` retiré seulement au prochain évènement : élément détaché retenu entre deux tâche… | P3 | L01 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-29 | ECharts (1 008 Kio) chargé même sans graphique (connexion) | P3 | L01 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-30 | `app.js` : déclaration en double (`toggleSpaceMenu`), invisible à `node --check` (lecture CommonJS), fatale en… | non classée | L02 | e5c4c34 | recette du lot | registre § L02 | **résolu** | — | — |
| UX-31 | Navigation rapide A → B → A : le second routage (`popstate` après `hashchange`) annulait la lecture du résumé,… | non classée | L02 | e5c4c34 | recette du lot | registre § L02 | **résolu** | — | — |
| UX-32 | cache servi seulement après confirmation de session ; 401 = purge et fermeture dans tous les onglets (D-M06-28… | P3 | L02 | voir lot | `recette_m06_l03_session.mjs` | registre § L03 | **résolu** | — | — |
| UX-33 | Barre des univers sous 400 px : « Données » coupé | non classée | L03 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-34 | Au-delà de 2 000 magasins, un magasin hors des 2 000 premiers était introuvable dans le sélecteur | non classée | L03 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-35 | Connexion : message serveur anglais (« Invalid email or password ») affiché tel quel | non classée | L03 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-36 | « impossible de afficher » (élision) dans les messages d'erreur | non classée | L03 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-37 | Variation nulle affichée « — 0,0 % », lisible comme une baisse | non classée | L03 | voir lot | `components.test.mjs` | registre § L03 | **résolu** | — | — |
| UX-38 | Thème clair : `--ink-4` à 4,44:1 sur le fond (sous 4,5:1) | non classée | L03 | voir lot | recette du lot | registre § L03 | **résolu** | — | — |
| UX-39 | Priorités de la Synthèse de type « variation » : la classe `var` reprenait le style du composant de variation… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-40 | Espace sans données : Prévisions et Modèles sans titre de niveau 1 | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-41 | Fenêtres « membres », « raccourcis », fiche série : focus laissé sur la page à l'ouverture | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-42 | 38 tableaux sans légende, 2 sans en-têtes (raccourcis, étapes) ; barres d'importance des variables sans valeur… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-43 | Boutons principaux des cartes Stocks à 33 px sur mobile (règle L10-BIS plus spécifique) ; champ fichier débord… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-44 | Alerte « prévisions au jour le jour » : conseil hebdomadaire donné même quand la période prévue est passée ; «… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-45 | Raccourcis à une touche (`1`-`4`, `/`, `?`, `t`, `h`) actifs sans moyen de les désactiver ni de les remapper (… | P3 | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-46 | « Ce que le système ignore » : motifs comptés deux fois ; section absente quand rien ne manquait | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-47 | Codes bruts affichés : statut de commande (`partiellement_recue`), mesure de stock (`final`), « unité : piece… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-48 | Accords et formulations : « dans 0 jour », « 0 ligne(s) », « 0 références » ; délais multiples dits « observés… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-49 | Projection : graduations décimales pour des pièces ; indicateur indisponible affiché 0 ; lecture experte débor… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-50 | Fiche plein écran sans titre de niveau 1 ; textes masqués des cellules élargissant la page mobile ; champs du… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-51 | Historique répétant le même événement (une proposition par calcul du même jour) ; file mobile à quatre pastill… | non classée | L04 | voir lot | recette du lot | registre § L04 | **résolu** | — | — |
| UX-52 | Fiche lente à 1 000 références : 1,9 s par fiche, la route relisait toutes les ventes à chaque ouverture | non classée | L04 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-53 | Colonne « Reçu » d'une commande toujours « inconnue », même avec une réception connue (champ du moteur `receiv… | non classée | L06 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-54 | Graphique de rupture permanente : une courbe plate à 0 sans information | non classée | L06 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-55 | Simulation sans référence nommée ; une amélioration partielle pouvait se lire comme une résolution | non classée | L06 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-56 | « oui (B) », « jour(s) », « correction(s) », dates ISO en mode simple ; aide clavier affichée sur écran tactil… | non classée | L06 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-57 | Analyses à 320 px : tableau de réconciliation (352 px) et sélecteur de niveau débordants ; liens « fiche stock… | non classée | L06 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-58 | Parts de la variation négatives ou supérieures à 100 % quand hausses et baisses se mêlent (exact, mais trompeu… | non classée | L06 | voir lot | recette du lot | registre § L06 | **résolu** | — | — |
| UX-59 | Première ouverture des analyses à 10 000 références : 3,96 s (lecture et préparation de la version, une fois p… | non classée | L06 | voir lot | — | registre § L11 | **reporté** | reporté au module 03 (lot séparé, non ouvert) : proposition de cache dérivé persistant par… | propriétaire (lot M03 du cache dérivé) |
| UX-60 | Lecteur M03 (`delta.read_sales_csv`, `to_numeric`) : 17 % des flottants longs relus à 1 ulp, contrairement à s… | non classée | L07 | b4afe56 | recette du lot | registre § L08 | **résolu** | — | — |
| UX-61 | Badge « Prix fixé dans votre plan … pris en compte » : faux, un prix de plan n'est jamais lu (dernier prix con… | non classée | L07 | voir lot | recette du lot | registre § L07 | **résolu** | — | — |
| UX-62 | « Promotions prises en compte » dès que le modèle lit la colonne, même sans aucune promotion dans l'historique… | non classée | L07 | voir lot | recette du lot | registre § L07 | **résolu** | — | — |
| UX-63 | Avertissement « non évalué » seulement au-delà de J+7, alors que J+7 lui-même peut ne pas être qualifié (84 li… | non classée | L07 | voir lot | recette du lot | registre § L07 | **résolu** | — | — |
| UX-64 | Horizon 56 j : motif citant la fenêtre de 90 j sans le dire | non classée | L07 | voir lot | recette du lot | registre § L07 | **résolu** | — | — |
| UX-65 | Fiche : « 80pièces », « 4 sept.. » ; promotions d'un jour invisibles sur le graphique (zone de largeur nulle) | non classée | L07 | voir lot | recette du lot | registre § L07 | **résolu** | — | — |
| UX-66 | Devise absente affichée « ¤ » ; unité absente passée sous silence | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-67 | « Horizon évalué » employé pour l'horizon d'entraînement ; horizons au-delà confondus avec une mesure insuffis… | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-68 | Évolution calculée sur une période précédente incomplète (historique faible, P6) | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-69 | Formulaire de préparation des stocks avec des noms de champs techniques (réserve L06) | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-70 | Ancienneté des ventes calculée à la date du navigateur dans la vue d'ensemble (« il y a 16 mois » contre « il… | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-71 | Légende « Même période l'an dernier » désactivée à 2,15:1 (ECharts, opacité 50 %) | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-72 | Comparaison de versions : « ajoutés : ventes.csv · retirés : ventes.csv » pour un même nom au contenu différen… | non classée | L08 | voir lot | recette du lot | registre § L08 | **résolu** | — | — |
| UX-73 | Logo compact de la coque à 23 px entre 1 024 et 1 080 px (hauteur minimale de 24 px appliquée seulement sous 1… | non classée | L08 | 8e5ab1a | recette du lot | registre § L08 | **résolu** | — | — |
| UX-74 | Après un lien de la barre latérale, le focus retombe sur `body` (barre reconstruite) : la tabulation repart du… | non classée | L09 | voir lot | recette du lot | registre § L09 | **résolu** | — | — |
| UX-75 | Sur téléphone, une nouvelle page s'ouvre avec le défilement de la précédente (la fenêtre défile, pas `#view`) | non classée | L09 | voir lot | recette du lot | registre § L09 | **résolu** | — | — |
| UX-76 | `GET /api/spaces` : 3,9 s pour un compte voyant 1 110 espaces (`auth.accessible_spaces` relit chaque espace) | non classée | L09 | voir lot | recette du lot | registre § L09-SEC | **résolu** | — | — |
| UX-77 | Onglet Espaces : relecture complète de `/api/spaces` à chaque affichage (4,7 s à 1 110 espaces) | non classée | L09 | voir lot | recette du lot | registre § L09 | **résolu** | — | — |
| UX-78 | `/api/account` : espaces comptés en relisant chaque espace (4,5 s à 1 110 espaces) | non classée | L09 | voir lot | recette du lot | registre § L09 | **résolu** | — | — |
| UX-79 | Import à 390 px (`l08/04-importer-mobile.png`) : tableau des tables défilant horizontalement, textes longs d'u… | non classée | L09 | voir lot | recette du lot | registre § L09 | **résolu** | — | — |
| UX-80 | Rapport L08 : P-14 décrit comme « historique » alors que P-14 est la saisie des relevés d'inventaire | non classée | L09 | voir lot | recette du lot | registre § L09 | **résolu** | — | — |
| UX-81 | Paramètres : le sélecteur d'espace n'a pas de largeur maximale ; avec un nom long, page de 543 px à 390 px (et… | non classée | L09-SEC | voir lot | recette du lot | registre § L09-SEC | **résolu** | — | — |
| UX-82 | Administration et Mon compte affichent le sélecteur de magasin et « Ventes connues jusqu'au … » : une action d… | non classée | L09-SEC | voir lot | recette du lot | registre § L09-SEC | **résolu** | — | — |
| UX-83 | Liste d'invitations : historique accepté sans fin sur mobile, aucune recherche ni pagination | non classée | L09-SEC | voir lot | recette du lot | registre § L09-SEC | **résolu** | — | — |
| UX-84 | Après une révocation réussie, la ligne quitte la liste : le focus serait retombé sur `body` | non classée | L09-SEC | voir lot | recette du lot | registre § L09-SEC | **résolu** | — | — |
| UX-85 | Adresses des membres coupées à chaque caractère (colonne réduite à ~72 px à 768 px, 11 car./ligne à 1 366 px a… | non classée | L09-SEC | 1b4c633 | recette du lot | registre § L09-SEC | **résolu** | — | — |
| UX-86 | Dépôt d'un référentiel de plus de 2 Mio (≈ 11 000 lignes) refusé en 413 par le middleware M02 (limite JSON), a… | P1 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-87 | Facette d'un niveau calculée avec son propre filtre : une fois une famille choisie, impossible d'en choisir un… | P2 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-88 | Une vue enregistrée par classification suivait le référentiel actif : après une nouvelle publication, ses regr… | P2 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-89 | Le contrat des classifications annonçait un filtre des stocks par rayon ou famille non implémenté et citait un… | P3 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-90 | Référentiel à 320 px (zoom 400 %) : le groupe d'états (« Classification incomplète »…) ne passait pas à la lig… | P2 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-91 | Fiche produit jamais affichée : le routeur refermait tout tiroir après la sélection (exception réservée à la f… | P1 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-92 | Recherche dans le référentiel à 50 000 références : p95 396 ms dans la mesure stricte (280 ms dans une premièr… | P3 | L09-BIS | ac9f5a3, 60d2f24 | recette du lot | registre § L10 | **résolu** | — | — |
| UX-93 | L'onglet « Importer » du référentiel était proposé au lecteur (page d'explication seulement, aucune action pos… | P3 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-94 | Contributions par classification : chaque valeur affichée deux fois, dans le graphique (« Laits · Laits ») et… | P3 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-95 | Fiche produit : unité brute « 323 piece » au lieu de « 323 pièces » ; trouvé par la planche (capture 10) | P3 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-96 | Depuis la fiche produit, le lien « Stock » ouvrait la page de stock mais laissait la fiche produit ouverte par… | P2 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-97 | Historique du référentiel vu par un lecteur : la mention « export réservé » répétée sur chaque ligne ; trouvé… | P3 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-98 | Publication d'un référentiel identique à la version active : `version` rendu comme identifiant nu, alors que «… | P3 | L09-BIS | voir lot | recette du lot | registre § L09-BIS | **résolu** | — | — |
| UX-99 | Page figée sur un squelette après des navigations rapides : un module de vue chargé à la demande arrivait aprè… | P1 | L10 | voir lot | `recette_m06_l10.mjs` | registre § L10 | **résolu** | — | — |
| UX-100 | Cache des lectures de l'interface : entrées expirées jamais retirées (une entrée par fiche ou URL consultée, t… | P3 | L10 | voir lot | recette du lot | registre § L10 | **résolu** | — | — |
| UX-101 | Tas JS après navigations : +61 % après 50 et +69 % après 100 navigations (référence après un tour des six vues… | P2 | L10 | voir lot | `heap_diag_m06_l10.mjs`, `mem_docs_probe_m06_l10_bis.mjs` | registre § L11 | **accepté sous réserve** | accepté sous réserve (non bloquant) : vérifications de session exigées par la mission fait… | propriétaire (protocole V-PERF-01c) |
| UX-102 | Fiche série : le total de la période (et celui d'un scénario) comptait un jour de prévision inconnu pour 0 (`r… | P2 | L10 | voir lot | recette du lot | registre § L10 | **résolu** | — | — |
| UX-103 | Comparaison des méthodes : une erreur de validation absente était dessinée comme une barre de largeur nulle (l… | P3 | L10 | voir lot | recette du lot | registre § L10 | **résolu** | — | — |
| UX-104 | « Produits à suivre » à 50 000 références : page prête p95 479 ms (> 400 ms, V-PERF-01a), file pourtant vide ;… | P2 | L10 | voir lot | recette du lot | registre § L10 | **résolu** | — | — |
| UX-105 | Vos données › Historique et Calendrier : une lecture impossible (serveur injoignable) s'affichait en gris, en… | P3 | L10 | voir lot | recette du lot | registre § L10 | **résolu** | — | — |
| UX-106 | Import du référentiel : « Envoi : 100 % » restait affiché pendant la lecture par le serveur (≈ 5 s à 50 000 ré… | P2 | L10 | voir lot | `recette_m06_l10.mjs` | registre § L10 | **résolu** | — | — |
| UX-107 | V-ROLE-01 : actions d'écriture affichées au lecteur dans des états vides ou des en-têtes : « Importer les donn… | P2 | L10 | voir lot | recette du lot | registre § L10 | **résolu** | — | — |
| UX-108 | Prévisions sans référentiel produits : la barre de filtres par classification disparaissait sans explication (… | P3 | L10 | voir lot | `class_filter.test.mjs` | registre § L10 | **résolu** | — | — |
| UX-109 | Troncatures observées sur captures L10 : listes déroulantes de filtres à 390 px (« Tous les fournisseu… », « D… | P3 | L10 | voir lot | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-110 | Synthèse des Analyses : la mention « sans cause établie », exigée par le contrat §13, avait disparu de la phra… | P2 | L10 | voir lot | `sales_analysis.test.mjs`, `recette_m06_l06.mjs` | registre § L10 | **résolu** | — | — |
| UX-111 | Régression UX-14 introduite par UX-74 (L09) : au chargement de la page, le focus était donné au contenu princi… | P2 | L10 | voir lot | `recette_m06_l02.mjs` | registre § L10 | **résolu** | — | — |
| UX-112 | Lectures en échec masquées (L10-J) : « Historique et versions » montrait une note grise pour les versions et «… | P2 | L10 | voir lot | `recette_m06_l10.mjs` | registre § L10 | **résolu** | — | — |
| UX-113 | Synthèse, espace en plusieurs devises : la carte « Chiffre d'affaires prévu » affichait « 66 € » puis « non ca… | P2 | L10 | voir lot | `recette_m04_l10.mjs` | registre § L10 | **résolu** | — | — |
| UX-114 | Import, étape « Vérification » : la raison d'une correspondance reprise de la mémoire cite la date au format I… | P3 | L10 | voir lot | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-115 | Bandeau complet « Recommandations périmées » (trois lignes, dates, repliables) répété en tête de Suivi, Fourni… | P2 | L10-BIS | e41fc87 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-116 | « Produits à suivre » : filtres encore sur plusieurs lignes quand la classification est active | P3 | L10-BIS | 215d078 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-117 | Objets `blink::MediaQuery` retenus par le moteur de style du document (+200 en 400 navigations, ≈ 27 Kio), cor… | P3 | L10-BIS | 8a49661 | — | registre § L10-BIS | **accepté sous réserve** | accepté sous réserve en L11 (non applicatif) : croissance mesurée linéaire, sans plafond (… | moteur du navigateur (aucune action Horizon) |
| UX-118 | Cache des descriptions du référentiel (`catalog_label.js`) : entrées expirées jamais retirées, taille non born… | P2 | L10-BIS | f3a0e9d | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-119 | File « Produits à suivre » : 4 lignes visibles à 1366 × 900, statuts empilés, description débordant sur la col… | P1 | L10-BIS | 7fee929 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-120 | Synthèse : faits sur deux lignes, « produits » confondus avec les références magasin × produit, graphique sous… | P2 | L10-BIS | a290308 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-121 | Fiche de stock : recommandation périmée lue après un niveau A mis en avant ; quantité historique lisible comme… | P1 | L10-BIS | 5641a33 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-122 | Analyses : conclusion après les indicateurs, indicateurs indisponibles en cartes, notes entre filtres et résul… | P2 | L10-BIS | 4af52e7 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-123 | Prévisions sur mobile : quatre listes de classification toujours ouvertes avant les résultats | P2 | L10-BIS | voir lot | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-124 | Séparateur de milliers (espace fine U+202F) invisible dans certaines polices | P3 | L10-BIS | 4af52e7 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-125 | Session expirée pendant le rendu d'une vue (401) : erreur journalisée dans la console en plus de l'écran de co… | P3 | L10-BIS | voir lot | `recette_m05_l10.mjs` | registre § L10-BIS | **résolu** | — | — |
| UX-126 | Régression L10-BIS (lot B) : blocs mobiles de « Produits à suivre », un code magasin sans espace ne se coupait… | P2 | L10-BIS | voir lot | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-127 | Régression L10-BIS (lot F, filtres pleine largeur) : « Produits à suivre » avec un filtre de classification ac… | P2 | L10-BIS | voir lot | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-128 | Référentiel à 390 px : code produit court (« 007 ») = bouton de 23 × 24 px trop près d'une autre cible (audit… | P3 | L10-BIS | 2e3b575 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-129 | Revue visuelle L10-BIS (captures 12 et 14) : la file « Produits à suivre » affichait la proposition d'un jeu p… | P1 | L10-BIS | d17bd4d | `test_m06_l11_stale_surfaces.py`, `stock_queue.test.mjs` | registre § L10-BIS | **résolu** | — | — |
| UX-130 | Fiches de stock et de prévision titrées par le code seul (« YAOURT », « CAFE-MOULU-250 ») même quand le référe… | P2 | L10-BIS | 126b8b3 | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-131 | Graphique de projection : « Ventes perdues projetées » répété dans chaque zone, libellés Décision / rupture su… | P2 | L10-BIS | c0276bd | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-132 | Mobile : les filtres secondaires des Prévisions (produit, méthode, variation, unité, devise, type de ventes) o… | P2 | L10-BIS | 8cec70e | recette du lot | registre § L10-BIS | **résolu** | — | — |
| UX-133 | Analyses en CA : un groupe (famille, produit, magasin) ou un périmètre dont TOUTES les ventes sont sans prix é… | P1 | L10-BIS | 0b6e0a2 | `test_m06_l11_revenue_unpriced.py` | registre § L10-BIS | **résolu** | — | — |
| UX-134 | Régression L11 (UX-131) : le libellé « 1re rupture · date » du graphique de projection prenait la couleur d'ét… | P2 | L11 | voir lot | recette du lot | registre § L11 | **résolu** | — | — |
| UX-135 | Suite d'UX-133, trouvée par le scénario dirigeant (étape 3) : la ligne « Tomates » (aucune vente valorisée) af… | P3 | L11 | voir lot | recette du lot | registre § L11 | **résolu** | — | — |
| UX-136 | Régression L11 (UX-130) : fiche prévisionnelle à 320 px, avec un titre commercial ou un code long, le bouton «… | P2 | L11 | 1e26e41, e77fe93 | recette du lot | registre § L11 | **résolu** | — | — |
| UX-137 | Régression L10-BIS (UX-121, `5641a33`) : la fiche de stock d'une référence sans proposition (niveau B ou C) af… | P2 | L11 | 5641a33, 6c75320 | `recette_m06_l05.mjs` | registre § L11 | **résolu** | — | — |
| UX-138 | Fiche d'une référence dans l'onglet Produits des stocks (`#stk-detail`), proposition périmée, 320 px : le bout… | P2 | L11 | 8d9d308, 7888ae2 | recette du lot | registre § L11 | **résolu** | — | — |
| UX-139 | Régression L10-BIS (lot D, `4af52e7`) : la mention de version des classifications des analyses disait « référe… | P3 | L11 | 4af52e7, 8d9d308 | `recette_m06_l09_bis.mjs` | registre § L11 | **résolu** | — | — |
