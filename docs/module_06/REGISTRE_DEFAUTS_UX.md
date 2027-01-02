# M06 — Registre des défauts UX (UX-01 …)

Ouvert en L00 sur `main` `e77fe93`. Instance QA isolée, données synthétiques (port 8061, `HORIZON_TODAY=2025-08-23`), comptes : administrateur, analyste, lecteur (organisation A), administrateur (organisation B).

**Priorités**
- **P0** : fuite entre organisations, action interdite rendue possible, donnée fausse présentée comme vraie, perte de données.
- **P1** : information trompeuse ou impasse sur un parcours principal.
- **P2** : gêne nette, incohérence, accessibilité non conforme.
- **P3** : finition.

**Preuves**
- *code* : fichier et ligne ;
- *observé* : capture `captures/avant/NN` ;
- *mesuré* : `mesures_ux.json` ;
- *HTTP* : requête rejouée ;
- *hypothèse* : à confirmer.

**Aucun P0 observé.**
- L'organisation B ne voit que ses espaces (capture 62).
- Le lecteur ne peut ni exporter ni écrire : le serveur répond 403 (HTTP).
- Non testé en L00 : le changement d'organisation dans un même onglet sans rechargement. Il est porté au plan de validation (V-ISO-02).

| ID | Écran | Description | Preuve | Utilisateur | Impact | Prio. | Correction proposée | Test | Lot |
|---|---|---|---|---|---|---|---|---|---|
| UX-01 | Fiche série | Texte « 8 fois sur 10 » et légende « Fourchette 80 % » affichés même quand aucune fourchette n'existe. La page Fiabilité dit pourtant « Fourchettes indisponibles » | code `series.js:81,90` ; observé 33 | tous | fausse promesse d'incertitude | **P1** | n'afficher le texte et la légende que si une fourchette est publiée ; sinon donner le motif (`band_motif`, comme `dashboard.js`) | unitaire (rendu sans bande) + e2e | L01 |
| UX-02 | Tableau de bord, Prévisions, Stocks | « Exporter CSV » et les exports Stocks sont visibles par le lecteur. Le clic donne un 403 JSON brut | code `dashboard.js:32`, `forecasts.js:61`, `stocks.js:105-106` ; HTTP | lecteur | impasse, page JSON | **P1** | masquer selon `canWrite` / `ACTION_ROLES` (l'export exige le rôle analyste), avec une mention « Export réservé aux analystes ». Le serveur reste l'autorité | e2e par rôle | L01 |
| UX-03 | Toutes | Unité brute « piece », singulier et pluriel mal gérés (« 461 piece », « piece prévu(e)s »), « u. » dans la fiche série | observé 18, 33 | tous | lisibilité, crédibilité | P2 | formateur d'unité unique (`pièce/pièces`, `kg`, `L`) utilisé partout | unitaire du formateur | L01 |
| UX-04 | Tableau de bord | Les barres « Par produit » et « Par magasin » mettent des kg et des pièces sur un même axe | observé 18 | direction | comparaison trompeuse | **P1** | une échelle par unité (petits multiples) ou un filtre d'unité obligatoire. Jamais de somme entre unités | unitaire (agrégat par unité) + visuel | L01 |
| UX-05 | Tableau de bord | 2 indicateurs sur 4 vides (« — » : chiffre d'affaires sans prix, an dernier). La carte « Ventes totales » est vide, seule la légende s'affiche | observé 18, 23 | direction | écran pauvre, questions | P2 | ne pas afficher un indicateur non calculable : le remplacer par l'action qui le rend possible (« Ajoutez les prix pour voir le chiffre d'affaires ») ; corriger la carte vide | e2e | L03 |
| UX-06 | Tableau de bord / barre latérale | Deux chiffres « Fiabilité » qui se contredisent (± 10 % par semaine et ± 27 % par jour) sans indication de granularité visible | observé 18 | direction | confiance | P2 | toujours écrire la granularité (« par jour », « par semaine ») ; un seul chiffre de référence par écran | e2e texte | L03 |
| UX-07 | Espace en échec | Exception anglaise brute « TrainingAuthorizationRevoked: Training authorization context is unavailable » en mode simple, et aucun h1 | observé 52 | tous | incompréhensible | **P1** | traduire les codes d'erreur côté interface (table de messages), avec l'action suivante. Garder le code en mode expert | unitaire (table) + e2e | L01 |
| UX-08 | Navigation | Même page nommée « Modèles » (expert, palette) et « Fiabilité » (simple) | code `app.js:21` ; observé | tous | désorientation | P2 | un seul nom, quel que soit le mode (proposition : « Fiabilité des modèles ») | e2e libellés | L02 |
| UX-09 | Navigation | Promotions et prix à venir rangés sous Données, « Compléter votre fichier » sous Prévisions | code `plan.js`, `fillfile.js` ; observé | achats, analyste | fonctions introuvables | P2 | ranger selon l'architecture cible (`ARCHITECTURE_INFORMATION.md`) | e2e navigation | L02 |
| UX-10 | Stocks | Bandeau d'aperçu très long. Deux messages « Calcul annulé » contradictoires (état laissé par la recette). Priorités en listes de liens, sans file de travail | observé 20, 28-32 | achats, stocks | effort, doute | P2 | file de priorités unique, bandeau réduit, un seul état de calcul | e2e | **résolu L05** : situation compacte (faits calculables seuls), file de travail unique, un seul état de calcul (`RAPPORT_L05.md` §2) |
| UX-11 | Stocks, Modèles, Tableau de bord | Débordement horizontal de page : 22 px à 320 px (Stocks, Modèles), 5 px (tableau de bord) ; 109 px à 375 px en mode expert (Modèles) | mesuré | mobile | défilement latéral (WCAG 1.4.10) | P2 | conteneurs `min-width:0`, tableaux défilants dans leur cadre ; contrôle automatique de débordement dans la CI | e2e largeurs | L04 |
| UX-12 | Tableau de bord, Modèles, fiche série | Graphiques ECharts sans nom accessible (aucun des graphiques mesurés n'est nommé). Éléments interactifs sans nom : Données 4, Prévisions 1 | mesuré | lecteur d'écran | non perceptible (WCAG 1.1.1, 4.1.2) | P2 | `role="img"` + `aria-label` récapitulatif, tableau équivalent (la bascule existe déjà), noms sur les boutons icônes | axe automatique + manuel | L04 |
| UX-13 | Stocks, Données | Cibles inférieures à 24 px : Stocks 15, Données 8, onglet Suivi 3 | mesuré | tactile, motricité | WCAG 2.5.8 | P2 | hauteur minimale de 24 px (44 px sur mobile pour les actions principales) | mesure automatique | L04 |
| UX-14 | Coque | Aucun lien d'évitement. Les badges 1-5 de la navigation ressemblent à des compteurs | mesuré ; observé | clavier, tous | WCAG 2.4.1 ; confusion | P3 | lien « Aller au contenu » ; afficher les raccourcis sous forme de touches (`kbd`) | e2e | L02 |
| UX-15 | Connexion | Logo « H » différent de l'icône de l'application. L'écran passe en sombre selon le système, avant le choix de l'utilisateur | observé 01 | tous | identité | P3 | identité unique (L03) | visuel | L03 |
| UX-16 | Mobile | Titres tronqués (« Tableau de b… »), tableau « Comment lire » rogné, « ± 10 % » coupé en fin de ligne | observé 03-12 | mobile | lisibilité | P3 | titres sur deux lignes, espaces insécables dans les valeurs | e2e largeurs | L04 |
| UX-17 | Barre latérale | Noms d'espaces tronqués ou ambigus | observé | multi-espaces | erreur d'espace | P3 | nom complet en info-bulle et dans le sélecteur ; organisation affichée | e2e | L02 |
| UX-18 | Données, Modèles | « il y a 493 jours » : date relative calculée avec l'horloge du navigateur alors que le serveur fixe une autre date | observé ; **hypothèse** : artefact QA (`HORIZON_TODAY`) | tous | âge des données faux si les horloges divergent | P2 | âge calculé côté serveur, ou date de référence fournie par l'API | unitaire + e2e avec date serveur | L03 |
| UX-19 | Raccourcis | Le dialogue annonce « 1 · 2 · 3 · 4 » alors que la touche 5 (Stocks) existe | code `app.js:436` | clavier | découvrabilité | P3 | générer la liste depuis `VIEWS` | unitaire | L02 |
| UX-20 | Toutes | Aucun filtre partagé (magasin, rayon, période) entre les vues ; contexte perdu à chaque changement de vue | code ; observé | direction, achats | répétition | P2 | contexte partagé dans l'URL, remis à zéro à chaque changement d'espace ou d'organisation (D-M06-05) | e2e + test d'isolation | L02 |
| UX-21 | Toutes | ECharts (1,03 Mo) chargé sur chaque page, même sans graphique | code `index.html` | tous | poids initial | P2 | chargement à la demande (`import()` dynamique, autorisé par la CSP `'self'`) ou graphiques SVG maison | mesure du poids | L06 |
| UX-22 | Toutes | Environ 135 `addEventListener` pour 2 `removeEventListener`. Nœuds DOM en hausse (4 977 → 10 060) au fil des navigations | code ; mesuré ; **hypothèse** : nœuds détachés | session longue | mémoire | P3 | délégation d'événements par vue, nettoyage à la sortie ; mesure de tas sur 50 navigations | mesure CDP | L06 |
| UX-23 | Stocks | Six onglets ; actions dispersées (suivi, préparation, imports) | observé 28-32 | achats | effort | P2 | file de travail + fiche ; préparation et imports déplacés vers Données | e2e parcours P-11 à P-14 | **résolu L05** : trois onglets (Situation, Produits à suivre, Fournisseurs) + Suivi ; fiche unique ; préparation et imports déplacés, anciennes URL préservées (P-11 à P-15 : `recette_m06_l05.mjs`) |
| UX-24 | Toutes | Un texte à contraste faible mesuré sur presque chaque page ; 21 dans la palette de commandes | mesuré | malvoyants | WCAG 1.4.3 | P2 | identifier l'encre `--muted` concernée ; ratio de 4,5:1 minimum | mesure automatique | L04 |
| UX-25 | Mode simple / expert | La bascule change libellés et colonnes sans dire ce qui change | observé 18 / 40 | tous | désorientation | P2 | message de changement ; même structure de page dans les deux modes | e2e | L02 |
| UX-26 | Compte | Pas de profil ni de changement de mot de passe (PASSWORD-RESET, M02) | code | tous | autonomie | P2 | page Paramètres > Profil. Le flux mot de passe dépend de M02 et n'est pas inventé côté interface | e2e + sécurité | L09 |

Défaut documentaire associé (L00) : `docs/module_05/TRANSMISSION_MODULE_06.md` §3 cite **L10-10** comme ouvert alors que `RAPPORT_L10_BIS.md` (§1, §6, §8) le déclare **résolu**. Selon ce rapport, la correction a été vérifiée par la recette navigateur 86/86 (L00 ne l'a pas rejouée). Le débordement de page de 22 px à 320 px mesuré en L00 (UX-11) touche Stocks et Modèles, mais l'élément en cause n'a pas été identifié. Il est suivi sous UX-11, sans rouvrir L10-10 (voir `AUDIT_UX_UI.md` §7).

## Statut après L01 (28/12/2026)

Corrections : commits `160de68` (P1) et `ae33200` (modules et tests), `a57609c` (échappement). Preuves
avant / après : `captures/l01/avant-*` et `apres-*` ; recette navigateur `tests/e2e/recette_m06_l01.mjs`
(4/19 avant, **19/19 après**) ; tests Node `tests/web/*.test.mjs` (42 cas) lancés par
`tests/unit/test_m06_web_modules.py` ; `tests/unit/test_m06_bands.py` (12).

| ID | Statut | Correction | Preuve |
|---|---|---|---|
| UX-01 | **résolu** | `src/serve/bands.py` publie l'état de la fourchette (disponible / partielle / indisponible, niveau nominal, couverture observée, effectif, horizon, étalonnage) ; `bands.js` n'affiche une bande que si elle existe, sinon un motif métier. Aucune borne fabriquée | `apres-ux01-fiche-serie.png`, `test_m06_bands.py`, `bands.test.mjs` |
| UX-02 | **résolu** (interface) | `capabilities.js` miroir de `ACTION_ROLES` (parité testée) ; export masqué avec motif pour le lecteur, téléchargement par `api.download` (plus de JSON brut) ; retrait de rôle = session close puis message à la reconnexion. Aucune politique serveur modifiée : le serveur reste l'autorité | `apres-ux02-*.png`, `test_client_capabilities_mirror_server_roles` |
| UX-03 | **résolu** | `format.js` : unités au singulier / pluriel, zéro ≠ absence, devise jamais supposée, quantité commandable jamais arrondie | `format.test.mjs` |
| UX-04 | **résolu** | un graphique par unité ; `breakdown` regroupé par unité (`by_unit`) ; classement des variations par unité, jamais global entre unités incompatibles | `apres-ux04-tableau-de-bord.png` |
| UX-07 | **résolu** | `errors.js` : titre, explication, conséquence, action, réessai, détail expert nettoyé ; vue d'erreur avec h1 | `apres-ux07-espace-en-echec.png`, `errors.test.mjs` |

Défauts trouvés en L01 :

| ID | Écran | Description | Preuve | Prio. | Statut |
|---|---|---|---|---|---|
| UX-27 | Stocks, fiche | `empty({ text: e.message })` insérait un message d'erreur brut comme HTML (CSP : aucune exécution possible) | `stocks.js:324` (code) | P2 | **résolu** `a57609c`, test de garde |
| UX-28 | Tableau de bord, Modèles | écouteur `job` sur `document` retiré seulement au prochain évènement : élément détaché retenu entre deux tâches | `dashboard.js:263-264`, `models.js:73-76` (code) | P3 | ouvert, démontage déterministe proposé (`ARCHITECTURE_FRONTEND_CIBLE.md` §3-4) |
| UX-29 | Toutes | ECharts (1 008 Kio) chargé même sans graphique (connexion) | `index.html:11` (mesuré) | P3 | ouvert, chargement différé préparé (§5) |

Le défaut documentaire L10-10 de `TRANSMISSION_MODULE_06.md` est rectifié (mention « résolu en L10-BIS »,
rectification documentaire du 28/12/2026, aucun résultat modifié).

## Résultats L02 (28/12/2026)

Commits `e5c4c34` (coque, navigation, vues), `e015041` (résumé), `04d2c2e` (tests). Preuves : `captures/l02/`,
`captures/l02/recette_m06_l02.json` (recette `tests/e2e/recette_m06_l02.mjs`, **102/102**), `tests/web/nav.test.mjs`.

| ID | Statut | Correction | Preuve |
|---|---|---|---|
| UX-08 | **résolu** | un seul nom, « Fiabilité des modèles », dans la navigation, la palette, le titre d'onglet et les deux modes | `nav.test.mjs`, recette (noms uniques, mêmes rubriques après bascule) |
| UX-09 | **résolu** | promotions et prix annoncés : Prévoir › Événements à venir (`events`) ; compléter un fichier : Données et modèles › Compléter un fichier (`fill`) ; anciennes ancres redirigées ; renvois depuis les anciennes pages | recette (anciens liens), `03`, `14b` |
| UX-14 | **résolu** | lien « Aller au contenu » (premier arrêt clavier), focus visible, aide des raccourcis en `kbd` (touche `?`) ; plus de badges numérotés dans la navigation | `02-lien-evitement.png`, `03-raccourcis.png` |
| UX-17 | **résolu** | fil d'Ariane organisation / espace / univers ; nom complet et organisation en info-bulle et dans le menu des espaces (recherche par nom ou organisation au-delà de 8) | `08-menu-espaces.png`, `09-organisation-b.png` |
| UX-19 | **résolu** | raccourcis 1 à 4 et aide générés depuis l'arborescence (`SHORTCUTS`) | `nav.test.mjs`, recette |
| UX-20 | **résolu** (dimension magasin) | contexte `store` dans l'URL, conservé en navigation, rechargement et retour ; remis à zéro au changement d'espace ou d'organisation ; avertissement sur les pages globales. Rayon et période : non pris en charge par le serveur, non proposés (D-M06-23) | `05`, `06`, `09`, recette V-ISO-02 |
| UX-25 | **résolu** | message à la bascule (« Mêmes pages et mêmes noms… ») ; mêmes rubriques dans les deux modes | recette |
| UX-28 | **résolu** (code), mesure partielle | écouteurs `job` et minuteries liés au signal de la vue, retirés au démontage. Mesure sur 15 allers-retours sans tâche en cours : écouteurs du document 5 → 5, tas 15,6 → 16,3 Mo après ramasse-miettes. L'état « tâche en cours » n'a pas été observé (aucun entraînement lancé en recette) | `recette_m06_l02.json` |
| UX-29 | ouvert | chargement différé d'ECharts laissé à son lot | — |

Défauts trouvés et corrigés pendant L02 :

| ID | Description | Statut |
|---|---|---|
| UX-30 | `app.js` : déclaration en double (`toggleSpaceMenu`), invisible à `node --check` (lecture CommonJS), fatale en module ES | **résolu** `e5c4c34` ; test `test_every_web_script_parses_as_an_es_module` |
| UX-31 | Navigation rapide A → B → A : le second routage (`popstate` après `hashchange`) annulait la lecture du résumé, la vue s'affichait « Pas encore de prévisions » pour un espace entraîné | **résolu** `e5c4c34` (D-M06-25) ; recette « réponse tardive » |
| UX-32 | Session close par un changement de rôle : des pages lues moins d'une minute avant restent affichées depuis le cache jusqu'à la prochaine lecture non mise en cache (comportement antérieur à L02) | ouvert, P3 : le serveur refuse toute lecture et action (401) ; purge à prévoir avec le lot sécurité de l'interface |

## Résultats L03 (28/12/2026)

Rapport : `RAPPORT_L03.md`. Preuves : `captures/l03/` (avant / après, recette), recettes
`tests/e2e/recette_m06_l03.mjs` (**45/45**), `recette_m06_l03_session.mjs` (**15/15**), `recette_m06_l03_ux28.mjs`
(**8/8**), mesures `perf_m06_l03.mjs` (`captures/l03/perf_avant.json`, `perf_apres.json`).

| ID | Statut | Correction | Preuve |
|---|---|---|---|
| UX-05 | **résolu** | Synthèse : aucun indicateur vide. Chiffre d'affaires sans prix → motif + « Compléter les prix » (droit d'écriture) ; montants par devise ; comparaison « an dernier » affichée seulement si elle existe ; graphique total jamais vide (une courbe par unité) | recette scénarios 6, 7, 8 ; `22-devises-modele-obsolete-1366.png` |
| UX-06 | **résolu** | « Écart moyen mesuré » toujours avec sa granularité (« par semaine », « jour par jour ») sur la Synthèse et dans la barre latérale ; un seul indicateur d'écart par écran | recette « écart moyen avec sa granularité » |
| UX-15 | **résolu** | connexion refaite avec le symbole Horizon ; thème choisi posé avant le premier rendu | recette « aucun flash » ; `apres/connexion-*.png` |
| UX-18 | **résolu** | âge et fraîcheur calculés par le serveur (`summary.freshness`, D-M06-34) ; « il y a N jours » et « période passée » lus dans la réponse | `test_web_api` (fraîcheur), recette scénario 9 (391 jours) |
| UX-28 | **résolu, mesuré avec une tâche réelle** | entraînement soumis (202) puis observé « running » avec le worker ; 6 allers-retours : écouteurs `job` Synthèse 0, Fiabilité 1 (celui de la vue affichée), écouteurs du document 6 → 6, tas 14,4 → 12,8 Mio | `captures/l03/ux28.json` |
| UX-29 | **résolu** | ECharts chargé à la demande (D-M06-32) : connexion 413 → 92 Kio, ECharts absent | `perf_*.json`, recette « ECharts non téléchargé » |
| UX-32 | **résolu** | cache servi seulement après confirmation de session ; 401 = purge et fermeture dans tous les onglets (D-M06-28) | `recette_m06_l03_session.mjs` 15/15 |

Défauts trouvés et corrigés pendant L03 :

| ID | Description | Statut |
|---|---|---|
| UX-33 | Barre des univers sous 400 px : « Données » coupé | **résolu** (D-M06-30), recette « quatre univers visibles à 320 » |
| UX-34 | Au-delà de 2 000 magasins, un magasin hors des 2 000 premiers était introuvable dans le sélecteur | **résolu** (D-M06-29), `test_web_api` (recherche), `test_api_ui` |
| UX-35 | Connexion : message serveur anglais (« Invalid email or password ») affiché tel quel | **résolu** côté client (message français), serveur inchangé |
| UX-36 | « impossible de afficher » (élision) dans les messages d'erreur | **résolu** `errors.js` |
| UX-37 | Variation nulle affichée « — 0,0 % », lisible comme une baisse | **résolu** : « stable » (`components.test.mjs`) |
| UX-38 | Thème clair : `--ink-4` à 4,44:1 sur le fond (sous 4,5:1) | **résolu** (#5c6e80, 4,85:1) |

Ouvert : orange de prévision en thème clair à 2,88:1 sur la surface (élément graphique, sous 3:1) — compensé par la
légende, le trait de séparation et le tableau équivalent ; à requalifier en L04 (accessibilité).

## L04 — accessibilité, responsive, finition (29/12/2026)

Mesure : `tests/e2e/a11y_m06_l04.mjs` (règles `a11y_rules.mjs`, arbre d'accessibilité du navigateur), instance QA isolée,
espace `recette-l10-supermarche-2` (données synthétiques, stocks compris). **Avant** = première exécution, mode rapide
(58 configurations) : **125 écarts bloquants**, 19 avertissements. **Après** = mode complet (170 configurations : 12 pages ×
11 largeurs, deux thèmes et deux modes, zoom 200 % et 400 %, connexion, dialogues) : **0 écart, 0 avertissement**.
Rapports : `captures/l04/audit_avant.json`, `audit_apres.json`.

| ID | Statut | Correction | Preuve (avant → après) |
|---|---|---|---|
| UX-11 | **résolu** | débordements à 320 px : collision de classes (`.var` du composant de variation appliqué aux priorités, UX-39), champ fichier et tableau « produits les plus difficiles » non bornés ; aucun `overflow:hidden` global | règle `debordement` : 2 → 0 (11 largeurs, zoom 400 %) |
| UX-12 | **résolu** | graphiques : `role="img"`, nom explicite et tableau équivalent sur les mêmes valeurs (D-M06-46) ; fenêtres nommées par leur titre, focus placé à l'ouverture (D-M06-45) ; éléments interactifs sans nom : aucun dans l'arbre d'accessibilité | `graphique-nom` 5 → 0, `graphique-alternative` 33 → 0, `nom-accessible` 0 ; dialogues membres, raccourcis, fiche série : focus dans la fenêtre KO → OK |
| UX-13 | **résolu** | résumés repliables et liens isolés ≥ 24 px, liens empilés de l'aperçu Stocks, exception d'espacement 2.5.8 appliquée telle quelle (D-M06-48) ; commandes principales 44 px sous 600 px | `cible` 39 → 0, `cible-mobile` 3 → 0 |
| UX-16 | **résolu** | rôle et organisation de la barre latérale, noms d'espace dans le menu : retour à la ligne au lieu de « … » ; espaces insécables entre valeur et unité ou « % » (D-M06-40) | `tronque` 19 → 0 ; « −18,5 % » jamais coupé |
| UX-24 | **résolu** | flèche de tri (1,67:1) et décompte des filtres (3,83:1) sans opacité ; orange de prévision 2,88 → 3,54:1 (D-M06-47) ; contraste mesuré en rendu réel (fonds composés, SVG, deux thèmes) | `contraste` 3 → 0 |

Défauts trouvés et corrigés pendant L04 :

| ID | Description | Statut |
|---|---|---|
| UX-39 | Priorités de la Synthèse de type « variation » : la classe `var` reprenait le style du composant de variation (`nowrap`), page de 343 px à 320 px | **résolu** (préfixe `is-`) |
| UX-40 | Espace sans données : Prévisions et Modèles sans titre de niveau 1 | **résolu** (h1), détecté par l'audit de l'espace vide |
| UX-41 | Fenêtres « membres », « raccourcis », fiche série : focus laissé sur la page à l'ouverture | **résolu** (D-M06-45) |
| UX-42 | 38 tableaux sans légende, 2 sans en-têtes (raccourcis, étapes) ; barres d'importance des variables sans valeur lisible | **résolu** (légendes, en-têtes, valeur relative en texte masqué) |
| UX-43 | Boutons principaux des cartes Stocks à 33 px sur mobile (règle L10-BIS plus spécifique) ; champ fichier débordant à 320 px | **résolu** |
| UX-44 | Alerte « prévisions au jour le jour » : conseil hebdomadaire donné même quand la période prévue est passée ; « fiez-vous à sa fourchette » sans fourchette | **résolu** (D-M06-42) |

Ouvert après L04 :

| ID | Description | Prio. | Lot proposé |
|---|---|---|---|
| UX-45 | Raccourcis à une touche (`1`-`4`, `/`, `?`, `t`, `h`) actifs sans moyen de les désactiver ni de les remapper (WCAG 2.1.4) ; ils sont déjà ignorés pendant une saisie et quand une fenêtre est ouverte | P3 | **résolu L05** : préférence persistante dans l'aide des raccourcis (D-M06-55) |

Défauts trouvés et corrigés pendant L05 (espace Approvisionner) :

| ID | Description | Statut |
|---|---|---|
| UX-46 | « Ce que le système ignore » : motifs comptés deux fois ; section absente quand rien ne manquait | **résolu** (dédoublonnage par code ; « Aucune information manquante signalée ») |
| UX-47 | Codes bruts affichés : statut de commande (`partiellement_recue`), mesure de stock (`final`), « unité : piece » ; code interne « (L08-B) » dans le résultat de simulation en mode simple | **résolu** (`motifs.js` ; note serveur réservée au mode expert ; contrôle ajouté à la recette) |
| UX-48 | Accords et formulations : « dans 0 jour », « 0 ligne(s) », « 0 références » ; délais multiples dits « observés » quelle que soit leur source ; « avant livraison » et « avant réception » pour la même situation | **résolu** |
| UX-49 | Projection : graduations décimales pour des pièces ; indicateur indisponible affiché 0 ; lecture experte débordante (valeurs JSON sans espace) | **résolu** (graduations entières, « indisponible — motif », retour à la ligne) |
| UX-50 | Fiche plein écran sans titre de niveau 1 ; textes masqués des cellules élargissant la page mobile ; champs du simulateur en erreur sans `aria-invalid` | **résolu** (audit étendu) |
| UX-51 | Historique répétant le même événement (une proposition par calcul du même jour) ; file mobile à quatre pastilles par ligne | **résolu** (regroupement « × n » ; une pastille, le reste annoncé) |
| UX-52 | Fiche lente à 1 000 références : 1,9 s par fiche, la route relisait toutes les ventes à chaque ouverture | **partiellement résolu** (cache des ventes récentes, D-M06-59) : fiche suivante médiane 436 ms, p95 543 ms ; première fiche à froid 1,6 s |

Ouvert après L05 : UX-52 (reste) ; formulaire de préparation avec des noms de champs techniques (`store_id`…, lot L08) ;
texte serveur concaténé « Stock actuel inconnu.; … ».

Aucun autre écart mesuré par l'audit. Non vérifié : un essai réel avec un lecteur d'écran (NVDA absent du poste,
procédure manuelle dans `MATRICE_ACCESSIBILITE.md` §5) ; l'audit ne juge ni la pertinence des textes alternatifs ni la
compréhension.

## L06 — analyses des ventes et consolidation L05 (31/12/2026)

| ID | Défaut | Statut après L06 |
|---|---|---|
| UX-21 | Tout le JavaScript des vues chargé au démarrage | **résolu** : vues chargées à leur première ouverture (D-M06-66). Au démarrage (Synthèse) : 17 modules, **76 Kio gzip**, contre 36 modules et 188 Kio avant ; cible ≤ 150 Kio ; ECharts absent (`captures/l06/perf_navigateur_l06.json`) |
| UX-22 | Nœuds DOM et écouteurs en hausse au fil des navigations | **résolu (mesuré)** : sur 50 navigations, après ramasse-miettes, tas +0,3 Mio, nœuds et écouteurs identiques entre la 10ᵉ et la 50ᵉ navigation |
| UX-52 | Fiche de stock lente à 1 000 références | **résolu pour la fiche suivante** (cache des tables d'inventaire indexé par l'empreinte du manifeste, D-M06-61) : médiane **289 ms**, p95 **369 ms** (436 et 543 avant) ; **première fiche 1 472 ms** (1 601 avant), car elle inclut la première lecture des tables : réserve |
| UX-53 | Colonne « Reçu » d'une commande toujours « inconnue », même avec une réception connue (champ du moteur `received_known` jamais exposé) | **résolu** (D-M06-62), test commandé 24 / reçu 10 / reste 14 |
| UX-54 | Graphique de rupture permanente : une courbe plate à 0 sans information | **résolu** : forme compacte (phrase et chronologie), tableau conservé, « Afficher la courbe » |
| UX-55 | Simulation sans référence nommée ; une amélioration partielle pouvait se lire comme une résolution | **résolu** : référence « sans nouvelle commande » et synthèse déterministe |
| UX-56 | « oui (B) », « jour(s) », « correction(s) », dates ISO en mode simple ; aide clavier affichée sur écran tactile ; file mobile trop haute | **résolu** |
| UX-57 | Analyses à 320 px : tableau de réconciliation (352 px) et sélecteur de niveau débordants ; liens « fiche stock · prévision » de 14 px de haut | **résolu** (audit complet 24/24, 0 constat) |
| UX-58 | Parts de la variation négatives ou supérieures à 100 % quand hausses et baisses se mêlent (exact, mais trompeur) | **résolu** : contributions en points de la référence, dont la somme égale la variation en % (D-M06-63) |
| UX-59 | Première ouverture des analyses à 10 000 références : 3,96 s (lecture et préparation de la version, une fois par version) | **ouvert, réserve** : analyses à chaud et filtres sous les cibles (≤ 159 ms et ≤ 63 ms) |

Toujours ouverts : texte serveur concaténé « Stock actuel inconnu.; … » ; formulaire de préparation avec des noms de
champs techniques (lot L08) ; essai avec un lecteur d'écran réel (NVDA absent du poste) ; UX-59.

## L07 — univers Prévoir et consolidation L06 (31/12/2026)

| ID | Défaut | Statut après L07 |
|---|---|---|
| FIN-01 | Analyses : une référence passée de 42 à « inconnu » comptée comme une baisse de 42 | **résolu** (contrat d'analyse 1.1) : hausses et baisses classées sur les seules références comparables ; nouvelles, absentes et non comparables publiées à part (`by_class`, somme = variation des totaux connus) ; 12 tests dont une propriété aléatoire |
| UX-59 | Première ouverture des analyses à 10 000 références | **partiellement résolu** : lecture typée `read_table` 6 248 → 4 799 ms (−23 %, même processus) ; analyse à froid 213 ms, pire filtre 129 ms, pic 908 Mio ; préchauffage écarté (il ferait tourner le cache entre espaces). Réserve maintenue |
| UX-60 | Lecteur M03 (`delta.read_sales_csv`, `to_numeric`) : 17 % des flottants longs relus à 1 ulp, contrairement à sa docstring | **constaté, non modifié** (moteur M03 hors périmètre) ; les analyses lisent la version par `read_table` (`float_precision="round_trip"`), équivalence testée |
| UX-61 | Badge « Prix fixé dans votre plan … pris en compte » : faux, un prix de plan n'est jamais lu (dernier prix connu prolongé, D-M04-21) | **résolu** : « Prix non utilisé » ; le plan n'accepte d'ailleurs que les promotions (`plannable`) |
| UX-62 | « Promotions prises en compte » dès que le modèle lit la colonne, même sans aucune promotion dans l'historique (aucun effet appris) | **résolu** (`promotions_learnable`) ; trouvé pendant la recette L07 |
| UX-63 | Avertissement « non évalué » seulement au-delà de J+7, alors que J+7 lui-même peut ne pas être qualifié (84 lignes < 200) | **résolu** : statut de chaque horizon lu dans le run, zone non évaluée dès l'origine, indicateur d'erreur marqué « indicatif » |
| UX-64 | Horizon 56 j : motif citant la fenêtre de 90 j sans le dire | **résolu** (« mesure à 90 jours : … ») |
| UX-65 | Fiche : « 80pièces », « 4 sept.. » ; promotions d'un jour invisibles sur le graphique (zone de largeur nulle) | **résolu** (relu sur captures) |

Ouverts : UX-59 (réserve) ; UX-60 (M03) ; simulation de promotion proposée par la fiche quand le modèle lit la colonne
mais qu'aucune promotion n'a été apprise (comportement M04 antérieur : le message `plan_used` reste exact, la fiche dit
« aucun effet n'a pu être appris ») ; abstention et modèle lisant réellement les promotions non observés sur un
entraînement réel (le moteur a retenu ETS sur le jeu L07) ; essai avec un lecteur d'écran réel.

## L08 — données, imports, qualité, historique (01/01/2027)

| ID | Défaut | Statut après L08 |
|---|---|---|
| UX-60 | Lecteur M03 : 17 % des flottants longs relus à 1 ulp ; sur un pur ajout, l'assistant proposait une décision (54 valeurs « changées ») au lieu d'un ajout | **résolu** (`b4afe56`, commit M03 distinct) : 3 tests échouaient sur l'ancien lecteur, 8/8 après ; suite `tests/module03` 1 019 réussis |
| UX-66 | Devise absente affichée « ¤ » ; unité absente passée sous silence | **résolu** (D-M06-79), capture 17 |
| UX-67 | « Horizon évalué » employé pour l'horizon d'entraînement ; horizons au-delà confondus avec une mesure insuffisante | **résolu** (D-M06-80), capture 19 |
| UX-68 | Évolution calculée sur une période précédente incomplète (historique faible, P6) | **résolu** (D-M06-81), captures 20-21 |
| UX-69 | Formulaire de préparation des stocks avec des noms de champs techniques (réserve L06) | **résolu** (D-M06-83), captures 11-12 |
| UX-70 | Ancienneté des ventes calculée à la date du navigateur dans la vue d'ensemble (« il y a 16 mois » contre « il y a 3 jours » dans la barre) | **résolu** avant livraison (date de référence du serveur) ; trouvé à la relecture des captures |
| UX-71 | Légende « Même période l'an dernier » désactivée à 2,15:1 (ECharts, opacité 50 %) | **résolu** (ink3 plein) ; défaut L07 révélé par l'audit L08 sur un espace ayant une comparaison annuelle |
| UX-73 | Logo compact de la coque à 23 px entre 1 024 et 1 080 px (hauteur minimale de 24 px appliquée seulement sous 1 023 px), trop près d'une cible voisine | **résolu** : même point de rupture que l'affichage (1 080 px) ; défaut L04 révélé par la CI de `8e5ab1a` (`ui-a11y`, 2 constats « cible »), lanceur CI rejoué en local : 24/24, 0 constat |
| UX-72 | Comparaison de versions : « ajoutés : ventes.csv · retirés : ventes.csv » pour un même nom au contenu différent | **résolu** (« nouveau contenu sous le même nom ») |

Ouverts : UX-59 (réserve, inchangé) ; catégories (D-M06-90, décision M03) ; essai avec un lecteur d'écran réel.

## L09 — compte, préférences, administration (01/01/2027)

| ID | Défaut | Statut après L09 |
|---|---|---|
| UX-26 | Pas de profil ni de changement de mot de passe | **partiellement résolu** : Mon compte (profil réel, préférences, changement authentifié M02, session, droits). Mot de passe oublié, réinitialisation par un administrateur, liste des sessions et modification du profil restent absents (M02, `DECISION_CAPACITES_ABSENTES_L09.md`) |
| UX-74 | Après un lien de la barre latérale, le focus retombe sur `body` (barre reconstruite) : la tabulation repart du haut du document | **résolu** : focus perdu → contenu principal (`#view`) ; défaut L02 révélé par le contrôle L09 de l'audit |
| UX-75 | Sur téléphone, une nouvelle page s'ouvre avec le défilement de la précédente (la fenêtre défile, pas `#view`) | **résolu** : défilement remis en haut au changement d'espace, de vue ou d'onglet ; défaut L04 révélé par l'audit complet (case sous la barre supérieure à 320 px) |
| UX-76 | `GET /api/spaces` : 3,9 s pour un compte voyant 1 110 espaces (`auth.accessible_spaces` relit chaque espace) | **résolu en L09-SEC** (SEC-D : 1 000 espaces 3 159 → 521 ms en HTTP, 1 connexion SQLite au lieu de 1 001 ; voir `RAPPORT_L09_SEC.md` §6). Historique L09 : **ouvert, réserve** (code M02, non modifié) ; l'administration ne relit plus cette liste |
| UX-77 | Onglet Espaces : relecture complète de `/api/spaces` à chaque affichage (4,7 s à 1 110 espaces) | **résolu** (liste de la coquille : 124 ms) |
| UX-78 | `/api/account` : espaces comptés en relisant chaque espace (4,5 s à 1 110 espaces) | **résolu** avant livraison (une requête SQL : 14 ms) |
| UX-79 | Import à 390 px (`l08/04-importer-mobile.png`) : tableau des tables défilant horizontalement, textes longs d'un bloc | **résolu** (L09-A B) : tableau empilé avec libellés, sections dépliables ; capture `l09/15` |
| UX-80 | Rapport L08 : P-14 décrit comme « historique » alors que P-14 est la saisie des relevés d'inventaire | **résolu** (correction documentaire, `RAPPORT_L08.md` §4) ; parcours fiche → relevé → retour vérifié (recette B19) |

Rappel : UX-60 résolu en L08 (`b4afe56`), rien de plus dans M03. UX-59 inchangé (réserve). Constats M02 hors registre UX : aucune limitation de débit sur `change-password` ; `workspaces/assign` répond 500 sans audit (`DECISION_CAPACITES_ABSENTES_L09.md` §3).

## L09-SEC — consolidation administrative et sécurité (01/01/2027)

| ID | Défaut | Statut |
|---|---|---|
| UX-76 | Liste des espaces lente (M02) | **résolu** (ci-dessus) |
| UX-81 | Paramètres : le sélecteur d'espace n'a pas de largeur maximale ; avec un nom long, page de 543 px à 390 px (et 542 px au zoom 400 %) | **résolu** (défaut L09 révélé par l'audit L09-SEC sur une organisation aux noms longs ; largeur bornée `.adm-org`) |
| UX-82 | Administration et Mon compte affichent le sélecteur de magasin et « Ventes connues jusqu'au … » : une action d'organisation peut sembler limitée au magasin | **résolu** (bandeau du périmètre réel, D-M06-105) |
| UX-83 | Liste d'invitations : historique accepté sans fin sur mobile, aucune recherche ni pagination | **résolu** (en attente d'abord, historique repliable, filtre, recherche, pagination serveur) |
| UX-84 | Après une révocation réussie, la ligne quitte la liste : le focus serait retombé sur `body` | **résolu avant livraison** (focus sur « En attente ») |
| UX-85 | Adresses des membres coupées à chaque caractère (colonne réduite à ~72 px à 768 px, 11 car./ligne à 1 366 px avec la note « dernier administrateur ») | **résolu** (finalisation L09-SEC, `1b4c633` : coupure aux points naturels, largeurs minimales, empilement jusqu'à 960 px ; `ux85_membres.mjs` avant 54/58, après 58/58) |

### Référentiel produits — registre L09-BIS (01/01/2027)

| ID | Défaut | Statut |
|---|---|---|
| UX-86 | P1 — Dépôt d'un référentiel de plus de 2 Mio (≈ 11 000 lignes) refusé en 413 par le middleware M02 (limite JSON), alors que le contrat annonce 64 Mio ; trouvé au palier 50 000 du banc | **résolu avant livraison** (D-M06-116 : le dépôt suit la limite des dépôts, plafond de 64 Mio en flux dans la route ; étapes JSON à 2 Mio ; test permanent) |
| UX-87 | P2 — Facette d'un niveau calculée avec son propre filtre : une fois une famille choisie, impossible d'en choisir une autre sans tout effacer ; trouvé par la mesure du filtre à 10 000 | **résolu avant livraison** (`query.listing`, test `test_facet_of_a_dimension_ignores_its_own_filter`, recette R05) |
| UX-88 | P2 — Une vue enregistrée par classification suivait le référentiel actif : après une nouvelle publication, ses regroupements changeaient en silence | **résolu avant livraison** (D-M06-117, test JS) |
| UX-89 | P3 — Le contrat des classifications annonçait un filtre des stocks par rayon ou famille non implémenté et citait un fichier de tests inexistant | **résolu** (contrat corrigé : filtre reporté, fichier de tests exact) |
| UX-90 | P2 — Référentiel à 320 px (zoom 400 %) : le groupe d'états (« Classification incomplète »…) ne passait pas à la ligne, page de 524 px ; trouvé par l'audit bloquant étendu au référentiel | **résolu avant livraison** (`.cat-tools .seg` passe à la ligne, champ de recherche borné) |
| UX-91 | P1 — Fiche produit jamais affichée : le routeur refermait tout tiroir après la sélection (exception réservée à la fiche de stock), à l'ouverture par clic, clavier ou adresse ; trouvé par la recette navigateur (R06, R07) | **résolu avant livraison** (`app.js` : exception étendue à `catalog` + `code` ; recette 16/16 ; la mesure « fiche » antérieure, non vérifiée, est invalidée et refaite) |
| UX-92 | P3 — Recherche dans le référentiel à 50 000 références : p95 396 ms dans la mesure stricte (280 ms dans une première mesure non stricte), objectif 300 ms ; atteint à 10 000 (164 ms) | **ouvert, réserve** (aucune optimisation dans ce lot ; piste : facettes recalculées à chaque recherche) |
| UX-93 | P3 — L'onglet « Importer » du référentiel était proposé au lecteur (page d'explication seulement, aucune action possible) | **résolu avant livraison** (onglet réservé aux rôles qui importent) |
| UX-94 | P3 — Contributions par classification : chaque valeur affichée deux fois, dans le graphique (« Laits · Laits ») et dans la phrase de synthèse (« Crèmerie (Crèmerie) ») ; « Non classé » exposé sous son code interne ; trouvé par la planche (captures 13, 14) | **résolu avant livraison** (même règle de nom que le tableau) |
| UX-95 | P3 — Fiche produit : unité brute « 323 piece » au lieu de « 323 pièces » ; trouvé par la planche (capture 10) | **résolu avant livraison** (`format.unitLabel`) |
| UX-96 | P2 — Depuis la fiche produit, le lien « Stock » ouvrait la page de stock mais laissait la fiche produit ouverte par-dessus ; trouvé par la planche (capture 16) | **résolu avant livraison** (fiche refermée à tout changement de page, sans réécrire l'adresse ; recette R15) |
| UX-97 | P3 — Historique du référentiel vu par un lecteur : la mention « export réservé » répétée sur chaque ligne ; trouvé par la planche (capture 19) | **résolu avant livraison** (mention unique sous le titre) |
| UX-98 | P3 — Publication d'un référentiel identique à la version active : `version` rendu comme identifiant nu, alors que « publié » et « réactivé » rendent l'entrée de version ; trouvé en rejouant la recette HTTP | **résolu avant livraison** (même forme pour les trois statuts, test) |
| UX-59 | Première ouverture des analyses à 10 000 références | **ouvert, réserve** : les classifications ajoutent 247 ms à froid (analyse par famille, 10 000 réf.) ; le coût dominant reste la lecture de la version des ventes |

### Sécurité (M02) — registre L09-SEC

| ID | Défaut | Statut |
|---|---|---|
| SEC-L09-A | `POST /api/security/workspaces/{slug}/assign` : rattachement appliqué puis 500 sans audit | **résolu** (SEC-A, test de reproduction permanent) |
| SEC-L09-B | `change-password` sans limitation des échecs | **résolu** (SEC-B) |
| SEC-L09-C | Invitation impossible à révoquer (72 h de validité sans recours) | **résolu** (SEC-C) |
| SEC-L09-D | `change_membership` et `create_invitation` vérifiaient le rôle de l'auteur avant la transaction d'écriture | **résolu** (`1e97f7f` : droit revérifié dans la transaction ; caractérisation 20 échecs avant, 22/22 après) |
| SEC-L09-E | Audit écrit après validation pour les écritures M02 (invitation, rôle, retrait, organisation, désactivation, acceptation, mot de passe) | **résolu** (`1e97f7f` : audit dans la même transaction, 503 si impossible ; inventaire `INVENTAIRE_ECRITURES_M02.md` ; connexion / déconnexion et trace de route restent après coup, documentées) |

### M06-L10 (01/01/2027)

| ID | Défaut | Statut |
|---|---|---|
| UX-92 | (suite) Recherche dans le référentiel à 50 000 références | **résolu en L10** (protocole gelé `ac9f5a3`, addendum `60d2f24`) : le filtre de recherche était recalculé pour la liste et pour chaque facette ; masques calculés une fois (`query._masks`), équivalence exacte vérifiée (test génératif + 10 requêtes affichées identiques avant/après). p95 dans la page 293-331 → 183-191 ms ; par sondage 343 → 179-180 ms (`RESULTATS_PERFORMANCE_L10.md`) |
| UX-99 | **P1** — Page figée sur un squelette après des navigations rapides : un module de vue chargé à la demande arrivait après le départ de l'utilisateur et écrivait dans `#view` par-dessus la page affichée (puis `dashboard.js` levait une erreur) ; trouvé par la mesure du tas L10 | **résolu en L10** (`lazyView` ne rend plus une vue quittée ; garde dans la synthèse ; contrôle E1 de `recette_m06_l10.mjs`) |
| UX-100 | P3 — Cache des lectures de l'interface : entrées expirées jamais retirées (une entrée par fiche ou URL consultée, toute la session) | **résolu en L10** (expirées purgées, 120 entrées au plus) |
| UX-101 | P2 — Tas JS après navigations : +61 % après 50 et +69 % après 100 navigations (référence après un tour des six vues, synthèse identique à chaque point, 505 nœuds), au-delà de ± 10 % (V-PERF-01c) ; croissance qui ralentit (+0,03 Mio par 10 navigations à la fin). **Cause établie** (`heap_diag_m06_l10.mjs`, deux instantanés du tas) : sur +2,33 Mio, +1,99 Mio de code machine de V8 (`InstructionStream`, `FeedbackVector` : fonctions optimisées à chaud) ; objets, fermetures, tableaux et chaînes de l'application : ≈ +0,06 Mio. Hypothèse du cache des lectures **rejetée** (tas inchangé après expiration) | **ouvert** : V-PERF-01c reste non tenu tel que défini (tas total, aucun seuil modifié). Proposition soumise au propriétaire : mesurer la référence après préchauffage du moteur JS ou exclure le code compilé (changement de protocole, non appliqué) |
| UX-102 | P2 — Fiche série : le total de la période (et celui d'un scénario) comptait un jour de prévision inconnu pour 0 (`r.y \|\| 0`) ; trouvé par la revue des graphiques L10-G | **résolu en L10** (`fc_logic.sumKnown` : un jour inconnu rend le total inconnu, test JS) |
| UX-103 | P3 — Comparaison des méthodes : une erreur de validation absente était dessinée comme une barre de largeur nulle (lisible comme « erreur nulle ») | **résolu en L10** (aucune barre si la mesure manque ; « — » inchangé) |
| UX-104 | P2 — « Produits à suivre » à 50 000 références : page prête p95 479 ms (> 400 ms, V-PERF-01a), file pourtant vide ; introduit par L10-F (facettes de classification) : correspondances code → valeur reconstruites à chaque appel (5 dimensions × 50 000 références) puis `Series.map(dict)` | **résolu en L10** : correspondances en cache par (espace, version, empreinte) et accès direct au dictionnaire ; `facets=1` 243 → 59 ms (p50) ; page prête p95 479 → 113 ms ; test `test_cached_maps_follow_new_version_without_invalidation` |
| UX-105 | P3 — Vos données › Historique et Calendrier : une lecture impossible (serveur injoignable) s'affichait en gris, en information, sans être annoncée ni dire quoi faire ; trouvé par le contrôle J2 durci (le premier J2 passait sur une page servie par le cache de 60 s : contrôle sans portée, corrigé) | **résolu en L10** (`errorCard` : annoncée, explication, « Que faire ? » ; J2 attend l'expiration du cache) |
| UX-106 | P2 — Import du référentiel : « Envoi : 100 % » restait affiché pendant la lecture par le serveur (≈ 5 s à 50 000 références) ; un second dépôt pendant l'envoi lançait un second envoi ; vérification, changement d'intention et publication sans état d'attente | **résolu en L10** (un envoi à la fois, pourcentage réservé aux octets envoyés, états d'attente textuels sans pourcentage, boutons désactivés ; côté serveur, un même aperçu publié deux fois ne crée qu'une version : `test_same_preview_published_twice_creates_one_version` ; contrôles H1-H2 de `recette_m06_l10.mjs`) |
| UX-107 | P2 — V-ROLE-01 : actions d'écriture affichées au lecteur dans des états vides ou des en-têtes : « Importer les données » (Prévisions sans ventes), « Importer » et « Préparer les prévisions » (Fiabilité), « Importer le référentiel produits » (Analyses sans classification) ; le serveur refusait l'action (403), mais le bouton était proposé. Trouvé par les parcours personas (lecteur, entreprises D et H) | **résolu en L10** (boutons conditionnés par `c.can.write` / `c.can.train`, phrase « Un analyste ou un administrateur… Votre rôle permet la consultation. » ; aucune protection serveur modifiée) |
| UX-108 | P3 — Prévisions sans référentiel produits : la barre de filtres par classification disparaissait sans explication (impasse muette, persona analyste sur B, E, F) | **résolu en L10** (phrase explicative ; test `class_filter.test.mjs`) |
| UX-109 | P3 — Troncatures observées sur captures L10 : listes déroulantes de filtres à 390 px (« Tous les fournisseu… », « Département ou univ… ») ; explication de la carte « Chiffre d'affaires » des Analyses coupée par des points de suspension ; même quantité affichée 79,75 kg (Synthèse) et 79,8 kg (Prévisions) | **ouvert** (non bloquant ; la liste native montre la valeur complète à l'ouverture) |
| UX-110 | P2 — Synthèse des Analyses : la mention « sans cause établie », exigée par le contrat §13, avait disparu de la phrase des hausses et baisses en M06-L07 (recette L06 non rejouée depuis) ; lecture causale possible | **résolu en L10** (phrase « …, à périmètre comparable, sans cause établie. », contrat §13 précisé ; `sales_analysis.test.mjs`, recette `recette_m06_l06.mjs` B-02) |
| UX-111 | P2 — Régression UX-14 introduite par UX-74 (L09) : au chargement de la page, le focus était donné au contenu principal ; la première tabulation sautait « Aller au contenu » et toute la navigation | **résolu en L10** (UX-74 limité aux navigations internes ; recette `recette_m06_l02.mjs` UX-14 ; recette L09-SEC C7 ouvre l'onglet Espaces par l'adresse interne, comme un clic, et vérifie toujours que le retour arrière ne perd pas le focus) |
| UX-112 | P2 — Lectures en échec masquées (L10-J) : « Historique et versions » montrait une note grise pour les versions et « Aucune session d'import » / « Aucun lot de stock publié » quand la lecture échouait ; « Fiabilité des modèles » affichait « Pas encore de prévisions » si la lecture des performances échouait alors qu'un modèle existe | **résolu en L10** (cartes d'erreur `role=alert` ; recette `recette_m06_l10.mjs` J2 durci et J2b) |
| UX-113 | P2 — Synthèse, espace en plusieurs devises : la carte « Chiffre d'affaires prévu » affichait « 66 € » puis « non calculable » sans nommer la devise de la seconde ligne (devise inconnue) ; l'en-tête « Prévision » du tableau du total avait perdu en M06-L03 la précision « ce n'est pas la médiane de la fourchette » (révélé par la recette M04-L10 rejouée, V-NR-03) | **résolu en L10** (« devise non précisée : non calculable », titre d'en-tête rétabli ; `browser_recette_m04_l10.mjs` 35/35) |
| UX-114 | P3 — Import, étape « Vérification » : la raison d'une correspondance reprise de la mémoire cite la date au format ISO (« … dans cet espace le 2027-01-01 ») au lieu du format français des autres dates | **ouvert** (texte produit par le moteur de correspondance `src/ingestion/mapping.py`, en lecture seule pour M06 ; à traiter par une reformulation côté interface ou au module suivant) |

### M06-L10-BIS (01/01/2027)

Audit visuel : `AUDIT_VISUEL_L10_BIS.md`. Mémoire : `PROTOCOLE_MEMOIRE_L10_BIS.md` (gelé `c357321` avant mesure),
`RESULTATS_MEMOIRE_L10_BIS.json`. Grands volumes : `ETUDE_UX59_L10_BIS.md`.

| ID | Défaut | Statut |
|---|---|---|
| UX-59 | (suite) Première ouverture des analyses à grand volume | **ouvert, réserve** : décomposition mesurée (lecture CSV ≈ 77-80 %, préparation ≈ 18-21 %) à 1 000 et 5 000 références ; 10 000 non remesuré (garde-fou mémoire, non contourné) ; lecture en catégories −5 % à équivalence exacte, non retenue ; cache dérivé persistant proposé en lot séparé |
| UX-101 | (suite) Tas JS en navigation prolongée | **ouvert, réserve conservée** (règle §7.3 du protocole) : 3 exécutions de 500 navigations valides, G = +4,66 / +4,58 / +6,05 % (C1 atteint, médiane 4,66 %) ; nœuds 1 732 et écouteurs 53 constants (C2, C4) ; temps de navigation stable (C6) ; 1 000 navigations : 8,45 Mio à 500, 8,68 Mio à 1 000. C3 **non atteint tel qu'écrit** : 2 documents à chaque point, constants, dont la page de connexion conservée par le cache arrière/avant du navigateur (1 document quand ce cache est désactivé, même sans code applicatif ; `mem_docs_probe_m06_l10_bis.mjs`) — seuil non modifié. Croissance 100→500 : code compilé +0,50 Mio, natif +0,37 Mio (tampon réseau de l'outil de mesure, tampons bornés du navigateur, UX-117) ; objets, fermetures, chaînes, tableaux de l'application : 0. V-PERF-01c rejoué sans changement : +61,7 % à 50, +70,8 % à 100 navigations, **non atteint** |
| UX-109 | Troncatures et arrondis incohérents | **résolu en L10-BIS** : règle unique des quantités prévues (entier ≥ 100, sinon une décimale ; 79,8 kg partout), CA « Non estimé : aucun prix de vente dans les données importées. » sans troncature, listes de filtres pleine largeur sous 600 px ; aucun chiffre source modifié |
| UX-114 | Date ISO dans la raison d'une correspondance | **résolu en L10-BIS côté interface** (`isoDatesFr` : date française dans un `<time datetime>`) ; texte du moteur `mapping.py` inchangé |
| UX-115 | P2 — Bandeau complet « Recommandations périmées » (trois lignes, dates, repliables) répété en tête de Suivi, Fournisseurs et Données de stock | **résolu en L10-BIS** (`e41fc87`) : une ligne et « Détail et limites » hors « Situation » ; bandeau complet inchangé sur « Situation des stocks » (contrôle `[data-known-after]` de la recette M05-L10 intact) |
| UX-116 | P3 — « Produits à suivre » : filtres encore sur plusieurs lignes quand la classification est active | **résolu en L11** : les 11 filtres secondaires ne sont plus en vrac ; deux groupes légendés (`fieldset` « Suivi », « Référentiel produits ») en grille régulière (colonnes de même largeur, `minmax(min(100%, 210px), 1fr)`) ; plusieurs lignes restent nécessaires à 1366 px (11 filtres), mais alignées ; vérifié à 1366 clair et 320 sombre (aucun débordement, largeur 320) |
| UX-117 | P3 — Objets `blink::MediaQuery` retenus par le moteur de style du document (+200 en 400 navigations, ≈ 27 Kio), corrélés aux champs texte affichés ; non reproduits par `matchMedia` ni par la création isolée d'un champ | **accepté sous réserve en L11 (non applicatif)** : croissance mesurée linéaire, sans plafond (35 → 514 objets en 240 allers-retours Produits à suivre ↔ Prévisions, ≈ 2 par aller-retour) ; identique avec `matchMedia` mémorisé côté outil (cause JS écartée) ; bisection par vue puis par sous-arbre : le HTML statique de la file reproduit seul, jusqu'à l'élément `<table>` ; sur `about:blank`, sans CSS ni JS d'Horizon, chaque `<table>` avec `<thead>` rendu retient 1 objet (table sans `thead`, `display: table`, champ texte : 0), libérés au changement de document (`tests/e2e/probe_ux117_mediaquery.mjs`, Edge 159.0.4402.78). Comportement du moteur, pas une accumulation de l'application ; ≈ 135 octets par tableau affiché. Aucune réécriture ; réserve : un seul moteur mesuré |
| UX-118 | P2 — Cache des descriptions du référentiel (`catalog_label.js`) : entrées expirées jamais retirées, taille non bornée (une entrée par référence vue, tous espaces) ; trouvé par le diagnostic C5 (codes produits de l'espace quitté retenus après 65 s) | **résolu en L10-BIS** (`f3a0e9d`, `label_cache.js` : purge à chaque usage, 2 000 entrées au plus ; 4 tests) ; diagnostic après : 0 chaîne de produit de l'espace quitté (avant : 15) |
| UX-119 | P1 — File « Produits à suivre » : 4 lignes visibles à 1366 × 900, statuts empilés, description débordant sur la colonne Magasin | **résolu en L10-BIS** (`7fee929`) : 8 lignes de 60 px, situation principale + « +N », aucun débordement de 1024 à 1920 px |
| UX-120 | P2 — Synthèse : faits sur deux lignes, « produits » confondus avec les références magasin × produit, graphique sous la ligne de flottaison à 1366 × 768 | **résolu en L10-BIS** (`a290308`) |
| UX-121 | P1 — Fiche de stock : recommandation périmée lue après un niveau A mis en avant ; quantité historique lisible comme exécutable | **résolu en L10-BIS** (`5641a33`) : état de décision en tête, quantité non utilisable barrée, « Niveau au moment du calcul » ; aucun moteur modifié |
| UX-122 | P2 — Analyses : conclusion après les indicateurs, indicateurs indisponibles en cartes, notes entre filtres et résultats | **résolu en L10-BIS** (`4af52e7`) |
| UX-123 | P2 — Prévisions sur mobile : quatre listes de classification toujours ouvertes avant les résultats | **résolu en L10-BIS** : panneau « Classification » repliable, nombre de filtres actifs |
| UX-124 | P3 — Séparateur de milliers (espace fine U+202F) invisible dans certaines polices | **résolu en L10-BIS** (`4af52e7`) : espace insécable U+00A0 |
| UX-125 | P3 — Session expirée pendant le rendu d'une vue (401) : erreur journalisée dans la console en plus de l'écran de connexion (révélé par `browser_recette_m05_l10.mjs` rejouée, graine 60601) | **résolu en L10-BIS** : un 401 pendant le rendu est laissé au mécanisme « session perdue » ; recette 86/86 |
| UX-126 | P2 — Régression L10-BIS (lot B) : blocs mobiles de « Produits à suivre », un code magasin sans espace ne se coupait pas ; page plus large que l'écran à 320 et 375 px (révélé par la même recette, données extrêmes) | **résolu en L10-BIS** (coupure autorisée, ligne repliable) ; recette 86/86 |
| UX-127 | P2 — Régression L10-BIS (lot F, filtres pleine largeur) : « Produits à suivre » avec un filtre de classification actif, à 320 px, la boîte « Plus de filtres » prend la largeur de sa plus longue option (306 px pour 288 disponibles) ; page de 322 px (audit ui-a11y complet, règle `debordement`) | **résolu en L10-BIS** : `.wq-more-box { min-width: 0 }` ; page de 320 px mesurée |
| UX-128 | P3 — Référentiel à 390 px : code produit court (« 007 ») = bouton de 23 × 24 px trop près d'une autre cible (audit ui-a11y complet, règle `cible`) ; vue inchangée depuis `2e3b575`, écart révélé par les données de la graine de recette | **résolu en L10-BIS** : `button.cat-code { min-width: 24px }` ; 24 × 24 mesuré |
| UX-129 | P1 — Revue visuelle L10-BIS (captures 12 et 14) : la file « Produits à suivre » affichait la proposition d'un jeu périmé (« YAOURT 138 pièces — À vérifier ») comme actuelle alors que la fiche la barrait ; l'export CSV remplissait la colonne de quantité ligne par ligne, l'état « JEU PÉRIMÉ » n'étant qu'en pied de fichier. Cause : `inventory/items` ne publiait pas l'état du jeu | **résolu en L11** : `items` publie `stale` (même `R.staleness` que la fiche et le résumé) ; file : quantité barrée + « calcul périmé / historique », décision « Recalcul nécessaire / Consultation seule » (tableau et blocs mobiles) ; export : en-tête de quantité daté « non utilisable » et colonne « État du jeu » sur chaque ligne, positions historiques conservées ; valeur historique conservée. Tests `test_m06_l11_stale_surfaces.py` (3), `stock_queue.test.mjs` |
| UX-130 | P2 — Fiches de stock et de prévision titrées par le code seul (« YAOURT », « CAFE-MOULU-250 ») même quand le référentiel ou le fichier de ventes fournit un libellé ; magasin toujours en code | **résolu en L11** : `identity()` (`catalog_logic.js`, test) : titre = libellé du référentiel, sinon nom du produit de `labels.json`, sinon code ; code exact conservé sous le titre (sélection en un clic) ; magasin nommé seulement par `labels.json` (fichier de magasins assemblé par M03), « Nom (CODE) » si le nom est partagé ; `src/workspace/display_labels.py` (lecture seule, 3 tests). Limite constatée : une colonne « nom du magasin » DANS le fichier de ventes n'alimente pas `labels.json` (M03 ne lit les libellés que dans les fichiers de référence) — non modifié, à décider dans M03 |
| UX-131 | P2 — Graphique de projection : « Ventes perdues projetées » répété dans chaque zone, libellés Décision / rupture superposés, jours fermés presque invisibles | **résolu en L11** : texte d'une zone affiché seulement si elle est unique (la légende nomme les zones), ligne de rupture nommée « 1re rupture · date », fusionnée avec « Décision » quand elles tombent le même jour, jours fermés en gris à bord tireté + pastille de légende « Jour fermé (déclaré) » ; jours exacts, tableau équivalent et clavier inchangés, aucun calcul M05 touché ; captures clair / sombre 1366×900 examinées |
| UX-132 | P2 — Mobile : les filtres secondaires des Prévisions (produit, méthode, variation, unité, devise, type de ventes) occupent l'écran avant le premier résultat ; « Plus de filtres » de la file ne dit pas combien de restrictions sont repliées | **résolu en L11** : à ≤ 640 px, filtres secondaires des Prévisions repliés derrière « Filtres », ouverts d'office et comptés « (n actifs) » dès qu'une restriction est posée (jamais masquée en silence) ; résumé du périmètre (`#f-sum`) et « Effacer » toujours visibles ; état porté par l'URL (inchangé) ; file : « Plus de filtres (n actifs) » ; indication J / K déjà masquée sur écran tactile (`hover: none`, `pointer: coarse`), conservée avec un clavier ; vérifié en navigateur 390 et 1366 (aucun débordement) |
| UX-133 | P1 — Analyses en CA : un groupe (famille, produit, magasin) ou un périmètre dont TOUTES les ventes sont sans prix était publié à 0,00 € « partiel », avec une variation « calculée » de 0 % (trouvé par le contrôle manuel du scénario chiffré : famille « Tomates ») | **résolu en L11** : `src/analytics/sales.py` — `_total` et `breakdown` : sans aucune vente valorisée, CA inconnu (`null`, statut « inconnu », `priced_share` 0), référence idem, variation « non calculable (prix inconnu) » (`prix_inconnu`) ; le reste du périmètre reste connu et « partiel ». Test d'abord en échec : `tests/unit/test_m06_l11_revenue_unpriced.py` (2 tests), JS `variationText` ; contrôle manuel `tests/e2e/controle_ca_m06_l11.py` 22/22 |

### M06-L11 (02/01/2027)

Décisions de statut prises dans le cadre fixé par la mission L11 (§4 et §5). Matrice finale : `MATRICE_CLOTURE_UX.md`.

| ID | Défaut | Statut |
|---|---|---|
| UX-59 | (suite) Première ouverture des analyses à grand volume | **reporté au module 03** (lot séparé, non ouvert) : proposition de cache dérivé persistant par version, invalidation et mesures à faire dans `NOTE_OPTIMISATION_M03_UX59.md` ; aucun gain annoncé, aucune ingestion modifiée en L11 |
| UX-101 | (suite) Tas JS en navigation prolongée ; second document retenu par le cache arrière / avant | **accepté sous réserve (non bloquant)** : vérifications de session exigées par la mission faites sur le SHA de L11 (`recette_m06_l11_session.mjs` 11/11 : session révoquée côté serveur → écran de connexion, ancien formulaire refusé, page restaurée par le cache arrière / avant après déconnexion puis purgée, aucune donnée protégée relue ; `recette_m06_l03_session.mjs` 16/16) ; cache arrière / avant non désactivé ; V-PERF-01c et C3 restent **non tenus tels qu'écrits**, seuils inchangés |
| UX-134 | P2 — Régression L11 (UX-131) : le libellé « 1re rupture · date » du graphique de projection prenait la couleur d'état critique (4,37:1 < 4,5:1 en thème clair, 11 px) ; trouvé par l'audit ui-a11y complet (5 pages de stock, 1366 clair) | **résolu en L11** : texte du libellé en encre principale (règle des graphiques : le texte garde les encres de texte, la ligne en pointillés porte la couleur critique) ; contrôlé par l'audit complet rejoué sur le SHA final. Même audit : « Chargement en cours… » à 1,00:1 (Administration › Paramètres, 1440) **qualifié non-défaut** : mesure prise pendant le fondu d'entrée de 180 ms de l'indicateur (opacité multipliée) ; au repos, opacité 1, encre `rgb(21,38,58)` sur blanc (≈ 15:1) ; audit non modifié |
| UX-135 | P3 — Suite d'UX-133, trouvée par le scénario dirigeant (étape 3) : la ligne « Tomates » (aucune vente valorisée) affichait « non disponible » puis un badge « partiel », lisible comme un montant partiel ; la définition « Partiel » de la méthode ne citait pas les ventes sans prix | **résolu en L11** : badge « partiel » du tableau seulement quand une valeur est publiée (le champ `partial` de l'API et de l'export, « information incomplète », est inchangé et reste testé) ; définition complétée (ventes sans prix ; ligne sans aucun prix : « non disponible », jamais 0) ; vérifié sur capture 1366 sombre. Même scénario : le contrôle manuel nommait « juin 2025 » la période du 31/05 au 30/06 (libellé de l'outil, pas de l'application) ; contrôle corrigé et étendu, 27/27, juin 2025 (01/06-30/06) = 35 368,94 € = page (35 369 €) |
| UX-136 | P2 — Régression L11 (UX-130) : fiche prévisionnelle à 320 px, avec un titre commercial ou un code long, le bouton « Fermer » de l'en-tête était comprimé à 23 × 32 px (cible < 24 px) ; trouvé par le job CI `ui-a11y` (Linux, polices plus larges) sur `1e26e41`, non vu par l'audit local (Windows) | **résolu en L11** : le bouton d'icône de l'en-tête ne se rétrécit plus (`flex: none`), le titre revient à la ligne (`min-width: 0`, `overflow-wrap: anywhere`) ; reproduit en local avec un titre long (20,4 px avant, 32 × 32 après, page de 320 px) ; contrôlé par l'audit complet et la CI sur le SHA final. Même exécution CI : lint bloquant en échec sur `tests/validation/matrice_cloture_ux_m06.py` (guillemets imbriqués dans une f-string, refusés par Python 3.11, acceptés par 3.14 en local) ; corrigé, 102 fichiers Python modifiés depuis `e77fe93` vérifiés pour le même motif |
| UX-137 | P2 — Régression L10-BIS (UX-121, `5641a33`) : la fiche de stock d'une référence sans proposition (niveau B ou C) affichait l'indicateur « Quantité proposée : aucune » ; la règle M05 / M06-L05 « aucune quantité proposée en C » (recette `recette_m06_l05.mjs`, P-15, S-10, S-12, S-14, S-16) échouait ; la recette L05 n'avait pas été rejouée après L10-BIS ; trouvée par la recette globale rejouée en L11 sur `6c75320` (23/27 fixtures) | **résolu en L11** : sans proposition, l'indicateur s'intitule « Quantité » et vaut « aucune proposée » ; « Quantité proposée » reste réservé à une proposition A utilisable, barrée si le jeu n'est pas utilisable ; assertion de la recette inchangée ; `recette_m06_l05.mjs` 77/77 (réel 50/50, fixtures 27/27) |
| UX-138 | P2 — Fiche d'une référence dans l'onglet Produits des stocks (`#stk-detail`), proposition périmée, 320 px : le bouton « Recalculer depuis la situation des stocks » restait sur une ligne (287 px) et la page mesurait 347 px ; la règle L10-BIS (L10-10) de passage à la ligne des boutons ne couvrait que `#stk-body .card` et `#stk-item` ; révélé en L11 par l'audit automatique sur `8d9d308` (48/49), les recettes de la chaîne ayant rendu périmées les propositions de l'espace audité | **résolu en L11** : règle étendue à `#stk-detail` (texte à la ligne, hauteur libre), avec sa règle jumelle des 44 px au doigt des commandes principales sous 600 px (oubliée au premier essai, `7888ae2` : audit 48/49, « Simuler » et « Enregistrer une correction » à 33 px, corrigée ensuite) ; mesures : 320 px, page 320 px, commandes principales 44 px ; 1366 px, boutons 33 px ; audit rejoué (voir `RAPPORT_L11.md`) |
| UX-139 | P3 — Régression L10-BIS (lot D, `4af52e7`) : la mention de version des classifications des analyses disait « référentiel publié le … » au lieu de « référentiel produits publié le … » (ambiguïté avec le jeu de ventes publié) ; la recette `recette_m06_l09_bis.mjs` R09 échouait, non rejouée après L10-BIS ; trouvée par la recette globale L11 sur `8d9d308` | **résolu en L11** : « classifications du référentiel produits publié le … » ; la règle « une reclassification ne crée aucune variation » reste dans « Méthode et définitions » ; assertion inchangée |
