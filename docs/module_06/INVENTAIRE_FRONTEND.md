# M06-L00 — Inventaire du frontend existant

Base auditée : `main` au SHA `e77fe93` (worktree `feature/module-06-ux-ui`). Le code de production n'a pas été modifié pendant L00.
Légende des preuves : **code** = lu dans le dépôt ; **observé** = vu sur l'instance QA isolée (captures `captures/avant/NN-*.png`) ; **mesuré** = valeur produite par `tests/e2e/audit_ux_m06_l00.mjs` (`captures/avant/mesures_ux.json`).

## 1. Socle technique

| Élément | Emplacement | Constat |
|---|---|---|
| Page unique | `src/web/index.html` (21 lignes) | aucun script en ligne. La CSP `script-src 'self'` est respectée (`src/security/middleware.py:261`) |
| Styles | `src/web/assets/app.css` (585 lignes, 34,6 Ko) | jetons CSS (`--accent #1b64be`, `--good/--warning/--serious/--critical`, `--r 10px`, `--sidebar 248px`, `--topbar 60px`, police `system-ui`). Gère `prefers-color-scheme`, `prefers-reduced-motion` et `:focus-visible` |
| Démarrage, connexion | `assets/js/boot.js` (118 lignes) | formulaire `#auth-form`, jeton CSRF, puis import de `app.js` |
| Routage et coque | `assets/js/app.js` (592 lignes) | ancre `#/<espace>/<vue>?params`. `VIEWS` (l. 17-23) : `dashboard` (1), `forecasts` (2), `data` (3), `models` (4, « Fiabilité » en mode simple), `stocks` (5). Palette Ctrl+K (l. 558), raccourcis (l. 435), horizon global 7/14/28 j (touche H), thème (T), bascule Simple/Expert |
| Client API | `assets/js/api.js` (254 lignes) | `fetch` avec CSRF. Cache `Map` en mémoire, vidé à chaque écriture |
| Composants | `assets/js/ui.js` (393 lignes) | `esc`, `icon`, `openModal`, tiroirs, badges, formats |
| Graphiques | `assets/js/charts.js` (273 lignes) + `vendor/echarts.min.js` (1,03 Mo) | ECharts chargé sur **toutes** les pages, y compris celles sans graphique |
| Sécurité côté interface | `assets/js/security.js` (156 lignes) | membres, invitation (modale), espaces |
| Thème | `assets/js/theme.js` (6 lignes) | appliqué avant le rendu |
| Total | 5 994 lignes HTML/CSS/JS hors bibliothèque tierce | environ 435 Ko non minifiés |

Indicateurs de dette (comptés dans le code) :
- environ 135 `addEventListener` pour 2 `removeEventListener` ;
- 109 `innerHTML` ;
- 277 attributs `style=` en ligne (autorisés par `style-src-attr 'unsafe-inline'`).

Aucune étape de build, aucun test unitaire de l'interface. Les tests de bout en bout sont dans `tests/e2e/` (recettes navigateur M05).

## 2. Vues, onglets, dialogues

| # | Écran | Code | Objectif | Utilisateur | État | Remarques |
|---|---|---|---|---|---|---|
| 1 | Connexion | `boot.js` | s'authentifier | tous | fonctionnel | logo « H » différent de l'icône de l'application. Suit le thème système (capture 01) |
| 2 | Aucun espace | `app.js` | orienter un compte sans espace | nouveau compte | fonctionnel | — |
| 3 | Nouvel espace | `app.js` (modale) | créer un espace | administrateur | fonctionnel | capture 39 |
| 4 | Tableau de bord | `views/dashboard.js` (235) | synthèse ventes et prévisions | direction, analyste | fonctionnel, défauts UX-03/04/05 | 4 indicateurs, dont 2 souvent vides. Export CSV visible pour le lecteur (l. 32) |
| 5 | Prévisions | `views/forecasts.js` (205) | consulter les prévisions par série | analyste, achats | fonctionnel | export CSV visible pour le lecteur (l. 61). Héberge « Compléter votre fichier » (`fillfile.js`, 90) |
| 6 | Fiche série (tiroir `?serie=`) | `views/series.js` (205) | détail d'une série, fourchette, scénario | analyste | **défaut UX-01** | l. 81 et 90 : texte « 8 fois sur 10 » et légende « Fourchette 80 % » affichés même sans fourchette |
| 7 | Données | `views/data.js` (1 426) | import guidé, versions, qualité, jours de fermeture | analyste, administrateur | fonctionnel, très dense | héberge aussi les promotions et prix à venir (`plan.js`, 104) et l'autorisation de préparation (`consent.js`, 62) |
| 8 | Modèles / Fiabilité | `views/models.js` (473) | fiabilité, comparaison, entraînement | data scientist, analyste | fonctionnel | deux noms pour la même page (UX-08). Débordement de 109 px à 375 px en mode expert (mesuré) |
| 9 | Stocks | `views/stocks.js` (796) | priorités, produits, suivi des décisions, fournisseurs, préparation, imports | achats, stocks | fonctionnel | 6 onglets (`TABS`, l. 13). Exports sans condition de rôle (l. 105-106). Calcul en tâche de fond avec annulation (l. 131, 167) |
| 10 | Fiche stock (tiroir `stocks?p=`) | `views/stocks.js` | décision par produit, simulation, vérification | achats | fonctionnel | simulation réservée aux analystes (l. 484). Le lecteur voit un message explicatif |
| 11 | Palette de commandes | `app.js` l. 400-430 | aller vite à une vue, une série, un espace | tous | fonctionnel | peu découvrable : bouton « Rechercher Ctrl K » en haut. 21 textes à contraste faible mesurés (capture 36) |
| 12 | Raccourcis | `app.js` l. 435 | aide clavier | tous | **incomplet** | annonce « 1 · 2 · 3 · 4 » alors que la touche 5 (Stocks) existe |
| 13 | Membres et invitation | `security.js` | gérer les accès | administrateur | fonctionnel | capture 38 |

Absents de l'interface (code et observation) :
- profil utilisateur ;
- changement ou réinitialisation de mot de passe (PASSWORD-RESET reporté, M02) ;
- page Rapports / BI dédiée ;
- export XLSX ;
- comparaison avec l'année précédente lorsque l'historique le permet ;
- tableau de bord multi-espaces ;
- notifications ;
- aide contextuelle centralisée.

## 3. Interactions transverses

| Interaction | Où | Découvrabilité |
|---|---|---|
| Horizon 7/14/28 j | barre supérieure (dashboard, prévisions), touche H | bonne |
| Simple / Expert | barre latérale | moyenne : change des libellés et des colonnes sans annoncer ce qui change |
| Thème | barre latérale, touche T | bonne |
| Recherche | palette Ctrl+K ou / | moyenne |
| Changement d'espace | bouton d'espace (barre latérale) | moyenne : noms longs tronqués (observé) |
| Lien direct | ancre `#/<espace>/<vue>?…` | bon : toute vue et tout tiroir ont une adresse |
| Filtres | propres à chaque vue (pas de contexte partagé) | faible : aucun filtre magasin/rayon commun aux vues |

## 4. Fonctionnalités fictives, obsolètes ou difficiles à trouver

- **Fictive à l'écran** : la fourchette 80 % de la fiche série quand le run n'en a pas (UX-01). Le serveur, lui, publie l'absence (`band_motif`, traité dans `dashboard.js`).
- **Impasse** : le bouton « Exporter CSV » visible par le lecteur aboutit à un 403 JSON brut (`{"detail":"Action non autorisée."}`), vérifié par HTTP (UX-02). Le serveur refuse correctement : il n'y a pas de contournement de droit.
- **Mal rangées** : promotions et prix à venir sous Données ; « Compléter votre fichier » sous Prévisions (UX-09).
- **Anciennes routes d'import** (`upload`/`assemble`/`import`) : façades dépréciées côté serveur (D76, M03), plus appelées par l'interface. Elles ne sont pas visibles.
- **`stock_90`** : retiré des parcours (M05-L10), visible seulement en mode expert. C'est conforme.

## 5. Composants réutilisables (base du design system)

Réutilisables tels quels :
- échappement `esc` ;
- `openModal` ;
- tiroirs adressables par l'ancre ;
- palette de commandes ;
- format de nombres français ;
- badges de niveau A/B/C (libellés de M05) ;
- état de calcul avec progression et annulation (`compute_job`) ;
- bascule Graphique/Tableau.

À reprendre :
- cartes d'indicateurs (valeurs vides, unités brutes) ;
- graphiques ECharts sans nom accessible ;
- barres mêlant les unités ;
- styles en ligne ;
- écouteurs jamais retirés.
