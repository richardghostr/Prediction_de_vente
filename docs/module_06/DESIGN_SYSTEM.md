# M06 — Design system Horizon Pilotage (appliqué, L03)

**Statut** : appliqué en L03 (28/12/2026), en attente de validation esthétique du propriétaire. Remplace, pour
l'interface réelle, les jetons proposés en L00 (`DESIGN_SYSTEM_PROPOSE.md`, conservé pour l'historique).
Source unique : `src/web/assets/app.css` (en-tête « Jetons ») ; `shell.css` n'en déclare aucun (D-M06-31).

## 1. Principes

- Logiciel professionnel B2B, sobre : aucune illustration, aucun dégradé décoratif, aucune ombre portée sur les
  cartes, rayons de 4 à 8 px, icônes seulement là où elles aident à lire (navigation, actions, états).
- La couleur porte un sens : action, état, ou nature d'une donnée (observé, prévision, comparaison, simulation,
  rupture, indisponible). Elle n'est jamais le seul porteur (flèche, libellé, légende, tableau).
- Chiffres tabulaires dans les contextes numériques seulement (tableaux, indicateurs, légendes, champs numériques) ;
  jamais sur le texte courant, où ils élargissent le trait d'union (D-M06-40, L04).
- Espace insécable entre une valeur et son unité, sa devise ou « % » : « 79,75 kg », « 27 % par jour » (D-M06-40).
- Densité pensée pour 1366×768 : contexte, situation et indicateurs visibles sans défiler (recette).

## 2. Couleurs (clair / sombre)

Contraste mesuré sur le fond (`--bg`) puis la surface (`--surface`) ; seuil WCAG : 4,5:1 texte, 3:1 éléments.

| Rôle | Jeton | Clair | Sombre | Contraste clair | Contraste sombre |
|---|---|---|---|---|---|
| Fond | `--bg` | #f4f6f8 | #0e1925 | — | — |
| Surface / surfaces secondaires | `--surface`, `-2`, `-3`, `--raised` | #ffffff, #f1f4f6, #e6ebef | #142334, #1a2c40, #22364b | — | — |
| Texte principal | `--ink` | #15263a | #e8eef3 | 14,2 / 15,3 | 15,2 / 13,6 |
| Texte secondaire | `--ink-2` | #3c4f62 | #c3cfd9 | 7,8 / 8,4 | 11,2 / 10,0 |
| Texte d'appoint | `--ink-3` | #536577 | #a3b3c1 | 5,6 / 6,0 | 8,3 / 7,4 |
| Libellés discrets | `--ink-4` | #5c6e80 | #90a2b2 | 4,9 / 5,3 | 6,8 / 6,1 |
| Bordures | `--border`, `--border-strong`, `--grid` | #dfe5e9, #c3ccd5, #e3e8ec | #2b3e52, #42566b, #26384b | — | — |
| Action (bouton principal) | `--accent` / `--accent-ink` | #007966 / blanc | #69dcc2 / #0b2031 | 5,4 (texte du bouton) | 10,0 |
| Lien | `--link` | #006556 | #69dcc2 | 6,5 / 7,0 | 10,7 / 9,6 |
| Sélection | `--selection` | #e2f3ef | #173a3b | — | — |
| Focus | `--focus` | #0b7fbf | #69dcc2 | 4,0 / 4,4 | 10,7 / 9,6 |
| Succès | `--good-ink` | #0b6b35 | #6fdc9d | 6,1 / 6,6 | 10,5 / 9,4 |
| Information | `--info-ink` | #0a5e8c | #8ccbf0 | 6,5 / 7,0 | 10,1 / 9,0 |
| Avertissement | `--warning-ink` | #7a5200 | #f7cd6b | 6,4 / 6,9 | 11,7 / 10,5 |
| Sérieux | `--serious-ink` | #9a3c10 | #f5ae86 | 6,4 / 6,9 | 9,5 / 8,6 |
| Erreur / critique | `--critical-ink` | #b02223 | #f59293 | 6,3 / 6,8 | 8,0 / 7,1 |
| Navigation | `--nav-top/bottom`, `--nav-ink`, `--nav-mark` | #102c3e → #0b2031, #d9e5ec, #69dcc2 | #0d2233 → #081826 | 11,3 (texte) | — |

Chaque état a aussi une teinte pleine (`--good`, `--info`, …) pour les puces et une teinte douce (`-soft`) pour les
fonds de bandeau.

**Données** (graphiques) :

| Nature | Jeton | Clair | Sombre |
|---|---|---|---|
| Observé | `--obs` | #257de0 | #338ced |
| Prévision | `--fc` | #e0621f (L04 ; était #f47230) | #e76624 |
| Comparaison historique | `--cmp` | #7d8b99 | #8899a9 |
| Simulation | `--sim` | #00a383 | #00a888 |
| Rupture | `--rupture` | = `--critical` | = `--critical` |
| Indisponible | `--na` | #c3ccd5 | #42566b |

Palette observé / prévision / simulation passée au validateur de palettes (bande de luminosité, séparation en
vision des couleurs altérée) dans les deux thèmes. L04 (D-M06-47) : l'orange de prévision en clair passe à
#e0621f, 3,54:1 sur la surface et 3,32:1 sur le fond (était 2,88:1) ; bleu, orange, vert revalidés en clair et en sombre
(séparation en vision altérée ΔE ≥ 12,5). Toujours accompagné de la légende, du trait de séparation et du tableau équivalent.

## 3. Typographie

Inter locale (OFL, `assets/fonts/`), repli système. Échelle : 11,5 / 12,5 / 14 (texte) / 15 / 17 / 20 px, chiffres
clés 26 px (`--fs-num`). Poids 400, 500, 600, 700. Titres de page 20 px, de section 15-17 px.

## 4. Géométrie

| Jeton | Valeur |
|---|---|
| Espacements `--sp-1` … `--sp-6` | 4, 8, 12, 16, 24, 32 px |
| Rayons `--r-sm`, `--r`, `--r-lg` | 4, 6, 8 px |
| Hauteurs de contrôle `--h-sm`, `--h`, `--h-lg` | 28, 32, 40 px (40 sur la connexion et sur écran tactile) |
| Barre latérale / barre de contexte | 236 / 52 px ; contenu ≤ 1 480 px |
| Élévation | ombres seulement sur les éléments flottants (menus, toast, fenêtres) |

## 5. Mouvement (D-M06-37)

`--t-fast` 120 ms (survol, contrôles), `--t-comp` 180 ms (composants), `--t-panel` 220 ms (tiroir, panneaux),
graphiques 260 ms ; courbe `--ease`. `prefers-reduced-motion` : aucune transition ni animation de graphique.

## 6. Composants et états

| Composant | Fichier | États |
|---|---|---|
| Bouton (`.btn`, `.primary`, `.ghost`, `.sm`) | `app.css` | repos, survol, actif, focus visible, indisponible, chargement (`aria-busy`) |
| Champ, liste, segment | `app.css` | repos, focus, lecture seule, indisponible, invalide (`aria-invalid`) |
| Variation (`components.variation`) | `components.js` | favorable, défavorable, neutre, stable, absente (rien) |
| Fait de contexte, indicateur (`kpiCell`), indicateur remplacé par une action (`kpiAction`) | `components.js` | complet, partiel (`.partial`), non calculable → action |
| Situation (`statusItem`) | `components.js` | information, avertissement, sérieux, critique ; action selon les droits |
| En-tête de section, bascule graphique / tableau | `components.js` | — |
| Étiquette (`.tag`) | `app.css` | à jour, à compléter, ancienne, période passée |
| Graphique (`charts.js`) | `charts.js` | chargement (squelette), dessiné, échec (`.chart-fail`), sans fourchette (dit) |
| Connexion | `boot.js`, `app.css` | vide, erreur de champ, erreur serveur, envoi, trop de tentatives (429) |

Une galerie de composants séparée n'a pas été jugée utile : les états sont couverts par la recette navigateur et
les captures (`captures/l03/recette/`).

## 7. Accessibilité et mise en page (L04)

- **Largeurs** : barre latérale 248 px (232 px jusqu'à 1 280 px) ; contenu jusqu'à 1 680 px (`--content-max`).
- **Synthèse** (D-M06-43) : à partir de 1 280 px, graphique (≈ 2/3) et priorités côte à côte ; graphique de 240 à 380 px
  selon la hauteur de l'écran ; situation sans alerte sur une ligne, « Limites des contrôles » en repli ; priorités en liste.
- **Graphiques** (D-M06-46) : `role="img"`, nom explicite, « Voir en tableau » (`details.chart-alt`) sur les mêmes valeurs ;
  valeur absente « non disponible ».
- **Tableaux** : légende (`caption`, masquée si le titre de carte la dit déjà), en-têtes `th`, défilement local dans `.table-wrap`.
- **Cibles** (D-M06-48) : 24 px minimum (résumés repliables, liens isolés, liens empilés) ; 44 px pour `.btn.primary` sous 600 px.
- **Fenêtres** (D-M06-45) : nommées par leur titre ; focus placé dans la fenêtre ; Échap rend le focus.
- **Classes de modificateur** : préfixe `is-` quand le nom d'une variante peut coïncider avec un composant (`.var`, UX-39).
- **Contrôle** : `tests/e2e/a11y_m06_l04.mjs` dans la CI (job `ui-a11y`), voir `MATRICE_ACCESSIBILITE.md`.

## 8. Consolidation L10 (01/01/2027)

Aucune couleur, aucune taille, aucun rayon n'a été modifié. Les changements réduisent les doublons et alignent
quelques règles isolées sur les jetons existants.

- **Doublons fusionnés** (`aca5d6a`) : `.nowrap`, `.dl`, `.dl dd`, `.sy-facts dd`, `.sidebar .model-chip .xs`,
  `.ident-meta small` étaient déclarés deux fois, avec des propriétés partiellement différentes. Chaque sélecteur a
  désormais une seule déclaration ; la valeur retenue est celle qui s'appliquait déjà (la dernière dans la cascade),
  pour que le rendu ne change pas.
- **Barre de classification** (`.cls-bar`, `.cls-scope`, L10-F) : elle partage ses règles avec `.cat-tools`
  (référentiel), au lieu d'en créer de nouvelles. Groupe nommé (`role="group"`), listes natives, ligne de périmètre
  « N séries sur M · Famille : X », bouton « Retirer les filtres ».
- **Mouvement** : la zone de dépôt (`.drop`) utilisait une durée écrite en dur (`.12s`) ; elle passe au jeton
  `--t-fast` et à la courbe `--ease`. Toutes les animations et transitions restent neutralisées par
  `prefers-reduced-motion: reduce` (`app.css`, `shell.css`) ; les graphiques lisent la même préférence
  (`charts.js`).
- **Symbole** : inchangé. Il est vérifié sur les captures de la galerie L10 (connexion, barre latérale, clair et
  sombre, mobile) et comme icône d'onglet (`favicon.svg`, vectoriel).
- **Graphiques** (L10-G) : un total n'est affiché que si toutes ses valeurs sont connues (`fc_logic.sumKnown`) ; une
  validation absente n'affiche plus de barre (UX-102, UX-103). Une sélection de produits n'a pas de fourchette :
  les fourchettes de produits ne s'additionnent pas.

## 9. Finitions L10-BIS (01/01/2027)

Aucune couleur, aucune police, aucun rayon n'a changé. Règles ajoutées ou précisées :

- **Nombres.** Séparateur de milliers = espace insécable `U+00A0` (l'espace fine `U+202F` disparaissait dans
  certaines polices et lecteurs d'écran) : `formatNumber`, `formatMoney`, `ui.num`, `ui.moneyParts`.
- **Quantités prévues** (`formatForecastQty`) : entier à partir de 100, une décimale en dessous (79,8 kg ; 461
  pièces), partout où une prévision moyenne est affichée. C'est une règle d'affichage : le chiffre source n'est pas
  modifié, et une prévision n'est jamais arrondie en quantité à commander (la quantité à commander vient du moteur M05).
- **Dates.** Format français partout ; une date ISO reçue dans un texte du serveur est rendue en français dans un
  élément `<time datetime>` (`isoDatesFr`), sans modifier le texte source.
- **Vocabulaire simple.** Le mode simple n'affiche aucun code interne (« longue absence de vente » au lieu de Z1) ;
  le mode expert garde les codes.
- **File de travail** : une situation principale par ligne ; les alertes suivantes derrière un bouton « +N »
  (`aria-expanded`) ; libellés courts, texte complet en infobulle et pour les lecteurs d'écran ; lignes de 60 px ;
  colonnes secondaires masquées sous 1 340 px ; blocs par référence sous 820 px.
- **Bandeaux d'état** : le bandeau complet des recommandations reste sur « Situation des stocks » ; les autres
  sous-onglets en montrent une version d'une ligne avec le lien « Détail et limites ».
- **Filtres de classification** : panneau repliable `<details>` « Classification » avec le nombre de filtres actifs ;
  ouvert par défaut à partir de 821 px.
