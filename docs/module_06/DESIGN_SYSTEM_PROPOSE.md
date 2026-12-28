# M06-L00 — Direction artistique et design system proposé

**Statut** : trois directions sont proposées. **Aucune n'est choisie** : le choix revient au propriétaire (D-M06-01). Les jetons ci-dessous sont communs aux trois, sauf mention contraire.

> Mise à jour L03 (28/12/2026) : la direction Horizon Pilotage est adoptée (D-M06-01) et le système appliqué est décrit dans `DESIGN_SYSTEM.md`. Ce document reste la trace des propositions L00-L02.

## 1. Intention

Horizon doit être **premium, sobre et reconnaissable**.

- **Premium** : précision typographique, chiffres alignés, aucune décoration gratuite.
- **Sobre** : une seule couleur d'accent ; la couleur porte un sens (réel, prévu, état).
- **Reconnaissable** : la séparation entre ce qui est **observé** et ce qui est **prévu**, autour d'« aujourd'hui », est l'idée propre au produit. La direction C en fait sa signature.

Références étudiées pour leurs principes, **sans copie** :
- Linear : densité et clavier ;
- Stripe : typographie et chiffres ;
- Vercel : sobriété ;
- Power BI : filtres croisés ;
- Shopify Analytics : comparaison de périodes ;
- Inventory Planner et RELEX : file de réapprovisionnement et motifs.

Aucun logo, nom, illustration ou mise en page de ces produits n'est repris.

**Anti-patterns à éviter** :
- cartes identiques en grille pour tout ;
- dégradés décoratifs ;
- indicateur vide affiché « — » ;
- couleur seule pour porter un sens ;
- deux axes verticaux ;
- somme entre unités ;
- fourchette affichée sans données ;
- jargon interne en mode simple (`stock_90`, codes d'exception) ;
- action visible mais refusée ;
- libellés en capitales espacées ;
- emoji ;
- promesse de précision (« prédiction exacte », « IA infaillible ») ;
- marge ou rentabilité sans coûts déclarés.

## 2. Les trois directions (prototypes)

Prototypes : `prototypes/index.html` (comparaison), `a-executive/`, `b-operational/`, `c-signature/`, sur un socle de données synthétiques commun (`prototypes/shared/`). Captures : `captures/prototypes/` (1366 et 390 px, clair, plus le sombre pour deux écrans).

| | A. Executive Intelligence | B. Operational Intelligence | C. Horizon Signature |
|---|---|---|---|
| Idée | une page = une question, une phrase-titre y répond | un poste de travail : file à gauche, détail à droite | la ligne d'horizon : passé bleu, futur orange, « aujourd'hui » au centre |
| Public cible | A, B (direction, petit commerce) | C, D, E (achats, stocks, analyste) | tous, avec une identité de marque |
| Navigation | barre horizontale ; onglets en bas sur mobile | rail d'icônes, recherche `/`, `g` puis lettre, `j`/`k` | barre latérale par univers ; contexte en phrase ; tiroir sur mobile |
| Typographie | Palatino Linotype (titres) + Segoe UI | Segoe UI 13 px, chiffres tabulaires | Bahnschrift (titres, chiffres) + Segoe UI |
| Accent | ardoise `#2f4b7c` | indigo `#3b4bc8` | encre marine `#13213c` + orange « futur » |
| Densité | faible | forte | moyenne |
| Graphique distinctif | courbe principale annotée, barres comparatives | petits multiples par rayon et unité ; matrice situation × magasin | frise des 14 prochains jours (quand les stocks s'épuisent) ; carte de chaleur jour × semaine |
| Stocks | listes par situation | file triée + détail, vues enregistrées | colonnes par échéance (maintenant, avant livraison, bientôt, à vérifier) |
| Risques | peu adapté au travail quotidien dense ; police à empattements moins lisible en petit | intimidant pour le persona A ; plus de travail d'accessibilité (listbox, raccourcis) | Bahnschrift n'existe que sous Windows (repli système ailleurs) ; identité forte, donc à tester |
| Captures | `a-*.png` | `b-*.png` | `c-*.png` |

Interactions réelles dans les trois :
- filtres partagés (magasin, rayon, période) ;
- clic sur une barre, une ligne ou une case → détail ou filtre ;
- fiche produit avec simulation d'une commande (curseur, champ ou pas à pas), sans enregistrement ;
- export CSV de la sélection (protégé contre les formules) ;
- thème clair et sombre ;
- graphiques au clavier (flèches, Échap) et bouton « Afficher le tableau ».

Écrans **hors périmètre** (grisés) : Données, Modèles. Les trois écrivent « Horizon ne passe aucune commande » et respectent les libellés A/B/C de M05.

**Recommandation (non décisionnelle).** Une **synthèse C + B** :
- l'identité et l'accueil de C ;
- la file de travail de B pour Approvisionner ;
- le mode simple proche de A.

Elle couvre les personas A et C sans deux interfaces. À confirmer par le propriétaire (D-M06-01) puis par une validation avec utilisateurs.

## 3. Jetons (proposés)

### Couleurs de données

Validées par `validate_palette.js`. Elles sont **identiques dans les trois directions**.

| Rôle | Clair | Sombre | Règle |
|---|---|---|---|
| Réel (série 1) | `#257de0` | `#338ced` | trait plein |
| Prévision (série 2) | `#f47230` (variante B : `#00a888`) | `#e76624` (B : `#00b894`) | tirets ; contraste < 3:1 sur le clair → étiquette directe + tableau obligatoires |
| Fourchette | série 2 à 16 % | série 2 à 22 % | seulement si publiée |
| Simulation | `#4a4f57` | `#c7cbd2` | pointillés, encre neutre |
| Période précédente | `#8a93a3` | idem | barre neutre, jamais la couleur « prévision ». Gris de contexte, hors palette catégorielle. Vérifié face au réel : ΔE 16,1 (vision normale), 13,8 (protan), contraste ≥ 3:1 |
| Séquentiel (carte de chaleur) | `#dbe9fb` → `#0f4d97` | `#17304f` → `#8cc0f5` | une teinte, clair → foncé |
| États | `--good`, `--warning`, `--serious`, `--critical` (existants) | idem | toujours avec un libellé, jamais la couleur seule |

### Typographie

| Usage | Proposition | Repli |
|---|---|---|
| Texte | Segoe UI 14-15 px (13 px en B), interligne 1,45-1,55 | `system-ui` |
| Titres | selon la direction : Palatino Linotype (A), Segoe UI 600 (B), Bahnschrift (C) | Georgia / `system-ui` |
| Chiffres | `font-variant-numeric: tabular-nums` partout | — |

Polices **système** uniquement : aucune police téléchargée, aucune dépendance externe, CSP inchangée.

### Espacement, rayons, élévation

| Jeton | Valeur | Remarque |
|---|---|---|
| Espacements | 4, 8, 12, 16, 24, 32 px | — |
| Rayons (aujourd'hui `--r 10px` partout) | 4 (champs), 8 (panneaux), 12 (C) | rayon selon la hiérarchie |
| Ombres | aucune sur les panneaux ; seulement les infobulles et les tiroirs | — |
| Cibles | ≥ 24 px ; ≥ 44 px pour les actions principales sur mobile | — |
| Focus | contour 2 px de la couleur d'accent (C : orange), décalé de 2 px | — |

## 4. Composants

| Composant | Existant réutilisable | À créer / refaire |
|---|---|---|
| Coque, navigation | routage par ancre, palette Ctrl+K, raccourcis | navigation par univers, contexte partagé, lien d'évitement |
| Fiche (tiroir adressable) | `?serie=`, `stocks?p=` | fiche produit unique (ventes, prévision, stock, décision) |
| Badges de niveau A/B/C | libellés M05 | style unique pour les trois niveaux, motif toujours visible |
| État de calcul | `compute_job` (progression, annulation) | un seul état affiché (UX-10) |
| Graphique de série | ECharts + bascule Tableau | `lineChart` SVG accessible (prototypes `shared/charts.js`) ou ECharts chargé à la demande avec nom et tableau |
| Barres comparatives | ECharts | `pairBars` : échelle par unité, période précédente neutre |
| Indicateur | cartes | « fait » : valeur + unité + comparaison + phrase ; masqué si non calculable |
| Tableau dense | tableaux `t` | en-tête fixe, tri annoncé (`aria-sort`), `caption` |
| Formulaires | `map-grid` | champs étiquetés, erreurs sous le champ |
| Messages d'erreur | textes serveur bruts | table de messages (code → phrase + action) |
| Export | liens CSV | affiché selon le rôle ; CSV protégé contre les formules |

## 5. Pistes L01 (28/12/2026), pour examen visuel

Aucune n'est adoptée : la direction définitive sera choisie par le propriétaire (D-M06-01).

### 5.1 D « Signature Pro »

Synthèse demandée au début de L01 : navigation latérale rétractable, quatre univers, bande d'indicateurs,
historique bleu `#2563EB` / prévision orange `#EA580C`, bandes seulement si publiées, neuf états de
démonstration. Prototype `prototypes/d-signature-pro/`, captures `captures/prototypes/d-signature-pro/`
(recette 76/76).

### 5.2 S « scène de décision » (brief du 28/12)

Une seule scène avant toute déclinaison : le commerçant trouve le produit qui réclame son attention, comprend
pourquoi, teste une autre date de réception, retrouve sa liste et ses filtres.

- **Signature sans logo : la ligne d'horizon est le zéro du stock.** Au-dessus, ce qui reste ; en dessous, sur
  une bande teintée, les ventes potentielles perdues. Le zéro (trait épais), l'inconnu (contour pointillé
  « ? »), le jour fermé (hachures verticales) et la perte (hachures obliques sous la ligne) ne se confondent
  jamais.
- **Deux voix** : la recommandation du serveur (bloc plein, vert d'eau, horodaté, immobile) et la simulation
  (contour pointillé violet, « ne modifie ni la commande ni la recommandation »).
- **Palette** (validée par un script de contrôle de palette : luminance, saturation, séparation pour les daltonismes, contraste ≥ 3:1 ; tous les contrôles réussis en clair et en sombre ; le gris du relevé est un contexte, hors palette catégorielle) :

| Rôle | Clair | Sombre |
|---|---|---|
| Fond / surface | `#EEF0F4` / `#FFFFFF` | `#0E1017` / `#14161F` |
| Encre / encre secondaire | `#161827` / `#4E536A` | `#E8EAF2` / `#A3A8BC` |
| Relevé (contexte, gris) | `#8A90A8` | `#5D6380` |
| Projection prévue | `#008A78` | `#1FA596` |
| Projection simulée | `#7B4FC9` | `#9A7BE6` |
| Ventes perdues | `#C2412D` | `#E5694F` |

- **Typographie** : Segoe UI Variable (Display pour titres et verdict, Text pour le corps), repli système ;
  chiffres tabulaires ; hiérarchie produit 34 px → verdict 24 px → corps 15 px.
- **Mouvement** : D-M06-19. Axes immobiles ; seule la partie projetée bouge.
- **Mobile** : liste, puis produit, puis feuille de détail ; la commande de date est l'unique action fixée en
  bas d'écran.

Prototype `prototypes/s-scene-decision/` ; captures et séquence animée
`captures/prototypes/s-scene-decision/` (recette 32/32).

## 6. Fondations Pilotage (L02, D-M06-01 et D-M06-21)

Appliquées à la coque seulement (`shell.css`) ; les composants des pages suivent en L03.

| Jeton | Clair | Sombre |
|---|---|---|
| Fond `--bg` | `#f4f6f8` | `#0e1925` |
| Surface `--surface` | `#ffffff` | `#162638` |
| Séparateur `--border` | `#dfe5e9` | `#33465a` |
| Encre `--ink` / `--ink-3` | `#15263a` / `#56687a` | `#e8eef3` / `#9fb0bf` |
| Accent `--accent` | `#007966` | `#69dcc2` |
| Navigation | dégradé `#102c3e` → `#0b2031` ; actif `#1b444f`, repère `#69dcc2`, étiquettes `#92a9ba` | `#0d2233` → `#081826` |

Typographie : Inter (fichier local `inter-latin.woff2`, licence OFL `Inter-LICENSE.txt`), 14 px / 1,48, chiffres
tabulaires par défaut ; repli `system-ui`. Le §3 « polices système uniquement » est remplacé par cette décision
(fichier servi par l'application, CSP `font-src 'self'` inchangée).

Contrastes mesurés en recette (navigation) : 10,3 à 15,3 pour la rubrique active, 5,7 à 6,9 pour les étiquettes
d'univers, clair et sombre. Mouvement : 140-200 ms, supprimé sous `prefers-reduced-motion`.

Préparé pour L03, non appliqué : séries observée `#105c9b` (trait plein), prévision `#078373` (tirets),
comparaison grise, toujours avec libellé ; une seule rangée d'indicateurs sur grand écran.
