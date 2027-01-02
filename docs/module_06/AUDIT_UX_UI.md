# M06-L00 — Audit UX/UI global

Base : `main` `e77fe93`. L'audit porte sur l'interface de production telle qu'elle est servie, **sans aucune modification**.
Défauts numérotés : `REGISTRE_DEFAUTS_UX.md`. Inventaire du code : `INVENTAIRE_FRONTEND.md`.

## 1. Méthode et limites

- **Instance QA isolée**, construite comme suit :
  - uvicorn sur le port 8061 ;
  - `WORKSPACES_DIR` dans un dossier QA marqué `.horizon-owner.json` ;
  - `HORIZON_TODAY=2025-08-23` et `HORIZON_WARMUP=0` ;
  - données synthétiques produites par la recette `tests/e2e/recette_m05_l10.py`, rejouée techniquement (graine déjà consommée, aucune mesure scientifique) ;
  - quatre comptes : administrateur (organisation A, également administrateur de plateforme), analyste, lecteur, administrateur de l'organisation B ;
  - espaces : supermarché complet, sans inventaire, organisation B, et un espace en échec d'entraînement.
  
  Le serveur a été arrêté à la fin de l'audit et aucun processus ne reste actif. Le serveur de l'utilisateur (port 8000) n'a pas été touché.
- **Captures et mesures** : `tests/e2e/audit_ux_m06_l00.mjs`, qui pilote Edge en headless par CDP. Il produit 62 captures dans `captures/avant/` et `mesures_ux.json`.
  - 5 vues × 5 largeurs (320, 375, 768, 1366, 1920), en mode clair et simple ;
  - onglets Stocks, tiroirs, palette, raccourcis, membres, nouvel espace ;
  - mode expert ; mode sombre ;
  - espace sans inventaire, espace en échec ;
  - rôles lecteur et analyste ; organisation B.
- **Mesures automatiques** : débordement horizontal, contraste du texte (calculé), cibles inférieures à 24 px, éléments interactifs sans nom, champs sans étiquette, titres, tableaux et légendes, graphiques nommés, lien d'évitement, 25 tabulations, performances (CDP).
- **Limites**.
  - Aucune étude utilisateur et aucun participant. Les personas sont des hypothèses, et aucun temps humain n'est mesuré.
  - Le volume est réduit à 8 séries, donc les mesures ne sont pas représentatives de STK-23 (1 000 références).
  - Les mesures automatiques ne valent pas conformité : aucune conformité WCAG n'est revendiquée.
  - Aucun lecteur d'écran réel n'a été utilisé.

## 2. Synthèse

L'application est **fonctionnelle, rapide et sûre**. Elle reste **difficile à lire pour un non-spécialiste**.

Points forts :
- adresses directes pour chaque vue et chaque tiroir ;
- palette Ctrl+K ;
- focus visible (25 tabulations sur 25) ;
- aucune erreur JavaScript ;
- page prête en environ 320 ms ;
- refus serveur systématique ;
- niveaux A/B/C et motifs explicites dans Stocks ;
- respect de la CSP sans script en ligne.

Faiblesses :
- **quatre P1** : fourchette fictive (UX-01), export en impasse pour le lecteur (UX-02), unités mêlées sur un axe (UX-04), exception anglaise brute (UX-07) ;
- **architecture de l'information éclatée** : fonctions rangées selon l'histoire des modules et non selon les questions métier (UX-08, UX-09, UX-23) ;
- **pas de contexte partagé** (UX-20) ;
- **dette d'accessibilité** sur les graphiques, les cibles et le contraste (UX-12, UX-13, UX-24) ;
- **identité visuelle générique** : bleu standard, cartes identiques, police système.

## 3. Audit visuel (observé)

| Thème | Constats | Captures |
|---|---|---|
| Hiérarchie | Le tableau de bord ouvre sur 4 cartes de même poids, dont 2 vides. Aucune phrase ne dit « ce qui compte aujourd'hui » | 18, 23 |
| Densité | Données (1 426 lignes de code) et Stocks (6 onglets) sont très denses ; Prévisions est correct | 21, 20, 28-32 |
| Cohérence | Deux noms pour une même page (UX-08). Unités brutes (UX-03). Deux chiffres de fiabilité (UX-06) | 18, 22, 33 |
| Mobile | Utilisable, mais titres tronqués, tableaux rognés, débordements de 5 à 22 px à 320 px et de 109 px en expert (UX-11, UX-16) | 03-12, 44 |
| Sombre | Lisible. Les graphiques ECharts gardent des couleurs pensées pour le clair (à valider) | 45-50 |
| Rôles | Le lecteur voit les boutons d'export (UX-02). L'analyste voit les mêmes écrans que l'administrateur, sans Membres | 54-61 |
| États vides et d'échec | Stocks sans inventaire : message clair (51). Espace en échec : exception anglaise (52, UX-07) | 51-53 |
| Identité | Connexion avec un logo différent (UX-15). Aucune signature visuelle propre au produit | 01, 18 |

## 4. Audit dataviz et BI

| Règle | État actuel | Cible |
|---|---|---|
| Un seul axe, une seule unité | **non respectée** : barres kg + pièces (UX-04) | une échelle par unité ; jamais de somme entre unités (appliqué dans les prototypes, `shared/core.js` `totalsByUnit`, `charts.js` `pairBars`) |
| Réel / prévision / simulation distinguables sans couleur | partiel : couleurs ECharts, traits proches | réel = trait plein, prévision = tirets, simulation = pointillés, ligne « Aujourd'hui » et zone future grisée |
| Incertitude | affichée seulement si elle existe dans le tableau de bord ; **fictive** dans la fiche série (UX-01) | bande seulement si elle est publiée ; sinon « Fourchette non disponible » et le motif |
| Granularité | jour et semaine mélangés sans mention (UX-06) | granularité écrite sur chaque chiffre de fiabilité |
| Légende et étiquettes | légendes ECharts, peu d'étiquettes directes | étiquettes directes (≤ 4 séries) + légende ; texte dans les encres de texte |
| Accessibilité | graphiques sans nom (UX-12) ; une bascule Tableau existe | `role="img"`, résumé, tableau équivalent, navigation au clavier (flèches) dans le réticule |
| Mobile | graphiques comprimés, axes chargés | moins de graduations, hauteur adaptée, tableau en repli |
| Indicateurs non calculables | affichés « — » (chiffre d'affaires sans prix, an dernier) | masqués et remplacés par l'action qui les rend calculables. **Aucune marge ni rentabilité** sans coûts déclarés |

**Palette des séries.** Elle a été validée avec `validate_palette.js` (méthode dataviz) :
- réel `#257de0` et prévision `#f47230` en clair ; `#338ced` et `#e76624` en sombre ;
- variante B : prévision turquoise `#00a888` (clair) et `#00b894` (sombre).

Tous les contrôles passent. **Avertissement de contraste** (< 3:1 sur fond clair) pour l'orange et la turquoise : les étiquettes directes et la vue tableau sont donc **obligatoires**, et elles sont présentes dans les prototypes.

**Indicateurs calculables avec les données actuelles** :
- quantités par unité, variation sur des périodes équivalentes, prévision sur l'horizon ;
- écart habituel (WAPE) avec sa granularité ;
- couverture en jours, situations de stock, niveaux A/B/C, quantité proposée (A seulement) ;
- chiffre d'affaires **seulement si un prix est publié** ;
- comparaison avec l'an dernier **seulement si 364 jours d'historique existent**.

**Non calculables sans nouvelles déclarations** : marge, rentabilité, coût de rupture, valeur du stock (il faut un coût unitaire).

**Interactions BI proposées** (démontrées dans les prototypes) :
- filtres partagés magasin × rayon × période ;
- clic sur une barre ou une ligne pour filtrer ou ouvrir le détail ;
- comparaison de périodes ;
- vue tableau et export de la sélection (CSV protégé contre les formules) ;
- réticule au clavier ;
- simulation d'une commande sans enregistrement.

## 5. Accessibilité (objectif WCAG 2.2 AA, non revendiqué)

| Critère | Automatique (L00) | Manuel nécessaire |
|---|---|---|
| 1.1.1 contenu non textuel | graphiques non nommés (UX-12) | lecteur d'écran (NVDA) sur chaque graphique |
| 1.3.1 structure | h1 présent sauf espace en échec (UX-07) ; **aucun** tableau mesuré n'a de `caption` (0 sur 1 à 3 par vue) | ordre de lecture |
| 1.4.3 contraste | ≈ 1 texte faible par page, 21 dans la palette (UX-24) | vérification dans les deux thèmes |
| 1.4.10 redistribution | débordements à 320 px (UX-11) | zoom à 400 % |
| 2.1.1 clavier / 2.4.7 focus visible | 25/25 éléments avec focus visible | pièges de focus dans les modales et tiroirs |
| 2.4.1 contournement | aucun lien d'évitement (UX-14) | — |
| 2.5.8 taille des cibles | 15 cibles < 24 px dans Stocks, 8 dans Données (UX-13) | — |
| 4.1.2 nom, rôle, valeur | Données 4 et Prévisions 1 éléments sans nom | annonces `aria-live` du calcul |

**Objectifs mesurables** (L04 ; contrôle automatique dans la CI) :
- 0 débordement de 320 à 1920 px ;
- 0 élément interactif sans nom ;
- 0 texte sous 4,5:1 ;
- 0 cible de moins de 24 px ;
- 100 % des graphiques nommés et doublés d'un tableau ;
- un lien d'évitement ;
- tests manuels NVDA et clavier consignés.

## 6. Performances de référence (mesurées, 8 séries, cache chaud, Edge headless)

| Page | Prêt (ms) | Requêtes | API | Ko transférés | API la plus lente (ms) | Tas JS (Mo) |
|---|---|---|---|---|---|---|
| Tableau de bord | 322 | 26 | 7 | 15 | 40 | 15,4 |
| Prévisions | 319 | 27 | 8 | 16 | 38 | 17,3 |
| Stocks | 321 | 27 | 8 | 18 | 72 | 19,1 |
| Données | 330 | 29 | 10 | 17 | 85 | 20,9 |
| Modèles | 321 | 29 | 10 | 22 | 52 | 20,3 |
| Stocks, suivi | 325 | 25 | 6 | 9 | 445 | 11,6 |

- La navigation interne prend 19 à 35 ms.
- Le premier chargement à froid inclut ECharts (1,03 Mo, UX-21).
- Le nombre de nœuds DOM monte de 4 977 à 10 060 au fil des navigations (UX-22, hypothèse de nœuds détachés).

**Objectifs pour la refonte**, mesurés avec le même script à volume égal :
- page prête ≤ 400 ms ;
- JS initial ≤ 150 Ko compressés hors graphiques ;
- aucune régression des appels API ;
- tas stable (± 10 %) après 50 navigations ;
- STK-22 et STK-23 restent hors périmètre M06 (moteur de stock).

## 7. Préservation des modules précédents et contradictions documentaires

Ce que la refonte doit garder intact, avec le contrôle prévu dans `PLAN_VALIDATION.md` :

| Garantie | Provenance |
|---|---|
| Autorisations par rôle, isolation par organisation, validations serveur | M02 |
| CSP sans script en ligne, CSRF, limites de corps, quotas | M02 |
| Versions de données, quarantaine, décisions de qualité proposées puis décidées | M03 |
| Unités et devises jamais supposées, explicabilité, intervalles jamais tirés du test | M04 |
| Niveaux A/B/C et libellés, aucune quantité en C, recommandations historiques datées, fraîcheur, exports sécurisés, limites de calcul, progression et annulation | M05 |
| Messages alignés sur les verdicts : aucune politique présentée comme validée commercialement | D-M05-116 |

**Contradictions relevées**
1. **L10-10.** `docs/module_05/TRANSMISSION_MODULE_06.md` §3 le dit ouvert, alors que `RAPPORT_L10_BIS.md` §1, §6 et §8 le disent résolu. L'état documenté le plus récent est **résolu**. Le débordement de 22 px mesuré en L00 sur Stocks et Modèles à 320 px est suivi sous UX-11. Correction de la transmission proposée en L01 (D-M06-09).
2. **`docs/architecture.md`** est obsolète (déjà signalé dans `CLAUDE.md`). La refonte s'appuie sur `INVENTAIRE_FRONTEND.md`.
3. **Libellé « Modèles » / « Fiabilité »** : il dépend du mode, ce qu'aucun document ne justifie (UX-08).
