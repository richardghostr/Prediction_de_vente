# Rapport M06-L06 : pilotage commercial, analyses des ventes (31/12/2026)

- **Branche** : `feature/module-06-ux-ui`.
- **PR** : brouillon #32, vers `main`, non fusionnée.
- **Base** : L05 (`9687d70`), validé sous réserves par le propriétaire.
- **Périmètre** : L06-A à L06-P. Aucun déploiement, aucune fusion, L07 non commencé.
- **Données** : synthétiques uniquement. Aucune donnée personnelle ni jeu scientifique final, aucune graine
  réservée ouverte.

## 1. Commits et CI

| Sous-lot | SHA | Objet |
|---|---|---|
| L06-A | `c8ee3c1` | consolidation L05 : rupture permanente compacte, référence de simulation nommée, cache UX-52, formulations, file mobile |
| L06-B | `171445b` | moteur d'analyses en lecture seule, routes, vues enregistrées, tests |
| L06-C | `08bb7ce` | rubrique « Analyses des ventes » dans Piloter |
| L06-B/O | `f04bb89` | contrat, préparation QA, recette e2e (43/43), synthèse en 3 phrases |
| L06-P | `71a132c` | 320 px sans débordement, cibles des liens d'exploration, S-04 réel, audit étendu |
| L06-M | `0ca430d` | UX-21 (vues chargées à la demande), « Reçu » d'une commande, bancs |
| documents | ce commit | rapport, registre, décisions, plan, matrice, planche |

La CI (Linux 3.11, Windows, `ui-a11y`) a été verte sur chaque sous-lot poussé jusqu'à `71a132c`. Le résultat sur
le SHA final est donné dans la description de la PR.

## 2. Consolidation de L05 (L06-A)

| Point | Résultat |
|---|---|
| A. M05-L10 sur dossier QA neuf | Dossier `horizon-qa-m06-l06-final-*` (marqueur d'appartenance). HTTP **46/46** ; navigateur **86/86** à la passe 1, 86/86 à la passe 2 (aucune dépendance à l'ordre : précondition « jeu périmé » idempotente), **86/86 à la passe 3 sur le code final**, 0 erreur JS. Les 5 erreurs réseau listées sont les 401 de `/api/auth/me` avant connexion. La graine **50599** est réutilisée pour les seules données de recette, comme prévu |
| B. Rupture permanente | Forme compacte (phrase et chronologie : dernier relevé, décision, rupture, manque, fin), tableau conservé, « Afficher la courbe » ; contrôlée par `a11y_m06_l04.mjs` |
| C. Simulation | Référence nommée « sans nouvelle commande » (définition publiée par `simulate`, `CONTRAT_API_INVENTAIRE.md`) ; synthèse déterministe ; une amélioration partielle est dite partielle ; test « scénario nul = référence » |
| D. Formulations | « oui : quantité à confirmer / à décider », pluriels exacts, dates lisibles en mode simple, file mobile compacte, aide clavier masquée sur écran tactile |
| E. UX-52 | Cache des tables d'inventaire (D-M06-61). À 1 000 références : fiche suivante en médiane **289 ms** et p95 **369 ms** (436 et 543 en L05) ; première fiche **1 472 ms** (1 601), réserve |
| F. S-04 et S-25 | **S-04 est désormais réel** : commande de 24 et réception de 10 publiées par l'API, fiche lue sur le vrai service. Il a révélé UX-53 (« Reçu » jamais exposé), corrigé. **S-25 reste une fixture** : aucune erreur réelle honnête n'est provocable, car le calcul en tâche de fond renvoie la tâche existante |

## 3. Fonctionnalités livrées

La rubrique **Piloter → Analyses des ventes** (`#/<espace>/sales`) est chargée à la demande. Elle comporte :

- quatre onglets : vue générale, par magasin, par produit, vues enregistrées ;
- une dimension catégorie **déclarée indisponible**, avec son motif (aucune catégorie n'est publiée) ;
- un mode simple et un mode expert (contrat, version de données, jours observés et inconnus).

Contenu de la vue :

- **Filtres et URL.** Période, comparaison, magasins, recherche sur toute la population, mesure, unité, devise.
  Tout est dans l'URL, avec des filtres actifs retirables un par un et un bouton « Réinitialiser ». Au-delà de
  2 000 magasins, la saisie se fait par codes.
- **Synthèse.** Au plus 3 phrases déterministes, sans cause.
- **Indicateurs.** Quantités, chiffre d'affaires, références vendues, moyenne par jour, retours, chacun avec son
  statut.
- **Graphique.** Deux périodes sans lissage, avec granularité jour, semaine ou mois. Le tableau équivalent et le
  bouton « Vue initiale » (après zoom) sont présents.
- **Contributions.** Barres divergentes avec points et réconciliation, puis prix-volume et périmètre commun.
- **Tableau détaillé.** Exploration magasin → produits → magasin × produit, avec liens vers la fiche Stocks et la
  prévision. Tri, filtre et pagination sont dans l'URL ; le retour arrière restitue l'état.
- **Export CSV** complet.
- **Vues enregistrées.** Personnelles, à période relative ou à dates fixes.

## 4. Définitions

`CONTRAT_ANALYSES_COMMERCIALES.md` (version 1.0) définit chaque indicateur :

- distinction entre observé, brut, net, retours, CA observé, CA estimé (prix reporté) et CA inconnu ;
- imputé et prévision exclus ;
- exclusions M04 non appliquées ;
- statuts des jours et des totaux ;
- règles de variation : 100 → 120 = +20 %, 0 → 50 = % indisponible, 0 → 0, inconnu ;
- périodes, comparaisons, classes, contributions, prix-volume, séries, tableau, routes, vues, export, synthèse,
  limites.

Indicateurs interdits, faute de donnée : marge, bénéfice, panier moyen, fréquentation, clients, conversion, coût de
revient, CA encaissé. Aucun n'est calculé.

## 5. Contrôles mathématiques

- **`test_m06_l06_sales_analytics.py`** (17 cas calculés à la main) :
  - croissance et référence nouvelle (119 contre 70, +70 %) ;
  - prix-volume exact ;
  - règles de variation sans epsilon ;
  - jours inconnus, imputés, fermés et en rupture ;
  - hors historique = `null` ;
  - unités et devises jamais additionnées ;
  - prix inconnus et reportés ;
  - 29 février et décalage de 364 jours ;
  - périodes ancrées sur la donnée ;
  - tris (inconnus en fin) ;
  - semaines coupées ;
  - alignement N-1 ;
  - retours ;
  - filtres et Unicode ;
  - export ;
  - points (A +20, B +50, somme +70 %) ;
  - catégories ;
  - **propriété aléatoire (graine 6402)** : aucun NaN, indépendance à l'ordre des lignes, contributions et
    prix-volume réconciliés, somme des points = variation totale, tableau = indicateur = courbe.
- **`test_m06_l06_analytics_api.py`** (8 tests HTTP sur un espace réellement importé) :
  - totaux recalculés depuis le fichier source ;
  - rôles, organisations, CSRF ;
  - vues, export ;
  - nouvelle version.
- **Recette sur un espace importé par le parcours guidé** : quantités identiques au fichier source pour quatre
  populations (2 207, 2 241, 336 kg, 728) ; contributions réconciliées ; prix-volume réconcilié ; somme des points =
  variation en % ; export dont la somme égale l'indicateur.

## 6. Périmètres et limites

- Le périmètre commun (références vendues dans les deux périodes) est publié à côté du total, avec ses exclusions.
- **Prix-volume strict** (D-M06-67) : un seul jour à prix reporté rend une référence non décomposable. Sur le jeu
  QA, avec 3 % de prix absents, 1 référence sur 12 est décomposable. Le reste est compté, jamais réparti.
- **Une référence arrêtée** produit des jours inconnus : le total est alors « partiel » et la moyenne par jour non
  calculée. C'est voulu (`missing_days=unknown`).
- Le CA est un CA de ventes, ni encaissé ni hors taxes. Aucune catégorie.
- Vues enregistrées non partagées.

## 7. Performances

**Moteur** (`perf_m06_l06.py`, jeu léger, graine 20261229, un palier par processus) :

| Références | Lignes | 1ʳᵉ ouverture | Analyse à froid | Pire analyse à chaud | Pire filtre | Export (séries) | Pic mémoire |
|---|---|---|---|---|---|---|---|
| 100 | 40 000 (400 j) | 106 ms | 11 ms | 13 ms | 10 ms | 8 ms | 89 Mio |
| 1 000 | 400 000 (400 j) | 838 ms | 30 ms | 27 ms | 17 ms | 22 ms | 256 Mio |
| 10 000 | 1 800 000 (180 j) | **3 958 ms** | 132 ms | 159 ms | 63 ms | 193 ms | 908 Mio |

Les cibles sont tenues sur les trois paliers : analyse < 2 s, filtre < 500 ms. **Réserve UX-59** : la première
ouverture d'une version à 10 000 références (lecture et préparation, une fois par version) prend 4 s.

**Navigateur** (`perf_m06_l06.mjs`, 18 références réelles) :

- premier affichage des analyses : 281 ms ;
- filtres de bout en bout (URL → requête → rendu) : 118-125 ms ;
- **UX-21** : JS au démarrage 76 Kio gzip (17 modules), contre 188 Kio auparavant, ECharts exclu ; cible
  ≤ 150 Kio ;
- **UX-22** : sur 50 navigations, après ramasse-miettes, tas +0,3 Mio, nœuds et écouteurs stables ;
- UX-52 : voir §2.

## 8. Sécurité

Routes sous les dépendances M02 existantes :

- lecture : READ ;
- export : EXPORT (le lecteur reçoit 403) ;
- écritures de vues : CSRF du middleware ;
- autre organisation : 404 ;
- vues : invisibles entre utilisateurs ;
- démonstration : 409.

Paramètres validés par motifs et listes, avec 422 pour toute entrée invalide. JSON strict (`allow_nan=False`). CSV
protégé contre les formules.

Aucune protection n'a été abaissée : la CSP `'self'` est inchangée (`import()` natif) et aucune dépendance n'a été
ajoutée. Aucun appel externe ni LLM.

## 9. Tests et commandes

| Ensemble | Résultat |
|---|---|
| `pytest` M06 (unités et API L06, L05, bandes, web), sécurité (autorisation, middleware, production) | **85/85** |
| `pytest` M05 L09 et L10 (API d'inventaire, affichage, journal, performances) | **101/101** |
| `node --test tests/web/*.test.mjs` | **81/81** |
| `flake8 --select=E9,F63,F7,F82` | 0 |
| Recette `recette_m06_l06.mjs` (19 contrôles API, 24 navigateur) | **43/43** |
| Recette `recette_m06_l05.mjs` | **77/77** (réel 50/50, fixture 27/27) |
| Audit `a11y_m06_l04.mjs`, rapide et complet, analyses comprises | **24/24**, 0 constat |
| M05-L10 (dossier neuf) | HTTP 46/46, navigateur 86/86 × 3 |

- **Recette M05-L09 non rejouée** : elle fabrique ses données avec la graine 50597, qui figure dans la liste des
  graines interdites ; elle était à 43/43 en L05.
- La suite complète est laissée à la CI. Localement, en L06-A, `tests/module05` a donné 12 échecs dus uniquement au
  garde-fou de RAM des runners L11 (RAM libre 1,95 Gio < 2,0) ; rejoués seuls : 38/38.

## 10. Captures

La planche des 15 vues est dans `captures/l06/PLANCHE.md`, avec les preuves JSON.

**Recette graphique manuelle : non réalisée** (facultative).

## 11. Défauts et réserves

- **Corrigés pendant le lot** : UX-21, UX-22, UX-52 (fiche suivante), UX-53 à UX-58 (`REGISTRE_DEFAUTS_UX.md`).
- **Réserves ouvertes** :
  - UX-59 : 1ʳᵉ ouverture à 10 000 références, 4 s ;
  - UX-52 : 1ʳᵉ fiche à 1 000 références, 1,5 s ;
  - S-25 reste une fixture ;
  - prix-volume peu applicable dès que des prix sont reportés ;
  - texte serveur concaténé « Stock actuel inconnu.; … » ;
  - formulaire de préparation technique (L08) ;
  - aucun essai avec un lecteur d'écran réel.
- Fonctionnalités démontrées sur **données synthétiques seulement** : aucune validation sur données commerciales
  réelles.

## 12. Recommandations pour L07 (non commencé)

1. Préparer la version en arrière-plan juste après la publication, et la conserver sous un format colonne
   (Parquet n'est pas une dépendance actuelle ; à décider), pour UX-59 et la première fiche.
2. Si le propriétaire le décide, publier des catégories et rayons dans le contrat d'import M03 : c'est la seule voie
   vers une analyse par catégorie.
3. Prix-volume : proposer, en mode expert seulement, une variante qui inclut les prix reportés comme « estimés »,
   distinguée et non confondue.
4. Partage des vues au sein d'une organisation, avec des permissions explicites.
5. Essai avec un lecteur d'écran réel, et recette graphique manuelle par le propriétaire.
