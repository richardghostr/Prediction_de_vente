# Audit visuel M06-L10-BIS

Date : 01/01/2027. Base : galerie L10 (`docs/module_06/revue_finale/`, 32 écrans × ordinateur / mobile × clair / sombre,
référence applicative `2e3b575`). Méthode : examen des captures par un agent (pas par un utilisateur), puis captures
neuves aux résolutions du lot, mesures dans le navigateur (`scrollWidth`, hauteur de ligne, lignes visibles).
Le vert de ui-a11y n'a servi de preuve pour aucun écran : chaque ligne ci-dessous vient d'une capture ou d'une mesure.

Statut : **observé** = vu sur capture ou mesuré ; **corrigé** = correction commitée et revue sur capture après ;
**ouvert** = constaté, non corrigé dans L10-BIS. Priorité : P1 gêne une décision, P2 gêne la lecture, P3 finition.

## 1. Écrans prioritaires

| Écran | Défaut observable (avant) | Conséquence | Correction | Prio. | Vérification après |
|---|---|---|---|---|---|
| 02 Synthèse, ordinateur clair | Faits du périmètre sur deux lignes ; « 8 produits » alors que 8 = références magasin × produit ; explication du CA longue et tronquée ; graphique coupé sous la ligne de flottaison à 1366×768 ; date des stocks répétée dans chaque priorité | Lecture lente, confusion produits / références | En-tête compact (Dernières ventes, Période prévue, Date de référence, Périmètre : produits distincts, magasins, références) ; « Non estimé : aucun prix de vente dans les données importées. » ; écart « · 27 % par jour » sur la même ligne ; date des stocks une fois (`a290308`) | P2 | Captures 1366×900 et 1366×768 : graphique entier visible à 768 |
| 02 Synthèse, mobile sombre | Icônes du bandeau sur une ligne à part ; cartes empilées longues | Défilement inutile | `.sy-lead` sans retour à la ligne, icône fixe ; même en-tête compact | P3 | Capture 390 sombre |
| 03 Prévisions, ordinateur clair | 79,75 kg (Synthèse) contre 79,8 kg (Prévisions) pour la même quantité (UX-109) | Doute sur les chiffres | Règle unique `formatForecastQty` : entier dès 100, sinon une décimale ; aucun chiffre source modifié (`a290308`) | P2 | Test `format.test.mjs` ; captures Synthèse et Prévisions |
| 03 Prévisions, mobile clair | Quatre listes de classification toujours ouvertes avant les résultats | Résultats sous trois écrans de filtres | Panneau repliable « Classification » avec nombre de filtres actifs et « Retirer les filtres » ; ouvert par défaut à partir de 821 px, état gardé pour la session | P2 | Captures mobile avec et sans filtre, ordinateur sombre |
| 10 Analyses par classification, ordinateur clair | Cinq indicateurs sur deux lignes dont des cartes « indisponible » ; CA tronqué ; notes de périmètre entre filtres et résultats ; conclusion après les indicateurs | La phrase utile arrive en dernier | Conclusion en tête ; indicateurs disponibles sur une ligne ; indisponibles regroupés dans une ligne avec leur motif ; classification résumée dans la ligne de périmètre ; contributions avant l'évolution hors onglet général (`4af52e7`) | P2 | Captures ordinateur et mobile |
| 11 Situation des stocks, ordinateur sombre | Aucun défaut nouveau au-delà du bandeau (voir 16-18) | — | — | — | Capture L10 relue |
| 12 Produits à suivre, ordinateur clair | Quatre lignes visibles à 1366×900 ; statuts empilés dans la cellule Situation ; description du produit débordant sur la colonne Magasin ; milliers séparés par une espace fine invisible dans certaines polices | File de travail lente à parcourir | Situation principale + bouton « +N » (liste des autres alertes, `aria-expanded`) ; libellés courts (texte complet en infobulle et pour le lecteur d'écran) ; lignes de 60 px ; colonnes secondaires masquées sous 1340 px ; espace insécable pour les milliers (`7fee929`, `4af52e7`) | P1 | Mesure 1366×900 : 8 lignes de 60 px, `scrollWidth` = `clientWidth` (1070) ; 1920, 1280, 1024 sans débordement |
| 12 Produits à suivre, mobile clair | Tableau large en défilement horizontal | Colonnes hors écran | Blocs par référence sous 820 px (libellé au-dessus de la valeur), 4 colonnes de 480 à 820 px ; filtres pleine largeur sous 600 px (`8298978`) | P2 | 320, 360, 414, 768 : aucun débordement de page |
| 14 Fiche de stock, ordinateur clair | Recommandation périmée lue après un niveau A en gros ; texte long ; la quantité historique semble exécutable | Risque de commander sur un calcul périmé | Bloc d'état en tête (`decisionState`) : aucune / périmée / historique / A, B, C du jour, avec l'action suivante ; quantité non utilisable barrée « Quantité (calcul non utilisable) » ; « Niveau au moment du calcul » ; simulation signalée comme telle ; aucun moteur modifié (`5641a33`) | P1 | Captures YAOURT ordinateur et mobile, LAIT-001 en 1920 sombre |

## 2. Autres écrans (planches-contact L10, ordinateur clair, puis mobile et sombre pour les cas cités)

| Écran | Observation | Suite |
|---|---|---|
| 01 Connexion | Sobre, lisible | aucune |
| 04 Prévisions filtrées | Même panneau que 03 | corrigé avec 03 |
| 05 Fiche prévisionnelle | Questions-réponses denses mais hiérarchisées ; Z1 nommée par son code en mode simple | « longue absence de vente » en mode simple, Z1 en mode expert (`8298978`) |
| 06 Événements, 07 Fiabilité, 08 Préparer | Lisibles ; pas de défaut nouveau | aucune |
| 13 Produits à suivre filtrés | Filtres sur quatre lignes pour une référence ; même cellule Situation que 12 | cellule corrigée avec 12 ; densité des filtres ouverte (UX-116) |
| 15 Projection | Bandeau « Recommandation périmée » propre à la fiche, lisible | aucune |
| 16 Suivi, 17 Fournisseurs, 18 Données de stock | Bandeau « Recommandations périmées » complet (trois lignes, dates, repliables) répété en tête de chaque sous-onglet | UX-115 : bandeau d'une ligne hors « Situation », lien « Détail et limites » |
| 19 à 22 Données | Lisibles ; raison de correspondance en date ISO (UX-114) | dates ISO rendues en français (`isoDatesFr`, `8298978`) ; texte du moteur non modifié |
| 23 à 26 Référentiel | Libellés de démonstration incohérents (« Article 007 — cafés (t10f) », YAOURT rangé en biscuits, FROM-KG en bœuf) : données de recette, pas défaut d'interface | scénario commercial séparé (lot J) |
| 27 à 30 Compte et administration | Comptes de recette « Membres SEC UI » nombreux : données de recette | galerie commerciale séparée (lot J) |
| 31 Espace vide | Message et action clairs ; zone vide large | aucune |
| 32 Lecture seule | Actions retirées, consultation claire | aucune |

## 3. Défauts ouverts issus de l'audit

- UX-116 (P3) : filtres de « Produits à suivre » encore sur plusieurs lignes quand la classification est active.
- Données de démonstration L10 incohérentes : traitées par une galerie commerciale séparée, pas par l'interface.
- Validation esthétique finale : **non déclarée** ; elle revient au propriétaire.
