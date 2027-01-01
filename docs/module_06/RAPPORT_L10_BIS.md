# Rapport M06-L10-BIS — finitions professionnelles, ergonomie métier et stabilité

Date : 02/01/2027. Branche `feature/m06-l10` (PR brouillon #35 → `feature/module-06-ux-ui`). Référence applicative
`2e3b575`, référence documentaire `accbcaa`. Aucune fusion, aucun déploiement, aucune migration de l'installation du
propriétaire, aucun moteur M03 / M04 / M05 modifié (aucun fichier Python de `src/` touché : `git diff 2e3b575 --stat --
src` ne liste que `src/web`).

Nature des preuves : **[M]** mesuré (outil, chiffre) ; **[O]** observé (capture examinée par l'agent, pas par un
utilisateur) ; **[T]** test automatisé ; **[D]** démonstration sur données synthétiques ; **[H]** validation humaine.
Aucune validation humaine n'a eu lieu dans L10-BIS : **la validation esthétique finale n'est pas déclarée ; elle
revient au propriétaire** (galerie `revue_l10_bis/index.html`).

## 1. SHA, commits et CI

Commits L10-BIS (`2e3b575..`), dans l'ordre :

| SHA | Objet |
|---|---|
| `7fee929` | Lot B : file d'approvisionnement dense (UX-119) |
| `a290308` | Lot A : Synthèse hiérarchisée, règle numérique des prévisions `formatForecastQty` (UX-109, UX-120) |
| `e773547` | Lot E : panneau « Classification » repliable (UX-123) |
| `4af52e7` | Lot D : Analyses, conclusion d'abord ; milliers lisibles (UX-122, UX-124) |
| `5641a33` | Lot C : fiche de stock en trois niveaux, `decisionState` (UX-121) |
| `8298978` | Lot F : dates ISO rendues en français, Z1 réservée à l'expert, filtres mobiles (UX-114) |
| `c357321` | Lot G : protocole mémoire **gelé avant mesure** |
| `71a3a3a` | Lot G : outil de mesure conforme au protocole |
| `6d6cb8d` | Audit visuel, graines de recette M06, scénario commercial, banc UX-59 |
| `f3a0e9d` | UX-118 : cache du référentiel borné |
| `e41fc87` | UX-115 : bandeau des recommandations d'une ligne hors « Situation » |
| `4a8e591`, `cb97266`, `7ea6de7` | Outils et résultats mémoire ; étude UX-59 |
| `8cd4834` | Galeries avant / après et commerciale |
| `63dbfda` | Graine 60604 réservée avant usage |
| `82b73d0` | UX-125, UX-126 ; démonstration autonome |
| `17dd048` | Recette L03 : note de stock datée reconnue |
| `bca7be1` | UX-127, UX-128 (audit ui-a11y complet) |

CI (`ci.yml`, 6 jobs) : voir §18 (dernier SHA).

## 2. Audit visuel indépendant

`AUDIT_VISUEL_L10_BIS.md` : les 32 vues de la galerie L10 examinées une à une, puis captures neuves et mesures
(`scrollWidth`, hauteur de ligne, lignes visibles) [O][M]. Le vert de ui-a11y n'a servi de preuve pour aucun écran.
« Indépendant » signifie ici : revue par l'agent sur captures, sans s'appuyer sur les tests ; ce n'est pas une revue par
une personne extérieure [H non réalisée].

## 3. Défauts observés et corrigés

Registre `REGISTRE_DEFAUTS_UX.md`, UX-115 à UX-128 :

| Défaut | Prio. | Correction | Preuve |
|---|---|---|---|
| UX-115 bandeau complet répété hors « Situation » | P2 | une ligne + « Détail et limites » | [O] + recette M05-L10 86/86 [T] |
| UX-118 cache du référentiel non borné | P2 | `label_cache.js`, purge et 2 000 entrées | 4 tests [T] ; 0 chaîne de l'espace quitté [M] |
| UX-119 file : 4 lignes visibles | P1 | 8 lignes de 60 px | [M] |
| UX-120 Synthèse | P2 | en-tête compact, graphique visible à 768 px | [O] |
| UX-121 fiche : calcul périmé lisible comme exécutable | P1 | état de décision en tête, quantité barrée | [O][T] |
| UX-122 Analyses | P2 | conclusion d'abord | [O] |
| UX-123 Prévisions mobile | P2 | panneau repliable | [O] |
| UX-124 séparateur de milliers invisible | P3 | U+00A0 | [T] |
| UX-125 401 journalisé pendant un rendu | P3 | laissé au mécanisme « session perdue » | [T] |
| UX-126 code magasin long à 320-375 px (régression lot B) | P2 | coupure autorisée | [T] 86/86 |
| UX-127 débordement 2 px à 320 px, filtre de classification (régression lot F) | P2 | `.wq-more-box { min-width: 0 }` | [M] 320 px |
| UX-128 code court = cible 23 px | P3 | `min-width: 24px` | [M] 24 × 24 |

Trois régressions introduites par L10-BIS (UX-126, UX-127, et le libellé de la note de stock dans la recette L03) ont
été révélées par les recettes et l'audit, puis corrigées ; aucune assertion n'a été relâchée (la recette L03 exige
toujours la note de stock, sous sa forme datée « Stocks au … : »).

## 4. Synthèse avant / après

Avant (`2e3b575`) : faits sur deux lignes, « 8 produits » pour 8 références magasin × produit, graphique coupé à
1366 × 768, 79,75 kg contre 79,8 kg entre Synthèse et Prévisions. Après : en-tête compact (dernières ventes, période
prévue, date de référence, périmètre en produits distincts, magasins, références), date des stocks une fois, règle
numérique unique (entier dès 100, sinon une décimale), aucun chiffre source modifié [O][T]. Galerie : vues 02.

## 5. Tableau d'approvisionnement avant / après

Avant : 4 lignes lisibles à 1366 × 900, statuts empilés, description débordant sur la colonne Magasin, tableau en
défilement horizontal sur mobile. Après : 8 lignes de 60 px, situation principale + « +N » (`aria-expanded`), colonnes
secondaires masquées sous 1340 px, blocs par référence sous 820 px [M][O]. Vues 12 et 13.

## 6. Fiche décisionnelle avant / après

Avant : niveau A en gros avant la mention « recommandation périmée ». Après : bloc d'état en tête (`decisionState` :
aucune / périmée / historique / A-B-C du jour et action suivante), quantité non utilisable barrée, « Niveau au moment du
calcul ». Un niveau A historique n'est jamais présenté comme exécutable ; une simulation n'est jamais une commande
[O][T]. Vue 14.

## 7. Analyses commerciales avant / après

Avant : cinq indicateurs sur deux lignes dont des cartes « indisponible », conclusion en dernier. Après : conclusion en
tête, indicateurs disponibles sur une ligne, indisponibles regroupés avec leur motif, aucune cause attribuée aux écarts
[O]. Vues 09 et 10.

## 8. Expérience mobile avant / après

Panneau « Classification » repliable (UX-123), file en blocs (UX-119), filtres pleine largeur, sans débordement de 320
à 1920 px après UX-126 et UX-127 [M][T]. Galerie : variantes mobile clair / sombre des 32 vues.

## 9. Cohérence numérique

Règle unique des quantités prévues (`formatForecastQty`, `format.test.mjs`) ; une prévision moyenne n'est jamais
arrondie en quantité à commander ; milliers en U+00A0 ; dates ISO du moteur rendues en français sans modifier le texte
source (`isoDatesFr`) ; « produits » distingué des « références magasin × produit » [T][O]. Aucun chiffre source
modifié.

## 10. UX-101 et qualification mémoire

Protocole `PROTOCOLE_MEMOIRE_L10_BIS.md` commité **avant** mesure (`c357321`) ; résultats
`RESULTATS_MEMOIRE_L10_BIS.json` [M] :

- 3 exécutions valides de 500 navigations : G = +4,66 / +4,58 / +6,05 % → **C1 atteint** (médiane 4,66 %).
- C2 (nœuds 1 732 constants), C4 (53 écouteurs constants), C6 (temps de navigation stable) **atteints**.
- **C3 non atteint tel qu'écrit** : 2 documents constants ; le second est la page de connexion gardée par le cache
  arrière / avant d'Edge (1 document quand ce cache est désactivé, même sans code applicatif). Seuil non modifié.
- C5 : chaînes de l'espace quitté retenues par le cache du référentiel au-delà de son TTL → UX-118 corrigé ; après :
  0 chaîne de produit, 2 occurrences de l'identifiant d'espace tenues par la liste des espaces (donnée affichée).
- 1 000 navigations : 8,45 Mio à 500, 8,68 Mio à 1 000. Croissance 100 → 500 : code compilé +0,50 Mio, natif +0,37 Mio
  (tampon de l'outil CDP, tampons bornés du navigateur, UX-117) ; objets JS de l'application : 0.
- V-PERF-01c historique rejoué sans changement : +61,7 % à 50, +70,8 % à 100 navigations → **non atteint** ; le critère
  historique n'est pas modifié rétroactivement.
- Aucune collecte mémoire artificielle ajoutée à l'application.

Décision selon la règle §7.3 du protocole : **réserve UX-101 conservée**.

## 11. UX-59 et performances

`ETUDE_UX59_L10_BIS.md`, `RESULTATS_UX59_L10_BIS.json` [M] : première ouverture des analyses, 1 000 réf. 1 045 ms
(lecture CSV 830 ms), 5 000 réf. 2 167 ms (lecture 1 661 ms) ; lecture ≈ 77-80 %, préparation ≈ 18-21 %. Palier
10 000 **refusé par le garde-fou mémoire, non contourné**. Lecture en catégories : −5 %, équivalence exacte vérifiée,
non retenue ; `pyarrow` absent (aucune installation). Aucun coût déplacé d'une page à l'autre, aucune version M03
modifiée, aucun partage entre organisations. Piste proposée en **lot séparé** (M03) : cache dérivé persistant par
version. **UX-59 reste ouvert.**

## 12. Recettes M05 complémentaires

Graines M06 réservées **avant usage** (`GRAINES_RECETTE_M06.md`, plage 60601-60610, contrôlée par `recipe_seed`) ;
elles ne servent ni à sélectionner un modèle, ni à adopter une politique, ni à requalifier M04 / M05.

| Recette | Graine | Résultat |
|---|---|---|
| `recette_m05_l10.py` (HTTP) | 60601 | **46/46** ; cas A présents (M1/007, M1/LAIT-001, M1/PROMO-1, M1/YAOURT, M2/LAIT-001), obtenus sans modifier aucune règle [T] |
| `browser_recette_m05_l10.mjs` | 60601 | 83/87 → UX-125, UX-126 corrigés → **86/86** (mêmes données) [T] |
| `recette_m05_l09.py` (HTTP) | 60604 | **52/53** : l'échec J (« A ne voit pas l'espace de B ») vient du compte `a`, administrateur de plateforme dans ce dossier QA ; vérifié dans l'autre sens (`b` : 404 sur les espaces de A, 200 sur le sien). Recette non modifiée [T] |
| `browser_recette_m05_l09.mjs` | 60604 | **42/43** : « stock inconnu affiché « inconnue » » **non exerçable** sur ce jeu (les 8 séries de l'espace principal ont un relevé ; la recette L09 ne crée aucune référence sans relevé). Le rendu est vérifié sur le jeu L10 (M2/BEURRE « inconnue », 60601) et par l'exécution de cette assertion sur le jeu L10 (OK). Assertion non modifiée [T] |

Second moteur de navigateur : **aucun** (ni Firefox ni WebKit installés ; Chrome et Edge = un seul moteur). Lecteur
d'écran : non installé, non essayé (accord du propriétaire requis). `PROTOCOLE_TEST_UTILISATEURS.md` vérifié (3 à 5
participants) : **non exécuté**, aucun participant, aucun retour inventé. Démonstration autonome :
`DEMONSTRATION_AUTONOME.md` [D].

## 13. Accessibilité

Audit `a11y_m06_l04.mjs` complet (12 largeurs, thèmes, modes) : première passe 48/49, deux écarts bloquants (UX-127,
UX-128) corrigés ; seconde passe et contrôles négatifs : voir §18 [T]. Pas d'essai avec un lecteur d'écran réel
(V-A11Y-02 ouvert).

## 14. Parité des données

- Avant / après sur **mêmes données, même rôle (administrateur), même résolution, même thème** : captures « avant »
  servies par un worktree temporaire détaché à `2e3b575` (port 8063, même dossier QA), « après » sur la branche ; le
  worktree a été retiré (`git worktree remove`, `prune`) [O].
- Interface ↔ serveur : les recettes M05 rejouées comparent les valeurs affichées aux réponses de l'API (listes filtrées,
  relevés, niveaux) [T] ; aucune valeur source modifiée par les finitions (les changements sont de présentation).
- Isolation : aucune optimisation ne partage de données entre organisations (cache des descriptions du référentiel
  indexé par identifiant d'espace, 60 s au plus ; il ne sert qu'à décorer une liste que le serveur a déjà autorisée ;
  contrôles org B des recettes L05 et M05-L09 verts) [T].

## 15. Galerie commerciale et galerie de recette

- Galerie L10 `revue_finale/` **conservée intacte** (référence historique).
- Nouvelle galerie `revue_l10_bis/index.html` : 32 vues × 4 variantes avant (`2e3b575`) / après (`e41fc87`), 128 + 128
  captures, hors ligne (polices locales, aucune ressource externe), contrôlée : 0 image cassée, aucune donnée
  personnelle, secret, base SQLite ni chemin local [O]. Les corrections postérieures (UX-125 à UX-128 : console,
  320-390 px, 1-2 px) ne figurent pas sur les captures « après ».
- Section séparée « Scénario commercial » : 15 captures du scénario synthétique `scenario_commercial_m06.py` (graine
  60603, organisation « Groupe Horizon Distribution (démonstration, données synthétiques) », espaces
  `reseau-alimentaire` — niveaux publiés par M05 : A 36, B 0, C 3, non choisis ni retouchés — et `commerce-en-ligne`
  sans stock) [D]. Aucun résultat scientifique n'en est tiré. Observé : magasins affichés par leur code (LIL, PAR, LYO),
  pas par leur nom.

## 16. Défauts encore ouverts

UX-59 (réserve, lot séparé M03 proposé), UX-101 (réserve conservée : C3 tel qu'écrit, V-PERF-01c), UX-116 (P3, filtres
sur plusieurs lignes avec classification), UX-117 (P3, `blink::MediaQuery`, cause non établie), noms de magasins non
affichés (codes seuls) dans le scénario commercial ; validations humaines : V-UX-01 (aucun participant), V-A11Y-02
(lecteur d'écran), validation esthétique finale (propriétaire). Réserves antérieures des modules inchangées.

## 17. Conditions de passage à L11

L11 **non commencé, non autorisé**. Conditions proposées au propriétaire :

1. Validation esthétique sur `revue_l10_bis/index.html` [H].
2. Décision sur les réserves UX-101 (accepter C3 tel qu'expliqué ou modifier le protocole pour une mesure future, sans
   réécrire l'historique) et UX-59 (ouvrir ou non le lot M03 du cache dérivé).
3. CI 6/6 sur le dernier SHA de #35 (§18) puis décision de fusion de #35 dans la branche de module.
4. Facultatif : test utilisateurs (3 à 5 participants) et essai d'un lecteur d'écran, avec accord pour l'installation.

## 18. Contrôles de fin

Sur le code de `bca7be1` (dernier commit touchant l'application ; `44c8166` et le commit de ce rapport ne modifient que
des documents), serveur QA isolé (port 8061, dossier QA synthétique, `HORIZON_TODAY=2025-08-23`) [T] :

| Contrôle | Commande | Résultat |
|---|---|---|
| Recette L03 | `node tests/e2e/recette_m06_l03.mjs 8061 …` | 44/45 → libellé adapté (`17dd048`) → **45/45** |
| Recette L05 | `node tests/e2e/recette_m06_l05.mjs 8061 … recette-l10-supermarche-2 --org-b recette-l10-org-b` | **77/77** (réel 50, fixture 27) |
| Recette L06 | `node tests/e2e/recette_m06_l06.mjs 8061 … l06_setup.json` | **43/43** |
| Recette L10 | `node tests/e2e/recette_m06_l10.mjs 8061 …` | **21/21** |
| Audit a11y complet | `node tests/e2e/a11y_m06_l04.mjs 8061 … recette-l10-supermarche-2 …` | 48/49 (UX-127, UX-128) → **49/49, 0 constat** (648 configurations) |
| Audit a11y négatif | `node tests/e2e/a11y_m06_l04.mjs --negatif …` | **13/13** (chaque règle détecte son défaut volontaire) |
| Personas | `node tests/e2e/personas_m06_l10.mjs 8061 …` | 56 parcours, 0 erreur JS, 0 contexte absent, **0 impasse muette** (20 impasses expliquées, comme en L10) |
| pytest M06 | `pytest -o addopts="" -q tests/**/test_m06_*.py` | **249 réussis** (109 s) |
| Interface | `node --test tests/web/*.test.mjs` | **135/135** |
| Lint bloquant | `flake8 src tests --select=E9,F63,F7,F82` | **0** |
| CI (`ci.yml`, 6 jobs) | `gh workflow run ci.yml --ref feature/m06-l10` | `44c8166` : **6/6** (run 53218418764) ; SHA final : voir la description de #35 |

Recettes M05 rejouées : §12. Suite Python complète : couverte par la CI (job `test`), non rejouée en local (aucun
fichier Python de `src/` modifié). Ressources : serveur QA et worker arrêtés par leur PID, aucun processus QA restant ;
archive hors ligne de la galerie dans le dossier QA (`revue_l10_bis.zip`, 13,7 Mio, hors dépôt).
