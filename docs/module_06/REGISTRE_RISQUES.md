# M06 — Registre des risques (clôture, 02/01/2027)

Risques **ouverts** du module 06 (interface) à sa clôture. Les défauts sont dans `REGISTRE_DEFAUTS_UX.md` et
`MATRICE_CLOTURE_UX.md` ; ce registre dit ce qui peut tromper un utilisateur, un décideur ou l'exploitant, et ce qui
le contient. Les risques scientifiques de M04 et M05 restent dans leurs propres registres
(`docs/module_04/REGISTRE_RISQUES.md`, `docs/module_05/REGISTRE_RISQUES.md`) : M06 n'en ferme aucun.

| ID | Risque | Gravité | Contenu par | Suite proposée |
|---|---|---|---|---|
| R-M06-1 | **Aucun test avec de vrais utilisateurs** (V-UX-01) : la compréhension des pages (niveaux A/B/C, fourchettes, CA partiel) n'est vérifiée que par des recettes et des lectures de captures | élevée | phrases explicatives, « ce que cela veut dire », mode simple ; protocole écrit (`PROTOCOLE_TEST_UTILISATEURS.md`, 3 à 5 participants), non exécuté | séances avec au moins une personne par persona A, C, E avant toute exposition |
| R-M06-2 | **Aucun lecteur d'écran réel** (V-A11Y-02) : noms accessibles et annonces vérifiés par l'arbre d'accessibilité du navigateur, pas par NVDA ou un autre lecteur | moyenne | audit automatique (648 configurations), focus et annonces testés ; aucune installation sans accord | essai NVDA + Edge avec l'accord du propriétaire |
| R-M06-3 | **Un seul moteur de navigateur** (Chromium : Edge, Chrome) ; Firefox et Safari non essayés | moyenne | JS et CSS standard, aucune API propre à Chromium volontaire ; UX-117 = comportement de Chromium | recette sur Firefox et WebKit quand ils sont installables |
| R-M06-4 | **Données synthétiques seulement** : aucune donnée réelle n'a été affichée ; formats, volumes et anomalies réels peuvent révéler des défauts d'affichage | moyenne | jeux synthétiques variés (entreprises A à H des parcours L10, devises, unités, prix absents, 50 000 références) ; parcours d'import guidé M03 | première recette sur des données réelles autorisées par le propriétaire |
| R-M06-5 | **Tas JS en navigation prolongée** (UX-101, V-PERF-01c non tenu) ; second document gardé par le cache arrière / avant | faible | 500 navigations : +4,6 à +6,1 % ; session révoquée → écran de connexion, page restaurée purgée (11/11) | mesure après préchauffage (changement de protocole à décider) |
| R-M06-6 | **Première ouverture des analyses lente à grand volume** (UX-59) : 1,0 s à 1 000 réf., 2,2 s à 5 000, ≈ 4 s estimés à 10 000 (non mesuré) | faible à moyenne | indicateur « Chargement en cours… » avec explication ; lectures suivantes en cache | lot M03 du cache dérivé (`NOTE_OPTIMISATION_M03_UX59.md`) |
| R-M06-7 | **CA lu comme complet ou comme marge** | moyenne | statuts observé / estimé / partiel / non disponible, « jamais 0 », aucune marge calculée (UX-133, UX-135) ; contrôle manuel 27/27 | aucune ; un import de coûts rendrait une marge possible, à concevoir avec ses propres garde-fous |
| R-M06-8 | **Proposition de stock périmée utilisée pour commander** | moyenne | quantité barrée, « Recalcul nécessaire », colonne « État du jeu » dans l'export (UX-121, UX-129) | aucune |
| R-M06-9 | **Migration d'identité v2 irréversible sans sauvegarde** : une version antérieure refuse la base v2 ; restaurer perd les changements de comptes postérieurs | moyenne | sauvegarde à froid vérifiée obligatoire, procédure répétée (`PROCEDURE_INTEGRATION_ET_RESTAURATION.md`) | aucune |
| R-M06-10 | **Exposition publique** : SEC-06 (charge réelle, flux de bout en bout) et SEC-07 (HTTPS, domaine) ouverts ; aucune réinitialisation de mot de passe en libre-service | élevée | développement local seulement ; `vercel.json` sans déploiement ; réinitialisation par la console locale | module d'industrialisation (M07) |
