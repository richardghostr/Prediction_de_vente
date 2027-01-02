# M06-L04 — Accessibilité, responsive et finition

Date : 29/12/2026. Branche `feature/module-06-ux-ui`, PR #32 (brouillon). Base : `8a50989` (L03 validé par le
propriétaire le 29/12). Autorisation : message du propriétaire du 29/12 (L04 intégral ; ni L05, ni fusion, ni déploiement).

Légende des preuves : **réalisé** (code présent), **testé** (test automatique exécuté), **observé** (capture relue),
**non vérifié**. Objectif de conception : WCAG 2.2 AA ; **aucune conformité n'est revendiquée** (`MATRICE_ACCESSIBILITE.md`).

## 1. Méthode

- Instance QA isolée (port 8061, `HORIZON_TODAY=2025-08-23`, données synthétiques, jamais `workspaces/`) ; Edge sans interface
  piloté par CDP ; aucune dépendance npm, aucun nouveau paquet Python.
- Audit automatique `tests/e2e/a11y_m06_l04.mjs` + règles `a11y_rules.mjs` : noms et rôles lus dans l'arbre d'accessibilité
  du navigateur, titres, régions, débordement, contraste en rendu réel, cibles, graphiques, tableaux, focus, dialogues,
  raccourcis, mouvement réduit, plus de 2 000 magasins (réponses simulées).
- Contrôles négatifs : `tests/e2e/fixtures/a11y_defauts.html` (11 défauts volontaires) ; **12/12** règles les détectent.
- Avant = première exécution (mode rapide, 58 configurations) ; après = mode complet (170 configurations).

## 2. L04-A — finition visuelle (corrections esthétiques de L03)

| Objectif | Avant | Correction | Après (observé) |
|---|---|---|---|
| A. Hiérarchie | fiabilité répétée dans la barre latérale, période et périmètre redits dans les indicateurs | bloc de fiabilité retiré de la barre latérale ; jours non vus dits une fois, dans la situation (D-M06-41) ; provenance du modèle en mode expert seulement | `03-synthese-1366x768.png`, `07-…-sombre-expert.png` |
| B. 1366×768 sans défilement | graphique et priorités l'un sous l'autre ; priorités hors écran | grille graphique + priorités à partir de 1 280 px, graphique 240-380 px selon la hauteur (D-M06-43) | périmètre, fraîcheur, période, situation, indicateurs, priorité principale et graphique (axe compris) visibles ; la légende passe sous la ligne de flottaison (texte non réduit, graphique non écrasé) |
| C. Bandeau sans alerte | bloc haut de plusieurs lignes | une ligne datée « Aucune alerte connue au … (date du serveur) » + « Limites des contrôles » (ne garantit ni l'absence de problème ni la stabilité) | `03-…` |
| D. Ordre des alertes | ordre de gravité seul ; ventes vieilles de 391 jours après le biais ; conseil hebdomadaire sur une période passée ; « fourchette » sans fourchette | catégories 1-5 publiées par le serveur, tri (catégorie, gravité) ; textes conditionnés (D-M06-42) ; aucun calcul modifié | `08-synthese-donnees-obsoletes.png` : obsolescence d'abord ; tests Python 114/114 |
| E. Typographie numérique | « 79,75kg » (espace fine invisible en gras), « e - mail » (chiffres tabulaires globaux) | espace insécable, chiffres tabulaires ciblés (D-M06-40) | « 79,75 kg », « 460,5 pièces », « 27 % par jour », « −18,5 % » insécables ; aucun arrondi changé |
| F. Mode simple | limites méthodologiques au même niveau que les résultats | limites de fiabilité repliées (« Détail ») en mode simple, jamais supprimées ; qualification des stocks dans « Limites des recommandations de stock » | `08-…` |
| G. Barre latérale | rôle et organisation tronqués, fiabilité répétée | 248 px (232 px ≤ 1 280 px), retour à la ligne, aucune rubrique retirée | `04-synthese-1920x1080.png` : toutes les rubriques et le périmètre visibles |
| H. Connexion | bascule de thème dans le flux du formulaire | bascule en haut à droite, champs obligatoires annoncés, erreur associée aux champs (D-M06-44) | `01-connexion-*.png`, `02-connexion-390-erreur.png` |

## 3. L04-B — accessibilité : défauts corrigés et mesures

| Règle (audit) | Avant | Après | Correction |
|---|---|---|---|
| `tableau-nom` / `tableau-entetes` | 38 / 2 | 0 / 0 | légendes sur 32 tableaux, en-têtes des raccourcis et des étapes (UX-42) |
| `graphique-nom` / `graphique-alternative` | 5 / 33 | 0 / 0 | `chartAlt`, `altTableHtml` : nom + tableau sur les mêmes valeurs (D-M06-46) |
| `cible` / `cible-mobile` | 39 / 3 | 0 / 0 | 24 px, exception d'espacement 2.5.8, 44 px mobile (D-M06-48) |
| `contraste` | 3 | 0 | flèche de tri 1,67 → ≥ 4,5:1, décompte des filtres 3,83 → ≥ 4,5:1 ; orange 2,88 → 3,54:1 (D-M06-47) |
| `debordement` | 2 | 0 | UX-39 (collision `.var`), champ fichier, tableau non borné |
| `tronque` (avertissement) | 19 | 0 | retour à la ligne des noms |
| Dialogues : focus à l'ouverture | 3 KO (membres, raccourcis, fiche) | OK | `openLayer` (D-M06-45) |
| Titres (espace vide) | 2 pages sans h1 | 0 | UX-40 |

Registre : UX-11, 12, 13, 16, 24 **résolus** ; UX-39 à UX-44 trouvés et résolus ; **UX-45 ouvert** (raccourcis à une touche
sans désactivation, WCAG 2.1.4, P3). Détail : `REGISTRE_DEFAUTS_UX.md` § L04.

## 4. L04-C — graphiques et tableaux

- Synthèse : bascule graphique / tableau existante (L03) vérifiée : même adresse, tableau légendé « Ventes observées et
  prévues, en kg », 21 lignes (**testé**). Détail par produit et par magasin : tableau équivalent par unité (**réalisé**).
- Fiabilité (simple et expert : jour de la semaine, horizon, mois) et fiche série : « Voir en tableau » (**observé**
  `13-…`). Valeur absente « non disponible », jamais 0 ; « — » = sans objet (jour passé ou futur).
- Importance des variables : valeur relative lue en texte (barre seule auparavant).
- Cas couverts par les jeux QA : multi-unités, deux devises, fourchette indisponible, données anciennes (391 jours),
  historique court, espace vide, noms Unicode extrêmes (`09-`, `10-…`). Non couverts par un jeu dédié en L04 : valeurs
  négatives, séries entièrement nulles (non vérifié). Contrats M04 et M05 inchangés (aucun appel ni champ modifié).

## 5. L04-D — responsive et zoom

11 largeurs (320 à 1 920 px), zoom 200 % et 400 %, 12 pages en clair simple, 1 366 px en sombre expert : **0 débordement,
0 troncature, 0 cible insuffisante** (**testé**). Tableaux bidimensionnels : défilement local. Aucun `overflow:hidden` global.
Mobile : priorités avant les analyses secondaires (`05-`, `06-…`, **observé**). Non vérifié : retour d'une fiche avec filtres
conservés sur mobile au-delà de l'adresse (la recette L02 le teste à 1 366 px).

## 6. L04-E et F — mouvement, états dynamiques, clavier, lecteur d'écran

- `prefers-reduced-motion: reduce` émulé : 0 transition ou animation résiduelle sur 31 éléments (**testé**).
- Clavier (**testé**) : parcours Tab sur chaque page (focus toujours visible, jamais perdu, centre jamais masqué), Ctrl+K,
  menu des espaces, membres, aide, fiche série, tiroir mobile : ouverture avec focus intérieur, Échap ferme et rend le focus ;
  raccourci « 2 » ignoré pendant une saisie ; magasin n° 2 500 (au-delà des 2 000) trouvé, choisi, conservé par lien.
- Lecteur d'écran : **NVDA absent du poste ; aucun essai réel**. Inspection de l'arbre d'accessibilité seulement ; procédure
  manuelle de 30 minutes dans `MATRICE_ACCESSIBILITE.md` §5. Annonces (entraînement, calcul des stocks) relues dans le code,
  non entendues.

## 7. L04-G — automatisation et coût CI

- Job `ui-a11y` (Ubuntu, Python 3.11, Node 22, Chrome) : `node --test tests/web/*.test.mjs`, puis
  `python tests/e2e/run_ui_audit.py` (dossier temporaire marqué, comptes aléatoires, uvicorn + worker isolés, jeu synthétique
  graine d'interface 6401 entraîné par la vraie file, espace vide, négatifs puis 180 configurations), rapport en artefact.
- Mesure locale du lanceur (**testé**) : préparation 6 s, entraînement 12,5 s, audit 196 s, **total 214 s** ; négatifs 12/12,
  application 13/13, 0 constat. Durée CI attendue : installation des dépendances + ~4 min ; à confirmer sur le run du SHA final.
- Pas de délais arbitraires sur les résultats : attentes conditionnelles (`waitFor`) ; courtes pauses de stabilisation seulement.

## 8. Tests exécutés (29/12, worktree `module06-dev`)

| Ensemble | Commande | Résultat |
|---|---|---|
| Node (format, composants…) | `node --test tests/web/*.test.mjs` | **58/58** |
| Python ciblés (UI, alertes, M04 L10, M05 UX) | `pytest tests/unit/test_m06_* tests/integration/test_web_api.py test_plan_flow.py test_tracking_flow.py tests/module04/test_m04_l10_defects.py … tests/module05/test_m05_l10_ux.py …` (13 fichiers) | **114 réussis** |
| Lint | `flake8 src tests --select=E9,F63,F7,F82` | **0** |
| Audit négatif / application (QA) | `a11y_m06_l04.mjs --negatif` ; complet | **12/12** ; **13/13**, 170 configurations, 0 constat |
| Audit autonome (jeu CI) | `run_ui_audit.py` | **12/12** et **13/13**, 180 configurations |
| Recettes L01 / L02 / L03 / sessions | `recette_m06_l0*.mjs` | **19/19**, **102/102**, **45/45** (3 contrôles mis à jour, non affaiblis), **16/16** ; 0 erreur JS |
| Suite complète | CI (Linux 3.11 et Windows) | voir le run du SHA final (PR #32) |

Écart de méthode : une fois, les tests Python ciblés ont tourné pendant l'entraînement synthétique de l'audit (deux tâches
lourdes en parallèle, contrairement à la règle) ; aucun incident, non répété.

## 9. Performances (même serveur, mêmes données, `perf_m06_l03.mjs`)

| Mesure | L03 | L04 |
|---|---|---|
| Connexion prête | 941 ms, 92 Kio | 933 ms, 94 Kio |
| Synthèse à froid (vue / graphique) | 366 / 528 ms | 432 / 438 ms |
| Synthèse à chaud (graphique) | 277 ms | 222 ms |
| Navigation (médianes : prévisions, données, stocks, synthèse) | 64, 60, 169, 65 ms | 61, 62, 168, 62 ms |

Écarts dans le bruit de mesure ; pas de cache serveur ajouté (arbitrage du propriétaire). `captures/l04/perf_l04.json`.

## 10. Captures

Planche L03/L04 : `captures/l04/PLANCHE.md` (16 captures, relues une à une). Rapports d'audit : `audit_avant.json`,
`audit_apres.json`, `audit_autonome_local.json`.

## 11. Contrats préservés

Aucun moteur, seuil scientifique ni calcul modifié ; `service.alerts()` : textes, catégorie et ordre seulement. Sécurité M02
inchangée (CSP, CSRF, sessions, autorisations : aucune route ni en-tête modifié). Données : aucun accès à `workspaces/`,
`models/`, `reports/` ; graines d'interface seulement (6401). Seuils de fraîcheur 2 et 7 jours documentés comme conventions
d'interface provisoires (D-M06-50).

## 12. Réserves et recommandations pour L05

1. **Essai réel avec un lecteur d'écran** (NVDA ou VoiceOver) selon la procédure §5 de la matrice : seule validation absente
   des critères 1.3.1 (ordre de lecture) et 4.1.3 (annonces).
2. **UX-45** : réglage pour désactiver les raccourcis à une touche (WCAG 2.1.4).
3. Critères non vérifiés : 1.4.12 (espacement du texte), 1.4.13 (infobulles des graphiques).
4. Jeu de démonstration avec valeurs négatives et séries entièrement nulles pour les graphiques.
5. L05 (Approvisionner) : garder le job `ui-a11y` bloquant et ajouter la fiche produit unique à la matrice des pages.
6. Recette graphique manuelle par le propriétaire : facultative, **non réalisée**.
