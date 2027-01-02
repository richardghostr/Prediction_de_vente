# M06-L00 — Rapport : audit UX/UI, stratégie produit, architecture frontend et propositions visuelles

| | |
|---|---|
| Date | 28/12/2026 |
| Base | `main` `e77fe93` (M05 intégré) |
| Branche | `feature/module-06-ux-ui` (PR brouillon vers `main`) |
| Périmètre | **L00 uniquement.** Interface de production **non modifiée** (`git diff e77fe93 -- src/` vide). L01 non commencé |
| Verdict | L00 livré. Direction artistique **en attente du choix du propriétaire** (D-M06-01) |

## 1. Livrables

| Document | Contenu |
|---|---|
| `INVENTAIRE_FRONTEND.md` | socle, vues, dialogues, interactions, fonctions fictives ou mal rangées, composants réutilisables (avec emplacements du code) |
| `AUDIT_UX_UI.md` | méthode et limites, audit visuel, dataviz et BI, accessibilité, performances de référence, préservation M01-M05, contradictions |
| `PARCOURS_UTILISATEURS.md` | 8 personas (hypothèses), 20 parcours de bout en bout |
| `ARCHITECTURE_INFORMATION.md` | 4 univers, arborescence cible, correspondance avec l'existant, mécanismes transverses |
| `DESIGN_SYSTEM_PROPOSE.md` | intention, anti-patterns, comparaison A/B/C, jetons, composants |
| `REGISTRE_DEFAUTS_UX.md` | UX-01 à UX-26 (0 P0, 4 P1, 16 P2, 6 P3) |
| `PLAN_IMPLEMENTATION.md` | options technologiques A/B/C, lots L00 à L11 |
| `PLAN_VALIDATION.md` | contrôles V-NR, ROLE, ISO, SEC, DATA, A11Y, RESP, PERF, UX, VIS |
| `DECISIONS_ARCHITECTURE.md` | D-M06-01 à D-M06-14 |
| `prototypes/` | `index.html` (comparaison), `a-executive/`, `b-operational/`, `c-signature/`, `shared/`, `README.md` (ouverture sous Windows) |
| `captures/avant/` | 62 captures de l'existant + `mesures_ux.json` |
| `captures/prototypes/` | 42 captures A/B/C + `comparaison-1600.png` + `rapport_captures_prototypes.json` |
| `tests/e2e/audit_ux_m06_l00.mjs`, `tests/e2e/capture_prototypes_m06.mjs` | outils d'audit et de capture (Edge par CDP, sans npm, hors CI) |

## 2. Résultats principaux

- **Défauts.**
  - Aucun P0 : isolation entre organisations observée, refus serveur systématique.
  - **4 P1** : fourchette « 80 % » affichée sans fourchette (UX-01) ; exports visibles par le lecteur, avec un 403 JSON brut au clic (UX-02) ; kg et pièces sur un même axe (UX-04) ; exception anglaise brute en mode simple (UX-07).
- **Parcours.**
  - Impossible : comparer deux périodes (P-07).
  - En impasse : l'export pour le lecteur (P-09).
  - Éclatés sur 6 onglets : les parcours d'achat (P-11 à P-15).
- **Navigation.** Elle suit l'ordre des modules et non les questions métier : une page a deux noms, les promotions sont dans Données, « Compléter votre fichier » est dans Prévisions, et il n'y a aucun contexte partagé.
- **Accessibilité** (automatique ; aucune conformité revendiquée) :
  - focus visible 25/25 ;
  - graphiques sans nom ;
  - aucun tableau avec `caption` ;
  - cibles < 24 px (15 dans Stocks) ;
  - débordements de 5 à 109 px ;
  - pas de lien d'évitement.
- **Performances** (8 séries, cache chaud) : page prête en ≈ 320 ms ; API la plus lente 445 ms (onglet suivi) ; ECharts (1,03 Mo) chargé partout.
- **Contradiction documentaire.** L10-10 est dit ouvert dans `TRANSMISSION_MODULE_06.md` et résolu dans `RAPPORT_L10_BIS.md`. Le débordement mesuré en L00 est suivi sous UX-11 (D-M06-09).

## 3. Prototypes

Trois directions réellement différentes (structure, navigation, densité, typographie, graphiques) sur les mêmes données synthétiques :
- **A. Executive Intelligence** : phrase-titre, Palatino Linotype, peu de cadres.
- **B. Operational Intelligence** : file de travail et détail, clavier, tableaux denses.
- **C. Horizon Signature** : ligne d'horizon passé / futur, Bahnschrift, frise des ruptures, contexte en phrase.

Contrôles :
- 42 captures (1366 et 390 px) : 0 erreur JS, 0 débordement.
- Polices système, aucune dépendance externe.
- Libellés A/B/C de M05 et « Horizon ne passe aucune commande ».

Défauts trouvés et corrigés dans les prototypes pendant l'inspection des captures :
- fourchette passée en paires ;
- graphique de simulation sans échelle ;
- barres comparatives mêlant les unités (échelle désormais par unité, période précédente en gris) ;
- carte de chaleur écrasée (normalisation min-max) ;
- couverture qui ignorait les livraisons en cours.

Recommandation non décisionnelle : synthèse **C + file de travail B + mode simple proche de A**.

**Ouvrir sous Windows.** Double-cliquer sur `docs\module_06\prototypes\index.html`, ou lancer `start docs\module_06\prototypes\index.html` depuis la racine du dépôt (détails dans `prototypes/README.md`).

## 4. Recommandation technologique

Option **B, migration progressive** : JS natif en modules ES, vérification de types par JSDoc, sans build ni dépendance de production. La CSP reste intacte et le retour arrière se fait vue par vue (D-M06-02, proposée). La réécriture React/TS/Vite (option C) n'est pas recommandée à ce stade : coût élevé, nouvelle chaîne à auditer, compatibilité M02-M05 à reprouver.

## 5. Preuves et limites

| Élément | Commande / source | Résultat |
|---|---|---|
| Production inchangée | `git diff --stat e77fe93 -- src/` | vide |
| Lint bloquant | `python -m flake8 src tests --count --select=E9,F63,F7,F82` | 0 |
| Syntaxe des scripts | `node --check` (prototypes, outils `.mjs`) | 0 erreur |
| Graines | aucune graine de recherche dans les outils M06. La graine technique de la recette (50599, déjà consommée) a été rejouée pour peupler l'instance QA, **sans mesure** | conforme |
| Instance QA | uvicorn 8061 arrêté. Dossier QA marqué, conservé (non nettoyé sans autorisation). Serveur de l'utilisateur (8000) non touché | aucun processus résiduel |
| CI | PR brouillon, 6 contrôles | voir §7 |

Limites :
- aucune étude utilisateur, aucun temps humain ;
- volume de 8 séries ;
- aucun lecteur d'écran réel ;
- aucune conformité WCAG revendiquée ;
- recette graphique manuelle « non réalisée » (facultative).

## 6. Décisions attendues du propriétaire

1. **D-M06-01** : direction artistique (A, B, C ou synthèse).
2. **D-M06-02** : option technologique B.
3. Autorisation de **L01** (corrections P1, sans refonte visuelle).

## 7. CI

Voir la PR brouillon. Les résultats du SHA final seront consignés dans la description de la PR.
