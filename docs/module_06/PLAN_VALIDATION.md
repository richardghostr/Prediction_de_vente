# M06 — Plan de validation

Ce plan s'applique de L01 à L11. Pour L00, la validation porte sur les livrables documentaires, les prototypes et la CI (§4).

Aucune graine scientifique n'est consommée par M06. Les recettes techniques peuvent rejouer des données synthétiques déjà consommées, **sans mesure scientifique**, comme en L00.

## 1. Familles de contrôles

| ID | Contrôle | Outil | Seuil | Lots |
|---|---|---|---|---|
| V-NR-01 | Non-régression Python complète | CI (Linux 3.11, Windows 3.11/3.14) | 0 échec, liste nominative comparée | tous |
| V-NR-02 | Recettes navigateur M05 (Stocks) | `tests/e2e/browser_recette_m05_l10.mjs` | 100 % | L01, L05, L10 |
| V-NR-03 | Recettes M04 (explication) et M03 (import) | recettes `tests/e2e/` existantes | 100 % | L07, L08, L10 |
| V-ROLE-01 | Lecteur : aucune action d'écriture ni d'export affichée ; serveur en 403 si l'action est forcée | e2e par rôle + HTTP | 0 action visible interdite | L01, L02, L09 |
| V-ISO-01 | Organisation B : aucune donnée de A visible | e2e deux comptes | 0 | L02, L10 |
| V-ISO-02 | Changement d'espace ou d'organisation dans un même onglet : contexte, caches, tiroirs et sélections remis à zéro | e2e (nouveau) | 0 donnée résiduelle | L02, L10 |
| V-SEC-01 | CSP inchangée, aucun script en ligne, CSRF sur toute écriture | test `middleware`, grep `<script>` en ligne | inchangé | tous |
| V-DATA-01 | Unités : aucune somme ni axe partagé entre unités ; formateur unique | unitaires (`node:test`) + e2e | 0 | L01, L06 |
| V-DATA-02 | Fourchette affichée seulement si elle est publiée | unitaire de rendu + e2e (espace sans fourchette) | 0 | L01, L07 |
| V-DATA-03 | Niveaux A/B/C, motifs, « Horizon ne passe aucune commande », aucune validation commerciale suggérée | e2e textes | 100 % | L05 |
| V-A11Y-01 | Automatique : noms, contraste ≥ 4,5:1, cibles ≥ 24 px, `caption`, lien d'évitement | script d'audit L00 étendu | 0 écart | L04, L10 |
| V-A11Y-02 | Manuel : NVDA + Edge, clavier seul, zoom 400 %, mouvement réduit | grille consignée | grille complète | L04, L10 |
| V-RESP-01 | Débordement horizontal nul à 320, 375, 768, 1366 et 1920 px, simple et expert, clair et sombre | script d'audit | 0 px | L04, L10 |
| V-PERF-01 | Page prête ≤ 400 ms ; JS initial ≤ 150 Ko compressés hors graphiques ; tas stable (± 10 %) après 50 navigations | mesures CDP (script d'audit) | seuils | L06, L10 |
| V-UX-01 | Validation avec utilisateurs (au moins 1 personne par persona A, C et E), tâches P-01, P-11, P-06 | protocole écrit avant les séances | **seulement avec de vrais participants** ; sinon « non réalisée » | L10 |
| V-VIS-01 | Captures avant / après comparées, validées par le propriétaire (recette graphique facultative, non bloquante) | scripts de capture | — | L03, L10 |

## 2. Données de recette

- Instance isolée (`uvicorn` sur un port libre, `WORKSPACES_DIR` dans `%LOCALAPPDATA%\Horizon-QA\…` marqué `.horizon-owner.json`).
- Ne jamais lancer `horizon-start.bat` si l'instance de l'utilisateur tourne.
- Comptes synthétiques : administrateur, analyste, lecteur (organisation A) ; administrateur (organisation B).
- Espaces : complet, sans inventaire, sans fourchette, en échec d'entraînement.
- Aucune donnée réelle, aucun `workspaces/` du dépôt.

## 3. Critères de clôture M06

- Aucun P0 ni P1 ouvert.
- V-NR, V-ROLE, V-ISO, V-SEC et V-DATA verts.
- Objectifs A11Y et RESP atteints.
- V-PERF tenu.
- Écarts restants inscrits au registre avec leur lot ou leur motif.

## 4. Validation de L00

| Élément | Contrôle | Résultat |
|---|---|---|
| Interface de production | `git diff e77fe93 -- src/` | aucune modification |
| Prototypes | `node --check` sur les scripts ; 42 captures A/B/C (1366 et 390 px, clair et sombre) + comparaison | 0 erreur JS, 0 débordement (`captures/prototypes/rapport_captures_prototypes.json`) |
| Audit | 62 captures + `mesures_ux.json` | 0 erreur JS ; mesures consignées |
| Lint bloquant | `flake8 --select=E9,F63,F7,F82` | voir `RAPPORT_L00.md` |
| CI | 6 contrôles sur la PR brouillon | voir `RAPPORT_L00.md` |
